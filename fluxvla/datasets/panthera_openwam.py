# Copyright 2026 Limx Dynamics
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Panthera joint-space serving I/O for the OpenWAM Alpha80 representation."""

import html
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from deploy.panthera.kinematics import PantheraKinematics, validate_state_vector
from fluxvla.engines import DATASETS, TRANSFORMS

_SCALED = [0, 1, 2, 9]  # XYZ and gripper openness


def padded_embedding_mask(embeddings: torch.Tensor) -> torch.Tensor:
    """Recover each Wan prompt's prefix through its last nonzero token."""
    positions = torch.arange(embeddings.shape[1], device=embeddings.device)
    populated = embeddings.ne(0).any(dim=-1)
    length = torch.where(populated, positions + 1, 0).amax(dim=1, keepdim=True)
    return positions < length


def _bounds(path, field):
    path = Path(path).expanduser()
    if path.suffix == '.npy':
        stats = np.load(path, allow_pickle=True).item()
    elif path.suffix == '.json':
        stats = json.loads(path.read_bytes())
    else:
        raise ValueError(f'Expected .json or .npy normalization stats: {path}')
    stats = stats.get('norm_stats', stats)
    entry = stats['eef' if field == 'eef_state' and field not in stats else field]
    bounds = np.asarray([entry['min'], entry['max']], np.float32)
    if bounds.shape != (2, 10) or not np.isfinite(bounds).all():
        raise ValueError(f'Expected ten finite {field} min/max values')
    low, high = bounds
    if (low > high).any():
        raise ValueError(f'Inverted {field} min/max values')
    return low, np.maximum(high - low, np.float32(1e-6))


def _joint_kinematics(urdf_path, norm_stats):
    if urdf_path is None:
        urdf_path = (os.environ.get('PANTHERA_OPENWAM_URDF') or
                     Path(norm_stats).expanduser().parent / 'panthera_6dof.urdf')
        if not Path(urdf_path).expanduser().is_file():
            raise ValueError(f'Panthera joint-space URDF missing at {urdf_path}. '
                             'Set urdf_path or PANTHERA_OPENWAM_URDF.')
    return PantheraKinematics(urdf_path)


def _mosaic(obs):
    canvas = Image.new('RGB', (320, 384))
    for keys, size, origin in (
        (('cam_high', 'image', 'front'), (320, 256), (0, 0)),
        (('cam_left_wrist', 'wrist_image', 'wrist_left'), (160, 128), (0, 256)),
        (('cam_right_wrist', 'wrist_right'), (160, 128), (160, 256)),
    ):
        frame = next((obs[k] for k in keys if obs.get(k) is not None), None)
        if frame is None:
            if keys[0] == 'cam_right_wrist':
                continue
            raise ValueError(f'Missing Panthera camera {keys[0]}')
        frame = np.asarray(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f'Expected HWC uint8 RGB frame for {keys[0]}')
        canvas.paste(Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR), origin)
    image = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).unsqueeze(0).to(torch.bfloat16)
    return image.mul_(2 / 255).sub_(1)


@DATASETS.register_module()
class PantheraOpenWAMInputs:
    """Prepare RGB, normalized state, and exact cached or tokenized instruction."""

    def __init__(self, norm_stats, prompt_cache_path=None, tokenizer_path=None,
                 input_state_space='joint', urdf_path=None):
        if input_state_space not in ('joint', 'eef'):
            raise ValueError(f'Unknown input_state_space: {input_state_space}')
        self.kinematics = _joint_kinematics(urdf_path, norm_stats) if input_state_space == 'joint' else None
        self.low, self.span = _bounds(norm_stats, 'eef_state')
        self.prompts = {}
        if prompt_cache_path:
            cache = torch.load(Path(prompt_cache_path).expanduser(), map_location='cpu', weights_only=True)
            for prompt, embed in cache.items():
                if embed.ndim != 3 or embed.shape[:2] != (1, 512) or not embed.is_floating_point():
                    raise ValueError(f'Expected [1, 512, D] cached prompt embedding for {prompt!r}')
                self.prompts[prompt] = (embed, padded_embedding_mask(embed))
        self.tokenizer = None
        if tokenizer_path:
            import sentencepiece as spm
            self.tokenizer = spm.SentencePieceProcessor(model_file=str(Path(tokenizer_path).expanduser()))
        if not self.prompts and self.tokenizer is None:
            raise ValueError('Expected a prompt cache or UMT5 tokenizer')

    def __call__(self, obs):
        state = (self.kinematics.fk(obs['qpos']) if self.kinematics else
                 validate_state_vector(obs['state'], 10).astype(np.float32))
        proprio = np.zeros((1, 80), np.float32)
        proprio[0, :10] = state
        proprio[0, _SCALED] = np.clip((state[_SCALED] - self.low[_SCALED]) / self.span[_SCALED] * 2 - 1, -1, 1)
        batch = dict(image=_mosaic(obs), proprio=torch.from_numpy(proprio), active_mask=torch.arange(80) < 10)
        prompt = obs['task_description']
        if prompt in self.prompts:
            batch['prompt_embeds'], batch['lang_masks'] = self.prompts[prompt]
        elif self.tokenizer is not None:
            cleaned = ' '.join(html.unescape(html.unescape(prompt)).split())
            ids = self.tokenizer.encode(cleaned)[:511] + [self.tokenizer.eos_id()]
            tokens = torch.full((1, 512), self.tokenizer.pad_id(), dtype=torch.long)
            tokens[0, :len(ids)] = torch.tensor(ids)
            batch.update(lang_tokens=tokens, lang_masks=torch.arange(512)[None] < len(ids))
        else:
            raise KeyError(f'Instruction missing from OpenWAM prompt cache: {prompt!r}')
        return batch


@TRANSFORMS.register_module()
class DenormalizePantheraOpenWAM:
    """Restore physical tool targets and optionally solve a joint trajectory."""

    def __init__(self, norm_stats, output_space='joint', urdf_path=None):
        if output_space not in ('joint', 'eef'):
            raise ValueError(f'Unknown output_space: {output_space}')
        self.kinematics = _joint_kinematics(urdf_path, norm_stats) if output_space == 'joint' else None
        low, span = _bounds(norm_stats, 'eef')
        self.scale = 2 / span
        self.offset = low + span / 2

    def __call__(self, sample):
        actions = np.asarray(sample['action'], dtype=np.float32)
        if actions.ndim == 3 and actions.shape[0] == 1:
            actions = actions[0]
        if actions.ndim != 2 or actions.shape[1] != 80:
            raise ValueError('Expected an OpenWAM action chunk of shape [T, 80]')
        eef = actions[:, :10].copy()
        eef[:, _SCALED] = eef[:, _SCALED] / self.scale[_SCALED] + self.offset[_SCALED]
        eef[:, 9] = np.clip(eef[:, 9], 0., 1.)
        if self.kinematics is None:
            return eef
        previous = validate_state_vector(sample['state'], 7)
        joints = np.empty((len(eef), 7), np.float32)
        for i, target in enumerate(eef):
            previous = self.kinematics.ik(target, previous)
            joints[i] = previous
        return joints
