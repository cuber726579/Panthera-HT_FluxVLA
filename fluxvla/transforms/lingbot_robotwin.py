"""RoboTwin mapping from Robbyant/lingbot-vla-v2 at be969b8 (Apache-2.0)."""
import json

import numpy as np
import torch
from torchvision.transforms.v2 import Resize

from fluxvla.engines.utils.root import TRANSFORMS

__all__ = [
    'LingBotPantheraActions', 'LingBotPantheraTransform', 'LingBotRobotwinActions',
    'LingBotRobotwinInputs'
]

_ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
_GRIPPERS = [6, 13]
# Released feature layout: 14 arm slots, 14 end-pose slots, 2 grippers.
_FEATURES = (('arm.position', _ARM, slice(0, 12)), ('effector.position',
                                                    _GRIPPERS, slice(28, 30)))
_PANTHERA_SLOTS = [0, 1, 2, 3, 4, 5, 28]


def bounds(stats, key):
    return tuple(
        np.asarray(stats[key][q], dtype=np.float64) for q in ('q01', 'q99'))


@TRANSFORMS.register_module()
class LingBotRobotwinInputs:

    def __init__(self, processor_path):
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(
            processor_path, local_files_only=True)
        self.resize = Resize((256, 256))

    def __call__(self, item):
        state = np.zeros(55, dtype=np.float32)
        # The released apply() path uses q01/q99 for both state and actions.
        for feature, raw, packed in _FEATURES:
            lo, hi = bounds(item['stats'], 'observation.state.' + feature)
            state[packed] = (item['states'][raw] - lo) / (hi - lo +
                                                          1e-6) * 2 - 1
        return self._encode(item['images'], item['task_description'], state)

    def _encode(self, views, task_description, state):
        images, grids = [], []
        for chw in views:
            img = self.resize(torch.as_tensor(chw).float())
            if img.max() <= 2:
                img = (img * 255).round().clamp(0, 255).byte()
            processed = self.processor.image_processor(
                img, return_tensors='pt')
            images.append(processed['pixel_values'])
            grids.append(processed['image_grid_thw'][0])
        prompt = self.processor.tokenizer.apply_chat_template(
            [dict(role='user', content=task_description)],
            tokenize=False,
            add_generation_prompt=False)
        tokens = self.processor.tokenizer(
            prompt,
            padding='max_length',
            padding_side='right',
            truncation=True,
            max_length=72,
            return_tensors='pt')
        return dict(
            images=torch.stack(images),
            image_grid_thw=torch.stack(grids),
            states=torch.from_numpy(state),
            lang_tokens=tokens.input_ids[0],
            lang_masks=tokens.attention_mask[0].bool())


@TRANSFORMS.register_module()
class LingBotPantheraActions:
    """Panthera state normalization and recovery of absolute action targets."""

    def __init__(self, norm_stats, statistic_name='norm_stats', norm_type='mean_std'):
        if norm_type != 'mean_std':
            raise ValueError(f'Panthera expects norm_type="mean_std", got {norm_type!r}')
        with open(norm_stats, encoding='utf-8') as stream:
            stats = json.load(stream)[statistic_name]
        self.state_mean, self.state_scale = self._parameters(
            stats, 'observation.state.')
        self.action_mean, self.action_scale = self._parameters(stats, 'action.')

    @staticmethod
    def _parameters(stats, prefix):
        means, scales = [], []
        for feature, width in (('arm.position', 6), ('effector.position', 1)):
            record = stats[prefix + feature]
            mean = np.asarray(record['mean'], dtype=np.float64)
            std = np.asarray(record['std'], dtype=np.float64)
            if (mean.shape != (width,) or std.shape != (width, )
                    or not np.isfinite(mean).all()
                    or not np.isfinite(std).all() or (std < 0).any()):
                raise ValueError(f'Invalid Panthera statistics for {prefix + feature}')
            means.append(mean)
            scales.append(std + 1e-6)
        return np.concatenate(means), np.concatenate(scales)

    def normalize_state(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (7, ) or not np.isfinite(values).all():
            raise ValueError('Expected seven finite Panthera state values')
        state = np.zeros(55, dtype=np.float32)
        state[_PANTHERA_SLOTS] = (values - self.state_mean) / self.state_scale
        return state

    def __call__(self, item):
        state = item['model_state'][0].detach().float().cpu().numpy()
        return self.denormalize_actions(item['action'], state)

    def normalize_actions(self, targets, normalized_state):
        """Encode committed absolute targets relative to this inference request."""
        relative = np.array(targets, dtype=np.float64, copy=True)
        if relative.ndim != 2 or relative.shape[1] != 7 or not np.isfinite(relative).all():
            raise ValueError('Expected finite Panthera action targets with shape [L, 7]')
        relative[:, :6] -= self._arm_state(normalized_state)
        packed = np.zeros((1, len(relative), 55), dtype=np.float32)
        packed[0][:, _PANTHERA_SLOTS] = (relative - self.action_mean) / self.action_scale
        return torch.from_numpy(packed)

    def _arm_state(self, normalized_state):
        if normalized_state.shape != (55, ):
            raise ValueError('Expected a packed Panthera state of shape (55,)')
        return normalized_state[:6] * self.state_scale[:6] + self.state_mean[:6]

    def denormalize_actions(self, actions, normalized_state):
        actions = np.asarray(actions)
        normalized_state = np.asarray(normalized_state)
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[-1] != 55:
            raise ValueError(f'Expected one [1, T, 55] action chunk, got {actions.shape}')
        targets = actions[0][:, _PANTHERA_SLOTS] * self.action_scale + self.action_mean
        # Use the same rounded state that was sent to the BF16 policy.
        targets[:, :6] += self._arm_state(normalized_state)
        return targets.astype(np.float32)


@TRANSFORMS.register_module()
class LingBotPantheraTransform(LingBotRobotwinInputs):
    """Pack the two camera views and the seven active Panthera joints."""

    def __init__(self, processor_path, norm_stats, statistic_name='norm_stats',
                 norm_type='mean_std'):
        self.actions = LingBotPantheraActions(norm_stats, statistic_name, norm_type=norm_type)
        super().__init__(processor_path)
        self.action_joint_mask = torch.zeros(55, dtype=torch.bool)
        self.action_joint_mask[_PANTHERA_SLOTS] = True

    def __call__(self, item):
        views = item['images']
        if len(views) != 2 or any(
                image.ndim != 3 or image.shape[0] != 3 for image in views):
            raise ValueError('Expected top and left wrist CHW RGB images')
        state = self.actions.normalize_state(item['states'])
        result = self._encode(views, item['task_description'], state)
        result['img_masks'] = torch.ones(len(views), dtype=torch.bool)
        result['action_joint_mask'] = self.action_joint_mask.clone()
        return result


@TRANSFORMS.register_module()
class LingBotRobotwinActions:

    def __init__(self, norm_stats, statistic_name='norm_stats'):
        if not isinstance(norm_stats, dict):
            with open(norm_stats, encoding='utf-8') as f:
                norm_stats = json.load(f)
        self.stats = norm_stats[statistic_name]

    def __call__(self, item):
        actions = np.asarray(item['action'])
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[
                -1] != 55:
            raise ValueError(
                f'Expected one [1, T, 55] action chunk, got {actions.shape}')
        result = np.empty((actions.shape[1], 14), dtype=np.float32)
        for feature, raw, packed in _FEATURES:
            lo, hi = bounds(self.stats, 'action.' + feature)
            result[:, raw] = (
                (actions[0, :, packed] + 1) / 2) * (hi - lo + 1e-6) + lo
        return result
