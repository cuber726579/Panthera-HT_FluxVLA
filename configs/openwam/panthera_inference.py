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
"""Native ZMQ inference for the Panthera OpenWAM-α 20k policy."""

_base_ = []
import os  # noqa: E402

_weights = os.environ.get('PANTHERA_OPENWAM_DIR', 'checkpoints/panthera_openwam_20k_deploy')
_urdf = os.environ.get('PANTHERA_OPENWAM_URDF', _weights + '/panthera_6dof.urdf')
_tokenizer = os.environ.get('PANTHERA_OPENWAM_TOKENIZER')
_stats = os.environ.get('PANTHERA_NORM_STATS', _weights + '/normalization_stats.npy')
_attention = dict(num_heads=24, attn_head_dim=128, num_layers=30, text_dim=4096, freq_dim=256, eps=1e-6)

inference_model = dict(
    type='PantheraOpenWAM',
    vla_head=dict(
        proprio_dim=80,
        video_dit_config=dict(
            hidden_dim=3072, ffn_dim=14336, in_dim=48, out_dim=48, patch_size=(1, 2, 2),
            has_image_input=False, seperated_timestep=True, fuse_vae_embedding_in_latents=True,
            video_attention_mask_mode='first_frame_causal', **_attention),
        action_dit_config=dict(action_dim=80, hidden_dim=1024, ffn_dim=4096, **_attention)),
    action_horizon=32, num_video_frames=9, denoising_steps=10, scheduler_shift=5.0,
    dit_quant=os.environ.get('PANTHERA_OPENWAM_DIT_QUANT', 'fp8'))

inference = dict(
    task_suite_name='panthera', param_dtype='checkpoint', mixed_precision_dtype='bf16',
    dataset=dict(
        type='PantheraOpenWAMInputs', norm_stats=_stats, urdf_path=_urdf,
        prompt_cache_path=os.environ.get(
            'PANTHERA_OPENWAM_PROMPT_CACHE', None if _tokenizer else _weights + '/prompt_embeds.pt'),
        tokenizer_path=_tokenizer),
    denormalize_action=dict(type='DenormalizePantheraOpenWAM', urdf_path=_urdf))

themis = dict(
    transport=dict(image_keys=['cam_high', 'cam_left_wrist'], state_keys=['qpos'], unnorm_key='panthera'),
    server=dict(
        ckpt_path=_weights + '/checkpoint_deploy_bf16.safetensors', norm_stats_path=_stats,
        dataset_section='inference', mixed_precision_dtype='bf16'))
