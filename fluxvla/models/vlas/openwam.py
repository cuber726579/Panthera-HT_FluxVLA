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
"""Native OpenWAM inference for Panthera."""

import re
import secrets

import torch
from accelerate import init_empty_weights
from torch import nn
from torch.nn import functional as F

from fluxvla.engines import HEADS, VLAS
from fluxvla.datasets.panthera_openwam import padded_embedding_mask
from ..heads.fastwam_head import FastWAMJointHead
from ..third_party_models.fastwam.modules.wan_video_text_encoder import WanTextEncoder
from .fastwam_vla import FastWAMVLA


@HEADS.register_module()
class OpenWAMHead(FastWAMJointHead):
    """Joint FastWAM experts with OpenWAM mutual attention and masked denoising."""

    def _build_mot_attention_mask(self, video_seq_len, action_seq_len,
                                  video_tokens_per_frame, device):
        mask = super()._build_mot_attention_mask(video_seq_len, action_seq_len,
                                                 video_tokens_per_frame,
                                                 device)
        # Future video sees actions. The observed frame remains independent.
        mask[video_tokens_per_frame:video_seq_len, video_seq_len:] = True
        return mask

    @torch.no_grad()
    def predict_action(self, first_frame_latents, context, context_mask,
                       action_horizon, video_latent_shape, num_inference_steps,
                       *, proprio, active_mask, seed):
        """Denoise both streams and return the packed [B, T, D] actions."""
        if num_inference_steps <= 0:
            raise ValueError('num_inference_steps must be positive')
        if proprio.ndim == 1:
            proprio = proprio.unsqueeze(0)
        if active_mask.dtype != torch.bool or active_mask.shape != (self.action_expert.action_dim,):
            raise ValueError('Expected a boolean active_mask over the packed action dimensions')
        context, context_mask = self._append_proprio_to_context(
            context, context_mask, proprio)
        batch = first_frame_latents.shape[0]
        device, dtype = first_frame_latents.device, first_frame_latents.dtype

        # Wan samples video noise in FP32 on CPU and action noise in model
        # precision on the action device. Each stream starts from the request seed.
        video = torch.randn(
            (batch, *video_latent_shape), generator=torch.Generator(device='cpu').manual_seed(seed),
            device='cpu', dtype=torch.float32).to(device=device, dtype=dtype)
        action = torch.randn(
            (batch, action_horizon, self.action_expert.action_dim),
            generator=torch.Generator(device=device).manual_seed(seed), device=device, dtype=dtype)
        initial_action_noise = action
        scheduler = self.video_inference_scheduler
        grid = torch.linspace(1., 0., num_inference_steps + 1, device='cpu', dtype=torch.float32)
        timesteps = (scheduler._phi(grid, scheduler.shift) * scheduler.num_train_timesteps).tolist()
        for timestep, next_timestep in zip(timesteps, timesteps[1:]):
            sigma = timestep / scheduler.num_train_timesteps
            next_sigma = next_timestep / scheduler.num_train_timesteps
            video[:, :, :1] = first_frame_latents
            time = first_frame_latents.new_full(
                (batch, ), timestep)
            video_flow, action_flow = self._predict_joint_noise(
                video, action, time, time, context, context_mask,
                self.video_expert.fuse_vae_embedding_in_latents)
            delta = next_sigma - sigma
            video = video + video_flow * delta
            action = torch.where(active_mask, action + action_flow * delta,
                                 initial_action_noise * next_sigma)
        return action


class WeightOnlyLinear(nn.Module):
    """Per-output-channel video DiT weights with transient activation quantization."""

    def __init__(self, linear, mode):
        super().__init__()
        dtype = torch.int8 if mode == 'int8' else torch.float8_e4m3fn
        limit = 127 if mode == 'int8' else 448
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax(dim=1, keepdim=True) / limit).clamp_min(1e-12)
        quantized = (weight / scale).clamp_(-limit, limit)
        if mode == 'int8':
            quantized.round_()
        self.register_buffer('weight', quantized.to(dtype))
        self.register_buffer('scale', scale.squeeze(1))
        self.register_buffer('bias', None if linear.bias is None else linear.bias.detach())

    def _apply(self, fn, recurse=True):
        # Move the packed representation without casting the weights or their FP32 scales.
        weight, scale = self.weight, self.scale
        probe = fn(torch.empty(0, device=weight.device))
        self.weight = None
        self.scale = None
        try:
            super()._apply(fn, recurse)
        finally:
            self.weight = weight.to(device=probe.device)
            self.scale = scale.to(device=probe.device)
        return self

    def forward(self, x):
        weight = self.weight
        flat = x.reshape(-1, x.shape[-1])
        fp8 = (x.is_cuda and weight.dtype == torch.float8_e4m3fn and x.dtype == torch.bfloat16
               and all(dim % 16 == 0 for dim in weight.shape)
               and torch.cuda.get_device_capability(x.device)[0] in (9, 10, 12))
        int8 = (x.is_cuda and weight.dtype == torch.int8 and flat.shape[0] > 16
                and all(dim % 8 == 0 for dim in weight.shape))
        if fp8 or int8:
            try:
                limit = 448 if fp8 else 127
                row_scale = (flat.abs().amax(dim=1, keepdim=True).float() / limit).clamp_min_(1e-12)
                values = (flat.float() / row_scale).clamp_(-limit, limit)
                if fp8:
                    result = torch._scaled_mm(
                        values.to(weight.dtype), weight.t(), row_scale, self.scale[None, :],
                        bias=None if self.bias is None else self.bias.to(dtype=x.dtype),
                        out_dtype=x.dtype, use_fast_accum=True)
                    return result.reshape(*x.shape[:-1], weight.shape[0])
                product = torch._int_mm(values.round_().to(torch.int8), weight.t()).float()
                product.mul_(row_scale).mul_(self.scale)
                if self.bias is not None:
                    product.add_(self.bias)
                return product.to(x.dtype).reshape(*x.shape[:-1], weight.shape[0])
            except torch.OutOfMemoryError:
                raise
            except (RuntimeError, NotImplementedError):
                # Some CUDA builds lack these kernels for this device or layout.
                pass
        dequantized = weight.to(x.dtype) * self.scale.to(x.dtype)[:, None]
        return F.linear(x, dequantized, self.bias)


_NATIVE_PREFIXES = {
    'action_backbone.action_decoder.': 'vla_head.mot.mixtures.action.head.',
    'action_backbone.time_embedding.mlp.': 'vla_head.mot.mixtures.action.time_embedding.',
    'action_backbone.time_projection.proj.': 'vla_head.mot.mixtures.action.time_projection.',
    'action_backbone.': 'vla_head.mot.mixtures.action.',
    'video_backbone.dit.': 'vla_head.mot.mixtures.video.',
    'proprio_encoder.': 'vla_head.proprio_encoder.',
    'video_backbone.vae.': 'vlm_backbone.vae.',
    'video_backbone.text_encoder.': 'vlm_backbone.text_encoder.',
}


@VLAS.register_module()
class PantheraOpenWAM(FastWAMVLA):
    """Joint video/action OpenWAM-α inference with cached or online UMT5 context."""

    uses_request_seed = True

    def __init__(self, vla_head, action_horizon=32, num_video_frames=9,
                 denoising_steps=10, scheduler_shift=5.0, dit_quant='none'):
        if dit_quant not in ('none', 'fp8', 'int8'):
            raise ValueError(f'Unknown dit_quant: {dit_quant}')
        if denoising_steps <= 0:
            raise ValueError('denoising_steps must be positive')
        schedule = dict(infer_shift=scheduler_shift)
        head = dict(vla_head, type='OpenWAMHead', video_scheduler=schedule,
                    action_scheduler=schedule)
        head['video_dit_config'] = dict(head['video_dit_config'], linear_patch_embedding=True)
        proprio_dim = head.pop('proprio_dim')
        # RoPE frequencies and VAE scaling constants must remain real CPU tensors.
        with init_empty_weights(include_buffers=False):
            super().__init__(
                vlm_backbone=dict(with_text_encoder=False, with_vae_decoder=False),
                vla_head=head, proprio_dim=proprio_dim, action_horizon=action_horizon,
                frame_window_size=num_video_frames, device='meta', torch_dtype=torch.bfloat16)
        self.denoising_steps = denoising_steps
        self.dit_quant = dit_quant

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Recognize native and FluxVLA names and materialize complete optional modules."""
        remapped = {}
        for name, tensor in state_dict.items():
            name = re.sub(r'^(action_backbone\.blocks\.\d+\.)context_attn_norm\.', r'\1norm3.', name)
            for source, dest in _NATIVE_PREFIXES.items():
                if name.startswith(source):
                    name = dest + name[len(source):]
                    break
            if name in remapped:
                raise ValueError(f'Duplicate checkpoint tensor: {name}')
            remapped[name] = tensor

        backbone = self.vlm_backbone
        vae = backbone.vae.model
        with torch.device('meta'):
            if any(k.startswith('vlm_backbone.text_encoder.') for k in remapped):
                if backbone.text_encoder is None:
                    backbone.text_encoder = WanTextEncoder().eval().requires_grad_(False)
            elif strict:
                backbone.text_encoder = None
            if any(k.startswith('vlm_backbone.vae.model.decoder.') for k in remapped):
                if vae.decoder is None:
                    vae.decoder = vae.build_decoder().eval().requires_grad_(False)
            elif strict:
                vae.decoder = None
        return super().load_state_dict(
            remapped, strict=strict, assign=assign or any(p.is_meta for p in self.parameters()))

    @torch.no_grad()
    def prepare_for_inference(self, device):
        device = torch.device(device)
        # Pack one linear at a time on the inference device. CPU and CUDA
        # round FP32 scales differently at some FP8 bin boundaries.
        if self.dit_quant != 'none':
            blocks = self.vla_head.video_expert.blocks
            names = [name for name, layer in blocks.named_modules() if isinstance(layer, nn.Linear)]
            for name in names:
                linear = blocks.get_submodule(name).to(device=device)
                blocks.set_submodule(name, WeightOnlyLinear(linear, self.dit_quant))
                del linear
        backbone = self.vlm_backbone
        if device.type == 'cuda' and backbone.text_encoder is not None:
            # A full UMT5 checkpoint can exceed the card even after DiT quantization.
            # Leave text encoding and the unused decoder on the host in that case.
            transfer_bytes = sum(t.nbytes for t in self.state_dict().values() if t.device != device)
            if transfer_bytes > torch.cuda.mem_get_info(device)[0]:
                backbone.text_encoder.cpu()
                for name, module in backbone.vae.model.named_children():
                    module.to('cpu' if name == 'decoder' else device)
                self.vla_head.to(device)
                return
        self.to(device=device)

    # The reference keeps BF16 LayerNorm outputs in the denoising blocks.
    @torch.inference_mode()
    @torch.autocast('cuda', enabled=False)
    def predict_action(self, image, proprio, active_mask, prompt_embeds=None,
                       lang_tokens=None, lang_masks=None, seed=None, **kwargs):
        """Return one normalized [1, action_horizon, 80] chunk."""
        backbone = self.vlm_backbone
        dtype = next(backbone.vae.parameters()).dtype
        frame = backbone.encode_input_image_latents(image.to(dtype))
        if prompt_embeds is None:
            if lang_tokens is None or lang_masks is None:
                raise ValueError('Expected cached prompt_embeds or lang_tokens and lang_masks')
            prompt_embeds = backbone.encode_prompt_embeddings(lang_tokens, lang_masks, output_dtype=dtype)
        elif lang_masks is None:
            lang_masks = padded_embedding_mask(prompt_embeds)
        return self.vla_head.predict_action(
            frame, prompt_embeds.to(frame), lang_masks.to(device=frame.device, dtype=torch.bool),
            self.action_horizon, self._build_video_latent_shape(image, self.frame_window_size),
            self.denoising_steps, proprio=proprio, active_mask=active_mask.to(frame.device),
            seed=secrets.randbits(63) if seed is None else int(seed))
