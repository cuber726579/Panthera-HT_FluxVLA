"""FluxVLA-native inference for Robbyant's LingBot VLA V2 6B checkpoints."""
from contextlib import nullcontext

import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import AutoConfig

from fluxvla.engines.utils.root import VLAS


@VLAS.register_module()
class LingBotVLAV2(nn.Module):
    """Run the released 6B base and RoboTwin weights in FP32 or BF16."""

    # These four distillation projectors have no consumers in sample_actions.
    # Inference still uses the query embeddings and shared task projections.
    ignored_checkpoint_keys = frozenset(
        f'model.{head}.projector.{suffix}'
        for head in ('depth_align_head', 'current_video_align_head',
                     'future_depth_align_head', 'future_video_align_head')
        for suffix in ('layers.0.0.norm1.bias', 'layers.0.0.norm1.weight',
                       'layers.0.0.norm2.bias', 'layers.0.0.norm2.weight',
                       'layers.0.0.to_kv.weight', 'layers.0.0.to_out.weight',
                       'layers.0.0.to_q.weight', 'layers.0.1.0.bias',
                       'layers.0.1.0.weight', 'layers.0.1.1.weight',
                       'layers.0.1.3.weight', 'norm_out.bias',
                       'norm_out.weight', 'proj_in1.bias', 'proj_in1.weight',
                       'proj_in2.bias', 'proj_in2.weight', 'proj_out.bias',
                       'proj_out.weight'))

    def __init__(self,
                 processor_path,
                 moe_backend='triton',
                 compile_velocity=False):
        super().__init__()
        from fluxvla.models.third_party_models.lingbot_vla_v2.model import \
            FlowMatching
        if moe_backend not in ('torch', 'triton', 'triton_ordered'):
            raise ValueError('moe_backend must be torch, triton, or triton_ordered')
        config = AutoConfig.from_pretrained(
            processor_path, local_files_only=True)
        text = getattr(config, 'text_config', None)
        dimensions = ('hidden_size', 'num_hidden_layers',
                      'num_attention_heads', 'num_key_value_heads', 'head_dim')
        text_shape = tuple(getattr(text, key, None) for key in dimensions)
        if config.model_type != 'qwen3_vl' or text_shape != (2560, 36, 32, 8,
                                                             128):
            raise ValueError(
                'LingBot VLA V2 6B requires the Qwen3-VL-4B processor/config')
        # Keep rotary buffers materialized. Loading parameters from each shard
        # directly avoids a second 25 GB host allocation.
        with init_empty_weights(include_buffers=False):
            self.model = FlowMatching(config, moe_backend)
        if compile_velocity:
            self.model.velocity = torch.compile(
                self.model.velocity,
                fullgraph=False,
                dynamic=False,
                options={'triton.cudagraphs': False})

    @staticmethod
    def prepare_checkpoint_tensor(name, tensor):
        # The official FP32 server loads these exact submodules into BF16
        # parameters first, then promotes the loaded model to FP32.
        expert = 'model.qwenvl_with_expert.qwen_expert.model.'
        if (name.startswith(
                'model.qwenvl_with_expert.qwenvl.model.language_model.')
                or (name.startswith(expert) and '.self_attn.' in name)
                or name == expert + 'norm.weight'):
            return tensor.bfloat16().float()
        return tensor

    @torch.no_grad()
    def predict_action(self,
                       images,
                       img_masks,
                       lang_tokens,
                       lang_masks,
                       states,
                       image_grid_thw,
                       noise=None,
                       action_joint_mask=None,
                       prev_actions=None,
                       prefix_len=0,
                       rtc_config=None,
                       **kwargs):
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision('high')
            dtype = self.model.state_proj.weight.dtype
            # Keep attention, rotary embeddings and router logits in FP32
            # when running with BF16 weights.
            context = (
                torch.autocast(states.device.type, enabled=False)
                if dtype == torch.bfloat16 else nullcontext())
            use_vjp = (rtc_config or {}).get('use_vjp', False)
            with torch.inference_mode(not use_vjp), torch.no_grad(), context:
                return self.model.sample(
                    images.to(dtype), img_masks, lang_tokens, lang_masks,
                    states.to(dtype), image_grid_thw,
                    noise.to(dtype) if noise is not None else None,
                    action_joint_mask=action_joint_mask,
                    prev_actions=prev_actions, prefix_len=prefix_len,
                    rtc_config=rtc_config)
        finally:
            torch.set_float32_matmul_precision(previous)
