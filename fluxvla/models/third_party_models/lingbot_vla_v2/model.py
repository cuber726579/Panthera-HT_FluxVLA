"""Released 6B policy inference, adapted from Robbyant/lingbot-vla-v2 (Apache-2.0)."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel, Qwen3VLVisionAttention, apply_rotary_pos_emb,
    apply_rotary_pos_emb_vision)

from fluxvla.models.compat.qwen3vl_457_compat import _get_rope_index_457
from .experts import ActionLayer


class VisionAttention(Qwen3VLVisionAttention):
    """The FP32 release runs just the vision FA2 attention calculation in BF16."""

    def forward(self, hidden_states, cu_seqlens, position_embeddings,
                **kwargs):
        from flash_attn import flash_attn_varlen_func
        n = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads,
                                                  -1).unbind(1)
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        max_len = int(cu_seqlens.diff().max())
        result = flash_attn_varlen_func(
            q.bfloat16(),
            k.bfloat16(),
            v.bfloat16(),
            cu_seqlens,
            cu_seqlens,
            max_len,
            max_len,
            softmax_scale=self.scaling,
            causal=False)
        return self.proj(result.to(hidden_states.dtype).reshape(n, -1))


def attention(q, k, v, mask):
    # Explicit FP32 eager attention, including the official all-masked-row behavior.
    groups = q.size(2) // k.size(2)
    k = k.repeat_interleave(groups, dim=2)
    v = v.repeat_interleave(groups, dim=2)
    scores = torch.einsum('bqhd,bkhd->bhqk', q, k) * q.size(-1)**-0.5
    probs = torch.where(mask[:, None], scores, -2.3819763e38).softmax(-1)
    return torch.einsum('bhqk,bkhd->bqhd', probs, v).flatten(2)


class BackboneWithExpert(nn.Module):

    def __init__(self, config, backend):
        super().__init__()
        self.qwenvl = nn.Module()
        self.qwenvl.model = Qwen3VLModel(config)
        for block in self.qwenvl.model.visual.blocks:
            block.attn = VisionAttention(config.vision_config)
        self.qwen_expert = nn.Module()
        expert = nn.Module()
        text = config.text_config
        expert.layers = nn.ModuleList(
            ActionLayer(768, text, backend)
            for _ in range(text.num_hidden_layers))
        expert.norm = nn.RMSNorm(768, eps=1e-6)
        self.qwen_expert.model = expert

    def layers_forward(self,
                       x,
                       positions,
                       mask,
                       *,
                       cache,
                       timestep=None,
                       visual_mask=None,
                       deepstack=()):
        """Fill each layer's cache on the prefix pass, then read it at each flow step."""
        language = self.qwenvl.model.language_model
        prefix = timestep is None
        decoder = language if prefix else self.qwen_expert.model
        # Upstream forms position embeddings from FP32 queries, also for BF16 weights.
        rope_dtype = x.new_empty((), dtype=torch.float32)
        cos, sin = language.rotary_emb(rope_dtype, positions)
        for i, layer in enumerate(decoder.layers):
            norm = layer.input_layernorm(
                x) if prefix else layer.input_layernorm(x, timestep)
            attn = layer.self_attn
            shape = (*norm.shape[:2], -1, language.config.head_dim)
            q, k, v = (
                proj(norm).view(shape)
                for proj in (attn.q_proj, attn.k_proj, attn.v_proj))
            if prefix:
                q, k = attn.q_norm(q), attn.k_norm(k)
            q, k = apply_rotary_pos_emb(
                q.float(), k.float(), cos, sin, unsqueeze_dim=2)
            v = v.float()
            if prefix:
                cache.append((k, v))
            else:
                k = torch.cat((cache[i][0], k), dim=1)
                v = torch.cat((cache[i][1], v), dim=1)
            attn_output = attention(q, k, v, mask).to(attn.o_proj.weight.dtype)
            x = attn.o_proj(attn_output) + x
            norm = layer.post_attention_layernorm(
                x) if prefix else layer.post_attention_layernorm(x, timestep)
            x = layer.mlp(norm) + x
            if prefix and i < len(deepstack):
                x = language._deepstack_process(x, visual_mask, deepstack[i])
        if prefix:
            return language.norm(x)
        # Official action decoder uses its own FP32 RMSNorm.
        value = x.float()
        norm = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        return decoder.norm.weight * norm.to(x.dtype)


class FlowMatching(nn.Module):

    def __init__(self, config, backend):
        super().__init__()
        self.qwenvl_with_expert = BackboneWithExpert(config, backend)
        width = config.text_config.hidden_size
        for name in ('depth_align_embs', 'current_video_align_embs',
                     'future_depth_align_embs', 'future_video_align_embs'):
            setattr(self, name, nn.Parameter(torch.empty(256, width)))
        self.current_shared_task_proj = nn.Linear(2 * width, width)
        self.future_shared_task_proj = nn.Linear(2 * width, width)
        self.state_proj = nn.Linear(55, 768)
        self.action_in_proj = nn.Linear(55, 768)
        self.action_out_proj = nn.Linear(768, 55)
        self.action_time_mlp_in = nn.Linear(1536, 768)
        self.action_time_mlp_out = nn.Linear(768, 768)

    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks,
                     image_grid_thw):
        model = self.qwenvl_with_expert.qwenvl.model
        cfg = model.config
        b, views = img_masks.shape
        grid = image_grid_thw.reshape(-1, 3)
        vision = model.visual(images.flatten(0, 2), grid, return_dict=True)
        embed = model.language_model.embed_tokens
        features = vision.pooler_output.reshape(b, views, -1,
                                                embed.embedding_dim)
        patches = features.shape[2]
        image_ids = lang_tokens.new_full((b, views, patches + 2),
                                         cfg.image_token_id)
        image_ids[:, :,
                  0], image_ids[:, :,
                                -1] = cfg.vision_start_token_id, cfg.vision_end_token_id
        pictures = torch.cat((embed(
            image_ids[:, :, :1]), features, embed(image_ids[:, :, -1:])),
                             dim=2)

        def query(depth, video, projection):
            tokens = [
                p.reshape(8, -1, embed.embedding_dim).mean(1)
                for p in (depth, video)
            ]
            return projection(torch.cat(tokens, dim=-1)).expand(b, -1, -1)

        current = query(self.depth_align_embs, self.current_video_align_embs,
                        self.current_shared_task_proj)
        future = query(self.future_depth_align_embs,
                       self.future_video_align_embs,
                       self.future_shared_task_proj)
        x = torch.cat(
            (pictures.flatten(1, 2), embed(lang_tokens), current, future),
            dim=1)
        query_ids = lang_tokens.new_full((b, 16), cfg.text_config.eos_token_id)
        ids = torch.cat((image_ids.flatten(1), lang_tokens, query_ids), dim=1)
        picture_valid = img_masks[:, :, None].expand_as(image_ids).flatten(1)
        valid = torch.cat((picture_valid, lang_masks,
                           torch.ones_like(query_ids, dtype=torch.bool)),
                          dim=1)
        visual_mask = (ids == cfg.image_token_id) & valid
        positions, _ = _get_rope_index_457(
            model, ids, grid[img_masks.flatten()], attention_mask=valid.long())
        deepstack = [
            t.reshape(b * views, patches,
                      -1)[img_masks.flatten()].flatten(0, 1)
            for t in vision.deepstack_features
        ]
        return x, valid, positions, visual_mask, deepstack

    def velocity(self, state, valid, positions, cache, actions, time):
        b, steps = actions.shape[:2]
        frac = torch.linspace(0, 1, 384, device=state.device)
        phase = time[..., None] * ((1 / (0.004 *
                                       (4.0 / 0.004)**frac)) * 2 * math.pi)
        cond = torch.cat((phase.sin(), phase.cos()), dim=-1).to(state.dtype)
        # Per-token time includes the state token at index zero.
        action_cond = (cond[:, 1:] if time.ndim == 2 else
                       cond[:, None].expand(-1, steps, -1))
        mixed = torch.cat((self.action_in_proj(actions), action_cond), dim=-1)
        suffix = torch.cat(
            (self.state_proj(state)[:, None],
             self.action_time_mlp_out(F.silu(self.action_time_mlp_in(mixed)))),
            dim=1)
        mask = torch.ones(
            b, steps + 1, steps + 1, device=state.device, dtype=torch.bool)
        mask[:, 0, 1:] = False
        mask = torch.cat((valid[:, None].expand(-1, steps + 1, -1), mask),
                         dim=-1)
        offset = positions.masked_fill(~valid[None], 0).amax(dim=(0, 2)) + 1
        pos = offset[:, None] + torch.arange(steps + 1, device=state.device)
        output = self.qwenvl_with_expert.layers_forward(
            suffix,
            pos[None].expand(3, -1, -1),
            mask,
            cache=cache,
            timestep=cond)
        return self.action_out_proj(output[:, 1:])

    def sample(self,
               images,
               img_masks,
               lang_tokens,
               lang_masks,
               state,
               image_grid_thw,
               noise=None,
               action_joint_mask=None,
               prev_actions=None,
               prefix_len=0,
               rtc_config=None):
        shape = (state.size(0), 50, self.action_in_proj.in_features)
        if noise is not None and noise.shape != shape:
            raise ValueError(
                f'Expected initial noise of shape {shape}, got {tuple(noise.shape)}'
            )
        if action_joint_mask is not None:
            action_joint_mask = action_joint_mask.to(device=state.device,
                                                     dtype=torch.bool)
            if action_joint_mask.ndim == 1:
                action_joint_mask = action_joint_mask.unsqueeze(0)
            if action_joint_mask.shape not in ((1, shape[-1]),
                                                (shape[0], shape[-1])):
                raise ValueError('Action joint mask must have shape [D] or [B, D]')
            action_joint_mask = action_joint_mask.unsqueeze(1)
        rtc_config = rtc_config or {}
        method = rtc_config.get('method', 'prefix' if prefix_len else 'none')
        if method not in ('none', 'prefix', 'guidance'):
            raise ValueError(f'Unknown RTC method: {method}')
        if method == 'none' or (prev_actions is None and prefix_len == 0):
            method = 'none'
        elif (prev_actions is None or prev_actions.ndim != 3 or
              prev_actions.shape[0] != shape[0] or prev_actions.shape[2] != shape[2]
              or not 0 < prefix_len <= prev_actions.shape[1] <= shape[1]):
            raise ValueError('RTC requires [B, L, D] targets and 0 < prefix_len <= L <= 50')
        if method != 'none':
            prev_actions = prev_actions.to(device=state.device)
        if method == 'prefix':
            prefix = torch.arange(shape[1], device=state.device) < prefix_len
            locked = prefix[None, :, None]
            if action_joint_mask is not None:
                locked = locked & action_joint_mask
            target = F.pad(prev_actions[:, :prefix_len], (0, 0, 0, shape[1] - prefix_len))
            model_target = target.to(state.dtype)
        elif method == 'guidance':
            from fluxvla.engines.utils.rtc_guidance import (
                apply_rtc_guidance, compute_prefix_weights)
            decay_end = min(prev_actions.size(1), rtc_config.get('decay_end', 2 * prefix_len))
            weights = compute_prefix_weights(
                shape[1], prefix_len, decay_end,
                rtc_config.get('schedule', 'exp'), state.device)
        x, valid, positions, visual_mask, deepstack = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks, image_grid_thw)
        mask = (valid[:, :, None] & valid[:, None, :]).tril()
        cache = []
        self.qwenvl_with_expert.layers_forward(
            x,
            positions,
            mask,
            cache=cache,
            visual_mask=visual_mask,
            deepstack=deepstack)
        initial_noise = (
            torch.randn(shape, device=state.device, dtype=state.dtype)
            if noise is None else noise)
        actions = initial_noise
        dt = state.new_tensor(-0.1)
        time = state.new_tensor(1.)
        for step in range(10):
            times = time.expand(state.size(0))
            if method == 'prefix':
                actions = torch.where(locked, model_target, actions)
                action_times = torch.where(prefix, 0., times[:, None])
                times = torch.cat((times[:, None], action_times), dim=1)
            if method == 'guidance':
                # Shared guidance uses the opposite time and velocity convention.
                def to_clean(x):
                    return -self.velocity(state, valid, positions, cache, x, times)

                velocity = -apply_rtc_guidance(
                    actions, to_clean, prev_actions, weights, step / 10,
                    rtc_config.get('max_guidance_weight', 5.),
                    use_vjp=rtc_config.get('use_vjp', False),
                    action_mask=action_joint_mask)
            else:
                velocity = self.velocity(state, valid, positions, cache, actions, times)
            actions = actions + dt * velocity
            time = time + dt
            if action_joint_mask is not None:
                actions = torch.where(action_joint_mask, actions,
                                      time.clamp_min(0) * initial_noise)
        # Keep the committed targets at their original precision for the decoder.
        return torch.where(locked, target, actions) if method == 'prefix' else actions
