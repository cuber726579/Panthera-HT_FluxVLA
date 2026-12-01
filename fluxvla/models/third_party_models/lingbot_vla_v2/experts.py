"""LingBot VLA V2 action expert. Adapted from Robbyant/lingbot-vla-v2, Apache-2.0."""
import torch
from torch import nn
from torch.nn import functional as F


class AdaptiveNorm(nn.Module):

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.gamma = nn.Linear(width, width)
        self.beta = nn.Linear(width, width)

    def forward(self, x, timestep):
        value = x.float()
        norm = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)
        if timestep.ndim == 2:
            timestep = timestep[:, None]
        gamma = self.gamma(timestep).float()
        beta = self.beta(timestep).float()
        return ((1 + gamma) * (self.weight * norm) + beta).to(x.dtype)


class ExpertMLP(nn.Module):

    def __init__(self, width, inner):
        super().__init__()
        self.gate_proj = nn.Linear(width, inner, bias=False)
        self.up_proj = nn.Linear(width, inner, bias=False)
        self.down_proj = nn.Linear(inner, width, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class PackedExperts(nn.Module):

    def __init__(self, width, count=32, inner=512):
        super().__init__()
        self.gate_proj = nn.Parameter(torch.empty(count, inner, width))
        self.up_proj = nn.Parameter(torch.empty(count, inner, width))
        self.down_proj = nn.Parameter(torch.empty(count, width, inner))

    def forward(self, tokens, weights, indices, backend):
        # The fused expert kernels are forward-only. RTC VJP differentiates
        # the velocity w.r.t. the noisy actions, including the routed experts.
        if backend in ('triton', 'triton_ordered') and not (
                torch.is_grad_enabled() and tokens.requires_grad):
            from fluxvla.ops.triton.lingbot_moe import robby_moe_forward
            return robby_moe_forward(
                tokens, weights, indices, self.gate_proj, self.up_proj,
                self.down_proj, ordered=backend == 'triton_ordered')
        output = torch.zeros_like(tokens, dtype=torch.float32)
        for expert in range(self.gate_proj.shape[0]):
            rows, slots = torch.where(indices == expert)
            x = tokens[rows]
            h = F.silu(F.linear(x, self.gate_proj[expert])) * F.linear(
                x, self.up_proj[expert])
            h = h * weights[rows, slots, None]
            output.index_add_(0, rows, F.linear(h, self.down_proj[expert]).float())
        return output


class RoutedMLP(nn.Module):

    def __init__(self, width, backend):
        super().__init__()
        self.backend = backend
        self.gate = nn.Linear(width, 32, bias=False)
        self.register_buffer('e_score_correction_bias', torch.zeros(32))
        self.experts = PackedExperts(width)
        self.shared_expert = ExpertMLP(width, 704)

    def forward(self, x):
        tokens = x.flatten(0, 1)
        # Top-k choices are sensitive to rounding; upstream computes logits in FP32.
        with torch.autocast(tokens.device.type, enabled=False):
            scores = F.linear(tokens.float(), self.gate.weight.float()).sigmoid()
        indices = (scores + self.e_score_correction_bias).topk(
            4, dim=-1).indices
        selected = scores.gather(1, indices)
        weights = selected / (selected.sum(dim=-1, keepdim=True) + 1e-20) * 4
        tokens = tokens.to(self.experts.gate_proj.dtype)
        routed = self.experts(tokens, weights.to(tokens.dtype), indices,
                              self.backend).to(tokens.dtype)
        return (routed + self.shared_expert(tokens)).reshape_as(x)


class ActionLayer(nn.Module):

    def __init__(self, width, text, backend):
        super().__init__()
        self.input_layernorm = AdaptiveNorm(width)
        self.post_attention_layernorm = AdaptiveNorm(width)
        self.mlp = RoutedMLP(width, backend)
        self.self_attn = nn.Module()
        head_dim = text.head_dim
        self.self_attn.q_proj = nn.Linear(width,
                                          text.num_attention_heads * head_dim)
        self.self_attn.k_proj = nn.Linear(width,
                                          text.num_key_value_heads * head_dim)
        self.self_attn.v_proj = nn.Linear(width,
                                          text.num_key_value_heads * head_dim)
        self.self_attn.o_proj = nn.Linear(
            text.num_attention_heads * head_dim, width, bias=False)
