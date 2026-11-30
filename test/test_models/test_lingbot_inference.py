import json

import numpy as np
import pytest
import torch

from fluxvla.models.third_party_models.lingbot_vla_v2.experts import RoutedMLP
from fluxvla.transforms.lingbot_robotwin import LingBotRobotwinActions


@pytest.mark.parametrize('inline', [True, False])
def test_bimanual_channel_order_and_unclipped_bounds(tmp_path, inline):
    stats = {
        'norm_stats': {
            'action.arm.position': dict(q01=[0] * 12, q99=[2] * 12),
            'action.effector.position': dict(q01=[0, 0], q99=[1, 1])
        }
    }
    source = stats
    if not inline:
        source = tmp_path / 'stats.json'
        source.write_text(json.dumps(stats))
    chunk = np.zeros((1, 2, 55), np.float32)
    chunk[0, :, :12] = np.arange(12)
    chunk[0, :, 28:30] = [[-1, 1], [1, -1]]
    physical = LingBotRobotwinActions(source)({'action': chunk})
    np.testing.assert_allclose(
        physical[:, [6, 13]], [[0, 1], [1, 0]], atol=2e-6)
    np.testing.assert_allclose(
        physical[:, :6], [np.arange(1, 7)] * 2, rtol=1e-6)
    np.testing.assert_allclose(
        physical[:, 7:13], [np.arange(7, 13)] * 2, rtol=1e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason='Triton grouped experts require CUDA')
@torch.inference_mode()
def test_routing_and_shared_expert_match_dense_calculation():
    # Nonzero correction bias changes expert selection only.
    model = RoutedMLP(64, 'triton').cuda().eval()
    model.e_score_correction_bias.copy_(torch.linspace(-0.1, 0.1, 32))
    for p in model.experts.parameters():
        p.normal_(std=0.06)
    x = torch.randn(1, 7, 64, device='cuda')
    scores = torch.nn.functional.linear(x[0], model.gate.weight).sigmoid()
    selected = (scores +
                model.e_score_correction_bias).argsort(descending=True)[:, :4]
    weights = scores.gather(1, selected)
    weights = weights / weights.sum(1, keepdim=True) * 4
    # Compute all 32 experts independently, then gather the selected ones.
    h = torch.nn.functional.silu(
        torch.einsum('td,eid->tei', x[0], model.experts.gate_proj))
    h *= torch.einsum('td,eid->tei', x[0], model.experts.up_proj)
    results = torch.einsum('tei,edi->ted', h, model.experts.down_proj)
    rows = torch.arange(x.shape[1], device='cuda')[:, None]
    expected = (results[rows, selected] *
                weights[:, :, None]).sum(1) + model.shared_expert(x[0])
    for backend in ('torch', 'triton', 'triton_ordered'):
        model.backend = backend
        torch.testing.assert_close(model(x)[0], expected, rtol=3e-3, atol=2e-3)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason='BF16 Triton requires CUDA')
@torch.inference_mode()
def test_bf16_expert_uses_fp32_routing_and_returns_bf16():
    from fluxvla.models.third_party_models.lingbot_vla_v2.experts import \
        AdaptiveNorm
    norm = AdaptiveNorm(64).cuda().bfloat16()
    mlp = RoutedMLP(64, 'triton').cuda().bfloat16().eval()
    for p in mlp.experts.parameters():
        p.normal_(std=0.03)
    x = torch.randn(1, 7, 64, device='cuda', dtype=torch.bfloat16)
    cond = torch.randn_like(x[:, 0])
    y = norm(x, cond)
    assert y.dtype == torch.bfloat16
    with torch.autocast('cuda', dtype=torch.bfloat16):
        triton = mlp(y)
    mlp.backend = 'torch'
    reference = mlp(y)
    assert triton.dtype == reference.dtype == torch.bfloat16
    torch.testing.assert_close(triton, reference, atol=0.004, rtol=0.02)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason='BF16 Triton requires CUDA')
@torch.inference_mode()
def test_bf16_ordered_routing_repeats_exactly():
    generator = torch.Generator(device='cuda').manual_seed(523)
    model = RoutedMLP(768, 'triton_ordered').cuda().bfloat16().eval()
    for parameter in model.experts.parameters():
        parameter.normal_(std=0.03, generator=generator)
    tokens = torch.randn((1, 51, 768), device='cuda', dtype=torch.bfloat16,
                         generator=generator)

    expected = model(tokens)
    assert expected.isfinite().all()
    for _ in range(8):
        torch.testing.assert_close(model(tokens), expected, rtol=0, atol=0)


@pytest.mark.parametrize('method,use_vjp', [('prefix', False), ('guidance', False),
                                            ('guidance', True)])
def test_rtc_conditions_suffix_and_ignores_unobserved_channels(method, use_vjp):
    from types import SimpleNamespace
    from fluxvla.models.third_party_models.lingbot_vla_v2.model import FlowMatching

    valid = torch.ones((1, 1), dtype=torch.bool)
    model = SimpleNamespace(
        action_in_proj=SimpleNamespace(in_features=2),
        embed_prefix=lambda *args: (None, valid, None, None, ()),
        qwenvl_with_expert=SimpleNamespace(layers_forward=lambda *args, **kwargs: None))
    # Couple the suffix to the prefix so a post-hoc overwrite would fail.
    def velocity(state, valid, positions, cache, actions, times):
        if method == 'prefix' and times.ndim == 2:
            assert torch.all(times[:, 1:4] == 0)
            torch.testing.assert_close(times[:, 4], times[:, 0])
        return -actions.mean(1, keepdim=True).expand_as(actions) * 0.5

    model.velocity = velocity
    def sample(previous=None):
        return FlowMatching.sample(
            model, None, None, None, None, torch.zeros(1, 2), None,
            noise=torch.zeros(1, 50, 2), action_joint_mask=torch.tensor([True, False]),
            prev_actions=previous, prefix_len=3 if previous is not None else 0,
            rtc_config=dict(method=method, use_vjp=use_vjp))

    old = torch.ones(1, 5, 2)
    with torch.no_grad():
        plain = sample()
        conditioned = sample(old)
        old[:, :, 1] = 999
        torch.testing.assert_close(conditioned, sample(old))
    assert conditioned[:, 5:, 0].mean() > plain[:, 5:, 0].mean()
    torch.testing.assert_close(conditioned[..., 1], plain[..., 1])
    if method == 'prefix':
        torch.testing.assert_close(conditioned[:, :3, 0], old[:, :3, 0])
