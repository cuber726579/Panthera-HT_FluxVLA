import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, PropertyMock, patch

import pytest
import torch
from mmengine import Config

# The unrelated RADIO backbone probes CUDA when FluxVLA registers its models.
with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 0)):
    from fluxvla.engines import build_vla_from_cfg
    from fluxvla.models.vlas.pi0_flowmatching import PI0FlowMatching
    from fluxvla.models.vlas import pi05_flowmatching_inference_rtc as rtc
    from fluxvla.models.vlas.pi05_flowmatching_inference_rtc import mm_projector
    from fluxvla.ops.triton import pi05_fast_ops


CONFIG_DIR = Path(__file__).resolve().parents[2] / 'configs/pi05'


@pytest.fixture(scope='module')
def config():
    return Config.fromfile(
        CONFIG_DIR / 'pi05_paligemma_panthera_rtc_kernel_inference.py')


@pytest.fixture(scope='module', autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _small_config(config, width=8):
    cfg = config.inference_model.to_dict()
    cfg.update(proj_width=width, n_action_steps=3, triton_max_prompt_len=4)
    # Gemma's packed Q/K layout still uses eight query heads of width 256.
    for name in ('llm_backbone', 'llm_expert'):
        cfg[name].update(hidden_size=width, intermediate_size=2 * width,
                         num_hidden_layers=1, vocab_size=256)
    cfg['llm_expert']['adarms_cond_dim'] = width
    cfg['vision_backbone']['vision_config'].update(
        image_size=16, patch_size=1, hidden_size=width, intermediate_size=2 * width,
        num_hidden_layers=1, num_attention_heads=2, projection_dim=width)
    for name in ('projector', 'time_mlp_in', 'time_mlp_out'):
        cfg[name].update(in_dim=width, out_dim=width)
    cfg['action_in_proj']['out_dim'] = width
    cfg['action_out_proj']['in_dim'] = width
    return cfg


@pytest.fixture
def model_cfg(config):
    return _small_config(config)


@pytest.fixture
def model(model_cfg, request):
    if getattr(request, 'param', None) is not None:
        model_cfg['kernel_backend'] = request.param
    return build_vla_from_cfg(model_cfg).eval().requires_grad_(False)


def test_panthera_kernel_config(config):
    cfg = config.inference_model
    assert cfg.type == 'PI05FlowMatchingRTCInference'
    assert cfg.num_views == 2
    assert cfg.triton_max_prompt_len == 64
    assert cfg.num_steps == 10
    assert cfg.ori_action_dim == 7
    assert cfg.max_action_dim == 32
    assert cfg.n_action_steps == 50
    assert cfg.proj_width == 1024 and cfg.openpi_fp32_flow
    assert cfg.pretrained_name_or_path is None

    base = Config.fromfile(CONFIG_DIR / 'pi05_paligemma_panthera_inference.py')
    for name, kind in (
        ('vision_backbone', 'SigLIPViTBackboneInference'),
        ('llm_backbone', 'ConditionGemmaInferenceModel'),
        ('llm_expert', 'ConditionGemmaInferenceModel'),
        ('projector', 'LinearProjectorInference'),
        ('action_in_proj', 'LinearProjectorInference'),
        ('action_out_proj', 'LinearProjectorInference'),
        ('time_mlp_in', 'LinearProjectorInference'),
        ('time_mlp_out', 'LinearProjectorInference'),
    ):
        assert cfg[name] == dict(base.inference_model[name], type=kind)

    transforms = base.inference.dataset.transforms
    transforms[2].model_path = 'checkpoints/openpi_panthera_15000'
    assert len(config.inference.dataset.transforms) == 6
    assert config.inference.dataset.transforms == transforms


@pytest.mark.parametrize('backend', ['cublas', 'triton_legacy', 'fp8', 'fp8_prefill', 'mxfp8', 'nvfp4'])
def test_panthera_rtc_kernel_backend_override(config, backend):
    cfg = Config.fromfile(CONFIG_DIR / 'pi05_paligemma_panthera_rtc_kernel_inference.py')
    cfg.merge_from_dict({'inference_model.kernel_backend': backend})
    assert cfg.inference_model == dict(config.inference_model, kernel_backend=backend)
    assert cfg.inference == config.inference


@pytest.mark.parametrize('model', [None, 'triton_legacy'], indirect=True)
def test_output_projection_rescales_from_fp32_after_eager_release(model):
    out = model.action_out_proj.projector
    out.weight[0, 1] = 1.00375
    out.bias[0] = -1.00375
    raw_w = out.weight.T.contiguous().clone()
    raw_b = out.bias.clone()
    for value in (raw_w[1, 0], raw_b[0]):
        single = (value * -0.1).bfloat16()
        double = value.bfloat16() * -0.1
        assert abs(single.view(torch.int16) - double.view(torch.int16)) == 1

    model.prepare_for_inference('cpu')
    for actual, expected in ((model._raw_action_out_proj_w, raw_w),
                             (model._raw_action_out_proj_b, raw_b)):
        assert actual.device.type == 'cpu' and actual.dtype == torch.float32
        assert torch.equal(actual, expected)

    weights, bufs = model._triton_weights, model._triton_bufs
    encoder_weight, kv_cache = weights['encoder_attn_qkv_w'], bufs['encoder_K']
    initial_times = weights['decoder_time_embeds'].clone()
    for steps in (10, 8, 6, 5, 4, 10):
        model.set_num_steps(steps)
        assert model.num_steps == model._num_steps == steps
        assert model.action_out_proj.projector.weight.is_meta
        assert weights['encoder_attn_qkv_w'] is encoder_weight
        assert bufs['encoder_K'] is kv_cache
        for key, raw in (('w', raw_w), ('b', raw_b)):
            torch.testing.assert_close(
                weights['decoder_action_out_proj_' + key],
                (raw * (-1.0 / steps)).bfloat16(), rtol=0, atol=0)
        times = weights['decoder_time_embeds']
        assert times.shape == (steps, model.proj_width)
        if steps != 10:
            assert not torch.equal(times[1], initial_times[1])
        for key in ('attn', 'ffn', 'final'):
            mods = bufs['decoder_adarms_mod_' + key]
            base = getattr(model, '_base_adarms_mod_' + key + '_vec')
            assert mods.shape == (*base.shape[:-1], model.n_action_steps,
                                  3 * model.proj_width)
            assert torch.equal(mods, base.unsqueeze(-2).expand_as(mods))
        assert model._cuda_graph is None and not model._cuda_graph_ready
        model._cuda_graph, model._cuda_graph_ready = object(), True
    assert torch.equal(weights['decoder_time_embeds'], initial_times)
    graph = model._cuda_graph
    model.set_num_steps(10)
    model.prepare_for_inference('cpu')
    assert model._cuda_graph is graph and model._cuda_graph_ready


@pytest.mark.parametrize('model', [None, 'triton_legacy'], indirect=True)
def test_only_language_embedding_keeps_its_weights(model):
    embed = model.llm_backbone.embed_tokens
    expected = embed.weight.bfloat16().clone()
    with patch.object(torch.cuda, 'empty_cache') as empty_cache:
        model.prepare_for_inference('cpu')
        model._offload_eager_modules_to_cpu()
        empty_cache.assert_not_called()
    assert embed is model.llm_backbone.embed_tokens
    assert embed.weight.device.type == 'cpu'
    assert model.device == embed.weight.device
    torch.testing.assert_close(embed.weight, expected, rtol=0, atol=0)
    for name, param in model.named_parameters():
        if name != 'llm_backbone.embed_tokens.weight':
            assert param.is_meta, name


@pytest.mark.parametrize(('max_prompt_len', 'chunk_size', 'message'), [
    (0, 3, 'max_prompt_len'),
    (64, 449, '1024'),  # 2 * 256 + 64 + 449 = 1025
])
def test_sequence_bounds_precede_weight_materialization(
        model, max_prompt_len, chunk_size, message):
    with patch.object(model.vision_backbone, 'materialize_weights') as fuse:
        with pytest.raises(ValueError, match=message):
            model.materialize_inference_weights(
                2, max_prompt_len, chunk_size, 10)
        fuse.assert_not_called()


@pytest.mark.parametrize('model', [None, 'triton_legacy'], indirect=True)
def test_attention_inputs_back_the_last_partial_tile(model):
    model.triton_max_prompt_len = 3
    model.prepare_for_inference('cpu')
    bufs = model._triton_bufs
    for matrix in (bufs['encoder_Q'], bufs['decoder_q_buf'],
                   bufs['encoder_K'][-1], bufs['encoder_V'][-1]):
        rows, width = matrix.shape
        assert rows % 32 and matrix.is_contiguous()
        elements = matrix.untyped_storage().nbytes() // matrix.element_size()
        padded_rows = (rows + 31) // 32 * 32
        assert elements - matrix.storage_offset() >= padded_rows * width


def test_decoder_rope_matches_eager_suffix_positions(model):
    model.prepare_for_inference('cpu')
    assert model._vit_num_patches == 256
    image_masks = torch.ones(1, model.num_views * 256, dtype=torch.bool)
    suffix_masks = torch.ones(1, model.n_action_steps, dtype=torch.bool)
    prompt_indices = torch.arange(model.triton_max_prompt_len)[None]
    for prompt_len in (1, 3, model.triton_max_prompt_len):
        lang_masks = prompt_indices < prompt_len
        prefix_masks = torch.cat((image_masks, lang_masks), dim=1)
        prefix_offsets = prefix_masks.sum(1, keepdim=True)
        positions = prefix_offsets + suffix_masks.cumsum(1) - 1
        cos, sin = model.llm_backbone.rotary_emb(
            torch.empty((), dtype=torch.bfloat16), positions)
        half = cos.shape[-1] // 2
        expected = torch.stack((cos[0, :, :half], sin[0, :, :half]), dim=-1)
        torch.testing.assert_close(model._get_decoder_rope_weights(prompt_len),
                                   expected.flatten(1), rtol=0, atol=0)


def test_first_request_preserves_seeded_noise_and_host_prompt_length(model):
    model.prepare_for_inference('cpu')
    bufs = model._triton_bufs

    def warmup():
        bufs['diffusion_noise'].fill_(99)
        bufs['encoder_x'].fill_(99)
        model._cuda_graph = Mock()
        model._cuda_graph_ready = True

    batch = dict(images=torch.zeros(1, 6, 16, 16), states=torch.zeros(1, 7),
                 lang_tokens=torch.tensor([[1, 2, 3, 0]]))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(7)
        expected_noise = PI0FlowMatching.sample_noise(
            model, (1, model.n_action_steps, model.max_action_dim),
            torch.device('cpu')).bfloat16().float()
        torch.default_generator.manual_seed(7)
        with patch.object(torch.cuda, 'device'), patch.object(
                model, '_build_cuda_graph', side_effect=warmup), patch.object(
                    torch.Tensor, 'item', side_effect=AssertionError('item')):
            result = model.predict_action(**batch, _prompt_len=2,
                                          lang_masks=torch.ones(1, 4))
    model._cuda_graph.replay.assert_called_once_with()
    torch.testing.assert_close(result, expected_noise, rtol=0, atol=0)
    expected_emb = model.llm_backbone.embed_tokens(batch['lang_tokens'][0, :2])
    expected_emb = expected_emb * expected_emb.shape[-1]**0.5
    assert torch.equal(bufs['encoder_x'][512:514], expected_emb)
    assert torch.count_nonzero(bufs['encoder_x'][514:]) == 0
    assert bufs['valid_encoder_len'].item() == 514


def test_predict_action_prompt_bounds_and_fallbacks(model):
    model.prepare_for_inference('cpu')
    batch = dict(images=torch.zeros(1, 6, 16, 16), states=torch.zeros(1, 7),
                 lang_tokens=torch.tensor([[1, 2, 3, 0]]))
    with patch.object(model, '_triton_forward',
                      return_value=torch.zeros(3, 32)) as forward:
        for length in (0, 5):
            with pytest.raises(ValueError, match=r'must be in \[1, 4\]'):
                model.predict_action(**batch, _prompt_len=length)
        short_batch = dict(batch, lang_tokens=torch.tensor([[1]]))
        with pytest.raises(ValueError, match='exceeds token width'):
            model.predict_action(**short_batch, _prompt_len=2)
        forward.assert_not_called()
        model.predict_action(**batch, lang_masks=torch.tensor([[1, 1, 1, 0]]))
        assert forward.call_args.args[2] == 3
        model.predict_action(**batch)
        assert forward.call_args.args[2] == 4


def test_prepare_resolves_current_cuda_device_once(model):
    with (
        patch.object(torch.cuda, 'is_available', return_value=True),
        patch.object(torch.cuda, 'current_device', return_value=1),
        patch.object(torch.cuda, 'device') as context,
        patch.object(model, 'materialize_inference_weights') as materialize,
    ):
        model.prepare_for_inference('cuda')
        model.prepare_for_inference(torch.device('cuda:1'))
    context.assert_called_once_with(torch.device('cuda:1'))
    materialize.assert_called_once_with(
        num_views=2, max_prompt_len=4, chunk_size=3, num_steps=10)


def test_unknown_kernel_backend(model_cfg):
    model_cfg['kernel_backend'] = 'sdpa'
    with pytest.raises(ValueError, match='kernel_backend.*sdpa'):
        build_vla_from_cfg(model_cfg)


@pytest.mark.parametrize('backend,maximum,explicit,expected', [
    ('cublas', 64, None, (32, 48, 64)), ('fp8', 56, None, (32, 48, 56)),
    ('fp8_prefill', 4, None, (4,)), ('triton_legacy', 64, None, (64,)),
    ('triton_legacy', 64, [48, 24, 48], (24, 48, 64))])
def test_prompt_buckets(model_cfg, backend, maximum, explicit, expected):
    model_cfg.update(kernel_backend=backend, triton_max_prompt_len=maximum, triton_prompt_buckets=explicit)
    model = build_vla_from_cfg(model_cfg)
    model.prepare_for_inference('cpu')
    assert model._prompt_buckets == expected
    for n in range(1, maximum + 1):
        assert model._select_prompt_bucket(n) == min(b for b in expected if b >= n)
    for n in (0, maximum + 1):
        with pytest.raises(ValueError, match='prompt_len'):
            model._select_prompt_bucket(n)


@pytest.mark.parametrize('buckets', [[0], [-1], [65], [32.5], [True]])
def test_invalid_prompt_buckets_precede_packing(model, buckets):
    with patch.object(model.vision_backbone, 'materialize_weights') as pack:
        with pytest.raises(ValueError, match='bucket'):
            model.materialize_inference_weights(2, 64, 3, 1, triton_prompt_buckets=buckets)
        pack.assert_not_called()


def test_bucket_views_and_decoder_suffix_use_logical_length(model):
    from triton.runtime.jit import JITFunction

    model.triton_max_prompt_len = 64
    model.num_steps = 1
    model.prepare_for_inference('cpu')
    enc = 560
    heads = model._num_kv_heads
    b = model._get_bucket_buffers(enc)
    master = model._triton_bufs
    assert b['encoder_K'] is master['encoder_K'] and b['encoder_V'] is master['encoder_V']
    assert b['valid_encoder_len'] is master['valid_encoder_len']
    for k in ('encoder_x', 'encoder_x_norm', 'encoder_rope_weights', 'encoder_gate_up_buf', 'encoder_hidden',
              'encoder_Q', 'encoder_ctx_buf'):
        assert b[k].shape[0] == (enc * heads if k in ('encoder_Q', 'encoder_ctx_buf') else enc)
        assert b[k].is_contiguous() and b[k].data_ptr() == master[k].data_ptr()
    with patch.object(JITFunction, 'run'), patch.object(rtc, 'split_qkv_apply_rope') as split:
        model._run_forward('reuse_prefill', enc, b)
    k_suffix, v_suffix = split.call_args.args[3:5]
    for suffix, name in ((k_suffix, 'encoder_K'), (v_suffix, 'encoder_V')):
        assert suffix.shape == (model.n_action_steps, model._head_dim)
        assert suffix.data_ptr() == master[name][0, enc].data_ptr()


@pytest.mark.parametrize('mode,vision,prefill', [('full', True, True), ('reuse_vision', False, True),
                                                ('reuse_prefill', False, False)])
def test_graph_only_executes_requested_stages(model, mode, vision, prefill):
    model.prepare_for_inference('cpu')
    with (patch.object(rtc, 'vision_encoder') as vit, patch.object(rtc, 'transformer_encoder_cublas') as enc,
          patch.object(rtc, 'transformer_decoder_rtc_cublas') as dec):
        model._run_forward(mode)
    assert vit.call_count == int(vision) and enc.call_count == int(prefill)
    dec.assert_called_once()


def test_mode_graph_routing_cache_reset_and_fresh_inputs(model):
    model.triton_max_prompt_len = 64
    model.prepare_for_inference('cpu')
    bufs = model._triton_bufs
    tokens = torch.arange(64)[None]
    nhwc = torch.ones_like(bufs['observation_images_normalized'])
    full = dict(_images_nhwc_bf16=nhwc, lang_tokens=tokens)
    captures = []

    def capture(mode='full', bucket=None):
        key = (mode, bucket or model._max_prompt_len)
        captures.append(key)
        model._cuda_graphs[key] = model._cuda_graph = Mock()
        model._cuda_graph_ready = True

    with patch.object(torch.cuda, 'device'), patch.object(model, '_build_cuda_graph', side_effect=capture):
        model.predict_action(**full, _prompt_len=37, reuse_prefill=True)
        assert model._cached_prompt_len == 37 and model._cached_prefill_bucket == 48
        model.predict_action(lang_tokens=tokens, _prompt_len=50, rtc_config={'reuse_vision': True})
        assert model._cached_prompt_len == 50 and model._cached_prefill_bucket == 64
        assert torch.equal(bufs['observation_images_normalized'], nhwc)
        rope = bufs['decoder_rope_weights'].clone()
        noise = torch.ones(1, model.n_action_steps, model.max_action_dim)
        result = model.predict_action(
            noise=noise, prev_actions=noise * 4, prefix_len=1, _prompt_len=999,
            rtc_config={'reuse_prefill': True, 'method': 'prefix'})
        assert torch.equal(result[:, 1:], noise[:, 1:]) and torch.equal(result[:, :1], 4 * noise[:, :1])
        assert torch.equal(bufs['decoder_rope_weights'], rope) and bufs['valid_encoder_len'].item() == 562
        result = model.predict_action(noise=noise, prev_actions=noise * 4, prefix_len=1,
                                      rtc_config={'reuse_prefill': True, 'method': 'none'})
        assert torch.equal(result, noise)
        model.predict_action(**full, _prompt_len=37, reuse_prefill=True, reset_history=True)
        assert model._cuda_graph is model._cuda_graphs['full', 48]
        model.reset_inference_cache()
        assert model._cached_prefill_bucket is None and not model._has_cached_vision
        model.predict_action(**full, _prompt_len=37, reuse_vision=True)
        assert captures == [('full', 48), ('reuse_vision', 64), ('reuse_prefill', 64)]
        assert model._cuda_graph.replay.call_count == 3
        model.set_num_steps(6)
        assert not model._cuda_graphs and model._cuda_graph is None and not model._cuda_graph_ready
        assert model._cached_prefill_bucket is None and not model._has_cached_vision


@pytest.mark.parametrize(('geometry', 'message'), [
    ({'num_key_value_heads': 2}, 'one K/V head'),
    ({'head_dim': 128}, 'share head_dim'),
])
def test_incompatible_kv_cache_precedes_packing(model_cfg, geometry, message):
    model_cfg['llm_expert'].update(geometry)
    model = build_vla_from_cfg(model_cfg).eval()
    with patch.object(model.vision_backbone, 'materialize_weights') as pack:
        with pytest.raises(ValueError, match=message):
            model.prepare_for_inference('cpu')
        pack.assert_not_called()


def test_default_backend_single_encoder_layer(model):
    assert model.kernel_backend == 'cublas'
    model.prepare_for_inference('cpu')
    weights, bufs = model._triton_weights, model._triton_bufs
    for name, shape in (
        ('encoder_ffn_gate_up_w', (0, 8, 32)),
        ('encoder_ffn_down_w', (0, 16, 8)),
        ('encoder_attn_o_w', (0, 2048, 8)),
    ):
        assert weights[name].shape == shape
        assert weights[name].untyped_storage().nbytes() == 0
    for name, shape in (
        ('encoder_gate_up_buf', (516, 32)), ('encoder_qkv_buf', (516, 2560)),
        ('decoder_gate_up_buf', (3, 32)), ('decoder_qkv_buf', (3, 2560)),
        ('decoder_ctx_buf', (24, 256)), ('decoder_proj_buf', (3, 8)),
    ):
        assert bufs[name].shape == shape
        assert bufs[name].is_contiguous()
        assert bufs[name].dtype == torch.bfloat16
    assert 'vision_x_split_k_buf' not in bufs
    for side in ('encoder', 'decoder'):
        assert side + '_logits_buf' not in bufs
        assert side + '_attn_buf' not in bufs
    with patch.object(model, '_prepare_cublas_weights') as repack:
        model.set_num_steps(4)
        model.prepare_for_inference('cpu')
        repack.assert_not_called()


@pytest.mark.parametrize('backend', ['cublas', 'triton_legacy'])
def test_cpu_weight_packing(model_cfg, backend):
    model_cfg['kernel_backend'] = backend
    for name in ('llm_backbone', 'llm_expert'):
        model_cfg[name]['num_hidden_layers'] = 2
    model = build_vla_from_cfg(model_cfg).eval().requires_grad_(False)
    original = model.llm_backbone.materialize_weights(role='llm')
    original.update(model.llm_expert.materialize_weights(role='expert'))
    model.prepare_for_inference('cpu')
    weights = model._triton_weights
    assert torch.equal(weights['encoder_attn_qkv_w'],
                       original['encoder_attn_qkv_w'])
    if backend == 'triton_legacy':
        for key, tensor in original.items():
            assert torch.equal(weights[key], tensor)
        for side in ('encoder', 'decoder'):
            assert side + '_gate_up_buf' not in model._triton_bufs
            assert side + '_logits_buf' in model._triton_bufs
            assert side + '_attn_buf' in model._triton_bufs
        assert 'vision_x_split_k_buf' in model._triton_bufs
        return

    for side, layers in (('encoder', 1), ('decoder', 2)):
        gate, up, down = (side + '_ffn_' + part + '_w'
                          for part in ('gate', 'up', 'down'))
        assert gate not in weights and up not in weights
        packed = weights[side + '_ffn_gate_up_w']
        assert packed.is_contiguous()
        assert torch.equal(packed, torch.cat((original[gate][:layers],
                                              original[up][:layers]), dim=-1))
        assert torch.equal(weights[down], original[down][:layers])
        assert weights[down].is_contiguous()
        assert weights[down].untyped_storage().nbytes() == weights[down].nbytes
    assert torch.equal(weights['encoder_attn_o_w'], original['encoder_attn_o_w'][:1])
    assert weights['encoder_attn_o_w'].is_contiguous()
    for name, layers in (('decoder_attn_qkv_w', 2), ('decoder_attn_o_w', 2)):
        assert name not in weights
        packed = weights[name + '_t']
        assert packed.is_contiguous()
        assert torch.equal(packed.transpose(1, 2), original[name][:layers])
        assert packed[0].T.stride() == (1, original[name].shape[1])


@pytest.mark.parametrize('model', ['fp8', 'fp8_prefill', 'mxfp8', 'nvfp4'], indirect=True)
def test_unaligned_fp8_falls_back_to_bf16(model):
    with patch.object(torch, '_scaled_mm', side_effect=AssertionError('CPU FP8 GEMM')):
        model.prepare_for_inference('cpu')
    weights = model._triton_weights
    assert not any(name.endswith('_fp8_nk') for name in weights)
    assert weights['vision_attn_qkv_w'].dtype == torch.bfloat16
    assert weights['encoder_attn_qkv_w'].dtype == torch.bfloat16
    assert weights['decoder_attn_qkv_w_t'].dtype == torch.bfloat16
    assert 'fp8_one' not in model._triton_bufs


@pytest.mark.parametrize('backend', ['fp8', 'fp8_prefill'])
def test_offline_fp8_stacks(config, backend):
    cfg = _small_config(config, width=16)
    cfg['kernel_backend'] = backend
    for name in ('llm_backbone', 'llm_expert'):
        cfg[name]['num_hidden_layers'] = 2
    model = build_vla_from_cfg(cfg).eval().requires_grad_(False)
    original = model.vision_backbone.materialize_weights()
    original.update(model.llm_backbone.materialize_weights(role='llm'))
    original.update(model.llm_expert.materialize_weights(role='expert'))
    with patch.object(torch, '_scaled_mm', side_effect=AssertionError('CPU FP8 GEMM')):
        model.prepare_for_inference('cpu')

    weights, bufs = model._triton_weights, model._triton_bufs
    assert bufs['fp8_one'].shape == () and bufs['fp8_one'].dtype == torch.float32
    assert bufs['fp8_one'].item() == 1.
    packed_keys = set()
    for stack in ('vision', 'encoder', 'decoder'):
        up = 'ffn_up' if stack == 'vision' else 'ffn_gate_up'
        for linear in ('attn_qkv', 'attn_o', up, 'ffn_down'):
            name = stack + '_' + linear
            if linear == 'ffn_gate_up':
                gate, up_w = (stack + '_ffn_' + part + '_w' for part in ('gate', 'up'))
                reference = torch.cat([original[gate], original[up_w]], dim=-1)
                assert gate not in weights and up_w not in weights
            else:
                reference = original[name + '_w']
            if stack == 'decoder' and backend == 'fp8_prefill':
                key = name + ('_w_t' if linear.startswith('attn') else '_w')
                actual = weights[key].transpose(1, 2) if key.endswith('_t') else weights[key]
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                continue
            if stack == 'encoder' and linear != 'attn_qkv':
                reference = reference[:-1]
            assert name + '_w' not in weights and name + '_w_t' not in weights
            packed_keys.add(name + '_w_fp8_nk')
            nk = weights[name + '_w_fp8_nk']
            scales = weights[name + '_scale']
            assert nk.shape == reference.transpose(1, 2).shape and nk.is_contiguous()
            assert nk.dtype == torch.float8_e4m3fn and nk.device.type == 'cpu'
            assert nk[0].T.stride() == (1, reference.shape[1])
            assert scales.shape == nk.shape[:2] and scales.dtype == torch.float32
            assert torch.all(scales > 0)
            expected = (reference.float().abs().amax(dim=1) / 448.).clamp_min(1.e-12)
            torch.testing.assert_close(scales, expected, rtol=0, atol=0)
            q = (reference.float().transpose(1, 2) / expected[..., None]).clamp(-448., 448.)
            assert torch.equal(nk.float(), q.to(torch.float8_e4m3fn).float())
    assert {key for key in weights if key.endswith('_fp8_nk')} == packed_keys
    for key in ('vision_patch_embedding_w', 'encoder_multi_modal_projector_w',
                'decoder_action_in_proj_w', 'decoder_action_out_proj_w',
                'decoder_time_mlp_in_w', 'decoder_pre_attn_norm_mod_w'):
        assert weights[key].dtype == torch.bfloat16
    assert model.llm_backbone.embed_tokens.weight.dtype == torch.bfloat16
    assert bufs['encoder_qkv_input'] is bufs['encoder_ffn_input']
    assert bufs['vision_hidden_fp8'].shape == (512, 32)
    assert bufs['encoder_hidden_fp8'].shape == (516, 32)
    assert ('decoder_hidden_fp8' in bufs) == (backend == 'fp8')
    assert 'vision_x_split_k_buf' not in bufs
    scratch = bufs['decoder_attn_split_buf']
    assert scratch.dtype == torch.float32 and scratch.numel() == 4 * 24 * 258
    model.set_num_steps(4)
    assert bufs['decoder_attn_split_buf'] is scratch


def test_outer_scales_and_zero_channel():
    generator = torch.Generator().manual_seed(19)
    w = torch.randn(2, 32, 16, generator=generator)
    w[:, :, 0] = 0
    w[:, :, 1] *= 100
    nk, sw = rtc._quantize_fp8_weights([w], 2)
    assert torch.all(sw[:, 0] == 1.e-12) and torch.all(nk[:, 0].float() == 0)
    x = torch.randn(5, 32, generator=generator)
    x[1] *= 100
    sx = x.abs().amax(dim=1) / 448.
    q = (x / sx[:, None]).to(torch.float8_e4m3fn)
    raw = torch.empty(5, 16, dtype=torch.bfloat16)
    weights = {'proj_w_fp8_nk': nk, 'proj_scale': sw}
    with patch.object(torch, '_scaled_mm', side_effect=AssertionError('CPU FP8 GEMM')):
        scale = rtc._outer_mm(weights, 'proj', 1, q, torch.ones(()), raw)
    expected = (q.float() @ nk[1].float().T).bfloat16().float()
    torch.testing.assert_close(raw.float() * (sx[:, None] * scale),
                               expected * (sx[:, None] * sw[1]), rtol=0, atol=0)
    # Verify the CUDA API call and both matrix layouts without a CUDA allocation.
    one = torch.ones(())
    with patch.object(torch.Tensor, 'is_cuda', new_callable=PropertyMock, return_value=True), \
            patch.object(torch, '_scaled_mm') as gemm:
        scale = rtc._outer_mm(weights, 'proj', 1, q, one, raw)
    a, b = gemm.call_args.args
    assert a is q and a.is_contiguous() and b.stride() == (1, 32)
    assert b.data_ptr() == nk[1].data_ptr() and scale.data_ptr() == sw[1].data_ptr()
    assert gemm.call_args.kwargs == dict(scale_a=one, scale_b=one, out_dtype=torch.bfloat16,
                                         use_fast_accum=True, out=raw)


def test_mixed_alignment_in_an_fp8_stack(config):
    cfg = _small_config(config, width=16)
    cfg['kernel_backend'] = 'fp8'
    cfg['vision_backbone']['vision_config']['intermediate_size'] = 30
    cfg['llm_expert']['intermediate_size'] = 24
    model = build_vla_from_cfg(cfg).eval().requires_grad_(False)
    model.prepare_for_inference('cpu')
    weights, bufs = model._triton_weights, model._triton_bufs
    for linear in ('vision_attn_qkv', 'vision_attn_o', 'decoder_ffn_gate_up'):
        assert weights[linear + '_w_fp8_nk'].dtype == torch.float8_e4m3fn
    for linear in ('vision_ffn_up', 'vision_ffn_down', 'decoder_ffn_down'):
        assert weights[linear + '_w'].dtype == torch.bfloat16
    assert bufs['vision_qkv_input'].dtype == torch.float8_e4m3fn
    assert bufs['vision_ffn_input'].dtype == torch.bfloat16
    assert bufs['decoder_ffn_input'].dtype == torch.float8_e4m3fn
    assert bufs['decoder_hidden'].dtype == torch.bfloat16


@pytest.mark.parametrize('backend', ['fp8', 'fp8_prefill'])
def test_forward_routes_fp8_stacks_and_fused_bf16_decoder(config, backend):
    from triton.runtime.jit import JITFunction

    cfg = _small_config(config, width=16)
    cfg.update(kernel_backend=backend, num_steps=1, proj_width=1024)
    cfg['llm_backbone']['num_hidden_layers'] = 2
    cfg['llm_expert'].update(hidden_size=1024, adarms_cond_dim=1024)
    for name in ('time_mlp_in', 'time_mlp_out'):
        cfg[name].update(in_dim=1024, out_dim=1024)
    cfg['action_in_proj']['out_dim'], cfg['action_out_proj']['in_dim'] = 1024, 1024
    model = build_vla_from_cfg(cfg).eval().requires_grad_(False)
    model.prepare_for_inference('cpu')
    weights, bufs = model._triton_weights, model._triton_bufs
    with (patch.object(JITFunction, 'run'),
          patch.object(rtc, 'conv2d_embed_res'),
          patch.object(rtc, 'matmul_k_1024_2560_qkv_rope') as fused_qkv,
          patch.object(rtc, 'flash_gqa_1kv', wraps=pi05_fast_ops.flash_gqa_1kv) as attention,
          patch.object(rtc, '_outer_mm', wraps=rtc._outer_mm) as gemms,
          patch.object(torch, '_scaled_mm', side_effect=AssertionError('CPU FP8 GEMM'))):
        model._run_forward()

    names = [c.args[1] for c in gemms.call_args_list]
    expected = ['vision_attn_qkv', 'vision_attn_o', 'vision_ffn_up', 'vision_ffn_down',
                'encoder_attn_qkv', 'encoder_attn_o', 'encoder_ffn_gate_up', 'encoder_ffn_down',
                'encoder_attn_qkv']
    if backend == 'fp8':
        expected += ['decoder_attn_qkv', 'decoder_attn_o', 'decoder_ffn_gate_up', 'decoder_ffn_down']
        fused_qkv.assert_not_called()
    else:
        fused_qkv.assert_called_once()
        w = fused_qkv.call_args.args[1]
        assert w.shape == (1024, 2560) and w.is_contiguous()
        assert w.data_ptr() == weights['decoder_attn_qkv_w'].data_ptr()
        assert 'decoder_qkv_buf' not in bufs
    assert names == expected
    assert all(c.args[3].dtype == torch.float8_e4m3fn and c.args[3].is_contiguous()
               and c.args[4] is bufs['fp8_one'] and c.args[5].dtype == torch.bfloat16
               for c in gemms.call_args_list)
    assert attention.call_args.kwargs['split_buf'] is bufs['decoder_attn_split_buf']


def test_nonstandard_head_width_prepares_legacy_attention_scratch(model_cfg):
    for name in ('llm_backbone', 'llm_expert'):
        model_cfg[name].update(head_dim=24, num_attention_heads=2)
    model = build_vla_from_cfg(model_cfg).eval().requires_grad_(False)
    model.prepare_for_inference('cpu')
    bufs = model._triton_bufs
    assert bufs['encoder_qkv_buf'].shape == (516, 96)
    assert bufs['decoder_qkv_buf'].shape == (3, 96)
    for side, shape in (('encoder', (1032, 516)), ('decoder', (6, 519))):
        assert bufs[side + '_logits_buf'].shape == shape
        assert bufs[side + '_attn_buf'].shape == shape
        suffix = 3 if side == 'decoder' else 0
        q = bufs['decoder_q_buf' if suffix else 'encoder_Q']
        k = bufs['encoder_K'][0, :shape[1]]
        v = bufs['encoder_V'][0, :shape[1]]
        softmax = (pi05_fast_ops.softmax_kernel_prefix_suffix if suffix
                   else pi05_fast_ops.softmax_kernel_masklen)
        with (patch.object(pi05_fast_ops.matmul_abT_scale, 'run') as qk,
              patch.object(softmax, 'run') as sm,
              patch.object(pi05_fast_ops.matmul_small, 'run') as sv,
              patch.object(torch.Tensor, 'new_empty') as alloc,
              patch.object(torch.nn.functional, 'pad') as pad):
            pi05_fast_ops.flash_gqa_1kv(
                q, k, v, bufs[side + '_ctx_buf'], bufs['valid_encoder_len'],
                516, suffix, 24**-0.5, logits=bufs[side + '_logits_buf'],
                attn=bufs[side + '_attn_buf'])
        alloc.assert_not_called()
        pad.assert_not_called()
        assert qk.call_count == sm.call_count == sv.call_count == 1
        assert qk.call_args.args[2] is bufs[side + '_logits_buf']
        assert sm.call_args.args[-2] is bufs['valid_encoder_len']
        assert sv.call_args.args[0] is bufs[side + '_attn_buf']


def test_cublas_device_move_preserves_column_major_matrix(model):
    column_major = torch.arange(40, dtype=torch.bfloat16).view(5, 8).T
    model._triton_weights = {'column_major': column_major}
    model._device = torch.device('cpu')
    model._move_triton_weights_to_cuda()
    moved = model._triton_weights['column_major']
    assert moved.stride() == (1, 8)
    assert torch.equal(moved, column_major)


def test_mm_projector_writes_only_image_rows(model):
    model.prepare_for_inference('cpu')
    w, b = model._triton_weights, model._triton_bufs
    b['vision_x'].normal_()
    b['encoder_x'].fill_(7)
    normalized = torch.nn.functional.layer_norm(
        b['vision_x'], (8,), w['vision_final_norm_w'],
        w['vision_final_norm_b'], eps=1e-6)
    expected = torch.addmm(w['encoder_multi_modal_projector_b'],
                           normalized.flatten(0, 1),
                           w['encoder_multi_modal_projector_w'])
    mm_projector(w, b)
    assert torch.equal(b['encoder_x'][:512], expected)
    assert torch.all(b['encoder_x'][512:] == 7)


def _assert_sm120_no_spills(tmp_path, kernel, call):
    """Assemble the exact signature and launch options recorded by the wrapper."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import (get_ptxas,
                                                 sm_arch_from_capability)
    from triton.compiler import ASTSource

    options = {key: call.kwargs[key] for key in ('num_warps', 'num_stages')
               if key in call.kwargs}
    signature, constants, aligned = {}, {}, {}
    pointer_types = {torch.bfloat16: '*bf16', torch.float32: '*fp32',
                     torch.int32: '*i32', torch.float8_e4m3fn: '*fp8e4nv'}
    for i, (name, value) in enumerate(zip(kernel.arg_names, call.args, strict=True)):
        if isinstance(value, torch.Tensor):
            signature[name] = pointer_types[value.dtype]
            aligned[(i,)] = [['tt.divisibility', 16]]
        else:
            signature[name] = 'constexpr'
            constants[name] = value
    src = ASTSource(kernel, signature, constants, aligned)
    compiled = triton.compile(src, target=GPUTarget('cuda', 120, 32),
                              options=options)
    ptx = tmp_path / (kernel.__name__ + '.ptx')
    ptx.write_text(compiled.asm['ptx'])
    result = subprocess.run(
        [get_ptxas().path, '-v', '-lineinfo',
         '--gpu-name=' + sm_arch_from_capability(120), str(ptx), '-o',
         str(ptx.with_suffix('.cubin'))], check=True, text=True,
        capture_output=True)
    expected = '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads'
    assert expected in result.stderr, result.stderr


@pytest.mark.parametrize(('rows', 'suffix', 'blocks'), [(4608, 0, 72), (520, 65, 33)])
def test_flash_gqa_sm120_compiles_without_spills(tmp_path, rows, suffix, blocks):
    kernel = pi05_fast_ops.flash_gqa_1kv_kernel
    q = torch.empty((rows, 256), dtype=torch.bfloat16, device='meta')
    k = q.new_empty((576 + suffix, 256))
    length = q.new_empty(1, dtype=torch.int32)
    with patch.object(kernel, 'run') as launch:
        pi05_fast_ops.flash_gqa_1kv(q, k, k, q, length, 576, suffix)
    assert launch.call_args.kwargs['grid'] == (blocks,)
    _assert_sm120_no_spills(tmp_path, kernel, launch.call_args)


def test_split_kv_sm120_compiles_without_spills(tmp_path):
    q = torch.empty((400, 256), dtype=torch.bfloat16, device='meta')
    k = q.new_empty((626, 256))
    scratch = q.new_empty(4 * 400 * 258, dtype=torch.float32)
    length = q.new_empty(1, dtype=torch.int32)
    split = pi05_fast_ops.flash_gqa_split_kv_kernel
    combine = pi05_fast_ops.flash_gqa_combine_kernel
    with (patch.object(split, 'run') as partial, patch.object(combine, 'run') as reduce,
          patch.object(torch.Tensor, 'new_empty', side_effect=AssertionError('split allocation'))):
        pi05_fast_ops.flash_gqa_1kv(q, k, k, q, length, 576, 50, split_buf=scratch)
    assert partial.call_args.kwargs['grid'] == (25, 4)
    assert partial.call_args.args[3] is scratch
    assert reduce.call_args.kwargs['grid'] == (25,)
    assert reduce.call_args.args[:2] == (scratch, q)
    _assert_sm120_no_spills(tmp_path, split, partial.call_args)
    _assert_sm120_no_spills(tmp_path, combine, reduce.call_args)


def test_triton_kernel_numerics_on_cpu():
    # Interpretation is selected when Triton imports its standard library.
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='')
    subprocess.run([sys.executable, '-c',
                    'import runpy, sys\nchecks = runpy.run_path(sys.argv[1])\n'
                    'checks["_check_split_kv"]()\nchecks["_check_fp8_epilogues"]()',
                    __file__], env=env, check=True)


def _check_split_kv():
    torch.set_num_threads(1)
    # Odd row/key counts cover both tails. The suffix starts inside a tile.
    rows, prefix, suffix, dim = 19, 97, 9, 256
    generator = torch.Generator().manual_seed(13)
    # Triton's CPU interpreter implements native FP16 dot products. Assembly
    # tests above exercise the production BF16 Tensor Core specialization.
    q = torch.randn(rows, dim, generator=generator).half()
    k = torch.randn(prefix + suffix, dim, generator=generator).half()
    v = torch.randn(prefix + suffix, dim, generator=generator).half()
    out = torch.empty_like(q, dtype=torch.bfloat16)
    scratch = torch.empty(4 * rows * (dim + 2))
    for valid in (0, 17, 64, prefix):
        scratch.fill_(float('nan'))
        length = torch.tensor([valid], dtype=torch.int32)
        pi05_fast_ops.flash_gqa_1kv(q, k, v, out, length, prefix, suffix, split_buf=scratch)
        mask = (torch.arange(prefix + suffix) < valid) | (torch.arange(prefix + suffix) >= prefix)
        scores = q.float() @ k[mask].float().T * dim**-0.5
        expected = scores.softmax(dim=-1) @ v[mask].float()
        torch.testing.assert_close(out.float(), expected, atol=.006, rtol=.01)
        if valid == 0:
            assert torch.isneginf(scratch[:4 * rows].view(4, rows)[:3]).all()
            assert not torch.count_nonzero(scratch[4 * rows:8 * rows].view(4, rows)[:3])

    # An all-empty reduction must also produce finite zeros.
    scratch.zero_()
    scratch[:4 * rows].fill_(-float('inf'))
    pi05_fast_ops.flash_gqa_combine_kernel[(2,)](scratch, out, rows, 4, 16)
    assert torch.equal(out, torch.zeros_like(out))


def _check_fp8_epilogues():
    ops = pi05_fast_ops
    generator = torch.Generator().manual_seed(53)

    def bf(*shape):
        return torch.randn(shape, generator=generator).bfloat16()

    def check_row_quant(out, scales, expected):
        reference = (expected.abs().amax(dim=1) / 448.).clamp_min(1.e-12)
        torch.testing.assert_close(scales, reference, rtol=1.e-5, atol=1.e-12)
        # Use the same interpreter conversion for the standalone reference.
        # Its software E4M3 rounding differs from ptxas at exponent boundaries.
        reference_out = torch.empty_like(out)
        ops.quantize_rows_fp8(expected.contiguous(), reference_out, torch.empty_like(scales))
        actual, target = out.float(), reference_out.float()
        different = (actual - target).abs() > 2**-9
        if different.any():
            # Equivalent FP32 GELU expressions can straddle a quantization tie.
            codes = out.view(torch.uint8).int() - reference_out.view(torch.uint8).int()
            assert torch.all(codes[different].abs() == 1)
            midpoint = (actual[different] + target[different]) * .5
            torch.testing.assert_close(midpoint, (expected / reference[:, None])[different],
                                       rtol=2.e-5, atol=1.e-4)

    rows, width = 3, 48
    x = bf(rows, width)
    x[0].zero_()
    out = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(rows)
    ops.quantize_rows_fp8(x, out, scales)
    check_row_quant(out, scales, x.float())
    ops.rms_norm_fp8(x, out, scales)
    normalized = x.float() * (x.float().square().mean(dim=1, keepdim=True) + 1.e-6).rsqrt()
    check_row_quant(out, scales, normalized)
    w, bias = bf(width), bf(width)
    ops.layer_norm_fp8(x, w, bias, out, scales)
    expected = torch.nn.functional.layer_norm(x.float(), (width,), w.float(), bias.float(), 1.e-6)
    check_row_quant(out, scales, expected)

    mod, gate = bf(rows, 3 * width), bf(rows, width)
    scale, shift, expected_gate = mod.float().chunk(3, dim=1)
    ops.adarms_norm_fp8_rowwise(x, mod, out, scales, gate)
    check_row_quant(out, scales, normalized * (1. + scale) + shift)
    torch.testing.assert_close(gate.float(), expected_gate, rtol=0, atol=0)

    raw, sx, sw = bf(rows, width), torch.tensor([.25, 2., 16.]), torch.linspace(.1, 1., width)
    delta = raw.float() * (sx[:, None] * sw)
    expected_residual = (x.float() + delta * gate.float()).bfloat16()
    ops.fused_dequant_gated_res_adarms_norm_fp8_rowwise(
        x, raw, sx, sw, gate, mod, out, scales, gate)
    torch.testing.assert_close(x.float(), expected_residual.float(), rtol=.008, atol=1.e-5)
    normalized = x.float() * (x.float().square().mean(dim=1, keepdim=True) + 1.e-6).rsqrt()
    check_row_quant(out, scales, normalized * (1. + scale) + shift)

    final = torch.empty_like(x)
    ops.fused_dequant_gated_res_adarms_norm_fp8_rowwise(
        x, raw, sx, sw, gate, mod, final, scales, gate)
    normalized = x.float() * (x.float().square().mean(dim=1, keepdim=True) + 1.e-6).rsqrt()
    torch.testing.assert_close(final.float(), normalized * (1. + scale) + shift,
                               rtol=.008, atol=1.e-6)
    raw[0].zero_()
    delta = raw.float() * (sx[:, None] * sw)
    y = torch.empty_like(raw)
    ops.vit_dequant_bias(raw, sx, sw, bias, y)
    torch.testing.assert_close(y.float(), delta + bias.float(), rtol=.008, atol=1.e-6)
    y.copy_(x)
    ops.vit_dequant_bias_res(raw, sx, sw, bias, y)
    torch.testing.assert_close(y.float(), x.float() + delta + bias.float(), rtol=.008, atol=1.e-6)
    y.copy_(x)
    ops.dequant_res_add(raw, sx, sw, y)
    torch.testing.assert_close(y.float(), x.float() + delta, rtol=.008, atol=1.e-6)
    ops.vit_dequant_bias_gelu_fp8(raw, sx, sw, bias, out, scales)
    check_row_quant(out, scales, torch.nn.functional.gelu(delta + bias.float(), approximate='tanh'))

    heads, dim = 8, 256
    raw = bf(rows, (heads + 2) * dim)
    sw = torch.linspace(.01, 1., raw.shape[1])
    phase = torch.randn(rows, dim // 2, generator=generator)
    rope = torch.stack((phase.cos(), phase.sin()), dim=-1).bfloat16().view(rows, dim)
    q, k, v = bf(rows * heads, dim), bf(rows, dim), bf(rows, dim)
    ops.dequant_split_qkv_apply_rope(raw, sx, sw, rope, q, k, v, dim, heads)
    vec = (raw.float() * (sx[:, None] * sw)).view(rows, heads + 2, dim)
    re, im = vec[:, :-1, ::2], vec[:, :-1, 1::2]
    cos, sin = rope[:, None, ::2].float(), rope[:, None, 1::2].float()
    rotated = torch.stack((re * cos - im * sin, im * cos + re * sin), dim=-1).flatten(-2)
    torch.testing.assert_close(q.float(), rotated[:, :heads].reshape_as(q), rtol=.008, atol=1.e-5)
    torch.testing.assert_close(k.float(), rotated[:, heads], rtol=.008, atol=1.e-5)
    torch.testing.assert_close(v.float(), vec[:, -1], rtol=.008, atol=1.e-5)

    for hidden in (4096, 16384):
        raw = bf(rows, 2 * hidden)
        raw[0].zero_()
        sw = torch.linspace(.01, .5, 2 * hidden)
        out = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn)
        ops.dequant_gelu_tanh_and_mul_fp8(raw, sx, sw, out, scales)
        gate, up = (raw.float() * (sx[:, None] * sw)).chunk(2, dim=1)
        check_row_quant(out, scales, torch.nn.functional.gelu(gate, approximate='tanh') * up)


def test_fp8_epilogues_sm120_compile_without_spills(tmp_path):
    ops = pi05_fast_ops
    bf, fp8, fp32 = torch.bfloat16, torch.float8_e4m3fn, torch.float32

    def buf(*shape, dtype=bf):
        return torch.empty(shape, dtype=dtype, device='meta')

    def check(op, *args):
        kernel = getattr(ops, op.__name__ + '_kernel')
        with patch.object(kernel, 'run') as launch:
            op(*args)
        _assert_sm120_no_spills(tmp_path, kernel, launch.call_args)

    for rows, width in ((512, 1152), (576, 2048), (50, 2048)):
        x, out, sx = buf(rows, width), buf(rows, width, dtype=fp8), buf(rows, dtype=fp32)
        check(ops.quantize_rows_fp8, x, out, sx)
    check(ops.layer_norm_fp8, buf(512, 1152), buf(1152), buf(1152),
          buf(512, 1152, dtype=fp8), buf(512, dtype=fp32))
    check(ops.rms_norm_fp8, buf(576, 2048), buf(576, 2048, dtype=fp8), buf(576, dtype=fp32))

    x, mod, gate = buf(50, 1024), buf(50, 3072), buf(50, 1024)
    x8, sx, sw = buf(50, 1024, dtype=fp8), buf(50, dtype=fp32), buf(1024, dtype=fp32)
    check(ops.adarms_norm_fp8_rowwise, x, mod, x8, sx, gate)
    for out in (x8, buf(50, 1024)):  # Intermediate norm and BF16 action-head norm
        check(ops.fused_dequant_gated_res_adarms_norm_fp8_rowwise, x, x, sx, sw,
              gate, mod, out, buf(50, dtype=fp32), gate)

    sx = buf(512, dtype=fp32)
    for width, epilogue in ((3456, ops.vit_dequant_bias), (1152, ops.vit_dequant_bias_res)):
        check(epilogue, buf(512, width), sx, buf(width, dtype=fp32), buf(width), buf(512, width))
    check(ops.vit_dequant_bias_gelu_fp8, buf(512, 4304), sx, buf(4304, dtype=fp32),
          buf(4304), buf(512, 4304, dtype=fp8), buf(512, dtype=fp32))
    for rows in (576, 50):
        k = buf(rows, 256)
        check(ops.dequant_split_qkv_apply_rope, buf(rows, 2560), buf(rows, dtype=fp32),
              buf(2560, dtype=fp32), k, buf(rows * 8, 256), k, k, 256, 8)
    check(ops.dequant_res_add, buf(576, 2048), buf(576, dtype=fp32),
          buf(2048, dtype=fp32), buf(576, 2048))
    for rows, hidden in ((50, 4096), (576, 16384)):
        check(ops.dequant_gelu_tanh_and_mul_fp8, buf(rows, 2 * hidden), buf(rows, dtype=fp32),
              buf(2 * hidden, dtype=fp32), buf(rows, hidden, dtype=fp8), buf(rows, dtype=fp32))


@pytest.mark.parametrize('backend', ['mxfp8', 'nvfp4'])
@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA Graph capture'))])
def test_blackwell_tiny_cache_and_schedules(model_cfg, backend, device):
    model_cfg.update(kernel_backend=backend, triton_max_prompt_len=64, num_steps=2)
    # Keep the query/KV layout small enough for an actual CPU attention pass.
    for key in ('llm_backbone', 'llm_expert'):
        model_cfg[key].update(head_dim=4, num_attention_heads=2, num_key_value_heads=1,
                              num_hidden_layers=2)
    m = build_vla_from_cfg(model_cfg).eval().requires_grad_(False)
    m.prepare_for_inference(device)
    noise = torch.randn(1, m.n_action_steps, m.max_action_dim)
    images = torch.randn_like(m._triton_bufs['observation_images_normalized'])
    tokens = torch.arange(64)[None]
    for length, bucket in ((55, 64), (40, 48), (21, 32), (55, 64)):
        args = dict(_images_nhwc_bf16=images, lang_tokens=tokens, noise=noise, _prompt_len=length)
        full = m.predict_action(**args).clone()
        assert torch.isfinite(full).all() and m._cached_prefill_bucket == bucket
        assert torch.equal(full, m.predict_action(**args, reuse_vision=True))
        assert torch.equal(full, m.predict_action(noise=noise, reuse_prefill=True))
    m.set_num_steps(1)
    assert m._cached_prefill_bucket is None
    assert torch.isfinite(m.predict_action(**args)).all()


@pytest.mark.parametrize('rotation', [16, 32, 64, 128])
def test_block_hadamard_orthogonality(rotation):
    from fluxvla.ops.triton.pi05_block_weights import rotate_weight

    x = torch.randn(7, 3 * rotation)
    w = torch.randn(9, 3 * rotation)
    torch.testing.assert_close(rotate_weight(x, rotation) @ rotate_weight(w, rotation).T,
                               x @ w.T, atol=4.e-5, rtol=1.e-5)


def test_block_scales_layout():
    from fluxvla.ops.triton.pi05_block_weights import round_up, swizzle_scales

    rows, blocks = 133, 7
    vals = torch.randint(1, 255, (rows, blocks), dtype=torch.uint8)
    result = swizzle_scales(vals)
    r, c = torch.arange(round_up(rows, 128))[:, None], torch.arange(round_up(blocks, 4))[None]
    index = ((((r // 128 * 2 + c // 4) * 32 + r % 32) * 4 + r % 128 // 32) * 4 + c % 4)
    dense = result[index]
    assert torch.equal(dense[:rows, :blocks], vals) and not dense[rows:].any() and not dense[:, blocks:].any()


_blackwell = pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                                reason='requires native sm_120 block-scaled GEMM')


@_blackwell
@pytest.mark.parametrize('rotation', [0, 16, 64])
def test_block_quantizer_sm120_zero_spills_and_padding(rotation):
    from fluxvla.ops.triton.pi05_block_weights import round_up

    group = 16 if rotation else 32
    for op, width, rows, fused in (
            ('rms', 2048, 576, False), ('rms', 2048, 560, True), ('rms', 2048, 544, True),
            ('plain', 2048, 576, False), ('geglu', 16384, 576, False),
            ('layer', 1152, 512, False), ('plain', 1152, 512, False), ('bias_gelu', 4304, 512, False),
            ('ada', 1024, 50, False), ('ada', 1024, 50, True), ('plain', 2048, 50, False),
            ('geglu', 4096, 50, False)):
        kp = round_up(width, max(32, rotation)) if rotation else width
        q = torch.empty(rows, kp // 2 if rotation else kp, device='cuda',
                        dtype=torch.float4_e2m1fn_x2 if rotation else torch.float8_e4m3fn)
        rpad = round_up(rows, 128)
        cpad = round_up((kp + group - 1) // group, 4)
        s = torch.empty(rpad * cpad, device='cuda',
                        dtype=torch.float8_e4m3fn if rotation else torch.float8_e8m0fnu)
        s.view(torch.uint8).fill_(255)
        x = torch.randn(rows, width * (2 if op == 'geglu' else 1), dtype=torch.bfloat16, device='cuda')
        weight = torch.ones(width, dtype=x.dtype, device='cuda') if op in ('rms', 'layer') else None
        bias = torch.zeros(width, dtype=x.dtype, device='cuda') if op in ('layer', 'bias_gelu') else None
        delta = x.clone() if fused else None
        gate = torch.ones_like(x) if op == 'ada' else None
        mod = torch.zeros(rows, 3 * width, dtype=x.dtype, device='cuda') if gate is not None else None
        alpha = torch.tensor(.25, device='cuda') if rotation and (fused or op in ('geglu', 'bias_gelu')) else None
        kernel = pi05_fast_ops.block_quantize_swizzled(
            x, q, s, op=op, rotation=rotation, gx=1/16 if rotation else 1., weight=weight, bias=bias,
            residual=delta, modulation=mod, gate=gate, prev_gate=gate if fused else None, w_scale=alpha)
        assert kernel.n_spills == 0, (op, width, rows, rotation, kernel.n_spills)
        if rotation:
            assert kernel.metadata.shared == 0
        logical = s.view(torch.uint8).view(rpad // 128, cpad // 4, 32, 4, 4).permute(
            0, 3, 2, 1, 4).reshape(rpad, cpad)
        assert not logical[rows:].any() and not logical[:, (kp + group - 1) // group:].any()


@_blackwell
@pytest.mark.parametrize('rotation', [0, 16, 64])
def test_block_quantizer_real_bucket_views_and_partial_tail(rotation):
    from fluxvla.ops.triton.pi05_block_weights import round_up

    width = 4304
    group = 16 if rotation else 32
    kp = round_up(width, max(32, rotation)) if rotation else width
    cpad = round_up((kp + group - 1) // group, 4)
    dtype = torch.float4_e2m1fn_x2 if rotation else torch.float8_e4m3fn
    scale_type = torch.float8_e4m3fn if rotation else torch.float8_e8m0fnu
    packed = torch.empty((576, kp // 2 if rotation else kp), device='cuda', dtype=dtype)
    scales = torch.empty(640 * cpad, device='cuda', dtype=scale_type)
    # Exercise the model's actual bucket-view logic on the same allocation.
    from types import SimpleNamespace
    owner = SimpleNamespace(_encoder_seq_len=576, _num_kv_heads=8,
                            _triton_bufs={'encoder_ffn_down_packed': packed, 'encoder_ffn_down_swizzled': scales})
    for rows in (576, 560, 544, 576):
        bufs = rtc.PI05FlowMatchingRTCInference._get_bucket_buffers(owner, rows)
        x = torch.zeros(rows, width, dtype=torch.bfloat16)
        x[:, -16:] = torch.arange(1, 17)
        q, s = bufs['encoder_ffn_down_packed'], bufs['encoder_ffn_down_swizzled']
        expect_q, expect_s = torch.empty_like(q, device='cpu'), torch.empty_like(s, device='cpu')
        s.view(torch.uint8).fill_(255)
        options = dict(rotation=rotation, gx=1/16 if rotation else 1.)
        pi05_fast_ops.block_quantize_swizzled(x, expect_q, expect_s, **options)
        pi05_fast_ops.block_quantize_swizzled(x.cuda(), q, s, **options)
        assert torch.equal(q.view(torch.uint8).cpu(), expect_q.view(torch.uint8))
        assert torch.equal(s.view(torch.uint8).cpu(), expect_s.view(torch.uint8))


def test_nvfp4_cpu_c1_scale_and_packed_bytes():
    from fluxvla.ops.triton.pi05_block_weights import pack_nvfp4, rotate_weight

    generator = torch.Generator().manual_seed(81)
    w = torch.randn(9, 64, generator=generator)
    w[0].zero_()
    q, sw, gw = pack_nvfp4(w, 16)
    v = rotate_weight(w, 16).reshape(len(w), -1, 16)
    levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    # Enumerate every quantization level independently of the packer's rounding formula.
    trial = torch.tensor([.8, .85, .9, .95, 1., 1.05])
    scales = (v.abs().amax(-1)[..., None] / (6 * gw) * trial).to(torch.float8_e4m3fn).float()
    recon = scales[..., None, None] * gw * levels
    squared = (v.abs()[:, :, None, :, None] - recon).square()
    error = squared.amin(-1).sum(-1)
    best = error.argmin(-1, keepdim=True)
    best_scale = scales.gather(2, best).squeeze(2)
    dense = sw.view(torch.uint8).reshape(1, 1, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(128, 4)
    assert torch.equal(dense[:len(w)], best_scale.to(sw.dtype).view(torch.uint8))
    byte = q.view(torch.uint8)
    nib = torch.stack((byte & 15, byte >> 4), -1).reshape_as(v)
    decoded = levels[(nib & 7).long()] * torch.where(nib >= 8, -1., 1.) * (best_scale * gw)[..., None]
    torch.testing.assert_close((decoded - v).square().sum(-1), error.amin(-1), rtol=2.e-6, atol=1.e-7)


@pytest.mark.parametrize('scale,expected_gain', [(0.5, 4), (2. ** -9, 1)])
def test_nvfp4_weight_scale_centering_is_lossless(scale, expected_gain):
    from fluxvla.ops.triton import pi05_block_weights as packing

    q = torch.zeros(1, 16, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    block_scales = torch.tensor([scale, 0.]).to(torch.float8_e4m3fn)
    layer = {'ffn_down': torch.zeros(1, 32)}
    with patch.object(packing, 'pack_nvfp4', return_value=(q, block_scales, torch.tensor(1.))):
        packed = packing.pack_block_stack('encoder', 2, lambda i: layer if i == 0 else {},
                                          {'ffn_down': 'nv'}, 16, False,
                                          weight_scale_gains={'encoder_ffn_down': (4,)})
    gain = packed['encoder_ffn_down_alpha'][0] / packed['encoder_ffn_down_gx']
    assert gain.item() == expected_gain
    assert torch.equal(packed['encoder_ffn_down_block_scales'][0].float() * gain, block_scales.float())


@_blackwell
@pytest.mark.parametrize('backend', ['mxfp8', 'nvfp4'])
def test_prepared_bf16_to_native_and_back(config, backend):
    cfg = _small_config(config, width=64)
    cfg.update(kernel_backend=backend, num_steps=1)
    for name in ('llm_backbone', 'llm_expert'):
        cfg[name].update(num_hidden_layers=2, head_dim=16, num_attention_heads=2, num_key_value_heads=1)
    model = build_vla_from_cfg(cfg).eval().requires_grad_(False)
    model.prepare_for_inference('cpu')
    assert 'encoder_ffn_down_w' in model._triton_weights
    model.prepare_for_inference('cuda:0')
    key = 'encoder_ffn_down_block_w'
    expected = model._triton_weights[key].view(torch.uint8).cpu().clone()
    model.prepare_for_inference('cpu')
    assert model._triton_weights['encoder_ffn_down_w'].dtype == torch.bfloat16
    assert torch.isfinite(model._triton_weights['encoder_ffn_down_w']).all()
    model.prepare_for_inference('cuda:0')
    assert torch.equal(expected, model._triton_weights[key].view(torch.uint8).cpu())


@_blackwell
def test_nvfp4_native_and_software_packing_match():
    x = torch.randn(73, 64, dtype=torch.bfloat16, device='cuda')
    q = torch.empty(73, 32, dtype=torch.float4_e2m1fn_x2, device='cuda')
    s = torch.empty(128 * 4, dtype=torch.float8_e4m3fn, device='cuda')
    pi05_fast_ops.quantize_nvfp4_swizzled(x, q, s)
    native = q.view(torch.uint8).clone()
    with patch.object(torch.cuda, 'get_device_capability', return_value=(10, 0)):
        kernel = pi05_fast_ops.quantize_nvfp4_swizzled(x, q, s)
    assert 'cvt.rn.satfinite.e2m1x2.f32' not in kernel.asm['ptx']
    assert kernel.n_spills == 0 and torch.equal(q.view(torch.uint8), native)


def test_signed_geglu_equilibration_preserves_dense_output():
    from fluxvla.ops.triton import pi05_block_weights as packing

    rng = torch.Generator().manual_seed(19)
    x = torch.randn(5, 64, generator=rng).bfloat16().float()
    gate_up = torch.randn(128, 64, generator=rng).bfloat16()
    down = torch.randn(64, 64, generator=rng).bfloat16()
    original = {'ffn_gate_up': gate_up, 'ffn_down': down}
    matrices = []

    pack = packing.pack_nvfp4

    def capture(weight, rotation, power_of_two):
        matrices.append(weight.float())
        return pack(weight, rotation, power_of_two)

    with patch.object(packing, 'pack_nvfp4', side_effect=capture):
        weights = packing.pack_block_stack('encoder', 2, lambda i: original if i == 0 else {},
                                           dict.fromkeys(original, 'nv'), 16, True, ffn_sign_seeds=[7])

    def dense(value, fused, out):
        gate, up = (value @ fused.T).chunk(2, -1)
        return (torch.nn.functional.gelu(gate, approximate='tanh') * up) @ out.T

    actual = dense(x * weights['encoder_ffn_gate_up_inv_smooth'][0], *matrices)
    torch.testing.assert_close(actual, dense(x, gate_up.float(), down.float()), rtol=1.e-6, atol=2.e-5)
