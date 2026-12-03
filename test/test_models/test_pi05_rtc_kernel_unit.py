import os
import subprocess
import sys
from unittest.mock import PropertyMock, patch

import pytest
import torch

# The unrelated RADIO backbone probes CUDA when FluxVLA registers its models.
with patch.object(torch.cuda, 'get_device_capability', return_value=(8, 0)):
    from fluxvla.models.vlas import pi05_flowmatching_inference_rtc as rtc
    from fluxvla.ops.triton import pi05_fast_ops


@pytest.fixture(scope='module', autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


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
