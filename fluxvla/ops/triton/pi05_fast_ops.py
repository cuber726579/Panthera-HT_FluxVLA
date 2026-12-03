"""Attention and BF16/FP8 pointwise kernels for PI0.5 RTC inference."""
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language._layouts import BlockedLayout

from .attention_triton_ops import (matmul_abT_scale, softmax_kernel_masklen,
                                   softmax_kernel_prefix_suffix)
from .matmul_triton_ops import matmul_small


DECODER_KV_SPLITS = 4


@lru_cache(maxsize=64)
def _pil_axis(stream, src, dst):
    from fluxvla.transforms.transform_images import _pil_bilinear_coeffs
    starts, weights = _pil_bilinear_coeffs(src, dst)
    return torch.from_numpy(starts).to(stream.device), torch.from_numpy(weights).to(stream.device)


@lru_cache(maxsize=8)
def _simple_norm_lut(stream):
    from fluxvla.transforms.transform_images import _UINT8_SIMPLE_NORM_LUT
    return torch.from_numpy(_UINT8_SIMPLE_NORM_LUT).to(stream.device)


@triton.jit
def _pil_horizontal(Raw, Tmp, Starts, Weights, SRC_W: tl.constexpr,
                    DST_W: tl.constexpr, TAPS: tl.constexpr, BLOCK: tl.constexpr):
    # One row of one RGB view. libImaging rounds back to uint8 between passes.
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = col < DST_W * 3
    x = col // 3
    start = tl.load(Starts + x, valid, other=0)
    acc = tl.full((BLOCK,), 1 << 21, tl.int32)
    for tap in range(TAPS):
        src_x = start + tap
        px = tl.load(Raw + (row * SRC_W + src_x) * 3 + col % 3,
                     valid & (src_x < SRC_W), other=0).to(tl.int32)
        weight = tl.load(Weights + x * TAPS + tap, valid, other=0)
        acc += px * weight
    tl.store(Tmp + row * DST_W * 3 + col, tl.minimum(acc >> 22, 255), valid)


@triton.jit
def _pil_vertical_lut(Tmp, Out, Lut, Starts, Weights,
                      SRC_H: tl.constexpr, RES_H: tl.constexpr, RES_W: tl.constexpr,
                      H: tl.constexpr, W: tl.constexpr, TOP: tl.constexpr,
                      LEFT: tl.constexpr, TAPS: tl.constexpr, NHWC: tl.constexpr,
                      BLOCK: tl.constexpr):
    row = tl.program_id(1)
    view, y = row // H, row % H
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x, ch = col // 3, col % 3
    ry, rx = y - TOP, x - LEFT
    inside = (ry >= 0) & (ry < RES_H) & (rx >= 0) & (rx < RES_W)
    base = (view * SRC_H * RES_W + rx) * 3 + ch
    if TAPS:
        start = tl.load(Starts + ry, (ry >= 0) & (ry < RES_H), other=0)
        acc = tl.full((BLOCK,), 1 << 21, tl.int32)
        for tap in range(TAPS):
            src_y = start + tap
            px = tl.load(Tmp + base + src_y * RES_W * 3,
                         inside & (src_y < SRC_H), other=0).to(tl.int32)
            weight = tl.load(Weights + ry * TAPS + tap, (ry >= 0) & (ry < RES_H), other=0)
            acc += px * weight
        u8 = tl.minimum(acc >> 22, 255)
    else:
        u8 = tl.load(Tmp + base + ry * RES_W * 3, inside, other=0).to(tl.int32)
    value = tl.load(Lut + u8)
    if NHWC:
        out_idx = row * W * 3 + col
    else:
        out_idx = ((view * 3 + ch) * H + y) * W + x
    tl.store(Out + out_idx, value, col < W * 3)


def gpu_pil_resize_pad_normalize(raw_nhwc_u8, height: int, width: int, *,
                                 out_format: str = 'nchw_fp32', workspace: dict | None = None):
    """Resize RGB views with Pillow's two integer passes and normalize into the final layout."""
    raw = raw_nhwc_u8
    if not raw.is_cuda or raw.dtype != torch.uint8 or raw.ndim != 4 or raw.shape[-1] != 3:
        raise ValueError('Expected a CUDA uint8 [views, H, W, 3] tensor')
    if out_format not in ('nchw_fp32', 'nhwc_bf16'):
        raise ValueError(f'Unknown image output format {out_format!r}')
    views, src_h, src_w, _ = raw.shape
    if min(views, src_h, src_w, height, width) <= 0:
        raise ValueError('Input and output image dimensions must be positive')
    ratio = max(src_w / width, src_h / height)
    rh, rw = int(src_h / ratio), int(src_w / ratio)
    if min(rh, rw) < 1:
        raise ValueError('PIL resized height and width must both be positive')
    nhwc = out_format == 'nhwc_bf16'
    block = 128
    device = raw.device
    with torch.cuda.device(device):
        # Keep constants on their allocation stream so LRU eviction is safe during DMA or kernel execution.
        stream = torch.cuda.current_stream(device)
        tmp = raw.contiguous()
        if rw != src_w:
            shape = (views, src_h, rw, 3)
            intermediate = workspace.pop(stream, None) if workspace is not None else None
            if intermediate is None or intermediate.shape != shape:
                intermediate = raw.new_empty(shape)
            starts, weights = _pil_axis(stream, src_w, rw)
            _pil_horizontal[(triton.cdiv(3 * rw, block), views * src_h)](
                tmp, intermediate, starts, weights, src_w, rw, weights.shape[1], block)
            tmp = intermediate
        lut = _simple_norm_lut(stream)
        if rh != src_h:
            starts, weights = _pil_axis(stream, src_h, rh)
            taps = weights.shape[1]
        else:
            starts = weights = None
            taps = 0
        out = (raw.new_empty((views, height, width, 3), dtype=torch.bfloat16) if nhwc else
               raw.new_empty((1, views * 3, height, width), dtype=torch.float32))
        _pil_vertical_lut[(triton.cdiv(width * 3, block), views * height)](
            tmp, out, lut, starts, weights, src_h, rh, rw, height, width,
            (height - rh) // 2, (width - rw) // 2, taps, nhwc, block)
        if workspace is not None and rw != src_w:
            workspace[stream] = tmp
    return out


@triton.jit
def _online_softmax_tile(q0, q1, K, V, cols, valid, m_i, l_i, acc0, acc1,
                         SCALE: tl.constexpr):
    offsets = cols[:, None] * 256 + tl.arange(0, 128)[None, :]
    k0 = tl.load(K + offsets, mask=valid[:, None], other=0.)
    k1 = tl.load(K + offsets + 128, mask=valid[:, None], other=0.)
    scores = tl.trans(tl.dot(k0, tl.trans(q0)) + tl.dot(k1, tl.trans(q1)))
    scores *= SCALE
    scores = tl.where(valid[None, :], scores, -2.3819763e38)
    m_new = tl.maximum(m_i, tl.max(scores, axis=1))
    p = tl.exp(scores - m_new[:, None])
    alpha = tl.exp(m_i - m_new)
    l_new = l_i * alpha + tl.sum(p, axis=1)
    p_dot = p.to(V.dtype.element_ty)
    v0 = tl.load(V + offsets, mask=valid[:, None], other=0.)
    acc0 = tl.dot(p_dot, v0, acc0 * alpha[:, None])
    v1 = tl.load(V + offsets + 128, mask=valid[:, None], other=0.)
    acc1 = tl.dot(p_dot, v1, acc1 * alpha[:, None])
    return m_new, l_new, acc0, acc1


@triton.jit
def flash_gqa_1kv_kernel(Q, K, V, Out, valid_prefix_len_ptr,
                         M: tl.constexpr, KEYS_PREFIX: tl.constexpr,
                         KEYS_SUFFIX: tl.constexpr, SCALE: tl.constexpr,
                         HAS_SUFFIX: tl.constexpr, BLOCK_M: tl.constexpr,
                         BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets = rows[:, None] * 256 + tl.arange(0, 128)[None, :]
    q0 = tl.load(Q + offsets, mask=rows[:, None] < M, other=0.)
    q1 = tl.load(Q + offsets + 128, mask=rows[:, None] < M, other=0.)
    m_i = tl.full((BLOCK_M,), -float('inf'), tl.float32)
    l_i = tl.full((BLOCK_M,), 0., tl.float32)
    acc0 = tl.full((BLOCK_M, 128), 0., tl.float32)
    acc1 = tl.full((BLOCK_M, 128), 0., tl.float32)
    valid_prefix = tl.minimum(tl.maximum(tl.load(valid_prefix_len_ptr), 0),
                              KEYS_PREFIX)
    if HAS_SUFFIX:
        for start_n in range(0, KEYS_PREFIX, BLOCK_N):
            if start_n < valid_prefix:
                cols = start_n + tl.arange(0, BLOCK_N)
                m_i, l_i, acc0, acc1 = _online_softmax_tile(
                    q0, q1, K, V, cols, cols < valid_prefix, m_i, l_i,
                    acc0, acc1, SCALE)
        for start_n in range(KEYS_PREFIX, KEYS_PREFIX + KEYS_SUFFIX, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)
            m_i, l_i, acc0, acc1 = _online_softmax_tile(
                q0, q1, K, V, cols, cols < KEYS_PREFIX + KEYS_SUFFIX,
                m_i, l_i, acc0, acc1, SCALE)
    else:
        # The device-side bound skips whole padding tiles. Streaming a tile
        # in 16-key fragments keeps both 64x128 accumulators in registers.
        for start_n in range(0, valid_prefix, BLOCK_N):
            for offset in range(0, BLOCK_N, 16):
                cols = start_n + offset + tl.arange(0, 16)
                m_i, l_i, acc0, acc1 = _online_softmax_tile(
                    q0, q1, K, V, cols, cols < valid_prefix, m_i, l_i,
                    acc0, acc1, SCALE)

    # Graph warmup can have an empty prefix before the first request.
    inv_l = 1. / tl.where(l_i > 0., l_i, 1.)
    tl.store(Out + offsets, (acc0 * inv_l[:, None]).to(tl.bfloat16),
             mask=rows[:, None] < M)
    tl.store(Out + offsets + 128, (acc1 * inv_l[:, None]).to(tl.bfloat16),
             mask=rows[:, None] < M)


@triton.jit
def flash_gqa_split_kv_kernel(Q, K, V, Partial, ValidPrefix,
                              M: tl.constexpr, KEYS_PREFIX: tl.constexpr,
                              KEYS_SUFFIX: tl.constexpr, SCALE: tl.constexpr,
                              SPLITS: tl.constexpr, BLOCK_M: tl.constexpr,
                              BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    split = tl.program_id(1)
    offsets = rows[:, None] * 256 + tl.arange(0, 128)[None, :]
    q0 = tl.load(Q + offsets, rows[:, None] < M, 0.)
    q1 = tl.load(Q + offsets + 128, rows[:, None] < M, 0.)
    m = tl.full((BLOCK_M,), -float('inf'), tl.float32)
    l = tl.full((BLOCK_M,), 0., tl.float32)
    acc0 = tl.full((BLOCK_M, 128), 0., tl.float32)
    acc1 = tl.full((BLOCK_M, 128), 0., tl.float32)
    prefix = tl.minimum(tl.maximum(tl.load(ValidPrefix), 0), KEYS_PREFIX)
    total: tl.constexpr = KEYS_PREFIX + KEYS_SUFFIX
    tiles: tl.constexpr = tl.cdiv(total, SPLITS * BLOCK_N)
    for tile in range(tiles):
        start = (split * tiles + tile) * BLOCK_N
        if (start < prefix) | ((start + BLOCK_N > KEYS_PREFIX) & (start < total)):
            cols = start + tl.arange(0, BLOCK_N)
            valid = (cols < prefix) | ((cols >= KEYS_PREFIX) & (cols < total))
            m, l, acc0, acc1 = _online_softmax_tile(
                q0, q1, K, V, cols, valid, m, l, acc0, acc1, SCALE)

    # One contiguous allocation contains [splits,M], [splits,M], [splits,M,256].
    idx = split * M + rows
    tl.store(Partial + idx, m, rows < M)
    tl.store(Partial + SPLITS * M + idx, l, rows < M)
    acc = Partial + 2 * SPLITS * M + split * M * 256
    tl.store(acc + offsets, acc0, rows[:, None] < M)
    tl.store(acc + offsets + 128, acc1, rows[:, None] < M)


@triton.jit
def flash_gqa_combine_kernel(Partial, Out, M: tl.constexpr,
                             SPLITS: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets = rows[:, None] * 256 + tl.arange(0, 256)[None, :]
    m_max = tl.full((BLOCK_M,), -float('inf'), tl.float32)
    for s in tl.static_range(SPLITS):
        m_max = tl.maximum(m_max, tl.load(Partial + s * M + rows,
                                          rows < M, -float('inf')))
    # tl.where evaluates both operands. Make the subtraction finite on the
    # right even for an all-empty row (or an inactive lane of the final CTA).
    m_max = tl.where(m_max == -float('inf'), 0., m_max)
    denom = tl.full((BLOCK_M,), 0., tl.float32)
    acc = tl.full((BLOCK_M, 256), 0., tl.float32)
    for s in tl.static_range(SPLITS):
        idx = s * M + rows
        m = tl.load(Partial + idx, rows < M, -float('inf'))
        l = tl.load(Partial + SPLITS * M + idx, rows < M, 0.)
        alpha = tl.where(l > 0., tl.exp(m - m_max), 0.)
        denom += l * alpha
        part = Partial + 2 * SPLITS * M + s * M * 256
        acc += alpha[:, None] * tl.load(part + offsets, rows[:, None] < M, 0.)
    acc *= (1. / tl.where(denom > 0., denom, 1.))[:, None]
    tl.store(Out + offsets, acc.to(tl.bfloat16), rows[:, None] < M)


def _back_last_qk_tile(x):
    """The legacy QK kernel reads whole tiles, including its last row tile."""
    rows, width = x.shape
    padded_rows = triton.cdiv(rows, 32) * 32
    capacity = x.untyped_storage().nbytes() // x.element_size()
    if capacity - x.storage_offset() < padded_rows * width:
        return torch.nn.functional.pad(x, (0, 0, 0, padded_rows - rows))
    return x


def flash_gqa_1kv(Q, K, V, Out, valid_prefix_len_ptr, keys_prefix: int,
                  keys_suffix: int, scale: float = 256**-0.5, *,
                  logits=None, attn=None, split_buf=None):
    """Attend to a right-padded prefix and an optional fixed-offset suffix.

    Q flattens token and query-head indices. All rows share one K/V head.
    Graph callers supply FP32 split scratch for short decoder queries and
    logits/attention scratch for the legacy head widths.
    """
    rows, head_dim = Q.shape
    if head_dim == 256:
        if keys_suffix and rows <= 512:
            if split_buf is None:
                split_buf = Q.new_empty(DECODER_KV_SPLITS * rows * (2 + head_dim),
                                        dtype=torch.float32)
            blocks = triton.cdiv(rows, 16)
            flash_gqa_split_kv_kernel[(blocks, DECODER_KV_SPLITS)](
                Q, K, V, split_buf, valid_prefix_len_ptr, rows, keys_prefix,
                keys_suffix, scale, DECODER_KV_SPLITS, 16, 16,
                num_warps=4, num_stages=2)
            flash_gqa_combine_kernel[(blocks,)](
                split_buf, Out, rows, DECODER_KV_SPLITS, 16, num_warps=4)
            return
        block_m = 16 if keys_suffix else 64
        flash_gqa_1kv_kernel[(triton.cdiv(rows, block_m),)](
            Q, K, V, Out, valid_prefix_len_ptr, rows, keys_prefix, keys_suffix,
            scale, keys_suffix > 0, block_m, 64, num_warps=4, num_stages=2)
        return

    keys = keys_prefix + keys_suffix
    if logits is None:
        logits = Q.new_empty((rows, keys), dtype=torch.float32)
    if attn is None:
        attn = Q.new_empty((rows, keys))
    matmul_abT_scale[(triton.cdiv(rows, 32) * triton.cdiv(keys, 32),)](
        _back_last_qk_tile(Q), _back_last_qk_tile(K), logits, rows, keys,
        head_dim, scale)
    if keys_suffix:
        softmax_kernel_prefix_suffix[(triton.cdiv(rows, 4),)](
            logits, rows, keys_prefix, keys_suffix, valid_prefix_len_ptr, attn)
    else:
        softmax_kernel_masklen[(triton.cdiv(rows, 4),)](
            logits, rows, keys, valid_prefix_len_ptr, attn)
    matmul_small[(triton.cdiv(rows, 32) * triton.cdiv(head_dim, 32),)](
        attn, V, Out, rows, keys, head_dim, 32, 32, 64)


@triton.jit
def _gelu_tanh(x):
    return x * tl.sigmoid(1.5957691216057308 * x * (1. + 0.044715 * x * x))


@triton.jit
def gelu_tanh_and_mul_kernel(GateUp, Out, H: tl.constexpr,
                             BLOCK_COL: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_COL + tl.arange(0, BLOCK_COL)
    gate = tl.load(GateUp + row * 2 * H + cols, cols < H, 0.).to(tl.float32)
    up = tl.load(GateUp + row * 2 * H + H + cols, cols < H, 0.).to(tl.float32)
    act = _gelu_tanh(gate)
    tl.store(Out + row * H + cols, (act * up).to(tl.bfloat16), cols < H)


def gelu_tanh_and_mul(gate_up, out):
    rows, width = out.shape
    block = min(1024, triton.next_power_of_2(width))
    gelu_tanh_and_mul_kernel[(rows, triton.cdiv(width, block))](
        gate_up, out, width, block, num_warps=4)


@triton.jit
def rms_norm_fast_kernel(X, Out, FEATURES: tl.constexpr, EPS: tl.constexpr,
                         BLOCK_SIZE: tl.constexpr):
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = tl.program_id(0) * FEATURES + cols
    x = tl.load(X + offsets, cols < FEATURES, 0.).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / FEATURES + EPS)
    tl.store(Out + offsets, (x * inv_rms).to(tl.bfloat16), cols < FEATURES)


def rms_norm_fast(x, out, eps=1e-6):
    rows, width = x.shape
    rms_norm_fast_kernel[(rows,)](x, out, width, eps,
                                  triton.next_power_of_2(width), num_warps=4)


@triton.jit
def fused_gated_res_adarms_norm_rowwise_kernel(
        X, Proj, PrevGate, Mod, XNormed, NextGate, FEATURES: tl.constexpr,
        EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < FEATURES
    offsets = row * FEATURES + cols
    x = tl.load(X + offsets, mask, 0.).to(tl.float32)
    proj = tl.load(Proj + offsets, mask, 0.).to(tl.float32)
    prev_gate = tl.load(PrevGate + offsets, mask, 0.).to(tl.float32)
    residual = (x + proj * prev_gate).to(tl.bfloat16)
    tl.store(X + offsets, residual, mask)
    # Match the BF16 store/load boundary between the residual and AdaRMSNorm.
    x = residual.to(tl.float32)
    rms_factor = tl.rsqrt(tl.sum(x * x, axis=0) / FEATURES + EPS)
    mod = Mod + row * 3 * FEATURES + cols
    scale = tl.load(mod, mask, 0.).to(tl.float32)
    shift = tl.load(mod + FEATURES, mask, 0.).to(tl.float32)
    gate = tl.load(mod + 2 * FEATURES, mask, 0.)
    normed = (x * rms_factor) * (1. + scale) + shift
    tl.store(XNormed + offsets, normed.to(tl.bfloat16), mask)
    tl.store(NextGate + offsets, gate.to(tl.bfloat16), mask)


def fused_gated_res_adarms_norm_rowwise(x, proj, prev_gate, adarms_mod,
                                        x_normed, next_gate, eps=1e-6):
    rows, width = x.shape
    fused_gated_res_adarms_norm_rowwise_kernel[(rows,)](
        x, proj, prev_gate, adarms_mod, x_normed, next_gate, width, eps,
        triton.next_power_of_2(width), num_warps=4)


@triton.jit
def _store_qkv_rope(vec, Rope, Q, K, V, token, head, cols,
                    HEAD_DIM: tl.constexpr, NUM_HEADS: tl.constexpr,
                    BLOCK_D: tl.constexpr):
    if head < NUM_HEADS + 1:
        rope = tl.load(Rope + token * HEAD_DIM + cols, cols < HEAD_DIM, 0.)
        x0, x1 = tl.split(vec.to(tl.float32).reshape(BLOCK_D // 2, 2))
        cos, sin = tl.split(rope.to(tl.float32).reshape(BLOCK_D // 2, 2))
        rotated = tl.interleave(x0 * cos - x1 * sin, x1 * cos + x0 * sin)
        if head < NUM_HEADS:
            dest = Q + (token * NUM_HEADS + head) * HEAD_DIM
        else:
            dest = K + token * HEAD_DIM
        tl.store(dest + cols, rotated.to(tl.bfloat16), cols < HEAD_DIM)
    else:
        tl.store(V + token * HEAD_DIM + cols, vec, cols < HEAD_DIM)


@triton.jit
def split_qkv_apply_rope_kernel(QKV, Rope, Q, K, V, HEAD_DIM: tl.constexpr,
                                NUM_HEADS: tl.constexpr,
                                BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    vec = tl.load(QKV + (token * (NUM_HEADS + 2) + head) * HEAD_DIM + cols,
                  cols < HEAD_DIM, 0.)
    _store_qkv_rope(vec, Rope, Q, K, V, token, head, cols, HEAD_DIM,
                    NUM_HEADS, BLOCK_D)


def split_qkv_apply_rope(qkv, rope_weights, Q, K, V, head_dim, num_heads):
    split_qkv_apply_rope_kernel[(qkv.shape[0], num_heads + 2)](
        qkv, rope_weights, Q, K, V, head_dim, num_heads,
        triton.next_power_of_2(head_dim), num_warps=2)


@triton.jit
def apply_prefill_mask_kernel(Noise, Delta, Prefill, Mask, InvMask,
                              SIZE: tl.constexpr, ACTION_DIM: tl.constexpr,
                              BLOCK_SIZE: tl.constexpr):
    i = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = i < SIZE
    noise = tl.load(Noise + i, valid, 0.).to(tl.float32)
    delta = tl.load(Delta + i, valid, 0.).to(tl.float32)
    prefill = tl.load(Prefill + i, valid, 0.).to(tl.float32)
    row = i // ACTION_DIM
    mask = tl.load(Mask + row, valid, 0.).to(tl.float32)
    inv_mask = tl.load(InvMask + row, valid, 0.).to(tl.float32)
    result = (noise + delta) * inv_mask + prefill * mask
    tl.store(Noise + i, result.to(tl.bfloat16), valid)


def apply_prefill_mask(noise, delta, prefill, mask, inv_mask):
    apply_prefill_mask_kernel[(triton.cdiv(noise.numel(), 256),)](
        noise, delta, prefill, mask, inv_mask, noise.numel(), noise.shape[1],
        256, num_warps=4)


@triton.jit
def _store_quantized_row(y, Out, ScaleOut, row, offsets, mask):
    # A BF16 destination is used by the final action head and by linear
    # projections whose dimensions do not meet the FP8 GEMM alignment.
    if Out.dtype.element_ty == tl.float8e4nv:
        amax = tl.max(tl.where(mask, tl.abs(y), 0.), axis=0)
        scale = tl.maximum(amax / 448., 1.e-12)
        tl.store(ScaleOut + row, scale)
        tl.store(Out + offsets, tl.clamp(y / scale, -448., 448.).to(tl.float8e4nv), mask)
    else:
        tl.store(Out + offsets, y.to(tl.bfloat16), mask)


@triton.jit
def _dequant(raw, XScale, WScale, row, cols, mask):
    y = raw.to(tl.float32)
    if WScale is not None and XScale is None:
        # NVFP4 block scales are already applied by the GEMM. Its remaining
        # tensor-wide dequantization factor is folded into the consumer.
        y = (y * tl.load(WScale)).to(tl.bfloat16).to(tl.float32)
    elif WScale is not None:
        sx = tl.load(XScale + row)
        sw = tl.load(WScale + cols, mask, 0.)
        y *= sx * sw
    return y


@triton.jit
def layer_norm_fp8_kernel(X, W, Bias, Out, ScaleOut, WIDTH: tl.constexpr,
                          EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, mask, 0.).to(tl.float32)
    mean = tl.sum(x, axis=0) / WIDTH
    centered = tl.where(mask, x - mean, 0.)
    inv_std = tl.rsqrt(tl.sum(centered * centered, axis=0) / WIDTH + EPS)
    w = tl.load(W + cols, mask, 0.).to(tl.float32)
    bias = tl.load(Bias + cols, mask, 0.).to(tl.float32)
    _store_quantized_row(centered * inv_std * w + bias, Out, ScaleOut,
                         row, offsets, mask)


def layer_norm_fp8(x, w, bias, out, scale_out, eps=1e-6):
    rows, width = out.shape
    layer_norm_fp8_kernel[(rows,)](x, w, bias, out, scale_out, width, eps,
                                   triton.next_power_of_2(width), num_warps=4)


@triton.jit
def rms_norm_fp8_kernel(X, Out, ScaleOut, WIDTH: tl.constexpr,
                        EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, cols < WIDTH, 0.).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    _store_quantized_row(y, Out, ScaleOut, row, offsets, cols < WIDTH)


def rms_norm_fp8(x, out, scale_out, eps=1e-6):
    rows, width = out.shape
    rms_norm_fp8_kernel[(rows,)](x, out, scale_out, width, eps,
                                 triton.next_power_of_2(width), num_warps=4)


@triton.jit
def _adarms_store(x, Mod, Out, ScaleOut, Gate, row, cols,
                  WIDTH: tl.constexpr, EPS: tl.constexpr):
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    style = Mod + row * 3 * WIDTH + cols
    scale = tl.load(style, mask, 0.).to(tl.float32)
    shift = tl.load(style + WIDTH, mask, 0.).to(tl.float32)
    gate = tl.load(style + 2 * WIDTH, mask, 0.)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / WIDTH + EPS)
    y = (x * inv_rms) * (1. + scale) + shift
    _store_quantized_row(y, Out, ScaleOut, row, offsets, mask)
    tl.store(Gate + offsets, gate, mask)


@triton.jit
def adarms_norm_fp8_rowwise_kernel(X, Mod, Out, ScaleOut, Gate,
                                   WIDTH: tl.constexpr, EPS: tl.constexpr,
                                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + row * WIDTH + cols, cols < WIDTH, 0.).to(tl.float32)
    _adarms_store(x, Mod, Out, ScaleOut, Gate, row, cols, WIDTH, EPS)


def adarms_norm_fp8_rowwise(x, mod, out, scale_out, gate, eps=1e-6):
    rows, width = x.shape
    adarms_norm_fp8_rowwise_kernel[(rows,)](
        x, mod, out, scale_out, gate, width, eps, triton.next_power_of_2(width),
        num_warps=4)


@triton.jit
def fused_dequant_gated_res_adarms_norm_fp8_rowwise_kernel(
        X, Raw, XScale, WScale, PrevGate, Mod, Out, ScaleOut, NextGate,
        WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, mask, 0.).to(tl.float32)
    raw = tl.load(Raw + offsets, mask, 0.)
    proj = _dequant(raw, XScale, WScale, row, cols, mask)
    prev_gate = tl.load(PrevGate + offsets, mask, 0.).to(tl.float32)
    residual = (x + proj * prev_gate).to(tl.bfloat16)
    tl.store(X + offsets, residual, mask)
    _adarms_store(residual.to(tl.float32), Mod, Out, ScaleOut, NextGate,
                  row, cols, WIDTH, EPS)


def fused_dequant_gated_res_adarms_norm_fp8_rowwise(
        x, raw, x_scale, w_scale, prev_gate, mod, out, scale_out, next_gate,
        eps=1e-6):
    rows, width = x.shape
    fused_dequant_gated_res_adarms_norm_fp8_rowwise_kernel[(rows,)](
        x, raw, x_scale, w_scale, prev_gate, mod, out, scale_out, next_gate,
        width, eps, triton.next_power_of_2(width), num_warps=4)


@triton.jit
def quantize_rows_fp8_kernel(X, Out, ScaleOut, WIDTH: tl.constexpr,
                             BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, cols < WIDTH, 0.).to(tl.float32)
    _store_quantized_row(x, Out, ScaleOut, row, offsets, cols < WIDTH)


def quantize_rows_fp8(x, out, scale_out):
    rows, width = out.shape
    quantize_rows_fp8_kernel[(rows,)](
        x, out, scale_out, width, triton.next_power_of_2(width), num_warps=4)


@triton.jit
def _dequant_bias(Raw, XScale, WScale, Bias, row, cols, WIDTH: tl.constexpr):
    mask = cols < WIDTH
    raw = tl.load(Raw + row * WIDTH + cols, mask, 0.)
    y = _dequant(raw, XScale, WScale, row, cols, mask)
    return y + tl.load(Bias + cols, mask, 0.).to(tl.float32)


@triton.jit
def vit_dequant_bias_kernel(Raw, XScale, WScale, Bias, Out,
                            WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    y = _dequant_bias(Raw, XScale, WScale, Bias, row, cols, WIDTH)
    tl.store(Out + row * WIDTH + cols, y.to(tl.bfloat16), cols < WIDTH)


def vit_dequant_bias(raw, x_scale, w_scale, bias, out):
    rows, width = raw.shape
    vit_dequant_bias_kernel[(rows, triton.cdiv(width, 256))](
        raw, x_scale, w_scale, bias, out, width, 256, num_warps=4)


@triton.jit
def vit_dequant_bias_res_kernel(Raw, XScale, WScale, Bias, X,
                                WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, cols < WIDTH, 0.).to(tl.float32)
    raw = tl.load(Raw + offsets, cols < WIDTH, 0.)
    proj = _dequant(raw, XScale, WScale, row, cols, cols < WIDTH)
    bias = tl.load(Bias + cols, cols < WIDTH, 0.).to(tl.float32)
    tl.store(X + offsets, (x + proj + bias).to(tl.bfloat16), cols < WIDTH)


def vit_dequant_bias_res(raw, x_scale, w_scale, bias, x):
    rows, width = raw.shape
    vit_dequant_bias_res_kernel[(rows, triton.cdiv(width, 256))](
        raw, x_scale, w_scale, bias, x, width, 256, num_warps=4)


@triton.jit
def vit_dequant_bias_gelu_fp8_kernel(Raw, XScale, WScale, Bias, Out, ScaleOut,
                                     WIDTH: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    y = _dequant_bias(Raw, XScale, WScale, Bias, row, cols, WIDTH)
    _store_quantized_row(_gelu_tanh(y), Out, ScaleOut, row,
                         row * WIDTH + cols, cols < WIDTH)


def vit_dequant_bias_gelu_fp8(raw, x_scale, w_scale, bias, out, scale_out):
    rows, width = raw.shape
    vit_dequant_bias_gelu_fp8_kernel[(rows,)](
        raw, x_scale, w_scale, bias, out, scale_out, width,
        triton.next_power_of_2(width), num_warps=8)


@triton.jit
def dequant_split_qkv_apply_rope_kernel(QKV, XScale, WScale, Rope, Q, K, V,
                                        HEAD_DIM: tl.constexpr, NUM_HEADS: tl.constexpr,
                                        BLOCK_D: tl.constexpr):
    token = tl.program_id(0)
    head = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    channels = head * HEAD_DIM + cols
    raw = tl.load(QKV + token * (NUM_HEADS + 2) * HEAD_DIM + channels,
                  cols < HEAD_DIM, 0.)
    vec = _dequant(raw, XScale, WScale, token, channels, cols < HEAD_DIM)
    _store_qkv_rope(vec, Rope, Q, K, V, token, head, cols, HEAD_DIM,
                    NUM_HEADS, BLOCK_D)


def dequant_split_qkv_apply_rope(raw, x_scale, w_scale, rope, q, k, v,
                                head_dim, num_heads):
    dequant_split_qkv_apply_rope_kernel[(raw.shape[0], num_heads + 2)](
        raw, x_scale, w_scale, rope, q, k, v, head_dim, num_heads,
        triton.next_power_of_2(head_dim), num_warps=2)


@triton.jit
def dequant_res_add_kernel(Raw, XScale, WScale, X, WIDTH: tl.constexpr,
                           BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = row * WIDTH + cols
    raw = tl.load(Raw + offsets, cols < WIDTH, 0.)
    delta = _dequant(raw, XScale, WScale, row, cols, cols < WIDTH)
    x = tl.load(X + offsets, cols < WIDTH, 0.).to(tl.float32)
    tl.store(X + offsets, (x + delta).to(tl.bfloat16), cols < WIDTH)


def dequant_res_add(raw, x_scale, w_scale, x):
    rows, width = raw.shape
    dequant_res_add_kernel[(rows, triton.cdiv(width, 256))](
        raw, x_scale, w_scale, x, width, 256, num_warps=4)


@triton.jit
def _dequant_gelu_mul_tile(Raw, XScale, WScale, row, cols, H: tl.constexpr):
    offsets = row * 2 * H + cols
    mask = cols < H
    gate = _dequant(tl.load(Raw + offsets, mask, 0.), XScale, WScale, row, cols, mask)
    up = _dequant(tl.load(Raw + offsets + H, mask, 0.), XScale, WScale, row,
                  cols + H, mask)
    return _gelu_tanh(gate) * up


@triton.jit
def dequant_gelu_tanh_and_mul_fp8_kernel(Raw, XScale, WScale, Out, ScaleOut,
                                         H: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    if H <= BLOCK_SIZE:
        y = _dequant_gelu_mul_tile(Raw, XScale, WScale, row, cols, H)
        _store_quantized_row(y, Out, ScaleOut, row, row * H + cols, cols < H)
    else:
        # The 16K encoder MLP revisits 2K-channel fragments. Only the running
        # maxima survive the first loop, independent of the intermediate width.
        if Out.dtype.element_ty == tl.float8e4nv:
            maxima = tl.full((BLOCK_SIZE,), 0., tl.float32)
            for start in range(0, H, BLOCK_SIZE):
                y = _dequant_gelu_mul_tile(Raw, XScale, WScale, row, cols + start, H)
                maxima = tl.maximum(maxima, tl.abs(y))
            scale = tl.maximum(tl.max(maxima, axis=0) / 448., 1.e-12)
            tl.store(ScaleOut + row, scale)
        for start in range(0, H, BLOCK_SIZE):
            idx = start + cols
            y = _dequant_gelu_mul_tile(Raw, XScale, WScale, row, idx, H)
            if Out.dtype.element_ty == tl.float8e4nv:
                y = tl.clamp(y / scale, -448., 448.)
            tl.store(Out + row * H + idx, y.to(Out.dtype.element_ty), idx < H)


def dequant_gelu_tanh_and_mul_fp8(raw, x_scale, w_scale, out, scale_out):
    rows, width = out.shape
    block = triton.next_power_of_2(width) if width <= 4096 else 2048
    dequant_gelu_tanh_and_mul_fp8_kernel[(rows,)](
        raw, x_scale, w_scale, out, scale_out, width, block, num_warps=8)


@triton.jit
def _swizzled_scale_index(row, col, GROUPS: tl.constexpr):
    return ((row // 128 * GROUPS + col // 4) * 512 + row % 32 * 16
            + row % 128 // 32 * 4 + col % 4)


@triton.jit
def mxfp8_quantize_swizzled_kernel(
        X, Out, Scales, Weight, Bias, ResidualDelta, PrevGate, Mod, Gate,
        XScale, WScale, ROWS: tl.constexpr, K: tl.constexpr, KP: tl.constexpr,
        OP: tl.constexpr, TILE: tl.constexpr):
    GROUP: tl.constexpr = 32
    row = tl.program_id(0)
    start = tl.program_id(1) * TILE
    cols = start + tl.arange(0, TILE)
    blk = start // GROUP + tl.arange(0, TILE // GROUP)
    groups: tl.constexpr = (KP + GROUP * 4 - 1) // (GROUP * 4)
    dest = _swizzled_scale_index(row, blk, groups)
    if row >= ROWS:
        tl.store(Scales + dest, 0, blk < groups * 4)
        return

    mask = cols < K
    stride: tl.constexpr = 2 * K if OP == 'geglu' else K
    offsets = row * stride + cols
    x = tl.load(X + offsets, mask, 0.).to(tl.float32)
    if ResidualDelta is not None:
        raw = tl.load(ResidualDelta + offsets, mask, 0.)
        delta = _dequant(raw, XScale, WScale, row, cols, mask)
        if PrevGate is not None:
            delta *= tl.load(PrevGate + offsets, mask, 0.).to(tl.float32)
        x = (x + delta).to(tl.bfloat16).to(tl.float32)
        tl.store(X + offsets, x, mask)

    if OP == 'layer':
        x = tl.where(mask, x - tl.sum(x, 0) / K, 0.)
    if OP == 'rms' or OP == 'layer' or OP == 'ada':
        x *= tl.rsqrt(tl.sum(x * x, 0) / K + 1.e-6)
        if Weight is not None:
            x *= tl.load(Weight + cols, mask, 0.).to(tl.float32)
        if Bias is not None:
            x += tl.load(Bias + cols, mask, 0.).to(tl.float32)
        if OP == 'ada':
            style = Mod + row * 3 * K + cols
            x = x * (1. + tl.load(style, mask, 0.).to(tl.float32)) + tl.load(style + K, mask, 0.)
            tl.store(Gate + offsets, tl.load(style + 2 * K, mask, 0.), mask)
    elif OP == 'geglu':
        gate = _dequant(x, XScale, WScale, row, cols, mask)
        up = _dequant(tl.load(X + offsets + K, mask, 0.), XScale, WScale, row, cols + K, mask)
        x = _gelu_tanh(gate) * up
    elif OP == 'bias_gelu':
        x = _gelu_tanh(_dequant(x, XScale, WScale, row, cols, mask)
                       + tl.load(Bias + cols, mask, 0.).to(tl.float32))
    # Preserve the existing BF16 activation boundary before block quantization.
    x = tl.where(mask, x, 0.).to(tl.bfloat16).to(tl.float32)
    values = x.reshape(TILE // GROUP, GROUP)
    peak = tl.max(tl.abs(values), 1)
    bits = tl.div_rn(tl.maximum(peak, 1.e-30), 448.).to(tl.int32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7fffff) != 0).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    quant = tl.clamp(values / scale[:, None], -448., 448.).to(tl.float8e4nv)
    tl.store(Out + row * KP + cols, quant.reshape(TILE).to(tl.uint8, bitcast=True), cols < KP)
    code = exponent.to(tl.uint8)
    tl.store(Scales + dest, tl.where(blk < tl.cdiv(KP, GROUP), code, 0), blk < groups * 4)


@gluon.jit
def _block_dequant(value, XScale, WScale, row, cols, mask):
    if WScale is not None:
        if XScale is None:
            value = (value.to(gl.float32) * gl.load(WScale)).to(gl.bfloat16)
        else:
            value = value.to(gl.float32) * (gl.load(XScale + row) * gl.load(WScale + cols, mask, cols * 0))
    return value.to(gl.float32)


@gluon.jit
def _block_gelu(x):
    return x * (1. / (1. + gl.exp(-1.5957691216057308 * x * (1. + 0.044715 * x * x))))


@gluon.jit
def _nv_scale_index(row, col, GROUPS: gl.constexpr):
    return ((row // 128 * GROUPS + col // 4) * 512 + row % 32 * 16
            + row % 128 // 32 * 4 + col % 4)


@gluon.jit
def _hadamard_butterfly(x, cols, TILE: gl.constexpr, ROT: gl.constexpr):
    # Consecutive pairs stay in each lane. All remaining stages exchange
    # registers inside a single warp, including the 64/128-element transforms.
    if ROT == 128:
        y = gl.inline_asm_elementwise(
            "{ .reg .f32 a,b,c,d; add.rn.f32 a,$4,$5; sub.rn.f32 b,$4,$5; "
            "add.rn.f32 c,$6,$7; sub.rn.f32 d,$6,$7; add.rn.f32 $0,a,c; "
            "add.rn.f32 $1,b,d; sub.rn.f32 $2,a,c; sub.rn.f32 $3,b,d; }",
            constraints="=f,=f,=f,=f,f,f,f,f", args=[x], dtype=gl.float32, is_pure=True, pack=4)
    else:
        pair = x.reshape(TILE // 2, 2)
        a, b = gl.split(pair)
        y = gl.convert_layout(gl.join(a + b, a - b).reshape(TILE), x.type.layout)
    first: gl.constexpr = 2 if ROT == 128 else 1
    levels: gl.constexpr = 4 if ROT == 16 else 5 if ROT == 32 else 6 if ROT == 64 else 7
    for stage in tl.static_range(first, levels):
        peer = gl.inline_asm_elementwise(
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;", constraints="=f,f,r",
            args=[y, 1 << (stage - first)], dtype=gl.float32, is_pure=True, pack=1)
        y = gl.where((cols & (1 << stage)) == 0, y + peer, peer - y)
    return y * (1.0 / (ROT ** .5))


@gluon.jit
def _e2m1_nibble(x):
    v = gl.abs(x)
    code = ((v > .25).to(gl.uint32) + (v >= .75).to(gl.uint32)
            + (v > 1.25).to(gl.uint32) + (v >= 1.75).to(gl.uint32)
            + (v > 2.5).to(gl.uint32) + (v >= 3.5).to(gl.uint32) + (v > 5.).to(gl.uint32))
    return code | ((x.to(gl.uint32, bitcast=True) >> 28) & 8)


@gluon.jit
def _activation_mse_scale(values, peak, GX: gl.constexpr):
    base = gl.minimum(peak * (1. / (6. * GX)), 448.)
    best = base.to(gl.float8e4nv)
    error = gl.full(peak.shape, float('inf'), gl.float32, peak.type.layout)
    for factor in tl.static_range(6):
        candidate = gl.minimum(base * (.80 + .05 * factor), 448.).to(gl.float8e4nv)
        step = candidate.to(gl.float32) * GX
        v = gl.abs(values) / gl.where(step > 0., step, 1.)[:, None]
        spacing = gl.where(v < 2., .5, gl.where(v < 4., 1., 2.))
        rounded = gl.inline_asm_elementwise("cvt.rni.f32.f32 $0, $1;", constraints="=f,f",
                                            args=[v / spacing], dtype=gl.float32, is_pure=True, pack=1)
        delta = gl.abs(values) - gl.minimum(rounded * spacing, 6.) * step[:, None]
        loss = gl.sum(delta * delta, 1)
        take = (step > 0.) & (loss < error)
        best = gl.where(take, candidate.to(gl.uint8, bitcast=True),
                        best.to(gl.uint8, bitcast=True)).to(gl.float8e4nv, bitcast=True)
        error = gl.where(take, loss, error)
    return best


@gluon.jit
def nvfp4_quantize_swizzled_kernel(
        X, Out, Scales, Weight, Bias, ResidualDelta, PrevGate, Mod, Gate,
        XScale, WScale, ROWS: gl.constexpr, K: gl.constexpr, KP: gl.constexpr,
        OP: gl.constexpr, ROT: gl.constexpr,
        GX: gl.constexpr, NATIVE: gl.constexpr, TILE: gl.constexpr, WARPS: gl.constexpr,
        ACT_MSE: gl.constexpr):
    GROUP: gl.constexpr = 16
    row = gl.program_id(0)
    start = gl.program_id(1) * TILE
    layout: gl.constexpr = BlockedLayout([4 if ROT == 128 else 2], [32], [WARPS], [0])
    cols = start + gl.arange(0, TILE, layout=layout)
    groups: gl.constexpr = (KP + GROUP * 4 - 1) // (GROUP * 4)
    if row >= ROWS:
        blk = start // GROUP + gl.arange(0, TILE // GROUP, layout=layout)
        dest = _nv_scale_index(row, blk, groups)
        gl.store(Scales + dest, gl.full((TILE // GROUP,), 0, gl.uint8, layout), blk < groups * 4)
        return

    mask = cols < K
    stride: gl.constexpr = 2 * K if OP == 'geglu' else K
    offsets = row * stride + cols
    x = gl.load(X + offsets, mask, cols * 0).to(gl.float32)
    if ResidualDelta is not None:
        raw = gl.load(ResidualDelta + offsets, mask, cols * 0)
        delta = _block_dequant(raw, XScale, WScale, row, cols, mask)
        if PrevGate is not None:
            delta *= gl.load(PrevGate + offsets, mask, cols * 0).to(gl.float32)
        x = (x + delta).to(gl.bfloat16).to(gl.float32)
        gl.store(X + offsets, x, mask)

    if OP == 'layer':
        x = gl.where(mask, x - gl.sum(x, 0) / K, 0.)
    if OP == 'rms' or OP == 'layer' or OP == 'ada':
        x *= gl.rsqrt(gl.sum(x * x, 0) / K + 1.e-6)
        if Weight is not None:
            x *= gl.load(Weight + cols, mask, cols * 0).to(gl.float32)
        if Bias is not None:
            x += gl.load(Bias + cols, mask, cols * 0).to(gl.float32)
        if OP == 'ada':
            style = Mod + row * 3 * K + cols
            x = x * (1. + gl.load(style, mask, cols * 0).to(gl.float32)) + gl.load(style + K, mask, cols * 0)
            gl.store(Gate + offsets, gl.load(style + 2 * K, mask, cols * 0), mask)
    elif OP == 'geglu':
        gate = _block_dequant(x, XScale, WScale, row, cols, mask)
        up = _block_dequant(gl.load(X + offsets + K, mask, cols * 0), XScale, WScale, row, cols + K, mask)
        x = _block_gelu(gate) * up
    elif OP == 'bias_gelu':
        x = _block_gelu(_block_dequant(x, XScale, WScale, row, cols, mask)
                       + gl.load(Bias + cols, mask, cols * 0).to(gl.float32))
    # Preserve the existing BF16 activation boundary before block quantization.
    x = gl.where(mask, x, 0.).to(gl.bfloat16).to(gl.float32)
    if ROT:
        x = _hadamard_butterfly(x, cols, TILE, ROT)
    values = x.reshape(TILE // GROUP, GROUP)
    peak = gl.max(gl.abs(values), 1)
    if ACT_MSE:
        scale8 = _activation_mse_scale(values, peak, GX)
    else:
        scale8 = gl.minimum(peak * (1. / (6. * GX)), 448.).to(gl.float8e4nv)
    scale = scale8.to(gl.float32) * GX
    normalized = gl.div_rn(values, gl.where(scale > 0., scale, 1.)[:, None])
    if NATIVE:
        even, odd = gl.split(normalized.reshape(TILE // 2, 2))
        packed = gl.inline_asm_elementwise(
            "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b16 $0, {p, 0}; }",
            constraints="=h,f,f", args=[even, odd], dtype=gl.uint16, is_pure=True, pack=1).to(gl.uint8)
    else:
        nibbles = _e2m1_nibble(normalized).to(gl.uint16)
        low, high = gl.split(nibbles.reshape(TILE // 2, 2))
        packed = (low | (high << 4)).to(gl.uint8)
    byte = start // 2 + gl.arange(0, TILE // 2, layout=packed.type.layout)
    gl.store(Out + row * (KP // 2) + byte, packed, byte < KP // 2)
    code = scale8.to(gl.uint8, bitcast=True)
    blk = start // GROUP + gl.arange(0, TILE // GROUP, layout=code.type.layout)
    dest = _nv_scale_index(row, blk, groups)
    gl.store(Scales + dest, gl.where(blk < (KP + GROUP - 1) // GROUP, code, 0), blk < groups * 4)


def _block_quantize_cpu(x, out, scales, op, rotation, gx, weight, bias, residual,
                        prev_gate, modulation, gate, x_scale, w_scale, activation_mse):
    from .pi05_block_weights import _c1_blocks, pack_mxfp8, rotate_weight, swizzle_scales

    def compensate(raw):
        if w_scale is None:
            return raw.float()
        if x_scale is None:
            return (raw.float() * w_scale).bfloat16().float()
        return raw.float() * (x_scale[:, None] * w_scale)

    value = x.float()
    if residual is not None:
        delta = compensate(residual)
        x.copy_(value + (delta * prev_gate if prev_gate is not None else delta))
        value = x.float()
    if op in ('rms', 'layer', 'ada'):
        if op == 'layer':
            value = value - value.mean(-1, keepdim=True)
        value = value * (value.square().mean(-1, keepdim=True) + 1.e-6).rsqrt()
        if weight is not None:
            value *= weight
        if bias is not None:
            value += bias
        if modulation is not None:
            gain, shift, gate_value = modulation.float().chunk(3, -1)
            value = value * (1. + gain) + shift
            gate.copy_(gate_value)
    elif op == 'geglu':
        a, b = compensate(x).chunk(2, -1)
        value = torch.nn.functional.gelu(a, approximate='tanh') * b
    elif op == 'bias_gelu':
        value = torch.nn.functional.gelu(compensate(x) + bias, approximate='tanh')
    value = value.bfloat16()
    if out.dtype == torch.float8_e4m3fn:
        packed, s = pack_mxfp8(value)
    else:
        rotated = (rotate_weight(value, rotation) if rotation else
                   torch.nn.functional.pad(value.float(), (0, (-value.shape[1]) % 32)))
        v = rotated.view(len(x), -1, 16)
        if activation_mse:
            q, s = _c1_blocks(v.reshape(-1, 16), torch.tensor(gx))
            out.view(torch.uint8).copy_(q.reshape(len(x), -1))
            scales.view(torch.uint8).copy_(swizzle_scales(s.reshape(len(x), -1)))
            return
        s = (v.abs().amax(-1) / (6 * gx)).clamp_max(448.).to(torch.float8_e4m3fn)
        decoded = s.float() * gx
        z = v / torch.where(decoded > 0, decoded, 1.)[..., None]
        mag = z.abs()
        code = ((mag > .25).byte() + (mag >= .75).byte() + (mag > 1.25).byte()
                + (mag >= 1.75).byte() + (mag > 2.5).byte() + (mag >= 3.5).byte()
                + (mag > 5.).byte()) | (torch.signbit(z).byte() << 3)
        packed = (code[..., ::2] | (code[..., 1::2] << 4)).flatten(1)
        s = swizzle_scales(s)
    out.view(torch.uint8).copy_(packed.view(torch.uint8))
    scales.view(torch.uint8).copy_(s.view(torch.uint8))


def block_quantize_swizzled(x, out, scales, *, op='plain', rotation=0, gx=1.,
                            weight=None, bias=None, residual=None, prev_gate=None,
                            modulation=None, gate=None, x_scale=None, w_scale=None, activation_mse=False):
    """Produce both cuBLAS operands in a single pass, including every padding byte."""
    if activation_mse and op != 'geglu':
        raise ValueError('Activation MSE packing requires a tiled GeGLU input')
    if not x.is_cuda:
        return _block_quantize_cpu(x, out, scales, op, rotation, gx, weight, bias,
                                   residual, prev_gate, modulation, gate, x_scale, w_scale, activation_mse)
    group = 16 if out.dtype == torch.float4_e2m1fn_x2 else 32
    rows, k = x.shape
    if op == 'geglu':
        k //= 2
    kp = out.shape[1] * (2 if group == 16 else 1)
    tile = max(group * 4, triton.next_power_of_2(kp))
    if op not in ('rms', 'layer', 'ada'):
        tile = min(tile, 512)
    grid = (triton.cdiv(rows, 128) * 128, triton.cdiv(kp, tile))
    arguments = (x, out.view(torch.uint8), scales.view(torch.uint8), weight, bias, residual,
                 prev_gate, modulation, gate, x_scale, w_scale, rows, k, kp, op)
    if group == 32:
        return mxfp8_quantize_swizzled_kernel[grid](*arguments, tile, num_warps=4)
    # Each norm row reduces inside one warp. Other tiles distribute independent
    # Hadamard blocks across four warps, with no shared-memory exchange.
    warps = 1 if tile <= 64 or op in ('rms', 'layer', 'ada') else 4
    return nvfp4_quantize_swizzled_kernel[grid](
        *arguments, rotation, gx, torch.cuda.get_device_capability(x.device) == (12, 0),
        tile, warps, activation_mse, num_warps=warps)


def quantize_mxfp8_swizzled(x, out, scales):
    return block_quantize_swizzled(x, out, scales)


def rms_norm_mxfp8_swizzled(x, inv_smooth, out, scales):
    return block_quantize_swizzled(x, out, scales, op='rms', weight=inv_smooth)


def fused_res_add_rms_norm_mxfp8_swizzled(x, proj, inv_smooth, out, scales):
    return block_quantize_swizzled(x, out, scales, op='rms', weight=inv_smooth, residual=proj)


def gelu_mul_mxfp8_swizzled(gate_up, out, scales):
    return block_quantize_swizzled(gate_up, out, scales, op='geglu')


def layer_norm_mxfp8_swizzled(x, weight, bias, out, scales):
    return block_quantize_swizzled(x, out, scales, op='layer', weight=weight, bias=bias)


def vit_bias_gelu_mxfp8_swizzled(x, bias, out, scales):
    return block_quantize_swizzled(x, out, scales, op='bias_gelu', bias=bias)


def quantize_nvfp4_swizzled(x, out, scales, rotation=64, gx=1/16):
    return block_quantize_swizzled(x, out, scales, rotation=rotation, gx=gx)


def rms_norm_nvfp4_swizzled(x, inv_smooth, out, scales, rotation=64, gx=1/16):
    return block_quantize_swizzled(x, out, scales, op='rms', weight=inv_smooth,
                                   rotation=rotation, gx=gx)


def gelu_mul_nvfp4_swizzled(gate_up, out, scales, rotation=64, gx=1/16, alpha=None):
    return block_quantize_swizzled(gate_up, out, scales, op='geglu', rotation=rotation,
                                   gx=gx, w_scale=alpha)


def layer_norm_nvfp4_swizzled(x, weight, bias, out, scales, rotation=64, gx=1/16):
    return block_quantize_swizzled(x, out, scales, op='layer', weight=weight, bias=bias,
                                   rotation=rotation, gx=gx)
