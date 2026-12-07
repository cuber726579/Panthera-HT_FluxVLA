"""Offline block-scale weight preparation for the Blackwell PI0.5 kernels."""
import math
from functools import lru_cache

import torch
import torch.nn.functional as F


# Calibrated on the Panthera 15k checkpoint. Each tuple follows execution order
# through the 17 active encoder FFNs. Both sides of each rotation use the same
# Sylvester basis, and the sign choices are folded into the offline weights.
PANTHERA_FFN_ROTATION = {
    'encoder_ffn_gate_up': (32, 32, 64, 32, 32, 32, 16, 16, 16, 16, 16, 32, 32, 16, 64, 64, 16),
    'encoder_ffn_down': (128, 128, 64, 128, 128, 128, 128, 128, 128, 16, 128, 32, 16, 128, 16, 128, 16),
}
PANTHERA_FFN_SIGNS = (43, 0, 31, 31, 17, 31, 17, 0, 31, 7, 43, 7, 31, 0, 31, 7, 0)
# Move powers of two from the E4M3 block scale into the existing GEMM epilogue.
PANTHERA_WEIGHT_SCALE_GAINS = {
    'encoder_ffn_down': (2, 1, 4, 4, 4, 4, 4, 1, 4, 4, 4, 8, 8, 2, 4, 2, 4),
}
PANTHERA_ACTIVATION_SCALES = {
    'encoder_ffn_down': (1/8, 1/32, 1/256, 1/128, 1/256, 1/128, 1/128, 1/8, 1/64,
                         1/64, 1/64, 1/32, 1/16, 1/8, 1/4, 1/4, 1.),
    'vision_ffn_down': (1/256, 1/512, 1/512, 1/512, 1/512, 1/512, 1/256, 1/512, 1/256,
                        1/256, 1/256, 1/512, 1/256, 1/256, 1/256, 1/128, 1/128, 1/64,
                        1/128, 1/128, 1/256, 1/64, 1/64, 1/64, 1/64, 1/64, 1/64),
}


def round_up(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def swizzle_scales(scales):
    """Pack logical [row, K-block] bytes into cuBLASLt 128 × 4 tiles."""
    rows, cols = scales.shape
    r, c = round_up(rows, 128), round_up(cols, 4)
    padded = F.pad(scales.view(torch.uint8), (0, c - cols, 0, r - rows))
    return (padded.reshape(r // 128, 4, 32, c // 4, 4)
            .permute(0, 3, 2, 1, 4).contiguous().flatten().view(scales.dtype))


@lru_cache(maxsize=4)
def _hadamard(size):
    if size not in (16, 32, 64, 128):
        raise ValueError(f'Unsupported Hadamard block size {size}')
    h = torch.ones(1, 1, dtype=torch.float32, device='cpu')
    while len(h) < size:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return h


def rotate_weight(nk, size):
    """Rotate the input channels of [N,K], padding before rotation."""
    width = round_up(nk.shape[1], max(32, size))
    w = F.pad(nk.float(), (0, width - nk.shape[1]))
    return (w.reshape(-1, size) @ _hadamard(size)).mul_(1 / math.sqrt(size)).view_as(w)


def _power_of_two(x):
    return torch.exp2(torch.log2(x).round().clamp_(-2, 2))


def equilibrate(matrices, side):
    """Return folded [N,K] matrices and reciprocal norm-input factors for one layer."""
    matrices = matrices.copy()
    inverse = {}
    if side != 'decoder':
        for key in ('attn_qkv', 'ffn_gate_up', 'ffn_up'):
            if key in matrices:
                weight = matrices[key]
                peak = weight.abs().amax(0).float().clamp_min_(1.e-15)
                factor = _power_of_two((peak.median() / peak).sqrt())
                matrices[key] = (weight * factor).to(weight.dtype)
                inverse[key] = factor.reciprocal()
    if 'ffn_gate_up' in matrices:
        gate, up = matrices['ffn_gate_up'].chunk(2)
        down = matrices['ffn_down']
        up_peak = up.abs().amax(1).float().clamp_min_(1.e-15)
        down_peak = down.abs().amax(0).float().clamp_min_(1.e-15)
        factor = _power_of_two((up_peak / down_peak).sqrt())
        matrices['ffn_gate_up'] = torch.cat((gate, (up / factor[:, None]).to(up.dtype)))
        matrices['ffn_down'] = (down * factor).to(down.dtype)
    return matrices, inverse


def pack_mxfp8(nk):
    n, k = nk.shape
    q = torch.empty(n, k, dtype=torch.float8_e4m3fn)
    s = torch.empty(n, round_up(k, 32) // 32, dtype=torch.uint8)
    for start in range(0, n, 256):
        src = nk[start:start + 256].contiguous().float()
        blocks = F.pad(src, (0, (-k) % 32)).view(len(src), -1, 32)
        bits = (blocks.abs().amax(-1).clamp_min_(1.e-30) / 448.).view(torch.int32)
        exponent = (bits >> 23) + ((bits & 0x7fffff) != 0)
        scale = (exponent << 23).view(torch.float32)
        q[start:start + len(src)].copy_((blocks / scale[..., None]).flatten(1)[:, :k])
        s[start:start + len(src)].copy_(exponent)
    return q, swizzle_scales(s.view(torch.float8_e8m0fnu))


def _e2m1_magnitudes(x):
    step = torch.where(x < 2., .5, torch.where(x < 4., 1., 2.))
    return ((x / step).round() * step).clamp_max(6.)


def _c1_blocks(blocks, global_scale):
    """C1 minimizes reconstructed squared error after E4M3 scale rounding."""
    magnitude = blocks.abs()
    base = magnitude.amax(-1, keepdim=True) / (6. * global_scale)
    best = base.to(torch.float8_e4m3fn).float()
    best_error = torch.full_like(base, float('inf'))
    for factor in (.80, .85, .90, .95, 1., 1.05):
        scale = (base * factor).clamp_max(448.).to(torch.float8_e4m3fn).float()
        decoded = scale * global_scale
        normalized = magnitude / torch.where(decoded > 0., decoded, 1.)
        error = (magnitude - _e2m1_magnitudes(normalized) * decoded).square().sum(-1, keepdim=True)
        take = (decoded > 0.) & (error < best_error)
        best = torch.where(take, scale, best)
        best_error = torch.where(take, error, best_error)
    decoded = best * global_scale
    v = magnitude / torch.where(decoded > 0., decoded, 1.)
    code = ((v > .25).byte() + (v >= .75).byte() + (v > 1.25).byte() + (v >= 1.75).byte()
            + (v > 2.5).byte() + (v >= 3.5).byte() + (v > 5.).byte())
    code |= torch.signbit(blocks).byte() << 3
    return code[:, ::2] | (code[:, 1::2] << 4), best.to(torch.float8_e4m3fn).view(torch.uint8)


@lru_cache(maxsize=1)
def _compiled_c1():
    # Fuse the six candidates on CPU. Only two output arrays leave the compiled loop.
    return torch.compile(_c1_blocks, fullgraph=True, dynamic=True)


def pack_nvfp4(nk, rotation, power_of_two_global=False):
    w = rotate_weight(nk, rotation)
    low, high = torch.aminmax(w)
    gw = torch.maximum(-low, high) / 48.
    gw = torch.where(gw > 0., gw, 1.)
    if power_of_two_global:
        # Power-of-two compensation commutes with rounding to BF16.
        gw = torch.exp2(gw.log2().round())
    blocks = w.reshape(-1, 16)
    q = torch.empty(len(blocks), 8, dtype=torch.uint8)
    s = torch.empty(len(blocks), 1, dtype=torch.uint8)
    pack = _compiled_c1() if len(blocks) >= 65536 else _c1_blocks
    for start in range(0, len(blocks), 65536):
        tile = blocks[start:start + 65536]
        quant, scale = pack(tile, gw)
        q[start:start + len(tile)].copy_(quant)
        s[start:start + len(tile)].copy_(scale)
    return (q.view(len(w), -1).view(torch.float4_e2m1fn_x2),
            swizzle_scales(s.view(len(w), -1).view(torch.float8_e4m3fn)), gw)


def projection_formats(side, backend, scope, mx_vision):
    up = 'ffn_up' if side == 'vision' else 'ffn_gate_up'
    formats = {}
    for linear in ('attn_qkv', 'attn_o', up, 'ffn_down'):
        if backend == 'mxfp8':
            fmt = 'mx' if side == 'encoder' or (side == 'vision' and mx_vision) else 'outer'
        elif side == 'decoder':
            nv = scope == 'full' or (scope == 'prefill_decoder_gate' and linear == up)
            fmt = 'nv' if nv else 'outer'
        elif side == 'vision':
            nv = scope in ('prefill', 'prefill_decoder_gate', 'full') or (
                scope == 'enc_all_vit_ffn' and linear.startswith('ffn'))
            fmt = 'nv' if nv else 'mx'
        else:
            fmt = 'mx' if scope == 'enc_ffn' and linear.startswith('attn') else 'nv'
        formats[linear] = fmt
    return formats


def pack_block_stack(side, layers, read_layer, formats, rotation, smooth, activation_scales=None,
                     ffn_sign_seeds=None, power_of_two_global=False, weight_scale_gains=None):
    """Pack only active projections. read_layer returns one layer in [N,K] order."""
    result = {}
    for i in range(layers):
        original = read_layer(i)
        fold = {key for key, fmt in formats.items()
                if (fmt == 'mx' and side == 'encoder') or (fmt == 'nv' and smooth)}
        if 'ffn_gate_up' in fold:
            fold.add('ffn_down')  # The linear up/down pair must use the same channel factors.
        transformed, inverse = equilibrate(original, side) if fold else (original, {})
        if (side == 'encoder' and formats.get('ffn_gate_up') == 'nv' and ffn_sign_seeds
                and 'ffn_gate_up' in transformed and ffn_sign_seeds[i]):
            # The inverse input signs fold into the existing RMSNorm multiplier.
            # Hidden signs fold into the linear up branch and the matching down
            # columns. Both transformations are exact before the Sylvester rotation.
            rng = torch.Generator(device='cpu').manual_seed(ffn_sign_seeds[i] + 65537 * i)
            gate, up = transformed['ffn_gate_up'].chunk(2)
            in_sign = torch.randint(2, (gate.shape[1],), generator=rng, dtype=torch.int8) * 2 - 1
            hidden_sign = torch.randint(2, (up.shape[0],), generator=rng, dtype=torch.int8) * 2 - 1
            transformed['ffn_gate_up'] = torch.cat((gate * in_sign, up * in_sign * hidden_sign[:, None]))
            transformed['ffn_down'] = transformed['ffn_down'] * hidden_sign
            inverse['ffn_gate_up'] = inverse['ffn_gate_up'] * in_sign
        for key, pristine in original.items():
            name = side + '_' + key
            nk = transformed[key] if key in fold else pristine
            fmt = formats[key]
            tensors = {}
            if fmt == 'outer':
                w = nk.contiguous().float()
                low, high = torch.aminmax(w, dim=1)
                scale = (torch.maximum(-low, high) / 448.).clamp_min_(1.e-12)
                tensors['_w_fp8_nk'] = w.div_(scale[:, None]).clamp_(-448., 448.).to(torch.float8_e4m3fn)
                tensors['_scale'] = scale
            else:
                if fmt == 'mx':
                    q, scales = pack_mxfp8(nk)
                else:
                    gx = (activation_scales or {}).get(name, 1 / 16)
                    size = rotation.get(name, 64) if isinstance(rotation, dict) else rotation
                    block_size = size[i] if isinstance(size, (list, tuple)) else size
                    q, scales, gw = pack_nvfp4(nk, block_size, power_of_two_global)
                    gains = (weight_scale_gains or {}).get(name)
                    if gains and gains[i] != 1:
                        gain = gains[i]
                        original_scales = scales.float()
                        centered = (original_scales / gain).to(scales.dtype)
                        # Other checkpoints can have subnormals that cannot be shifted exactly.
                        if torch.equal(centered.float().mul_(gain), original_scales):
                            scales, gw = centered, gw * gain
                    tensors['_alpha'] = gw * (gx[i] if isinstance(gx, (list, tuple)) else gx)
                    result[name + '_rotation'] = size
                    result[name + '_gx'] = gx
                tensors['_block_w'] = q
                tensors['_block_scales'] = scales
                if key in inverse and key in fold:
                    tensors['_inv_smooth'] = inverse[key]
            for suffix, value in tensors.items():
                storage_key = name + suffix
                if storage_key not in result:
                    count = layers - int(side == 'encoder' and key != 'attn_qkv')
                    result[storage_key] = torch.empty((count, *value.shape), dtype=value.dtype, device='cpu')
                # Some packed shell types have no native indexed copy on CPU.
                result[storage_key][i:i + 1].view(torch.uint8).copy_(value.reshape(1, *value.shape).view(torch.uint8))
    return result


def unpack_block_matrix(weights, name, i, k):
    """Recover a BF16 [N,K] projection when moving a prepared model to CPU."""
    if name + '_block_w' not in weights:
        w = weights[name + '_w_fp8_nk'][i]
        return (w.float() * weights[name + '_scale'][i, :, None]).bfloat16()
    w = weights[name + '_block_w'][i]
    nv = w.dtype == torch.float4_e2m1fn_x2
    n, packed_width = w.shape
    width = packed_width * (2 if nv else 1)
    group = 16 if nv else 32
    cols = round_up(width, group) // group
    rp, cp = round_up(n, 128), round_up(cols, 4)
    sw = weights[name + '_block_scales'][i]
    scale = (sw.view(torch.uint8).reshape(rp // 128, cp // 4, 32, 4, 4)
             .permute(0, 3, 2, 1, 4).reshape(rp, cp)[:n, :cols].view(sw.dtype).float())
    if nv:
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
        gx = weights[name + '_gx']
        gx = gx[i] if isinstance(gx, (list, tuple)) else gx
        scale.mul_(weights[name + '_alpha'][i] / gx)
        rotation = weights[name + '_rotation']
        rotation = rotation[i] if isinstance(rotation, (list, tuple)) else rotation
    out = torch.empty(n, k, dtype=torch.bfloat16)
    inverse = weights.get(name + '_inv_smooth')
    for start in range(0, n, 128):
        tile = w[start:start + 128]
        if nv:
            byte = tile.view(torch.uint8)
            nibble = torch.stack((byte & 15, byte >> 4), -1).flatten(1)
            values = levels[(nibble & 7).long()] * torch.where(nibble >= 8, -1., 1.)
        else:
            values = tile.float()
        values *= scale[start:start + len(tile)].repeat_interleave(group, dim=-1)[:, :width]
        if nv:
            values = rotate_weight(values, rotation)
        values = values[:, :k]
        if inverse is not None:
            values *= inverse[i]
        out[start:start + len(tile)].copy_(values)
    return out
