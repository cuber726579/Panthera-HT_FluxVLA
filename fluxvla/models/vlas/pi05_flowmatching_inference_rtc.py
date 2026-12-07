import math
from contextlib import nullcontext
from copy import copy
from functools import partial

import torch
import triton

from fluxvla.engines import VLAS
# yapf: disable
from fluxvla.ops.atomic_ops import (AttnMultiKey,
                                    adarms_matmul_k_1024_32_bias_res_rowwise,
                                    adarms_norm_mod_proj_rowwise,
                                    conv2d_embed_res, layer_norm_matmul_bias,
                                    layer_norm_matmul_bias_gelu,
                                    layer_norm_QKV_matmul_bias, matmul_attn_v,
                                    matmul_bias_res, matmul_bias_small,
                                    matmul_k_1024_2560_qkv_rope, matmul_res,
                                    matmul_res_gate, matmul_small_gate,
                                    matmul_split_k_bias_res, rms_matmul_gate,
                                    rms_matmul_qkv_rope)
from fluxvla.ops.cuda.matmul_bias import matmul_bias_cuda
from fluxvla.ops.triton.attention_triton_ops import (
    matmul_abT_scale, matmul_n_2048_2560_qkv_rope, softmax_kernel_masklen,
    softmax_kernel_prefix_suffix)
from fluxvla.ops.triton.norm_triton_ops import (adarms_norm_kernel_rowwise,
                                                layer_norm_small_kernel)
from fluxvla.ops.triton.pi05_fast_ops import (
    DECODER_KV_SPLITS, adarms_norm_fp8_rowwise, apply_prefill_mask, block_quantize_swizzled,
    dequant_gelu_tanh_and_mul_fp8, dequant_res_add, dequant_split_qkv_apply_rope,
    flash_gqa_1kv, fused_dequant_gated_res_adarms_norm_fp8_rowwise,
    fused_gated_res_adarms_norm_rowwise, gelu_tanh_and_mul, layer_norm_fp8,
    quantize_rows_fp8, rms_norm_fast, rms_norm_fp8, split_qkv_apply_rope,
    vit_dequant_bias, vit_dequant_bias_gelu_fp8, vit_dequant_bias_res)
from fluxvla.ops.triton.pi05_block_weights import (
    PANTHERA_ACTIVATION_SCALES, PANTHERA_FFN_ROTATION, PANTHERA_FFN_SIGNS,
    PANTHERA_WEIGHT_SCALE_GAINS, pack_block_stack, projection_formats, round_up, unpack_block_matrix)
# yapf: enable
from .pi05_flowmatching import PI05FlowMatching


def _swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def _posemb_sincos_torch(t: torch.Tensor,
                         embedding_dim: int = 1024,
                         min_period: float = 4e-3,
                         max_period: float = 4.0) -> torch.Tensor:
    fraction = torch.linspace(
        0.0, 1.0, embedding_dim // 2, dtype=torch.float32, device=t.device)
    period = min_period * (max_period / min_period)**fraction
    sinusoid_input = t[:, None] * (1.0 / period)[None, :] * (2.0 * math.pi)
    return torch.cat([torch.sin(sinusoid_input),
                      torch.cos(sinusoid_input)],
                     dim=-1)


def _apply_prefill_mask(buffers) -> None:
    buffers['diffusion_noise'].mul_(buffers['prefill_inv_mask'])
    buffers['diffusion_noise'].add_(buffers['prefill_actions'] *
                                    buffers['prefill_mask'])


def _quantize_fp8_weights(parts, layers):
    """Pack [L,K,N] weights on CPU, concatenating gate/up output channels."""
    k = parts[0].shape[1]
    n = sum(w.shape[2] for w in parts)
    packed = torch.empty((layers, n, k), dtype=torch.float8_e4m3fn, device='cpu')
    scales = torch.empty((layers, n), dtype=torch.float32, device='cpu')
    # Bound peak memory to one FP32 matrix, including for the 16K encoder MLP.
    offset = 0
    for part in parts:
        channels = slice(offset, offset + part.shape[2])
        for i in range(layers):
            nk = part[i].detach().T.to(device='cpu', dtype=torch.float32,
                                       memory_format=torch.contiguous_format, copy=True)
            low, high = torch.aminmax(nk, dim=1)
            scale = (torch.maximum(-low, high) / 448.).clamp_min_(1.e-12)
            scales[i, channels].copy_(scale)
            packed[i, channels].copy_(nk.div_(scale[:, None]).clamp_(-448., 448.))
            del nk
        offset = channels.stop
    return packed, scales


def vision_encoder(weights, buffers, num_views, num_vit_layers=27):
    num_patches = 256
    vit_hidden = 1152
    vit_intermediate = 4304
    vit_num_heads = 16
    vit_head_dim = 72
    vit_qkv_hidden = 3 * vit_hidden
    grid_size = 16
    patch_size = 14
    split_k_buf = buffers.get('vision_x_split_k_buf')

    conv2d_embed_res(buffers['observation_images_normalized'],
                     weights['vision_patch_embedding_w'],
                     weights['vision_patch_embedding_b'],
                     weights['vision_position_embedding'], buffers['vision_x'],
                     grid_size, patch_size, num_patches, vit_hidden)

    for i in range(num_vit_layers):
        layer_norm_QKV_matmul_bias(
            buffers['vision_x'], weights['vision_pre_attn_norm_w'][i],
            weights['vision_pre_attn_norm_b'][i],
            weights['vision_attn_qkv_w'][i], weights['vision_attn_qkv_b'][i],
            buffers['vision_QKV'], buffers['vision_x_norm'], num_patches,
            vit_hidden, vit_qkv_hidden)

        attn = AttnMultiKey(buffers['vision_QKV'], num_patches, vit_num_heads,
                            vit_head_dim, vit_hidden)

        matmul_bias_res(attn, weights['vision_attn_o_w'][i],
                        weights['vision_attn_o_b'][i], buffers['vision_x'],
                        buffers['vision_x'], split_k_buf,
                        num_patches, vit_hidden)

        layer_norm_matmul_bias_gelu(
            buffers['vision_x'], weights['vision_pre_ffn_norm_w'][i],
            weights['vision_pre_ffn_norm_b'][i], weights['vision_ffn_up_w'][i],
            weights['vision_ffn_up_b'][i], buffers['vision_hidden'],
            buffers['vision_x_norm'], num_patches, vit_hidden,
            vit_intermediate)

        matmul_split_k_bias_res(buffers['vision_hidden'],
                                weights['vision_ffn_down_w'][i],
                                weights['vision_ffn_down_b'][i],
                                buffers['vision_x'], buffers['vision_x'],
                                split_k_buf, num_patches,
                                vit_intermediate, vit_hidden)


def _outer_mm(weights, name, layer, activation, one, raw):
    """Write the unscaled GEMM result and return its channel scales."""
    if activation.dtype == torch.float8_e4m3fn:
        weight = weights[name + '_w_fp8_nk'][layer].T
        if activation.is_cuda:
            torch._scaled_mm(activation, weight, scale_a=one, scale_b=one,
                             out_dtype=torch.bfloat16, use_fast_accum=True, out=raw)
        else:
            torch.mm(activation.bfloat16(), weight.bfloat16(), out=raw)
        return weights[name + '_scale'][layer]
    # An unaligned linear in an otherwise FP8 stack uses BF16 end to end.
    weight = weights.get(name + '_w')
    matrix = weight[layer] if weight is not None else weights[name + '_w_t'][layer].T
    torch.mm(activation, matrix, out=raw)
    return None


def _attention_projection_input(ctx, buffers, stack):
    out = buffers.get(stack + '_ctx_fp8')
    if out is None:
        return ctx
    quantize_rows_fp8(ctx, out, buffers[stack + '_ctx_scale'])
    return out


def vision_encoder_fp8(weights, buffers, num_heads, num_layers):
    vision = buffers['vision_x']
    _, patches, width = vision.shape
    grid = math.isqrt(patches)
    images = buffers['observation_images_normalized']
    conv2d_embed_res(images, weights['vision_patch_embedding_w'],
                     weights['vision_patch_embedding_b'],
                     weights['vision_position_embedding'], vision,
                     grid, images.shape[1] // grid, patches, width)

    x = vision.view(-1, width)
    qkv = buffers['vision_QKV'].view(x.shape[0], 3 * width)
    raw_up = buffers['vision_hidden'].flatten(0, 1)
    hidden = buffers.get('vision_hidden_fp8', raw_up)
    raw_proj = buffers['vision_proj_buf']
    qkv_in, ffn_in = buffers['vision_qkv_input'], buffers['vision_ffn_input']
    sx, sc, sh = (buffers['vision_' + key + '_scale']
                  for key in ('x', 'ctx', 'hidden'))
    one = buffers['fp8_one']
    for i in range(num_layers):
        layer_norm_fp8(x, weights['vision_pre_attn_norm_w'][i],
                       weights['vision_pre_attn_norm_b'][i], qkv_in, sx)
        sw = _outer_mm(weights, 'vision_attn_qkv', i, qkv_in, one, qkv)
        vit_dequant_bias(qkv, sx, sw, weights['vision_attn_qkv_b'][i], qkv)
        ctx = AttnMultiKey(buffers['vision_QKV'], patches, num_heads,
                           width // num_heads, width).reshape(-1, width)
        ctx_in = _attention_projection_input(ctx, buffers, 'vision')
        sw = _outer_mm(weights, 'vision_attn_o', i, ctx_in, one, raw_proj)
        vit_dequant_bias_res(raw_proj, sc, sw, weights['vision_attn_o_b'][i], x)

        layer_norm_fp8(x, weights['vision_pre_ffn_norm_w'][i],
                       weights['vision_pre_ffn_norm_b'][i], ffn_in, sx)
        sw = _outer_mm(weights, 'vision_ffn_up', i, ffn_in, one, raw_up)
        vit_dequant_bias_gelu_fp8(raw_up, sx, sw, weights['vision_ffn_up_b'][i],
                                  hidden, sh)
        sw = _outer_mm(weights, 'vision_ffn_down', i, hidden, one, raw_proj)
        vit_dequant_bias_res(raw_proj, sh, sw, weights['vision_ffn_down_b'][i], x)


def transformer_encoder(weights,
                        buffers,
                        encoder_seq_len,
                        num_encoder_layers=18):
    layer_norm_matmul_bias(
        buffers['vision_x'],
        weights['vision_final_norm_w'],
        weights['vision_final_norm_b'],
        weights['encoder_multi_modal_projector_w'],
        weights['encoder_multi_modal_projector_b'],
        buffers['encoder_x'],
        buffers['vision_x_norm'],
        num_patches=256,
        in_features=1152,
        out_features=2048,
        eps=1e-6)

    for i in range(num_encoder_layers):
        rms_matmul_qkv_rope(
            buffers['encoder_x'],
            weights['encoder_attn_qkv_w'][i],
            buffers['encoder_rope_weights'],
            buffers['encoder_Q'],
            buffers['encoder_K'][i, :encoder_seq_len],
            buffers['encoder_V'][i, :encoder_seq_len],
            buffers['encoder_x_norm'],
            hidden_dim=2048,
            head_dim=256,
            num_kv_heads=8)

        if i != num_encoder_layers - 1:
            scale = 1.0 / (256**0.5)
            total_queries = buffers['encoder_Q'].shape[0]
            total_keys = encoder_seq_len
            matmul_abT_scale[(((total_queries + 31) // 32) *
                              ((total_keys + 31) // 32), )](
                                  buffers['encoder_Q'],
                                  buffers['encoder_K'][i, :encoder_seq_len],
                                  buffers['encoder_logits_buf'],
                                  total_queries,
                                  total_keys,
                                  256,
                                  scale,
                                  BLOCK_SIZE_M=32,
                                  BLOCK_SIZE_N=32,
                                  BLOCK_SIZE_K=64)

            softmax_kernel_masklen[((total_queries + 3) // 4, )](
                buffers['encoder_logits_buf'],
                total_queries,
                total_keys,
                buffers['valid_encoder_len'],
                buffers['encoder_attn_buf'],
                BLOCK_SIZE_M=4,
                BLOCK_SIZE=1024)

            matmul_attn_v(
                buffers['encoder_attn_buf'],
                buffers['encoder_V'][i, :encoder_seq_len],
                buffers['encoder_ctx_buf'],
                head_dim=256)

            matmul_res(
                buffers['encoder_ctx_buf'].view(-1, 2048),
                weights['encoder_attn_o_w'][i],
                buffers['encoder_x'],
                in_features=2048,
                out_features=2048)

            rms_matmul_gate(
                buffers['encoder_x'],
                weights['encoder_ffn_gate_w'][i],
                weights['encoder_ffn_up_w'][i],
                buffers['encoder_hidden'],
                buffers['encoder_x_norm'],
                hidden_dim=2048,
                intermediate_dim=16384)

            matmul_res(
                buffers['encoder_hidden'],
                weights['encoder_ffn_down_w'][i],
                buffers['encoder_x'],
                in_features=16384,
                out_features=2048)


def transformer_decoder_rtc(weights,
                            buffers,
                            encoder_seq_len,
                            num_decoder_layers=18,
                            num_steps=10):
    for step in range(num_steps):
        matmul_bias_small(
            buffers['diffusion_noise'],
            weights['decoder_action_in_proj_w'],
            weights['decoder_action_in_proj_b'],
            buffers['decoder_x'],
            in_features=32,
            out_features=1024,
            BLOCK_SIZE_N=32,
            BLOCK_SIZE_M=32,
            BLOCK_SIZE_K=32,
        )
        seq_len = buffers['decoder_x'].shape[0]
        for i in range(num_decoder_layers):
            adarms_norm_mod_proj_rowwise(
                buffers['decoder_x'],
                buffers['decoder_adarms_mod_attn'][step, i],
                buffers['x_normed_buf'],
                buffers['gate_buf'],
            )
            matmul_k_1024_2560_qkv_rope(
                buffers['x_normed_buf'],
                weights['decoder_attn_qkv_w'][i],
                buffers['decoder_rope_weights'],
                buffers['decoder_q_buf'],
                buffers['encoder_K'][i, encoder_seq_len:encoder_seq_len +
                                     seq_len],
                buffers['encoder_V'][i, encoder_seq_len:encoder_seq_len +
                                     seq_len],
            )
            total_queries = buffers['decoder_q_buf'].shape[0]
            prefix_keys = encoder_seq_len
            suffix_keys = seq_len
            total_keys = prefix_keys + suffix_keys

            matmul_abT_scale[(((total_queries + 31) // 32) *
                              ((total_keys + 31) // 32), )](
                                  buffers['decoder_q_buf'],
                                  buffers['encoder_K'][i, :encoder_seq_len +
                                                       seq_len],
                                  buffers['decoder_logits_buf'],
                                  total_queries,
                                  total_keys,
                                  256,
                                  256**-0.5,
                                  BLOCK_SIZE_M=32,
                                  BLOCK_SIZE_N=32,
                                  BLOCK_SIZE_K=64)
            softmax_kernel_prefix_suffix[((total_queries + 3) // 4, )](
                buffers['decoder_logits_buf'],
                total_queries,
                prefix_keys,
                suffix_keys,
                buffers['valid_encoder_len'],
                buffers['decoder_attn_buf'],
                BLOCK_SIZE_M=4,
                BLOCK_SIZE=1024,
            )
            matmul_attn_v(
                buffers['decoder_attn_buf'],
                buffers['encoder_V'][i, :encoder_seq_len + seq_len],
                buffers['decoder_q_buf'],
                head_dim=256)
            matmul_res_gate(
                buffers['decoder_q_buf'].view(-1, 2048),
                weights['decoder_attn_o_w'][i],
                buffers['decoder_x'],
                buffers['gate_buf'],
                in_features=2048,
                out_features=1024)
            adarms_norm_mod_proj_rowwise(
                buffers['decoder_x'],
                buffers['decoder_adarms_mod_ffn'][step, i],
                buffers['x_normed_buf'],
                buffers['gate_buf'],
            )
            seq_len = buffers['decoder_x'].shape[0]
            matmul_small_gate[((seq_len + 127) // 128, (4096 + 63) // 64)](
                buffers['x_normed_buf'],
                weights['decoder_ffn_gate_w'][i],
                weights['decoder_ffn_up_w'][i],
                buffers['decoder_hidden'],
                seq_len,
                1024,
                4096,
            )
            matmul_res_gate(
                buffers['decoder_hidden'],
                weights['decoder_ffn_down_w'][i],
                buffers['decoder_x'],
                buffers['gate_buf'],
                in_features=4096,
                out_features=1024,
                BLOCK_SIZE_N=16,
                BLOCK_SIZE_M=32,
                BLOCK_SIZE_K=256)

        adarms_matmul_k_1024_32_bias_res_rowwise(
            buffers['decoder_x'],
            buffers['x_normed_buf'],
            buffers['gate_buf'],
            buffers['decoder_adarms_mod_final'][step],
            weights['decoder_action_out_proj_w'],
            weights['decoder_action_out_proj_b'],
            buffers['diffusion_noise'],
            buffers['diffusion_noise'],
        )
        _apply_prefill_mask(buffers)


def mm_projector(weights, buffers):
    vision = buffers['vision_x']
    x_norm = buffers['vision_x_norm']
    num_views, num_patches, width = vision.shape
    rows = num_views * num_patches
    out = buffers['encoder_x'][:rows]
    norm_w = weights['vision_final_norm_w']
    norm_b = weights['vision_final_norm_b']
    proj_w = weights['encoder_multi_modal_projector_w']
    proj_b = weights['encoder_multi_modal_projector_b']
    if vision.is_cuda and width <= 2048:
        layer_norm_small_kernel[(rows,)](
            vision, x_norm, norm_w, norm_b, rows, width, eps=1e-6)
    else:
        x_norm.copy_(torch.nn.functional.layer_norm(
            vision, (width,), norm_w, norm_b, eps=1e-6))
    if vision.is_cuda and buffers['encoder_Q'].shape[1] == 256:
        matmul_bias_cuda(x_norm, proj_w, proj_b, out=out)
    else:
        torch.addmm(proj_b, x_norm.view(rows, width), proj_w, out=out)


def transformer_encoder_cublas(weights, buffers, encoder_seq_len,
                                num_encoder_layers):
    mm_projector(weights, buffers)
    x, x_norm = buffers['encoder_x'], buffers['encoder_x_norm']
    q, ctx = buffers['encoder_Q'], buffers['encoder_ctx_buf']
    head_dim = q.shape[1]
    num_heads = q.shape[0] // encoder_seq_len
    rope = buffers['encoder_rope_weights']
    qkv_buf = buffers.get('encoder_qkv_buf')
    gate_up = buffers['encoder_gate_up_buf']
    hidden = buffers['encoder_hidden']
    for i in range(num_encoder_layers):
        k = buffers['encoder_K'][i, :encoder_seq_len]
        v = buffers['encoder_V'][i, :encoder_seq_len]
        rms_norm_fast(x, x_norm)
        qkv_w = weights['encoder_attn_qkv_w'][i]
        if qkv_buf is None:
            matmul_n_2048_2560_qkv_rope[
                (triton.cdiv(encoder_seq_len, 64), qkv_w.shape[1] // 64)](
                    x_norm, qkv_w, rope, q, k, v, encoder_seq_len,
                    x.shape[1], head_dim, num_heads)
        else:
            torch.mm(x_norm, qkv_w, out=qkv_buf)
            split_qkv_apply_rope(qkv_buf, rope, q, k, v, head_dim, num_heads)
        if i == num_encoder_layers - 1:
            break

        flash_gqa_1kv(q, k, v, ctx, buffers['valid_encoder_len'],
                      encoder_seq_len, 0, head_dim**-0.5,
                      logits=buffers.get('encoder_logits_buf'),
                      attn=buffers.get('encoder_attn_buf'))
        torch.addmm(x, ctx.view(encoder_seq_len, -1),
                    weights['encoder_attn_o_w'][i], out=x)
        rms_norm_fast(x, x_norm)
        torch.mm(x_norm, weights['encoder_ffn_gate_up_w'][i], out=gate_up)
        gelu_tanh_and_mul(gate_up, hidden)
        torch.addmm(x, hidden, weights['encoder_ffn_down_w'][i], out=x)


def transformer_encoder_fp8(weights, buffers, encoder_seq_len, num_layers):
    mm_projector(weights, buffers)
    x, raw_proj = buffers['encoder_x'], buffers['encoder_x_norm']
    q, ctx = buffers['encoder_Q'], buffers['encoder_ctx_buf']
    qkv, raw_up = buffers['encoder_qkv_buf'], buffers['encoder_gate_up_buf']
    qkv_in, ffn_in = buffers['encoder_qkv_input'], buffers['encoder_ffn_input']
    hidden = (buffers['encoder_hidden_fp8'] if 'encoder_hidden_fp8' in buffers
              else buffers['encoder_hidden'])
    sx, sc, sh = (buffers['encoder_' + key + '_scale']
                  for key in ('x', 'ctx', 'hidden'))
    one = buffers['fp8_one']
    heads, dim = q.shape[0] // encoder_seq_len, q.shape[1]
    for i in range(num_layers):
        k = buffers['encoder_K'][i, :encoder_seq_len]
        v = buffers['encoder_V'][i, :encoder_seq_len]
        rms_norm_fp8(x, qkv_in, sx)
        sw = _outer_mm(weights, 'encoder_attn_qkv', i, qkv_in, one, qkv)
        dequant_split_qkv_apply_rope(qkv, sx, sw, buffers['encoder_rope_weights'],
                                    q, k, v, dim, heads)
        if i == num_layers - 1:
            break

        flash_gqa_1kv(q, k, v, ctx, buffers['valid_encoder_len'],
                      encoder_seq_len, 0, dim**-0.5,
                      logits=buffers.get('encoder_logits_buf'),
                      attn=buffers.get('encoder_attn_buf'))
        ctx_in = _attention_projection_input(ctx.view(encoder_seq_len, -1),
                                             buffers, 'encoder')
        sw = _outer_mm(weights, 'encoder_attn_o', i, ctx_in, one, raw_proj)
        dequant_res_add(raw_proj, sc, sw, x)
        rms_norm_fp8(x, ffn_in, sx)
        sw = _outer_mm(weights, 'encoder_ffn_gate_up', i, ffn_in, one, raw_up)
        dequant_gelu_tanh_and_mul_fp8(raw_up, sx, sw, hidden, sh)
        sw = _outer_mm(weights, 'encoder_ffn_down', i, hidden, one, raw_proj)
        dequant_res_add(raw_proj, sh, sw, x)


def transformer_decoder_rtc_cublas(weights, buffers, encoder_seq_len,
                                   num_decoder_layers, num_steps):
    x, x_norm = buffers['decoder_x'], buffers['x_normed_buf']
    gate, proj = buffers['gate_buf'], buffers['decoder_proj_buf']
    q, ctx = buffers['decoder_q_buf'], buffers['decoder_ctx_buf']
    qkv = buffers.get('decoder_qkv_buf')
    gate_up = buffers['decoder_gate_up_buf']
    fp8 = 'decoder_qkv_input' in buffers
    if fp8:
        one = buffers['fp8_one']
        qkv_in, ffn_in = buffers['decoder_qkv_input'], buffers['decoder_ffn_input']
        hidden = (buffers['decoder_hidden_fp8'] if 'decoder_hidden_fp8' in buffers
                  else buffers['decoder_hidden'])
        sx, sc, sh = (buffers['decoder_' + key + '_scale']
                      for key in ('x', 'ctx', 'hidden'))
    else:
        hidden = buffers['decoder_hidden']
    noise, delta = buffers['diffusion_noise'], buffers['decoder_action_buf']
    seq_len, width = x.shape
    head_dim = q.shape[1]
    num_heads = q.shape[0] // seq_len
    for step in range(num_steps):
        torch.addmm(weights['decoder_action_in_proj_b'], noise,
                    weights['decoder_action_in_proj_w'], out=x)
        attn_mod = buffers['decoder_adarms_mod_attn'][step]
        ffn_mod = buffers['decoder_adarms_mod_ffn'][step]
        final_mod = buffers['decoder_adarms_mod_final'][step]
        if fp8:
            adarms_norm_fp8_rowwise(x, attn_mod[0], qkv_in, sx, gate)
        else:
            adarms_norm_kernel_rowwise[(seq_len,)](
                x, attn_mod[0], x_norm, gate, seq_len, width, 3 * width,
                BLOCK_SIZE=512)
        for i in range(num_decoder_layers):
            k, v = buffers['encoder_K'][i], buffers['encoder_V'][i]
            rope = buffers['decoder_rope_weights']
            k_suffix = k[encoder_seq_len:encoder_seq_len + seq_len]
            v_suffix = v[encoder_seq_len:encoder_seq_len + seq_len]
            if fp8:
                sw = _outer_mm(weights, 'decoder_attn_qkv', i, qkv_in, one, qkv)
                dequant_split_qkv_apply_rope(qkv, sx, sw, rope, q, k_suffix,
                                            v_suffix, head_dim, num_heads)
            elif qkv is None:
                matmul_k_1024_2560_qkv_rope(
                    x_norm, weights['decoder_attn_qkv_w'][i], rope, q,
                    k_suffix, v_suffix)
            else:
                torch.mm(x_norm, weights['decoder_attn_qkv_w_t'][i].T, out=qkv)
                split_qkv_apply_rope(qkv, rope, q, k_suffix, v_suffix, head_dim,
                                     num_heads)
            flash_gqa_1kv(q, k, v, ctx, buffers['valid_encoder_len'],
                          encoder_seq_len, seq_len, head_dim**-0.5,
                          logits=buffers.get('decoder_logits_buf'),
                          attn=buffers.get('decoder_attn_buf'),
                          split_buf=buffers.get('decoder_attn_split_buf'))
            last = i + 1 == num_decoder_layers
            next_mod = final_mod if last else attn_mod[i + 1]
            if fp8:
                ctx_in = _attention_projection_input(ctx.view(seq_len, -1),
                                                     buffers, 'decoder')
                sw = _outer_mm(weights, 'decoder_attn_o', i, ctx_in, one, proj)
                fused_dequant_gated_res_adarms_norm_fp8_rowwise(
                    x, proj, sc, sw, gate, ffn_mod[i], ffn_in, sx, gate)
                sw = _outer_mm(weights, 'decoder_ffn_gate_up', i, ffn_in, one, gate_up)
                dequant_gelu_tanh_and_mul_fp8(gate_up, sx, sw, hidden, sh)
                sw = _outer_mm(weights, 'decoder_ffn_down', i, hidden, one, proj)
                fused_dequant_gated_res_adarms_norm_fp8_rowwise(
                    x, proj, sh, sw, gate, next_mod, x_norm if last else qkv_in, sx, gate)
            else:
                torch.mm(ctx.view(seq_len, -1), weights['decoder_attn_o_w_t'][i].T,
                         out=proj)
                fused_gated_res_adarms_norm_rowwise(x, proj, gate, ffn_mod[i],
                                                    x_norm, gate)
                torch.mm(x_norm, weights['decoder_ffn_gate_up_w'][i], out=gate_up)
                gelu_tanh_and_mul(gate_up, hidden)
                torch.mm(hidden, weights['decoder_ffn_down_w'][i], out=proj)
                fused_gated_res_adarms_norm_rowwise(x, proj, gate, next_mod,
                                                    x_norm, gate)

        torch.addmm(weights['decoder_action_out_proj_b'], x_norm,
                    weights['decoder_action_out_proj_w'], out=delta)
        apply_prefill_mask(noise, delta, buffers['prefill_actions'],
                           buffers['prefill_mask'],
                           buffers['prefill_inv_mask'])


def _portable_block_forward(w, b, heads, vit_heads, nv, ne, nd, steps, mode):
    """BF16 reference for CPU and small geometries outside the native GEMM domain."""
    import torch.nn.functional as F

    def norm(x):
        v = x.float()
        return v * (v.square().mean(-1, keepdim=True) + 1.e-6).rsqrt()

    def adarms(x, mod):
        scale, shift, gate = mod.chunk(3, -1)
        return (norm(x) * (1. + scale.float()) + shift).bfloat16(), gate

    def qkv(side, x, i, start):
        key = side + '_attn_qkv_w'
        matrix = w[key][i] if key in w else w[key + '_t'][i].T
        vectors = (x @ matrix).reshape(len(x), heads + 2, -1)
        pairs = vectors[:, :-1].float().unflatten(-1, (-1, 2))
        cos, sin = b[side + '_rope_weights'].float().unflatten(-1, (-1, 2)).unbind(-1)
        a, d = pairs.unbind(-1)
        rotated = torch.stack((a * cos[:, None] - d * sin[:, None],
                               d * cos[:, None] + a * sin[:, None]), -1).flatten(-2).bfloat16()
        b['encoder_K'][i, start:start + len(x)].copy_(rotated[:, -1])
        b['encoder_V'][i, start:start + len(x)].copy_(vectors[:, -1])
        return rotated[:, :heads].transpose(0, 1)

    def attention(q, i, length, mask):
        k, v = (b['encoder_' + key][i, :length].unsqueeze(0) for key in ('K', 'V'))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(0, 1).flatten(1)

    def ffn(x, side, i):
        gate, up = (x @ w[side + '_ffn_gate_up_w'][i]).chunk(2, -1)
        hidden = (F.gelu(gate.float(), approximate='tanh') * up.float()).bfloat16()
        return hidden @ w[side + '_ffn_down_w'][i]

    if mode == 'full':
        images = b['observation_images_normalized']
        patch = w['vision_patch_embedding_w']
        x = F.conv2d(images.permute(0, 3, 1, 2), patch.permute(3, 2, 0, 1),
                     w['vision_patch_embedding_b'], stride=patch.shape[:2]).flatten(2).transpose(1, 2)
        x = x + w['vision_position_embedding']
        width = x.shape[-1]
        for i in range(nv):
            def layer_norm(which):
                key = 'vision_pre_' + which + '_norm_'
                return F.layer_norm(x, (width,), w[key + 'w'][i], w[key + 'b'][i], 1.e-6)

            def linear(value, name):
                key = 'vision_' + name
                return value @ w[key + '_w'][i] + w[key + '_b'][i]

            views = linear(layer_norm('attn'), 'attn_qkv').unflatten(-1, (3, vit_heads, width // vit_heads))
            q, k, v = views.transpose(1, 3).unbind(2)
            ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
            x = x + linear(ctx, 'attn_o')
            x = x + linear(F.gelu(linear(layer_norm('ffn'), 'ffn_up'), approximate='tanh'), 'ffn_down')
        b['vision_x'].copy_(x)

    prefix = len(b['encoder_x'])
    device = b['encoder_x'].device
    if mode != 'reuse_prefill':
        image = b['vision_x']
        z = F.layer_norm(image, (image.shape[-1],), w['vision_final_norm_w'], w['vision_final_norm_b'], 1.e-6)
        z = z.flatten(0, 1) @ w['encoder_multi_modal_projector_w'] + w['encoder_multi_modal_projector_b']
        x = b['encoder_x']
        x[:len(z)].copy_(z)
        mask = torch.arange(prefix, device=device) < b['valid_encoder_len']
        for i in range(ne):
            q = qkv('encoder', norm(x).bfloat16(), i, 0)
            if i + 1 < ne:
                x = x + attention(q, i, prefix, mask) @ w['encoder_attn_o_w'][i]
                x = x + ffn(norm(x).bfloat16(), 'encoder', i)

    noise = b['diffusion_noise']
    keys = torch.arange(prefix + len(noise), device=device)
    mask = (keys < b['valid_encoder_len']) | (keys >= prefix)
    for step in range(steps):
        x = noise @ w['decoder_action_in_proj_w'] + w['decoder_action_in_proj_b']
        for i in range(nd):
            z, gate = adarms(x, b['decoder_adarms_mod_attn'][step, i])
            q = qkv('decoder', z, i, prefix)
            proj = attention(q, i, len(keys), mask) @ w['decoder_attn_o_w_t'][i].T
            x = (x.float() + proj.float() * gate).bfloat16()
            z, gate = adarms(x, b['decoder_adarms_mod_ffn'][step, i])
            x = (x.float() + ffn(z, 'decoder', i).float() * gate).bfloat16()
        z, _ = adarms(x, b['decoder_adarms_mod_final'][step])
        noise.add_(z @ w['decoder_action_out_proj_w'] + w['decoder_action_out_proj_b'])
        _apply_prefill_mask(b)


class _PackedProjection:
    """One layer's static activation, weight and epilogue scales during capture."""

    def __init__(self, weights, buffers, side, linear, i):
        name = side + '_' + linear
        self.block = name + '_block_w' in weights
        self.inverse = None
        if self.block:
            self.input = buffers[name + '_packed']
            self.scales = buffers[name + '_swizzled']
            self.weight = weights[name + '_block_w'][i].T
            self.weight_scales = weights[name + '_block_scales'][i]
            self.rotation = weights.get(name + '_rotation', 0)
            if isinstance(self.rotation, (tuple, list)):
                self.rotation = self.rotation[i]
            self.activation_mse = weights.get(name + '_activation_mse', False)
            if isinstance(self.activation_mse, (tuple, list)):
                self.activation_mse = self.activation_mse[i]
            self.gx = weights.get(name + '_gx', 1.)
            if isinstance(self.gx, (tuple, list)):
                self.gx = self.gx[i]
            alpha = weights.get(name + '_alpha')
            self.epilogue = (None, None if alpha is None else alpha[i])
            if name + '_inv_smooth' in weights:
                self.inverse = weights[name + '_inv_smooth'][i]
        else:
            stage, scale = {'attn_qkv': ('qkv_input', 'x'), 'attn_o': ('ctx_fp8', 'ctx'),
                            'ffn_gate_up': ('ffn_input', 'x'), 'ffn_down': ('hidden_fp8', 'hidden')}[linear]
            self.input = buffers[side + '_' + stage]
            self.scales = self.weight_scales = buffers['fp8_one']
            self.weight = weights[name + '_w_fp8_nk'][i].T
            self.epilogue = buffers[side + '_' + scale + '_scale'], weights[name + '_scale'][i]

    def mm(self, out):
        torch._scaled_mm(self.input, self.weight, scale_a=self.scales, scale_b=self.weight_scales,
                         out_dtype=out.dtype, use_fast_accum=not self.block, out=out)

    def pack(self, x, op='plain', *, previous=(None, None), **kwargs):
        return block_quantize_swizzled(x, self.input, self.scales, op=op, rotation=self.rotation,
                                       gx=self.gx, x_scale=previous[0], w_scale=previous[1],
                                       activation_mse=self.activation_mse, **kwargs)

    def split_qkv(self, raw, rope, q, k, v, dim, heads):
        if self.epilogue[1] is None:
            split_qkv_apply_rope(raw, rope, q, k, v, dim, heads)
        else:
            dequant_split_qkv_apply_rope(raw, *self.epilogue, rope, q, k, v, dim, heads)

    def pack_adarms(self, x, mod, gate, residual=None, previous=(None, None)):
        if self.block:
            self.pack(x, 'ada', modulation=mod, gate=gate, residual=residual,
                      prev_gate=gate if residual is not None else None, previous=previous)
        elif residual is None:
            adarms_norm_fp8_rowwise(x, mod, self.input, self.epilogue[0], gate)
        else:
            fused_dequant_gated_res_adarms_norm_fp8_rowwise(
                x, residual, *previous, gate, mod, self.input, self.epilogue[0], gate)


def vision_encoder_block(weights, buffers, num_heads, num_layers):
    vision = buffers['vision_x']
    _, patches, width = vision.shape
    grid = math.isqrt(patches)
    images = buffers['observation_images_normalized']
    conv2d_embed_res(images, weights['vision_patch_embedding_w'], weights['vision_patch_embedding_b'],
                     weights['vision_position_embedding'], vision, grid, images.shape[1] // grid, patches, width)
    x = vision.flatten(0, 1)
    raw_qkv = buffers['vision_QKV'].flatten(0, 1)
    raw_up = buffers['vision_hidden'].flatten(0, 1)
    proj = buffers['vision_proj_buf']
    for i in range(num_layers):
        qkv, o, up, down = (_PackedProjection(weights, buffers, 'vision', linear, i)
                            for linear in ('attn_qkv', 'attn_o', 'ffn_up', 'ffn_down'))
        qkv.pack(x, 'layer', weight=weights['vision_pre_attn_norm_w'][i], bias=weights['vision_pre_attn_norm_b'][i])
        qkv.mm(raw_qkv)
        vit_dequant_bias(raw_qkv, *qkv.epilogue, weights['vision_attn_qkv_b'][i], raw_qkv)
        ctx = AttnMultiKey(buffers['vision_QKV'], patches, num_heads, width // num_heads, width)
        o.pack(ctx.reshape(-1, width))
        o.mm(proj)
        vit_dequant_bias_res(proj, *o.epilogue, weights['vision_attn_o_b'][i], x)
        up.pack(x, 'layer', weight=weights['vision_pre_ffn_norm_w'][i], bias=weights['vision_pre_ffn_norm_b'][i])
        up.mm(raw_up)
        down.pack(raw_up, 'bias_gelu', previous=up.epilogue, bias=weights['vision_ffn_up_b'][i])
        down.mm(proj)
        vit_dequant_bias_res(proj, *down.epilogue, weights['vision_ffn_down_b'][i], x)


def transformer_encoder_block(weights, buffers, rows, num_layers):
    mm_projector(weights, buffers)
    x, proj = buffers['encoder_x'], buffers['encoder_x_norm']
    q, ctx = buffers['encoder_Q'], buffers['encoder_ctx_buf']
    raw_qkv, raw_up = buffers['encoder_qkv_buf'], buffers['encoder_gate_up_buf']
    heads, dim = q.shape[0] // rows, q.shape[1]
    qkv = _PackedProjection(weights, buffers, 'encoder', 'attn_qkv', 0)
    qkv.pack(x, 'rms', weight=qkv.inverse)
    for i in range(num_layers):
        k, v = buffers['encoder_K'][i, :rows], buffers['encoder_V'][i, :rows]
        qkv.mm(raw_qkv)
        qkv.split_qkv(raw_qkv, buffers['encoder_rope_weights'], q, k, v, dim, heads)
        if i + 1 == num_layers:
            break
        flash_gqa_1kv(q, k, v, ctx, buffers['valid_encoder_len'], rows, 0, dim**-.5,
                      logits=buffers.get('encoder_logits_buf'), attn=buffers.get('encoder_attn_buf'))
        o, up, down = (_PackedProjection(weights, buffers, 'encoder', linear, i)
                       for linear in ('attn_o', 'ffn_gate_up', 'ffn_down'))
        o.pack(ctx.view(rows, -1))
        o.mm(proj)
        up.pack(x, 'rms', residual=proj, previous=o.epilogue, weight=up.inverse)
        up.mm(raw_up)
        down.pack(raw_up, 'geglu', previous=up.epilogue)
        down.mm(proj)
        qkv = _PackedProjection(weights, buffers, 'encoder', 'attn_qkv', i + 1)
        qkv.pack(x, 'rms', residual=proj, previous=down.epilogue, weight=qkv.inverse)


def transformer_decoder_rtc_block(weights, buffers, prefix, num_layers, num_steps):
    x, x_norm = buffers['decoder_x'], buffers['x_normed_buf']
    gate, proj = buffers['gate_buf'], buffers['decoder_proj_buf']
    q, ctx = buffers['decoder_q_buf'], buffers['decoder_ctx_buf']
    raw_qkv, raw_up = buffers['decoder_qkv_buf'], buffers['decoder_gate_up_buf']
    noise, delta = buffers['diffusion_noise'], buffers['decoder_action_buf']
    rows, dim = len(x), q.shape[1]
    heads = len(q) // rows
    layers = [tuple(_PackedProjection(weights, buffers, 'decoder', linear, i)
                    for linear in ('attn_qkv', 'attn_o', 'ffn_gate_up', 'ffn_down'))
              for i in range(num_layers)]
    for step in range(num_steps):
        torch.addmm(weights['decoder_action_in_proj_b'], noise, weights['decoder_action_in_proj_w'], out=x)
        attn_mod = buffers['decoder_adarms_mod_attn'][step]
        ffn_mod = buffers['decoder_adarms_mod_ffn'][step]
        layers[0][0].pack_adarms(x, attn_mod[0], gate)
        for i, (qkv, o, up, down) in enumerate(layers):
            k, v = buffers['encoder_K'][i], buffers['encoder_V'][i]
            qkv.mm(raw_qkv)
            qkv.split_qkv(raw_qkv, buffers['decoder_rope_weights'], q,
                          k[prefix:prefix + rows], v[prefix:prefix + rows], dim, heads)
            flash_gqa_1kv(q, k, v, ctx, buffers['valid_encoder_len'], prefix, rows, dim**-.5,
                          logits=buffers.get('decoder_logits_buf'), attn=buffers.get('decoder_attn_buf'),
                          split_buf=buffers.get('decoder_attn_split_buf'))
            if o.block:
                o.pack(ctx.view(rows, -1))
            else:
                quantize_rows_fp8(ctx.view(rows, -1), o.input, o.epilogue[0])
            o.mm(proj)
            up.pack_adarms(x, ffn_mod[i], gate, proj, o.epilogue)
            up.mm(raw_up)
            if down.block:
                down.pack(raw_up, 'geglu', previous=up.epilogue)
            else:
                dequant_gelu_tanh_and_mul_fp8(raw_up, *up.epilogue, down.input, down.epilogue[0])
            down.mm(proj)
            if i + 1 < num_layers:
                layers[i + 1][0].pack_adarms(x, attn_mod[i + 1], gate, proj, down.epilogue)
            else:
                fused_dequant_gated_res_adarms_norm_fp8_rowwise(
                    x, proj, *down.epilogue, gate, buffers['decoder_adarms_mod_final'][step],
                    x_norm, None, gate)
        torch.addmm(weights['decoder_action_out_proj_b'], x_norm, weights['decoder_action_out_proj_w'], out=delta)
        apply_prefill_mask(noise, delta, buffers['prefill_actions'], buffers['prefill_mask'],
                           buffers['prefill_inv_mask'])


def pi05rtc_model(weights,
                  buffers,
                  num_views,
                  encoder_seq_len,
                  num_vit_layers=27,
                  num_encoder_layers=18,
                  num_decoder_layers=18,
                  num_steps=10,
                  kernel_backend='triton_legacy',
                  num_vit_heads=16,
                  mode='full'):
    if kernel_backend in ('mxfp8', 'nvfp4') and 'encoder_attn_qkv_packed' not in buffers:
        heads = len(buffers['encoder_Q']) // encoder_seq_len
        return _portable_block_forward(weights, buffers, heads, num_vit_heads, num_vit_layers,
                                       num_encoder_layers, num_decoder_layers, num_steps, mode)
    if mode == 'full':
        if 'vision_attn_qkv_packed' in buffers:
            vision_encoder_block(weights, buffers, num_vit_heads, num_vit_layers)
        elif 'vision_qkv_input' in buffers:
            vision_encoder_fp8(weights, buffers, num_vit_heads, num_vit_layers)
        else:
            vision_encoder(weights, buffers, num_views, num_vit_layers)
    if mode != 'reuse_prefill':
        if kernel_backend == 'triton_legacy':
            encoder = transformer_encoder
        elif 'encoder_attn_qkv_packed' in buffers:
            encoder = transformer_encoder_block
        else:
            encoder = (transformer_encoder_fp8 if 'encoder_qkv_input' in buffers
                       else transformer_encoder_cublas)
        encoder(weights, buffers, encoder_seq_len, num_encoder_layers)
    decoder = transformer_decoder_rtc if kernel_backend == 'triton_legacy' else transformer_decoder_rtc_cublas
    if 'decoder_ffn_gate_up_packed' in buffers:
        decoder = transformer_decoder_rtc_block
    decoder(weights, buffers, encoder_seq_len, num_decoder_layers, num_steps)


@VLAS.register_module()
class PI05FlowMatchingRTCInference(PI05FlowMatching):
    """Inference variant of PI05FlowMatching with Triton acceleration.

    Captures vision, language prefill and denoising together, or replays only
    the requested stages when the current episode has a reusable prefix.

    Args:
        num_views (int): Number of camera views. Default: 3.
        kernel_backend (str): cuBLAS, legacy Triton, outer FP8, MXFP8 or NVFP4.
            The outer-FP8 prefill variant keeps the denoising decoder in BF16.
        nvfp4_scope (str): Select encoder FFNs (enc_ffn), the encoder and vision
            FFNs (enc_all_vit_ffn), all prefill transformer projections (prefill),
            or both prefill and decoder (full). prefill_decoder_gate also packs
            the decoder gate/up projection. Remaining decoder projections use outer FP8.
        nvfp4_activation_scales (dict, optional): Static input scales per projection.
            The Panthera geometry uses the 15k checkpoint calibration by default.
        *args: Forwarded to :class:`PI05FlowMatching`.
        **kwargs: Forwarded to :class:`PI05FlowMatching`.
    """

    _mxfp8_vision = True
    _nvfp4_rotation = PANTHERA_FFN_ROTATION
    _nvfp4_equilibrate = True
    _nvfp4_ffn_sign_seeds = PANTHERA_FFN_SIGNS
    _nvfp4_power_of_two_global = True
    _nvfp4_weight_scale_gains = PANTHERA_WEIGHT_SCALE_GAINS

    def __init__(self,
                 num_views=3,
                 triton_max_prompt_len=48,
                 num_steps=10,
                 *args,
                 kernel_backend: str = 'cublas',
                 nvfp4_scope: str = 'enc_ffn',
                 nvfp4_activation_scales: dict | None = None,
                 triton_prompt_buckets: tuple[int, ...] | list[int] | None = None,
                 **kwargs):
        if kernel_backend not in ('cublas', 'triton_legacy', 'fp8', 'fp8_prefill', 'mxfp8', 'nvfp4'):
            raise ValueError(f'Unknown kernel_backend {kernel_backend!r}')
        super().__init__(*args, **kwargs)
        if nvfp4_scope not in ('enc_ffn', 'enc_all_vit_ffn', 'prefill', 'prefill_decoder_gate', 'full'):
            raise ValueError(f'Unknown nvfp4_scope {nvfp4_scope!r}')
        self.nvfp4_scope = nvfp4_scope
        self.nvfp4_activation_scales = nvfp4_activation_scales
        self.kernel_backend = kernel_backend
        self.num_views = num_views
        self.triton_max_prompt_len = self._max_prompt_len = triton_max_prompt_len
        self.triton_prompt_buckets = triton_prompt_buckets
        self._prompt_buckets = self._resolve_prompt_buckets(triton_max_prompt_len, triton_prompt_buckets)
        self.num_steps = self._num_steps = num_steps
        self._device = torch.device('cuda:0')
        self._triton_weights = {}
        self._triton_ready = False
        self._cuda_graphs: dict[tuple[str, int], torch.cuda.CUDAGraph] = {}
        self._cuda_graph = None
        self._cuda_graph_ready = False
        self.reset_inference_cache()

    def reset_inference_cache(self):
        self._has_cached_vision = False
        self._cached_prefill_bucket = None
        self._cached_prompt_len = None

    def _clear_cuda_graphs(self):
        self._cuda_graphs.clear()
        self._cuda_graph = None
        self._cuda_graph_ready = False
        self.reset_inference_cache()

    def _resolve_prompt_buckets(self, maximum, buckets):
        if maximum <= 0:
            raise ValueError(f'max_prompt_len must be positive, got {maximum}')
        if buckets is None:
            buckets = ()
            if maximum >= 48 and self.kernel_backend != 'triton_legacy':
                buckets = [b for b in (32, 48, 64) if b <= maximum]
        result = {maximum}
        for b in buckets:
            if type(b) is not int or not 0 < b <= maximum:
                raise ValueError(f'Prompt bucket {b!r} must be an integer in [1, {maximum}]')
            result.add(b)
        return tuple(sorted(result))

    def _select_prompt_bucket(self, prompt_len):
        if not 0 < prompt_len <= self._max_prompt_len:
            raise ValueError(f'prompt_len ({prompt_len}) must be in [1, {self._max_prompt_len}]')
        return next(b for b in self._prompt_buckets if prompt_len <= b)

    @property
    def device(self) -> torch.device:
        return self._device if self._triton_ready else super().device

    def prepare_for_inference(
            self, device: torch.device | str = 'cuda:0') -> None:
        """Prepare the loaded checkpoint on the requested inference device."""
        target = torch.device(device)
        if (target.type == 'cuda' and target.index is None
                and torch.cuda.is_available()):
            target = torch.device('cuda', torch.cuda.current_device())
        if self._triton_ready and self._device == target:
            return

        self._clear_cuda_graphs()
        self._device = target
        self._triton_ready = False
        with (torch.cuda.device(self._device)
              if target.type == 'cuda' else nullcontext()):
            self.materialize_inference_weights(
                num_views=self.num_views,
                max_prompt_len=self.triton_max_prompt_len,
                chunk_size=self.n_action_steps,
                num_steps=self.num_steps,
                **({'triton_prompt_buckets': self.triton_prompt_buckets}
                   if self.triton_prompt_buckets is not None else {}))
        self._triton_ready = True

    def _init_buffers(self):
        nv = self.num_views
        enc = self._encoder_seq_len
        dec = self._decoder_seq_len
        num_kv_layers = max(self._num_encoder_layers, self._num_decoder_layers)
        bf = torch.bfloat16
        dev = self._device

        img = self._vit_image_size
        np_ = self._vit_num_patches
        vh = self._vit_hidden
        vi = self._vit_intermediate
        eh = self._enc_hidden
        ei = self._enc_intermediate
        dh = self._dec_hidden
        di = self._dec_intermediate
        hd = self._head_dim
        nkv = self._num_kv_heads
        ad = self._action_dim

        def qk_buffer(rows, *batch_dims):
            # matmul_abT_scale loads complete 32-row tiles from Q and K.
            padded_rows = (rows + 31) // 32 * 32
            storage = torch.zeros(*batch_dims, padded_rows, hd,
                                  dtype=bf, device=dev)
            return storage[..., :rows, :]

        self._triton_bufs = {
            'observation_images_normalized':
            torch.zeros(nv, img, img, 3, dtype=bf, device=dev),
            'vision_x':
            torch.zeros(nv, np_, vh, dtype=bf, device=dev),
            'vision_x_norm':
            torch.zeros(nv, np_, vh, dtype=bf, device=dev),
            'vision_QKV':
            torch.zeros(nv, np_, 3 * vh, dtype=bf, device=dev),
            'vision_hidden':
            torch.zeros(nv, np_, vi, dtype=bf, device=dev),
            'encoder_rope_weights':
            torch.zeros(enc, hd, dtype=bf, device=dev),
            'encoder_x':
            torch.zeros(enc, eh, dtype=bf, device=dev),
            'encoder_x_norm':
            torch.zeros(enc, eh, dtype=bf, device=dev),
            'encoder_K':
            qk_buffer(enc + dec, num_kv_layers),
            'encoder_V':
            qk_buffer(enc + dec, num_kv_layers),
            'encoder_Q':
            qk_buffer(enc * nkv),
            'valid_encoder_len':
            torch.zeros((1, ), dtype=torch.int32, device=dev),
            'encoder_ctx_buf':
            torch.zeros(enc * nkv, hd, dtype=bf, device=dev),
            'decoder_rope_weights':
            torch.zeros(dec, hd, dtype=bf, device=dev),
            'decoder_x':
            torch.zeros(dec, dh, dtype=bf, device=dev),
            'decoder_action_buf':
            torch.zeros(dec, ad, dtype=bf, device=dev),
            'decoder_q_buf':
            qk_buffer(dec * nkv),
            'x_normed_buf':
            torch.zeros(dec, dh, dtype=bf, device=dev),
            'gate_buf':
            torch.zeros(dec, dh, dtype=bf, device=dev),
            'prefill_actions':
            torch.zeros((dec, ad), dtype=bf, device=dev),
            'prefill_mask':
            torch.zeros((dec, 1), dtype=bf, device=dev),
            'prefill_inv_mask':
            torch.ones((dec, 1), dtype=bf, device=dev),
            'diffusion_noise':
            torch.zeros(dec, ad, dtype=bf, device=dev),
        }
        bufs = self._triton_bufs
        weights = self._triton_weights
        for side, rows, intermediate in (('encoder', enc, ei), ('decoder', dec, di)):
            if side + '_ffn_down_w_fp8_nk' in weights:
                bufs[side + '_hidden_fp8'] = torch.empty(
                    rows, intermediate, dtype=torch.float8_e4m3fn, device=dev)
            elif side + '_ffn_down_block_w' not in weights:
                bufs[side + '_hidden'] = torch.zeros(rows, intermediate, dtype=bf, device=dev)
        if self.kernel_backend != 'triton_legacy':
            self._init_fp8_buffers()
            self._init_block_buffers()
            bufs['encoder_gate_up_buf'] = torch.empty(
                enc, 2 * ei, dtype=bf, device=dev)
            bufs['decoder_gate_up_buf'] = torch.empty(
                dec, 2 * di, dtype=bf, device=dev)
            if (dh, hd, nkv) != (1024, 256, 8) or 'decoder_qkv_input' in bufs or 'decoder_attn_qkv_packed' in bufs:
                bufs['decoder_qkv_buf'] = torch.empty(
                    dec, (nkv + 2) * hd, dtype=bf, device=dev)
            bufs['decoder_ctx_buf'] = torch.empty(
                dec * nkv, hd, dtype=bf, device=dev)
            bufs['decoder_proj_buf'] = torch.empty(
                dec, dh, dtype=bf, device=dev)
            if (eh, hd, nkv) != (2048, 256, 8) or 'encoder_qkv_input' in bufs or 'encoder_attn_qkv_packed' in bufs:
                bufs['encoder_qkv_buf'] = torch.empty(
                    enc, (nkv + 2) * hd, dtype=bf, device=dev)
            if hd == 256 and dec * nkv <= 512:
                bufs['decoder_attn_split_buf'] = torch.empty(
                    DECODER_KV_SPLITS * dec * nkv * (2 + hd),
                    dtype=torch.float32, device=dev)
        else:
            bufs['vision_x_split_k_buf'] = torch.zeros(
                nv * np_ * vh * 4, dtype=torch.float32, device=dev)
            bufs['decoder_x_buf'] = torch.zeros(dec, dh, dtype=bf, device=dev)
            bufs['decoder_time_emb'] = torch.zeros(
                dec, dh, dtype=bf, device=dev)
        if self.kernel_backend == 'triton_legacy' or hd != 256:
            for name, rows, keys in (('encoder', enc * nkv, enc),
                                     ('decoder', dec * nkv, enc + dec)):
                bufs[f'{name}_logits_buf'] = torch.zeros(
                    rows, keys, dtype=torch.float32, device=dev)
                bufs[f'{name}_attn_buf'] = torch.zeros(
                    rows, keys, dtype=bf, device=dev)

    def _init_fp8_buffers(self):
        bufs, weights = self._triton_bufs, self._triton_weights
        dev = self._device
        dtype = torch.float8_e4m3fn
        for side, norm_key, up, ctx_width in (
                ('vision', 'vision_x_norm', 'ffn_up', self._vit_hidden),
                ('encoder', 'encoder_x_norm', 'ffn_gate_up', self._num_kv_heads * self._head_dim),
                ('decoder', 'x_normed_buf', 'ffn_gate_up', self._num_kv_heads * self._head_dim)):
            quantized = {linear for linear in ('attn_qkv', 'attn_o', up, 'ffn_down')
                         if f'{side}_{linear}_w_fp8_nk' in weights}
            if not quantized:
                continue
            if 'fp8_one' not in bufs:
                bufs['fp8_one'] = torch.ones((), dtype=torch.float32, device=dev)
            norm = bufs[norm_key].view(-1, bufs[norm_key].shape[-1])
            rows = norm.shape[0]
            for stage in ('x', 'ctx', 'hidden'):
                bufs[f'{side}_{stage}_scale'] = torch.empty(rows, dtype=torch.float32, device=dev)
            # Norm outputs have disjoint lifetimes at attention and FFN entry.
            norm_fp8 = torch.empty_like(norm, dtype=dtype) if {'attn_qkv', up} & quantized else None
            bufs[side + '_qkv_input'] = norm_fp8 if 'attn_qkv' in quantized else norm
            bufs[side + '_ffn_input'] = norm_fp8 if up in quantized else norm
            if 'attn_o' in quantized:
                bufs[side + '_ctx_fp8'] = torch.empty(rows, ctx_width, dtype=dtype, device=dev)
            if side == 'vision':
                bufs['vision_proj_buf'] = torch.empty_like(norm)
                if 'ffn_down' in quantized:
                    bufs['vision_hidden_fp8'] = torch.empty(rows, self._vit_intermediate,
                                                           dtype=dtype, device=dev)

    def _init_block_buffers(self):
        bufs = self._triton_bufs
        for name, weight in self._triton_weights.items():
            if not name.endswith('_block_w'):
                continue
            name = name.removesuffix('_block_w')
            if name.startswith('encoder_'):
                rows = self._encoder_seq_len
            elif name.startswith('decoder_'):
                rows = self._decoder_seq_len
            else:
                rows = self.num_views * self._vit_num_patches
                if 'vision_proj_buf' not in bufs:
                    bufs['vision_proj_buf'] = torch.empty_like(bufs['vision_x'].flatten(0, 1))
            width = weight.shape[-1]
            nv = weight.dtype == torch.float4_e2m1fn_x2
            groups = triton.cdiv(width, 8 if nv else 32)
            bufs[name + '_packed'] = torch.empty(rows, width, dtype=weight.dtype, device=self._device)
            bufs[name + '_swizzled'] = torch.empty(
                round_up(rows, 128) * round_up(groups, 4), device=self._device,
                dtype=torch.float8_e4m3fn if nv else torch.float8_e8m0fnu)

    def _init_rope_table(self):
        head_dim = self._head_dim
        position_ids = torch.arange(
            self._encoder_seq_len + self._decoder_seq_len, device=self._device)
        inv_freq = 1.0 / (10000**(
            torch.arange(0, head_dim, 2, dtype=torch.float32,
                         device=self._device) / head_dim))
        k_phase = inv_freq[None, :] * position_ids[:, None]
        k_cos = torch.cos(k_phase).to(torch.bfloat16)
        k_sin = torch.sin(k_phase).to(torch.bfloat16)
        self._rope_table = torch.cat([k_cos[:, :, None], k_sin[:, :, None]],
                                     2).view(-1, head_dim)
        self._triton_bufs['encoder_rope_weights'].copy_(
            self._rope_table[:self._encoder_seq_len])

    def _get_decoder_rope_weights(self, prompt_len):
        start = self.num_views * self._vit_num_patches + prompt_len
        end = start + self._decoder_seq_len
        return self._rope_table[start:end]

    def _build_adarms_mod_bases(self):
        """Prepare modulation for denoising steps and the fixed RTC prefix."""
        weights = self._triton_weights
        in_w = weights['decoder_time_mlp_in_w'].float()
        in_b = weights['decoder_time_mlp_in_b'].float()
        out_w = weights['decoder_time_mlp_out_w'].float()
        out_b = weights['decoder_time_mlp_out_b'].float()

        def project_time(embedding):
            hidden = _swish(embedding.float() @ in_w + in_b)
            return _swish(hidden @ out_w + out_b)

        self._time_step_emb = torch.stack(
            [project_time(t) for t in weights['decoder_time_embeds']]).float()
        zero = torch.zeros(1, dtype=torch.float32, device=self._device)
        zero_embed = _posemb_sincos_torch(zero, self.proj_width)[0]
        self._time_zero_emb = project_time(zero_embed).float()

        def layer_mods(name):
            # Only one layer stack needs an FP32 copy at a time.
            w = weights[f'decoder_pre_{name}_norm_mod_w'].float()
            b = weights[f'decoder_pre_{name}_norm_mod_b'].float()
            steps = torch.einsum('sd,ldh->slh', self._time_step_emb, w) + b
            prefix = torch.einsum('d,ldh->lh', self._time_zero_emb, w) + b
            return steps.bfloat16(), prefix.bfloat16()

        (self._base_adarms_mod_attn_vec,
         self._base_adarms_mod_attn_t0) = layer_mods('attn')
        (self._base_adarms_mod_ffn_vec,
         self._base_adarms_mod_ffn_t0) = layer_mods('ffn')
        final_w = weights['decoder_final_norm_mod_w'].float()
        final_b = weights['decoder_final_norm_mod_b'].float()
        self._base_adarms_mod_final_vec = (
            self._time_step_emb @ final_w + final_b).bfloat16()
        self._base_adarms_mod_final_t0 = (
            self._time_zero_emb @ final_w + final_b).bfloat16()

    def _update_runtime_adarms_mods(self, prefill_len: int):
        '''
        update the runtime adarms mods to timestep=0
        '''
        self._triton_bufs['decoder_adarms_mod_attn'][:] = (
            self._base_adarms_mod_attn_vec[:, :, None, :])
        self._triton_bufs['decoder_adarms_mod_ffn'][:] = (
            self._base_adarms_mod_ffn_vec[:, :, None, :])
        self._triton_bufs['decoder_adarms_mod_final'][:] = (
            self._base_adarms_mod_final_vec[:, None, :])

        if prefill_len > 0:
            self._triton_bufs[
                'decoder_adarms_mod_attn'][:, :, :prefill_len, :] = (
                    self._base_adarms_mod_attn_t0[None, :, None, :])
            self._triton_bufs[
                'decoder_adarms_mod_ffn'][:, :, :prefill_len, :] = (
                    self._base_adarms_mod_ffn_t0[None, :, None, :])
            self._triton_bufs[
                'decoder_adarms_mod_final'][:, :prefill_len, :] = (
                    self._base_adarms_mod_final_t0[None, None, :])

    def _prepare_prefill(self, diffusion_noise, prefill_actions,
                         action_prefill_len):
        prefill_len = int(action_prefill_len or 0)
        prefill_len = max(0, min(prefill_len, self._decoder_seq_len))

        self._triton_bufs['prefill_actions'].zero_()
        self._triton_bufs['prefill_mask'].zero_()
        self._triton_bufs['prefill_inv_mask'].fill_(1)
        if prefill_len == 0:
            return 0
        if prefill_actions is None:
            raise ValueError('prefix_len > 0 requires prev_actions.')

        pref = torch.as_tensor(
            prefill_actions, device=self._device, dtype=torch.bfloat16)
        if pref.ndim == 3:
            pref = pref[0]
        if pref.shape[-1] < self._action_dim:
            pad = torch.zeros(
                pref.shape[0],
                self._action_dim - pref.shape[-1],
                dtype=torch.bfloat16,
                device=pref.device)
            pref = torch.cat([pref, pad], dim=-1)

        copy_len = min(prefill_len, int(pref.shape[0]), self._decoder_seq_len)
        self._triton_bufs['prefill_actions'][:copy_len].copy_(pref[:copy_len])
        self._triton_bufs['prefill_mask'][:copy_len].fill_(1)
        self._triton_bufs['prefill_inv_mask'][:copy_len].fill_(0)
        diffusion_noise[:copy_len].copy_(
            self._triton_bufs['prefill_actions'][:copy_len])
        return copy_len

    def _get_bucket_buffers(self, encoder_seq_len_b):
        """Views into the master allocation. The per-layer KV cache keeps its physical stride."""
        if encoder_seq_len_b == self._encoder_seq_len:
            return self._triton_bufs
        bufs = self._triton_bufs.copy()
        queries = encoder_seq_len_b * self._num_kv_heads
        for name, buf in self._triton_bufs.items():
            if name in ('encoder_logits_buf', 'encoder_attn_buf'):
                # The legacy kernels use the logical width as their row stride.
                bufs[name] = buf.view(-1)[:queries * encoder_seq_len_b].view(queries, encoder_seq_len_b)
            elif name in ('decoder_logits_buf', 'decoder_attn_buf'):
                keys = encoder_seq_len_b + self._decoder_seq_len
                bufs[name] = buf.view(-1)[:buf.shape[0] * keys].view(buf.shape[0], keys)
            elif name in ('encoder_Q', 'encoder_ctx_buf'):
                bufs[name] = buf[:queries]
            elif name.startswith('encoder_') and name.endswith('_swizzled'):
                stride = buf.numel() // round_up(self._encoder_seq_len, 128)
                bufs[name] = buf[:round_up(encoder_seq_len_b, 128) * stride]
            elif name.startswith('encoder_') and name not in ('encoder_K', 'encoder_V'):
                bufs[name] = buf[:encoder_seq_len_b]
        return bufs

    def _run_forward(self, mode='full', encoder_seq_len_b=None, bucket_bufs=None):
        enc = self._encoder_seq_len if encoder_seq_len_b is None else encoder_seq_len_b
        bufs = self._get_bucket_buffers(enc) if bucket_bufs is None else bucket_bufs
        pi05rtc_model(self._triton_weights, bufs, self.num_views,
                      enc, self._num_vit_layers,
                      self._num_encoder_layers, self._num_decoder_layers,
                      self._num_steps, self.kernel_backend, self._num_vit_heads, mode)

    def _build_cuda_graph(self, mode='full', bucket_prompt_len=None):
        bucket = self._max_prompt_len if bucket_prompt_len is None else bucket_prompt_len
        enc = self.num_views * self._vit_num_patches + bucket
        bufs = self._get_bucket_buffers(enc)
        with torch.cuda.device(self._device):
            print(f'[Triton Inference] Recording CUDA Graph ({mode}, bucket {bucket}) ...')
            for _ in range(3):
                self._run_forward(mode, enc, bufs)
            torch.cuda.synchronize(self._device)

            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            with torch.cuda.graph(graph, stream=stream):
                self._run_forward(mode, enc, bufs)
            torch.cuda.synchronize(self._device)

            self._cuda_graphs[mode, bucket] = self._cuda_graph = graph
            self._cuda_graph_ready = True

    def _triton_forward(self,
                        images_nhwc,
                        prompt_embeds,
                        prompt_len,
                        diffusion_noise,
                        prev_actions=None,
                        prefix_len: int = 0,
                        mode='full'):
        """Refresh live inputs after capture, then replay the selected stages."""
        cpu = self._device.type == 'cpu' and self.kernel_backend in ('mxfp8', 'nvfp4')
        with (nullcontext() if cpu else torch.cuda.device(self._device)):
            bufs = self._triton_bufs
            start = self.num_views * self._vit_num_patches
            if mode == 'reuse_prefill':
                bucket = self._cached_prefill_bucket
            else:
                bucket = self._select_prompt_bucket(prompt_len)
                self._cached_prefill_bucket = self._cached_prompt_len = None
                if mode == 'full':
                    self._has_cached_vision = False
            key = (mode, bucket)
            if not cpu and key not in self._cuda_graphs:
                if mode == 'full' and bucket == self._max_prompt_len:
                    self._build_cuda_graph()
                else:
                    self._build_cuda_graph(mode, bucket)
            self._cuda_graph = self._cuda_graphs.get(key, self._cuda_graph)

            if mode == 'full':
                bufs['observation_images_normalized'].copy_(images_nhwc)
            if mode != 'reuse_prefill':
                bufs['encoder_x'][start:start + prompt_len].copy_(prompt_embeds)
                bufs['encoder_x'][start + prompt_len:start + bucket].zero_()
                bufs['valid_encoder_len'].fill_(start + prompt_len)
                bufs['decoder_rope_weights'].copy_(self._get_decoder_rope_weights(prompt_len))
            bufs['diffusion_noise'].copy_(diffusion_noise)
            prefill_len = self._prepare_prefill(bufs['diffusion_noise'],
                                                prev_actions, prefix_len)
            self._update_runtime_adarms_mods(prefill_len)
            if cpu:
                self._run_forward(mode, start + bucket)
            else:
                self._cuda_graph.replay()
            if mode != 'reuse_prefill':
                self._has_cached_vision = True
                self._cached_prefill_bucket = bucket
                self._cached_prompt_len = prompt_len
            return bufs['diffusion_noise']

    def predict_action(self,
                       images=None,
                       lang_tokens=None,
                       states=None,
                       img_masks=None,
                       lang_masks=None,
                       past_key_values=None,
                       noise=None,
                       prev_actions=None,
                       prefix_len: int = 0,
                       rtc_config: dict = None,
                       *args,
                       _prompt_len: int | None = None,
                       _images_nhwc_bf16=None,
                       reuse_vision: bool = False,
                       reuse_prefill: bool = False,
                       reset_history: bool = False,
                       **kwargs):
        if reset_history:
            self.reset_inference_cache()
        if not self._triton_ready:
            target = (states.device if states is not None and states.device.type == 'cuda'
                      else self._device)
            self.prepare_for_inference(target)

        config = rtc_config or {}
        mode = 'full'
        if reuse_prefill or config.get('reuse_prefill'):
            if self._cached_prefill_bucket is not None:
                mode = 'reuse_prefill'
        elif (reuse_vision or config.get('reuse_vision')) and self._has_cached_vision:
            mode = 'reuse_vision'

        images_nhwc = _images_nhwc_bf16
        if mode == 'full' and images_nhwc is None:
            if images is None:
                raise ValueError('Full inference requires images or _images_nhwc_bf16')
            pixels = images.unflatten(1, (-1, 3))[0]
            images_nhwc = pixels.permute(0, 2, 3, 1).to(
                device=self._device, dtype=torch.bfloat16, memory_format=torch.contiguous_format)
        lang_emb, prompt_len = None, self._cached_prompt_len
        if mode != 'reuse_prefill':
            if lang_tokens is None:
                raise ValueError('Language prefill requires lang_tokens')
            if _prompt_len is not None:
                prompt_len = int(_prompt_len)
            elif lang_masks is not None:
                prompt_len = int(lang_masks[0].sum().item())
            else:
                prompt_len = int(lang_tokens.shape[1])
            self._select_prompt_bucket(prompt_len)
            if prompt_len > lang_tokens.shape[1]:
                raise ValueError(f'prompt_len ({prompt_len}) exceeds token width ({lang_tokens.shape[1]})')
            embed = self.llm_backbone.embed_tokens
            prompt_tokens = lang_tokens[0, :prompt_len].to(embed.weight.device, non_blocking=True)
            lang_emb = embed(prompt_tokens)
            lang_emb = (lang_emb * math.sqrt(lang_emb.shape[-1])).to(device=self._device, dtype=torch.bfloat16)

        chunk_size = self.n_action_steps
        if noise is None:
            noise_t = self.sample_noise(
                (1, chunk_size, self.max_action_dim),
                self._device)[0].to(torch.bfloat16)
        else:
            noise_t = noise[0].to(device=self._device, dtype=torch.bfloat16)
        if noise_t.shape[-1] < self._action_dim:
            pad = torch.zeros(
                noise_t.shape[0],
                self._action_dim - noise_t.shape[-1],
                dtype=torch.bfloat16,
                device=noise_t.device)
            noise_t = torch.cat([noise_t, pad], dim=-1)

        rtc_method = None
        if prev_actions is not None and prefix_len > 0 and rtc_config:
            if rtc_config.get('enabled', True):
                rtc_method = rtc_config.get('method', 'prefix')
        if rtc_method not in (None, 'none', 'prefix'):
            raise NotImplementedError(
                'PI05FlowMatchingRTCInference only supports prefix RTC.')

        denoised = self._triton_forward(
            images_nhwc,
            lang_emb,
            prompt_len,
            noise_t,
            prev_actions=prev_actions,
            prefix_len=prefix_len if rtc_method == 'prefix' else 0,
            mode=mode)
        result = denoised[:, :self.max_action_dim].unsqueeze(0).float()

        return result

    def _prepare_adarms_cond(self, num_steps):
        """Pre-compute sinusoidal time embeddings for each step."""
        dt = -1.0 / num_steps
        time_val = torch.tensor(1.0, dtype=torch.float32, device=self._device)
        min_period = 4e-3
        max_period = 4.0
        fraction = torch.linspace(
            0.0, 1.0, self.proj_width // 2, dtype=torch.float32,
            device=self._device)
        period = min_period * (max_period / min_period)**fraction
        time_embs = []
        for _ in range(num_steps):
            sinusoid_input = (
                time_val.unsqueeze(-1) * (1.0 / period).unsqueeze(0) * 2 *
                math.pi)
            emb = torch.cat(
                [torch.sin(sinusoid_input),
                 torch.cos(sinusoid_input)], dim=-1)
            time_embs.append(emb.to(torch.bfloat16))
            time_val = time_val + dt
        return torch.cat(time_embs, dim=0)

    def _materialize_gemma_weights(self, gemma, role):
        cfg = gemma.config
        if (self.kernel_backend != 'triton_legacy' and
                (cfg.num_attention_heads, cfg.head_dim) != (8, 256)):
            # The shared Gemma packer calls its RoPE formatter with 8x256
            # defaults. Override those on a shallow copy sharing the weights.
            format_rope = gemma._apply_rope_format_conversion
            gemma = copy(gemma)
            gemma._apply_rope_format_conversion = partial(
                format_rope, head_dim=cfg.head_dim,
                num_heads_q=cfg.num_attention_heads)
        return gemma.materialize_weights(role=role)

    def _prepare_block_weights(self, weights):
        panthera = (self._enc_hidden, self._enc_intermediate, self._num_encoder_layers,
                    self._vit_hidden, self._vit_intermediate, self._num_vit_layers) == (
                        2048, 16384, 18, 1152, 4304, 27)
        rotation = self._nvfp4_rotation if panthera else 64
        signs = self._nvfp4_ffn_sign_seeds if panthera else None
        scales = self.nvfp4_activation_scales
        if scales is None and panthera:
            scales = PANTHERA_ACTIVATION_SCALES
        for side, layers in (('vision', self._num_vit_layers), ('encoder', self._num_encoder_layers),
                             ('decoder', self._num_decoder_layers)):
            up = 'ffn_up' if side == 'vision' else 'ffn_gate_up'
            sources = {key: weights.pop(side + '_' + key + '_w')
                       for key in ('attn_qkv', 'attn_o', 'ffn_up', 'ffn_down')}
            if side != 'vision':
                sources['ffn_gate'] = weights.pop(side + '_ffn_gate_w')

            def read_layer(i):
                row = {'attn_qkv': sources['attn_qkv'][i].T}
                if side == 'encoder' and i + 1 == layers:
                    return row
                row.update(attn_o=sources['attn_o'][i].T, ffn_down=sources['ffn_down'][i].T)
                row[up] = (sources['ffn_up'][i].T if side == 'vision' else
                           torch.cat((sources['ffn_gate'][i].T, sources['ffn_up'][i].T)))
                return row

            formats = projection_formats(side, self.kernel_backend, self.nvfp4_scope, self._mxfp8_vision)
            packed = pack_block_stack(side, layers, read_layer, formats, rotation, self._nvfp4_equilibrate,
                                      scales, signs, self._nvfp4_power_of_two_global,
                                      self._nvfp4_weight_scale_gains if panthera else None)
            if side == 'vision':
                for linear, norm in (('attn_qkv', 'attn'), ('ffn_up', 'ffn')):
                    inv = packed.pop('vision_' + linear + '_inv_smooth', None)
                    if inv is not None:
                        for suffix in ('w', 'b'):
                            key = f'vision_pre_{norm}_norm_{suffix}'
                            weights[key] = (weights[key].float() * inv).bfloat16()
            weights.update(packed)

    def _supports_native_blocks(self):
        return (self._device.type == 'cuda'
                and torch.cuda.get_device_capability(self._device) == (12, 0)
                and self._vit_hidden % 64 == 0 and self.num_views * self._vit_num_patches % 64 == 0
                and all(width % 16 == 0 for width in (
                    self._vit_hidden, self._vit_intermediate, self._enc_hidden, self._enc_intermediate,
                    self._dec_hidden, self._dec_intermediate, self._head_dim)))

    def _switch_block_device(self):
        """Restore native packs after a CPU visit, or convert the first CPU pack."""
        native = self._supports_native_blocks()
        weights = self._triton_weights
        if native == ('encoder_attn_qkv_block_w' in weights):
            return
        if native and getattr(self, '_saved_block_weights', None) is not None:
            self._triton_weights, self._saved_block_weights = self._saved_block_weights, None
            return
        cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in weights.items()}
        if native:
            for side in ('encoder', 'decoder'):
                gate, up = cpu.pop(side + '_ffn_gate_up_w').chunk(2, dim=-1)
                cpu[side + '_ffn_gate_w'], cpu[side + '_ffn_up_w'] = gate, up
            for name in ('decoder_attn_qkv', 'decoder_attn_o'):
                if name + '_w_t' in cpu:
                    cpu[name + '_w'] = cpu.pop(name + '_w_t').transpose(1, 2)
            self._prepare_block_weights(cpu)
            self._triton_weights = cpu
            return

        # Keep the exact native bytes on the host during portable execution.
        # This avoids a second quantization when moving back to Blackwell.
        self._saved_block_weights = cpu
        portable = cpu.copy()
        for side, width, intermediate in (('vision', self._vit_hidden, self._vit_intermediate),
                                          ('encoder', self._enc_hidden, self._enc_intermediate),
                                          ('decoder', self._dec_hidden, self._dec_intermediate)):
            for linear in projection_formats(side, self.kernel_backend, self.nvfp4_scope, self._mxfp8_vision):
                name = side + '_' + linear
                bank = cpu.get(name + '_block_w', cpu.get(name + '_w_fp8_nk'))
                if bank is None:
                    continue
                k = intermediate if linear == 'ffn_down' else width
                if linear == 'attn_o' and side != 'vision':
                    k = self._num_kv_heads * self._head_dim
                transpose = side == 'decoder' and (linear == 'attn_o' or (
                    linear == 'attn_qkv' and (width, self._head_dim, self._num_kv_heads) != (1024, 256, 8)))
                n = bank.shape[1]
                shape = (n, k) if transpose else (k, n)
                dense = torch.empty(len(bank), *shape, dtype=torch.bfloat16)
                for i in range(len(bank)):
                    nk = unpack_block_matrix(cpu, name, i, k)
                    dense[i].copy_(nk if transpose else nk.T)
                for suffix in ('_block_w', '_block_scales', '_inv_smooth', '_gx', '_rotation',
                               '_alpha', '_w_fp8_nk', '_scale'):
                    portable.pop(name + suffix, None)
                portable[name + ('_w_t' if transpose else '_w')] = dense
        self._triton_weights = portable

    def _prepare_cublas_weights(self, weights):
        """Pack on CPU once. The final encoder layer only populates K/V."""
        if self.kernel_backend in ('mxfp8', 'nvfp4') and self._supports_native_blocks():
            self._prepare_block_weights(weights)
            return
        active = max(0, self._num_encoder_layers - 1)
        quantize_prefill = self.kernel_backend in ('fp8', 'fp8_prefill')
        fused_decoder_qkv = (self._dec_hidden, self._head_dim, self._num_kv_heads) == (1024, 256, 8)

        def pack(name, layers, fp8, *, transpose=False, parts=()):
            stacks = [weights.pop(key + '_w') for key in parts or (name,)]
            k = stacks[0].shape[1]
            n = sum(w.shape[2] for w in stacks)
            if fp8 and k % 16 == 0 and n % 16 == 0:
                weights[name + '_w_fp8_nk'], weights[name + '_scale'] = (
                    _quantize_fp8_weights(stacks, layers))
            elif parts:
                weights[name + '_w'] = torch.cat([w[:layers] for w in stacks], dim=-1)
            elif transpose:
                weights[name + '_w_t'] = stacks[0][:layers].transpose(1, 2).contiguous()
            elif layers < stacks[0].shape[0]:
                # A leading slice still owns the unused last layer's storage.
                weights[name + '_w'] = stacks[0][:layers].clone(memory_format=torch.contiguous_format)
            else:
                weights[name + '_w'] = stacks[0].contiguous()

        if quantize_prefill:
            for linear in ('attn_qkv', 'attn_o', 'ffn_up', 'ffn_down'):
                pack('vision_' + linear, self._num_vit_layers, True)
        for side, layers, fp8 in (('encoder', active, quantize_prefill),
                                  ('decoder', self._num_decoder_layers, self.kernel_backend == 'fp8')):
            pack(side + '_attn_qkv', self._num_encoder_layers if side == 'encoder' else layers,
                 fp8, transpose=side == 'decoder' and not fused_decoder_qkv)
            pack(side + '_attn_o', layers, fp8, transpose=side == 'decoder')
            pack(side + '_ffn_gate_up', layers, fp8,
                 parts=(side + '_ffn_gate', side + '_ffn_up'))
            pack(side + '_ffn_down', layers, fp8)

    def _move_triton_weights_to_cuda(self):
        for key, value in self._triton_weights.items():
            if not torch.is_tensor(value):
                continue
            if (self.kernel_backend != 'triton_legacy' and value.ndim == 2
                    and not value.is_contiguous() and value.T.is_contiguous()):
                value = value.T.to(self._device).T
            else:
                value = value.contiguous().to(self._device)
            self._triton_weights[key] = value

    def _release_eager_modules(self):
        modules = (self.vision_backbone, self.llm_backbone.layers,
                   self.llm_backbone.norm, self.llm_expert, self.projector,
                   self.action_in_proj, self.action_out_proj, self.time_mlp_in,
                   self.time_mlp_out)
        had_cuda_weights = any(p.is_cuda for module in modules
                               for p in module.parameters())
        for module in modules:
            module.to('meta')
        if had_cuda_weights:
            torch.cuda.empty_cache()

    def _offload_eager_modules_to_cpu(self):
        self._release_eager_modules()

    def _materialize_action_time_weights(self) -> dict:
        weights = {}
        weights.update(
            self.action_in_proj.materialize_weights('decoder_action_in_proj'))
        # Scale in FP32 before the single BF16 rounding for each step count.
        output = self.action_out_proj.projector
        self._raw_action_out_proj_w = (
            output.weight.detach().float().T.contiguous().cpu())
        self._raw_action_out_proj_b = output.bias.detach().to(
            device='cpu', dtype=torch.float32, copy=True)
        weights.update(
            self.time_mlp_in.materialize_weights('decoder_time_mlp_in'))
        weights.update(
            self.time_mlp_out.materialize_weights('decoder_time_mlp_out'))
        return weights

    def set_num_steps(self, num_steps: int) -> None:
        """Switch denoising schedules using the materialized weights."""
        if num_steps <= 0:
            raise ValueError(f'num_steps must be positive, got {num_steps}')
        self.num_steps = num_steps
        if self._num_steps == num_steps:
            return
        self._num_steps = num_steps
        if self._triton_ready:
            self._init_denoising_steps()

    def _init_denoising_steps(self):
        num_steps = self._num_steps
        self._triton_ready = False
        self._clear_cuda_graphs()
        scale = -1.0 / float(num_steps)
        weights = self._triton_weights
        weights['decoder_action_out_proj_w'] = (
            (self._raw_action_out_proj_w * scale).bfloat16().to(self._device))
        weights['decoder_action_out_proj_b'] = (
            (self._raw_action_out_proj_b * scale).bfloat16().to(self._device))
        weights['decoder_time_embeds'] = self._prepare_adarms_cond(num_steps)

        layer_shape = (num_steps, self._num_decoder_layers,
                       self._decoder_seq_len, self._dec_style_dim)
        for key in ('decoder_adarms_mod_attn', 'decoder_adarms_mod_ffn'):
            self._triton_bufs[key] = torch.empty(
                layer_shape, dtype=torch.bfloat16, device=self._device)
        self._triton_bufs['decoder_adarms_mod_final'] = torch.empty(
            (num_steps, self._decoder_seq_len, self._dec_style_dim),
            dtype=torch.bfloat16, device=self._device)
        self._build_adarms_mod_bases()
        self._update_runtime_adarms_mods(0)
        self._triton_ready = True

    def materialize_inference_weights(self, num_views, max_prompt_len,
                                      chunk_size, num_steps,
                                      triton_prompt_buckets: tuple[int, ...] | list[int] | None = None):
        """Collect weights and build the Triton pipeline.

        Args:
            num_views (int): The number of views.
            max_prompt_len (int): The maximum prompt length.
            chunk_size (int): The chunk size.
            num_steps (int): Denoising steps.
        """
        # Vision dimensions (from SigLIP config)
        vit_cfg = self.vision_backbone.vision.vision_model.config
        self._vit_image_size = vit_cfg.image_size
        self._vit_num_patches = (vit_cfg.image_size // vit_cfg.patch_size)**2
        self._vit_hidden = vit_cfg.hidden_size
        self._vit_intermediate = vit_cfg.intermediate_size
        self._num_vit_layers = vit_cfg.num_hidden_layers
        self._num_vit_heads = vit_cfg.num_attention_heads

        # Encoder dimensions (from Gemma backbone config)
        enc_cfg = self.llm_backbone.config
        self._enc_hidden = enc_cfg.hidden_size
        self._enc_intermediate = enc_cfg.intermediate_size
        self._num_encoder_layers = len(self.llm_backbone.layers)

        # Decoder dimensions (from Gemma expert config)
        dec_cfg = self.llm_expert.config
        self._dec_hidden = dec_cfg.hidden_size
        self._dec_intermediate = dec_cfg.intermediate_size
        self._dec_style_dim = 3 * self._dec_hidden
        self._num_decoder_layers = len(self.llm_expert.layers)

        # Shared attention dimensions
        self._head_dim = enc_cfg.head_dim
        # Historical name for the query heads sharing a single K/V head.
        self._num_kv_heads = enc_cfg.num_attention_heads
        self._action_dim = self.max_action_dim
        if self.kernel_backend != 'triton_legacy':
            if (enc_cfg.num_key_value_heads != 1
                    or dec_cfg.num_key_value_heads != 1):
                raise ValueError('RTC cuBLAS attention requires one K/V head')
            if (dec_cfg.head_dim != self._head_dim
                    or dec_cfg.num_attention_heads != self._num_kv_heads):
                raise ValueError('RTC encoder and decoder must share '
                                 'head_dim and num_attention_heads')

        encoder_seq_len = num_views * self._vit_num_patches + max_prompt_len
        self._prompt_buckets = self._resolve_prompt_buckets(max_prompt_len, triton_prompt_buckets)
        if encoder_seq_len + chunk_size > 1024:
            raise ValueError(
                f'Prefix and suffix length ({encoder_seq_len} + {chunk_size}) '
                'exceeds the softmax kernel limit of 1024 tokens')
        if num_steps <= 0:
            raise ValueError(f'num_steps must be positive, got {num_steps}')

        self.num_views = num_views
        self.num_steps = self._num_steps = num_steps
        self.triton_max_prompt_len = self._max_prompt_len = max_prompt_len
        self._encoder_seq_len = encoder_seq_len
        self.n_action_steps = self._decoder_seq_len = chunk_size
        self._triton_ready = False
        # A device change can reuse the fused weights after eager release.
        if not self._triton_weights:
            weights = self.vision_backbone.materialize_weights()
            weights.update(self._materialize_gemma_weights(self.llm_backbone,
                                                          'llm'))
            weights.update(self._materialize_gemma_weights(self.llm_expert,
                                                          'expert'))
            weights.update(self.projector.materialize_weights(
                prefix='encoder_multi_modal_projector'))
            weights.update(self._materialize_action_time_weights())
            if self.kernel_backend != 'triton_legacy':
                self._prepare_cublas_weights(weights)
            self._triton_weights = weights
        elif self.kernel_backend in ('mxfp8', 'nvfp4'):
            self._switch_block_device()
        self._move_triton_weights_to_cuda()
        self.llm_backbone.embed_tokens.to(
            device=self._device, dtype=torch.bfloat16)
        self._release_eager_modules()
        self._init_buffers()
        self._init_rope_table()
        self._init_denoising_steps()
