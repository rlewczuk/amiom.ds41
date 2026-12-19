# SPDX-License-Identifier: Apache-2.0
"""GPU/CPU exact DeepSeek-V4.1-Flash-1214 rounding, dequantization, GEMM, sparse attention, and Sinkhorn kernels.

Adapted from src/ttiom.ds41/python/src/ttiom/ref/{rounding,quant,kernels}.py to run natively on ROCm GPUs
(gfx1201, 32 GiB VRAM) with query/tile-chunked sparse attention and BF16 WMMA / FP32 GEMMs.
"""

import torch
import torch.nn.functional as F

_E4M3_MAX = 448.0
_E2M1_MAX = 6.0

_E2M1_VALUES_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
# convert.py L13-15: code 8 decodes to +0.0 for weights
_FP4_TABLE_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_CONST_CACHE: dict[torch.device, dict[str, torch.Tensor]] = {}


def _consts(device: torch.device) -> dict[str, torch.Tensor]:
    table = _CONST_CACHE.get(device)
    if table is None:
        table = {
            "inv448": torch.tensor(1.0 / 448.0, dtype=torch.float32, device=device),
            "inv6": torch.tensor(1.0 / 6.0, dtype=torch.float32, device=device),
            "floor_fp8_e8m0": torch.tensor(1e-4, dtype=torch.float32, device=device),
            "floor_fp4_e8m0": torch.tensor(6.0 * 2.0**-126, dtype=torch.float32, device=device),
            "floor_fp4_e4m3": torch.tensor(6.0 * 2.0**-9, dtype=torch.float32, device=device),
            "six": torch.tensor(6.0, dtype=torch.float32, device=device),
            "e2m1_values": torch.tensor(_E2M1_VALUES_LIST, dtype=torch.float32, device=device),
            "fp4_table": torch.tensor(_FP4_TABLE_LIST, dtype=torch.float32, device=device),
        }
        _CONST_CACHE[device] = table
    return table


# --- Activation rounding (exact match to kernel.py act_quant / fp4_act_quant)


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    if x.dtype != torch.bfloat16:
        raise TypeError(f"expected a bfloat16 input, got {x.dtype}")
    if x.shape[-1] % block != 0:
        raise ValueError(f"last dimension {x.shape[-1]} is not a multiple of the block {block}")
    return x.float().unflatten(-1, (-1, block))


def _amax(xb: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
    return torch.maximum(xb.abs().amax(dim=-1), floor)


def _pow2_ceil(p: torch.Tensor) -> torch.Tensor:
    """fast_pow2(fast_log2_ceil(p)) of kernel.py on fp32 bits: a subnormal p gives 2^-126."""
    bits = p.view(torch.int32)
    k = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((k + 127) << 23).view(torch.float32)


def _e4m3_codes(q: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE FP32 -> E4M3FN round-to-nearest-even with sign of zero preserved and clamp to +-448.

    Implemented in pure FP32/INT32 bit arithmetic so CPU and ROCm gfx1201 produce identical bytes across all
    edge cases (-0.0, subnormals, and round-to-even ties) regardless of ROCm float8 cast semantics.
    """
    clamped = q.clamp(-_E4M3_MAX, _E4M3_MAX)
    bits = clamped.view(torch.int32)
    sign = ((bits >> 24) & 0x80).to(torch.uint8)
    abs_bits = bits & 0x7FFFFFFF
    exp = (abs_bits >> 23) & 0xFF
    mant = abs_bits & 0x7FFFFF

    # Normal E4M3 range: fp32 exp >= 121 (value >= 2^-6). Bias shift: 127 - 7 = 120.
    # Round 23-bit mantissa to 3-bit mantissa (shift 20), round-to-nearest-even:
    # tie bit = 1 << 19, sticky = lower 19 bits, lsb = (mant >> 20) & 1.
    norm_round = mant + 0x7FFFF + ((mant >> 20) & 1)
    norm_code = ((exp - 120) << 3) + (norm_round >> 20)
    # Clamp max finite E4M3 code to 0x7E (448.0); clamp(-448, 448) guarantees exp<=135 and mant<=0x600000
    norm_code = norm_code.clamp(0, 0x7E)

    # Subnormal E4M3 range: 2^-9 * (0..7) = 0..7/512, i.e. fp32 exp in [117, 120] (and < 117 rounds to 0).
    # Multiply |x| by 512.0 (exact power of two) and round to nearest even integer in [0, 8].
    # If it rounds to 8 (= 2^-6), that is E4M3 code 0x08 (smallest normal 1.0 * 2^-6), which matches!
    sub_code = (clamped.abs() * 512.0).round().to(torch.int32).clamp(0, 8)

    code = torch.where(exp >= 121, norm_code, sub_code).to(torch.uint8)
    return sign | code


def _e4m3_to_float(code: torch.Tensor) -> torch.Tensor:
    return code.view(torch.float8_e4m3fn).float()


def _e2m1_codes(q: torch.Tensor) -> torch.Tensor:
    """E2M1 nibbles of fp32 q, round to nearest even, sign bit 8."""
    magnitude = torch.nan_to_num(q.abs(), nan=_E2M1_MAX, posinf=_E2M1_MAX).clamp(max=_E2M1_MAX)
    code = torch.where(
        magnitude < 2.0,
        (magnitude * 2.0).round(),
        torch.where(magnitude < 4.0, magnitude.round() + 2.0, (magnitude * 0.5).round() + 4.0),
    ).to(torch.uint8)
    return code | (torch.signbit(q).to(torch.uint8) * 8)


def _result(xshape: torch.Size, values: torch.Tensor, s: torch.Tensor, code: torch.Tensor):
    y = (values * s.unsqueeze(-1)).bfloat16()
    return y.reshape(xshape), s, code.reshape(xshape)


def fp8_e8m0(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """act_quant with ue8m0 scales: returns (y_bf16, scale_f32, code_u8)."""
    c = _consts(x.device)
    xb = _blocks(x, block)
    s = _pow2_ceil(_amax(xb, c["floor_fp8_e8m0"]) * c["inv448"])
    code = _e4m3_codes(xb / s.unsqueeze(-1))
    return _result(x.shape, _e4m3_to_float(code), s, code)


def fp4_e8m0(x: torch.Tensor, block: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4_act_quant with E8M0 scales: returns (y_bf16, scale_f32, code_u8)."""
    c = _consts(x.device)
    xb = _blocks(x, block)
    s = _pow2_ceil(_amax(xb, c["floor_fp4_e8m0"]) * c["inv6"])
    code = _e2m1_codes(xb / s.unsqueeze(-1))
    return _result(x.shape, c["e2m1_values"][code.long()], s, code)


def fp4_e4m3(x: torch.Tensor, block: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp4_act_quant with E4M3 scales: returns (y_bf16, scale_f32, code_u8)."""
    c = _consts(x.device)
    xb = _blocks(x, block)
    s_code = _e4m3_codes(_amax(xb, c["floor_fp4_e4m3"]) / c["six"])
    s = _e4m3_to_float(s_code)
    code = _e2m1_codes(xb / s.unsqueeze(-1))
    return _result(x.shape, c["e2m1_values"][code.long()], s, code)


# --- Quantization / dequantization helpers


def _bytes(x: torch.Tensor, allowed: tuple[torch.dtype, ...]) -> torch.Tensor:
    if x.dtype not in allowed:
        raise TypeError(f"expected one of {allowed}, got {x.dtype}")
    return x.view(torch.uint8)


def unpack_fp4(p: torch.Tensor) -> torch.Tensor:
    """[..., K/2] packed E2M1 (int8, u8, or float4_e2m1fn_x2) -> fp32 [..., K], low nibble first."""
    b = _bytes(p, (torch.uint8, torch.int8, torch.float4_e2m1fn_x2))
    codes = torch.stack([b & 0x0F, b >> 4], dim=-1).flatten(-2)
    return _consts(p.device)["fp4_table"][codes.long()]


def e8m0_to_float(s: torch.Tensor) -> torch.Tensor:
    """E8M0 (float8_e8m0fnu or u8) -> fp32, exact."""
    return _bytes(s, (torch.uint8, torch.float8_e8m0fnu)).view(torch.float8_e8m0fnu).float()


def e4m3_to_float(x: torch.Tensor) -> torch.Tensor:
    """E4M3 (float8_e4m3fn, u8, or int8) -> fp32, exact."""
    return _bytes(x, (torch.uint8, torch.int8, torch.float8_e4m3fn)).view(torch.float8_e4m3fn).float()


def _scale_to_float(s: torch.Tensor) -> torch.Tensor:
    return s if s.dtype == torch.float32 else e8m0_to_float(s)


def _expand_scale(s: torch.Tensor, shape: torch.Size, block: tuple[int, int]) -> torch.Tensor:
    (br, bc), (r, c) = block, shape[-2:]
    if s.shape != (*shape[:-2], -(-r // br), -(-c // bc)):
        raise ValueError(f"scale shape {tuple(s.shape)} does not match {tuple(shape)} in blocks of {block}")
    s_f32 = _scale_to_float(s)
    return s_f32.repeat_interleave(br, dim=-2).repeat_interleave(bc, dim=-1)[..., :r, :c]


def dequant_fp8(w: torch.Tensor, scale: torch.Tensor, block: tuple[int, int] = (32, 32)) -> torch.Tensor:
    """E4M3 weight * E8M0 block scale -> bf16 (exact)."""
    v = e4m3_to_float(w)
    return (v * _expand_scale(scale, v.shape, block)).bfloat16()


def dequant_fp4(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 weight [..., R, C/2] * E8M0 scale [..., R, C/32] -> bf16 [..., R, C] (exact)."""
    v = unpack_fp4(w)
    return (v * _expand_scale(scale.unsqueeze(-2), v.unsqueeze(-2).shape, (1, 32)).squeeze(-2)).bfloat16()


def _scale_as(scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float8_e8m0fnu:
        return (scale.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)
    return scale.to(dtype)


# --- kernel.py drop-in functions


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
):
    N = x.size(-1)
    assert N % block_size == 0
    if scale_fmt is None:
        raise NotImplementedError("act_quant without scale_fmt is not supported")
    y, scale, code = fp8_e8m0(x, block_size)
    if inplace:
        x.copy_(y)
        return x
    return code.view(torch.float8_e4m3fn), _scale_as(scale, scale_dtype)


def matmul(a: torch.Tensor, b: torch.Tensor, *, fp32: bool = False) -> torch.Tensor:
    """a [..., K] @ b [N, K]^T -> bf16 [..., N].

    On CUDA uses BF16 WMMA (with hardware FP32 accumulation) unless `fp32=True`; on CPU uses FP32 matmul.
    E4M3*E8M0 and E2M1*E8M0 dequantized operands are exact in BF16.
    """
    k = a.size(-1)
    if not fp32 and a.is_cuda:
        c = F.linear(a.bfloat16().reshape(-1, k), b.bfloat16())
        return c.view(*a.shape[:-1], b.size(0))
    c = a.float().reshape(-1, k) @ b.float().T
    return c.bfloat16().view(*a.shape[:-1], b.size(0))


def fp8_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    block_size: int = 128,
    *,
    fp32: bool = False,
) -> torch.Tensor:
    """C[..., N] = A_fp8[..., K] @ B_fp8[N, K]^T."""
    assert a.is_contiguous() and b.is_contiguous(), "Input tensors must be contiguous"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "Scaling factor tensors must be contiguous"
    assert block_size in (32, 128)
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert K % block_size == 0
    assert a_s.numel() == M * (K // block_size)
    assert b_s.shape == ((N + block_size - 1) // block_size, K // block_size)
    a_deq = dequant_fp8(a.view(M, K), a_s.view(M, -1), (1, block_size))
    b_deq = dequant_fp8(b, b_s, (block_size, block_size))
    return matmul(a_deq, b_deq, fp32=fp32).view(*a.shape[:-1], N)


def fp4_gemm(
    a: torch.Tensor,
    a_s: torch.Tensor,
    b: torch.Tensor,
    b_s: torch.Tensor,
    scale_dtype: torch.dtype = torch.float32,
    act_block_size: int = 128,
    *,
    fp32: bool = False,
) -> torch.Tensor:
    """C[..., N] = A_fp8[..., K] @ B_fp4[N, K]^T."""
    assert a.is_contiguous() and b.is_contiguous(), "Input tensors must be contiguous"
    assert a_s.is_contiguous() and b_s.is_contiguous(), "Scaling factor tensors must be contiguous"
    K = a.size(-1)
    M = a.numel() // K
    N = b.size(0)
    assert act_block_size in (32, 128)
    assert K % act_block_size == 0
    assert a_s.numel() == M * (K // act_block_size)
    assert b_s.shape == (N, K // 32)
    a_deq = dequant_fp8(a.view(M, K), a_s.view(M, -1), (1, act_block_size))
    b_deq = dequant_fp4(b, b_s)
    return matmul(a_deq, b_deq, fp32=fp32).view(*a.shape[:-1], N)


def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    *,
    q_chunk: int = 256,
) -> torch.Tensor:
    """Tiled online-softmax sparse attention matching kernel.py L310-403.

    Tiles over both query chunks (`q_chunk`) and 64-wide KV blocks so peak VRAM stays < 60 MiB even at
    m = 17,000 or 262,144 while preserving exact online-softmax tile order and P-to-bf16 rounding.
    """
    b, m, h, d = q.shape
    n = kv.shape[1]
    if topk_idxs.numel() and ((topk_idxs < -1) | (topk_idxs >= n)).any():
        raise IndexError(f"topk_idxs must lie in [-1, {n})")
    block = 64
    pad = -topk_idxs.shape[-1] % block
    if pad:
        topk_padded = torch.cat([topk_idxs, topk_idxs.new_full((b, m, pad), -1)], dim=-1)
    else:
        topk_padded = topk_idxs
    k_total = topk_padded.shape[-1]
    scale = torch.tensor(softmax_scale, dtype=torch.float32, device=q.device)
    sink = attn_sink.float().view(1, 1, h)
    batch_idx = torch.arange(b, device=q.device).view(b, 1, 1)

    out = torch.empty((b, m, h, d), dtype=torch.bfloat16, device=q.device)
    for start in range(0, m, q_chunk):
        end = min(start + q_chunk, m)
        mc = end - start
        qc = q[:, start:end].float()
        tc = topk_padded[:, start:end]

        scores_max = torch.full((b, mc, h), -1e30, dtype=torch.float32, device=q.device)
        sum_exp = torch.zeros((b, mc, h), dtype=torch.float32, device=q.device)
        acc = torch.zeros((b, mc, h, d), dtype=torch.float32, device=q.device)

        for t in range(0, k_total, block):
            tile_idx = tc[:, :, t : t + block]
            mask = tile_idx != -1
            safe_idx = tile_idx.masked_fill(~mask, 0).long()
            # Gather in bf16 first, cast tile to fp32, mask -1 slots to 0 so non-finite kv[0] cannot leak.
            kv_tile = kv[batch_idx, safe_idx].float().masked_fill_(~mask.unsqueeze(-1), 0.0)
            # [b, mc, h, d] @ [b, mc, d, block] -> [b, mc, h, block]
            scores = torch.matmul(qc, kv_tile.transpose(-1, -2))
            scores = scores.masked_fill(~mask.unsqueeze(2), float("-inf")) * scale
            scores_max_prev = scores_max
            scores_max = torch.maximum(scores_max_prev, scores.amax(dim=-1))
            alpha = torch.exp(scores_max_prev - scores_max)
            p = torch.exp(scores - scores_max.unsqueeze(-1))
            sum_exp = sum_exp * alpha + p.sum(dim=-1)
            # kernel.py L377: P is rounded to bf16 before P @ V; sum_exp sums fp32 P.
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p.bfloat16().float(), kv_tile)

        sum_exp = sum_exp + torch.exp(sink - scores_max)
        out[:, start:end] = (acc / sum_exp.unsqueeze(-1)).bfloat16()
    return out


def _sinkhorn_normalize(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    x = x.softmax(-1) + eps
    x = x / (x.sum(-2, keepdim=True) + eps)
    for _ in range(repeat - 1):
        x = x / (x.sum(-1, keepdim=True) + eps)
        x = x / (x.sum(-2, keepdim=True) + eps)
    return x


def _split_mixes(
    mixes: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc: int, post_mult: float, eps: float
):
    a, b = mixes.shape[:2]
    scale_vec = torch.cat([scale[0].expand(hc), scale[1].expand(hc), scale[2].expand(hc * hc)])
    mixes = mixes * scale_vec + base
    pre = mixes[:, :, :hc].sigmoid() + eps
    post = mixes[:, :, hc : 2 * hc].sigmoid() * post_mult
    comb = mixes[:, :, 2 * hc :].view(a, b, hc, hc)
    return pre, post, comb


def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """fp32 mixes [b, s, (2 + hc) * hc] -> (pre [b, s, hc], post [b, s, hc], comb [b, s, hc, hc])."""
    pre, post, comb = _split_mixes(mixes, hc_scale, hc_base, hc_mult, 2.0, eps)
    return pre, post, _sinkhorn_normalize(comb, sinkhorn_iters, eps)
