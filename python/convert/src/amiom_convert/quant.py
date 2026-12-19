# SPDX-License-Identifier: Apache-2.0
"""Checkpoint quantization decoders (FP8 E4M3, FP4 E2M1, UE8M0) and strict UE8M0 <= 246 validation."""

import numpy as np

# Maximum safe UE8M0 exponent byte so 448 * 2^(e - 127) stays finite in BF16/FP32.
MAX_SAFE_UE8M0 = 246


def _e4m3_table() -> np.ndarray:
    """Sign, 4 exponent bits (bias 7), 3 mantissa bits; 0x7F and 0xFF are NaN."""
    code = np.arange(256)
    sign = np.where(code & 0x80, -1.0, 1.0)
    exp, man = (code >> 3) & 0x0F, code & 0x07
    value = np.where(exp == 0, np.ldexp(man / 8, -6), np.ldexp(1 + man / 8, exp - 7))
    table = (sign * value).astype(np.float32)
    table[[0x7F, 0xFF]] = np.nan
    return table


def _e8m0_table() -> np.ndarray:
    """Byte e is 2^(e - 127), exact in fp32; 0xFF is NaN."""
    return np.append(np.ldexp(1.0, np.arange(255) - 127), np.nan).astype(np.float32)


# E2M1 codes 0..15; code 8 (-0) decodes to +0.
_E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)

E4M3 = _e4m3_table()
E8M0 = _e8m0_table()
FP4 = np.stack([_E2M1[np.arange(256) & 0x0F], _E2M1[np.arange(256) >> 4]], axis=-1)


def _bytes(x: np.ndarray) -> np.ndarray:
    if x.dtype not in (np.uint8, np.int8):
        raise TypeError(f"expected uint8 or int8 codes, got {x.dtype}")
    return x.view(np.uint8)


def validate_ue8m0(scales: np.ndarray, name: str = "", max_ue8m0: int = MAX_SAFE_UE8M0) -> None:
    """Reject any UE8M0 scale byte > max_ue8m0 (default 246) or 0xFF (NaN)."""
    s = _bytes(scales)
    if s.size == 0:
        return
    max_val = int(s.max())
    if max_val > max_ue8m0:
        prefix = f"{name}: " if name else ""
        if max_val == 0xFF:
            raise ValueError(f"{prefix}UE8M0 scale contains 0xFF (NaN; max allowed is {max_ue8m0})")
        raise ValueError(f"{prefix}UE8M0 scale byte {max_val} exceeds maximum safe value {max_ue8m0}")


def validate_fp8(weights: np.ndarray, name: str = "") -> None:
    """Reject any FP8 E4M3 NaN byte ((code & 0x7F) == 0x7F)."""
    w = _bytes(weights)
    if ((w & 0x7F) == 0x7F).any():
        prefix = f"{name}: " if name else ""
        raise ValueError(f"{prefix}FP8 E4M3 payload contains NaN (0x7F/0xFF)")


def e4m3_to_f32(x: np.ndarray) -> np.ndarray:
    return E4M3[_bytes(x)]


def e8m0_to_f32(x: np.ndarray) -> np.ndarray:
    return E8M0[_bytes(x)]


def fp4_to_f32(x: np.ndarray) -> np.ndarray:
    """[..., K/2] packed E2M1 bytes -> [..., K] float32, low nibble first."""
    b = _bytes(x)
    return FP4[b].reshape(*b.shape[:-1], -1)


def _expand_scale(scale: np.ndarray, shape: tuple[int, ...], block: tuple[int, int]) -> np.ndarray:
    """E8M0 block scales [..., ceil(R/br), ceil(C/bc)] -> float32 [..., R, C]."""
    (br, bc), (r, c) = block, shape[-2:]
    want = (*shape[:-2], -(-r // br), -(-c // bc))
    s = e8m0_to_f32(scale)
    if s.shape != want:
        raise ValueError(f"scale shape {s.shape} does not match {shape} in blocks of {block}: expected {want}")
    return s.repeat(br, axis=-2).repeat(bc, axis=-1)[..., :r, :c]


def dequant_fp8(w: np.ndarray, scale: np.ndarray, block: tuple[int, int] = (32, 32)) -> np.ndarray:
    """Dequantize F8_E4M3 [..., R, C] with 32x32 UE8M0 scales to float32."""
    v = e4m3_to_f32(w)
    return v * _expand_scale(scale, v.shape, block)


def dequant_fp4(w: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantize checkpoint-packed FP4 [..., R, C/2] with UE8M0 scales [..., R, C/32] to float32."""
    v = fp4_to_f32(w)
    return v * _expand_scale(scale[..., None, :], v[..., None, :].shape, (1, 32))[..., 0, :]


def dequant_mxfp4_blocks(raw: bytes | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Dequantize ggml block_mxfp4 bytes (17 B per 32 elements) to float32 `shape`."""
    if shape[-1] % 32 != 0:
        raise ValueError(f"MXFP4 shape {shape}: last dim must be a multiple of 32")
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
    scales = E8M0[blocks[:, 0]][:, None]  # [n_blocks, 1]
    packed = blocks[:, 1:]  # [n_blocks, 16]
    lo = _E2M1[packed & 0x0F]
    hi = _E2M1[(packed >> 4) & 0x0F]
    vals = np.concatenate([lo, hi], axis=-1) * scales
    return vals.reshape(shape)
