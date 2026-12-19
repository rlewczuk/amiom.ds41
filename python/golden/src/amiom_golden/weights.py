# SPDX-License-Identifier: Apache-2.0
"""Checkpoint configuration, layout, tokenizer adapter, and layer-streamed weight loader."""

import json
import mmap
import os
import re
import struct
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tokenizers
import torch
from safetensors import safe_open

from amiom_golden import kernels


@dataclass
class ModelArgs:
    """DeepSeek-V4.1-Flash model configuration matching inference/config.json."""

    max_batch_size: int = 4
    max_seq_len: int = 4096
    temperature: float = 1
    dtype: Literal["bf16", "fp8"] = "fp8"
    expert_dtype: Literal["fp4"] | None = "fp4"
    vocab_size: int = 129280
    dim: int = 1024
    moe_inter_dim: int = 1024
    n_layers: int = 5
    n_mtp_layers: int = 1
    n_heads: int = 16
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.0
    swiglu_limit: float = 0.0
    q_lora_rank: int = 256
    head_dim: int = 128
    rope_head_dim: int = 32
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 256
    window_size: int = 128
    compress_ratios: tuple[int, ...] = (0, 2, 2, 1, 1, 0)
    kv_source_layers: tuple[int, ...] = (1, 3)
    index_source_layers: tuple[int, ...] = (1, 3)
    compress_rope_theta: float = 40000.0
    original_seq_len: int = 0
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 16
    index_head_dim: int = 64
    index_topk: int = 64
    candidate_source_layer: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = ()
    engram_num_embeddings: tuple[int, ...] = ()
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 0
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 544 * 544
    vision_max_wh_ratio: int | None = None
    image_token_id: int = 129264
    dspark_block_size: int = 0
    dspark_noise_token_id: int = 0
    dspark_target_layer_ids: tuple[int, ...] = ()
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 0
    dspark_n_activated_experts: int = 0


def load_config(checkpoint_dir: Path | str) -> ModelArgs:
    root = Path(checkpoint_dir)
    cfg_path = root / "inference" / "config.json"
    if not cfg_path.is_file():
        cfg_path = root / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return ModelArgs(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})


class Tokenizer:
    """HF `tokenizers` adapter matching PreTrainedTokenizerFast's subset used by engram.py."""

    def __init__(self, backend: tokenizers.Tokenizer, path: Path | None = None):
        self.backend_tokenizer = backend
        self.path = path

    @classmethod
    def from_file(cls, path: Path | str) -> "Tokenizer":
        p = Path(path)
        return cls(tokenizers.Tokenizer.from_file(str(p)), p)

    def __len__(self) -> int:
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)

    def encode(self, text: str) -> list[int]:
        return self.backend_tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.backend_tokenizer.decode(ids, skip_special_tokens=False)


def _ceil32(n: int) -> int:
    return -(-n // 32)


def checkpoint_layout(args: ModelArgs) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Every Backbone tensor of the checkpoint for `args`: name -> (safetensors dtype, stored shape)."""
    if args.dtype != "fp8" or args.expert_dtype != "fp4":
        raise ValueError(f"expected fp8/fp4 checkpoint, got {args.dtype}/{args.expert_dtype}")
    layout: dict[str, tuple[str, tuple[int, ...]]] = {}

    def bf16(name, *shape):
        layout[name] = ("BF16", shape)

    def f32(name, *shape):
        layout[name] = ("F32", shape)

    def fp8(stem, r, c):
        layout[f"{stem}.weight"] = ("F8_E4M3", (r, c))
        layout[f"{stem}.scale"] = ("F8_E8M0", (_ceil32(r), _ceil32(c)))

    def fp4(stem, r, c):
        if c % 32:
            raise ValueError(f"{stem}: FP4 needs whole 32-blocks along {c}")
        layout[f"{stem}.weight"] = ("I8", (r, c // 2))
        layout[f"{stem}.scale"] = ("F8_E8M0", (r, c // 32))

    d, inter, hc = args.dim, args.moe_inter_dim, args.hc_mult
    hd, q, o = args.head_dim, args.q_lora_rank, args.o_groups * args.o_lora_rank
    m = (2 + hc) * hc
    bf16("embed.weight", args.vocab_size, d)
    for layer, ratio in enumerate(args.compress_ratios[: args.n_layers]):
        p = f"layers.{layer}."
        bf16(p + "attn_norm.weight", d)
        bf16(p + "ffn_norm.weight", d)
        for part in ("attn", "ffn"):
            f32(p + f"hc_{part}_fn", m, hc * d)
            f32(p + f"hc_{part}_base", m)
            f32(p + f"hc_{part}_scale", 3)
        f32(p + "attn.attn_sink", args.n_heads)
        fp8(p + "attn.wq_a", q, d)
        fp8(p + "attn.wq_b", args.n_heads * hd, q)
        fp8(p + "attn.wkv", hd, d)
        fp8(p + "attn.wo_a", o, args.n_heads * hd // args.o_groups)
        fp8(p + "attn.wo_b", d, o)
        bf16(p + "attn.q_norm.weight", q)
        bf16(p + "attn.kv_norm.weight", hd)
        kv_source = layer in args.kv_source_layers
        if kv_source:
            bf16(p + "attn.compressor.wkv.weight", hd, d)
            bf16(p + "attn.compressor.norm.weight", hd)
            if ratio > 1:
                bf16(p + "attn.compressor.wgate.weight", hd, d)
        if layer in args.index_source_layers:
            fp8(p + "attn.indexer.wq_b", args.index_n_heads * args.index_head_dim, q)
            bf16(p + "attn.indexer.weights_proj.weight", args.index_n_heads, d)
            if kv_source:
                bf16(p + "attn.indexer.wk.weight", args.index_head_dim, hd)
                bf16(p + "attn.indexer.k_norm.weight", args.index_head_dim)
        e = args.n_routed_experts
        bf16(p + "ffn.gate.weight", e, d)
        f32(p + "ffn.gate.bias", e)
        f32(p + "ffn.gate.bias_vl", e)
        for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
            fp8(p + f"ffn.shared_experts.{w}", r, c)
        for expert in range(e):
            for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
                fp4(p + f"ffn.experts.{expert}.{w}", r, c)
    for layer, rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        p, ehd = f"layers.{layer}.engram.", args.engram_head_dim
        if ehd % 32:
            raise ValueError(f"engram_head_dim {ehd} is not a multiple of 32")
        layout[p + "embed.weight"] = ("F8_E4M3", (rows, ehd))
        layout[p + "embed.scale"] = ("F8_E8M0", (rows, ehd // 32))
        fp8(p + "wkv", d * (hc + 1), (args.engram_max_ngram_size - 1) * args.engram_n_heads * ehd)
        bf16(p + "q_weight", hc, d)
        bf16(p + "k_weight", hc, d)
    bf16("head.weight", args.vocab_size, d)
    bf16("norm.weight", d)
    return layout


def _dtypes(fp8: list[str], fp4: list[str], bf16: list[str], f32: list[str]) -> dict[str, str]:
    table = {n: "BF16" for n in bf16} | {n: "F32" for n in f32}
    for stem, dtype in [(s, "F8_E4M3") for s in fp8] + [(s, "I8") for s in fp4]:
        table[f"{stem}.weight"] = dtype
        table[f"{stem}.scale"] = "F8_E8M0"
    return table


_DTYPES = _dtypes(
    fp8=[
        *(f"layers.L.attn.{w}" for w in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")),
        "layers.L.attn.indexer.wq_b",
        *(f"layers.L.ffn.shared_experts.{w}" for w in ("w1", "w2", "w3")),
        "layers.L.engram.embed",
        "layers.L.engram.wkv",
    ],
    fp4=[f"layers.L.ffn.experts.E.{w}" for w in ("w1", "w2", "w3")],
    bf16=[
        "embed.weight",
        "head.weight",
        "norm.weight",
        "layers.L.attn_norm.weight",
        "layers.L.ffn_norm.weight",
        "layers.L.attn.q_norm.weight",
        "layers.L.attn.kv_norm.weight",
        *(f"layers.L.attn.compressor.{w}.weight" for w in ("wkv", "norm", "wgate")),
        *(f"layers.L.attn.indexer.{w}.weight" for w in ("weights_proj", "wk", "k_norm")),
        "layers.L.ffn.gate.weight",
        "layers.L.engram.q_weight",
        "layers.L.engram.k_weight",
    ],
    f32=[
        *(f"layers.L.hc_{part}_{t}" for part in ("attn", "ffn") for t in ("fn", "base", "scale")),
        "layers.L.attn.attn_sink",
        "layers.L.ffn.gate.bias",
        "layers.L.ffn.gate.bias_vl",
    ],
)


def checkpoint_dtype(name: str) -> str:
    pattern = re.sub(r"^layers\.\d+\.", "layers.L.", name)
    pattern = re.sub(r"\.experts\.\d+\.", ".experts.E.", pattern)
    if pattern not in _DTYPES:
        raise KeyError(f"{name} is not a Backbone tensor of the checkpoint")
    return _DTYPES[pattern]


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    if size == 0:
        return b""
    first = os.pread(fd, size, offset)
    if len(first) == size:
        return first
    if not first:
        raise EOFError(f"unexpected EOF reading {size} bytes at offset {offset}")
    buf = bytearray(size)
    buf[: len(first)] = first
    done = len(first)
    while done < size:
        chunk = os.pread(fd, size - done, offset + done)
        if not chunk:
            raise EOFError(f"unexpected EOF after {done}/{size} bytes at offset {offset}")
        buf[done : done + len(chunk)] = chunk
        done += len(chunk)
    return bytes(buf)


def _fp8_block(weight: tuple[int, ...], scale: tuple[int, ...]) -> tuple[int, int]:
    for b in (32, 128):
        if scale == (-(-weight[0] // b), -(-weight[1] // b)):
            return b, b
    raise ValueError(f"no 32x32 or 128x128 block maps weight {weight} to scale {scale}")


class CheckpointSource:
    """Layer-streamed checkpoint reader with 2-shard LRU `safe_open` and `mmap`+`MADV_RANDOM` Engram rows.

    When `cache_dense_cpu=True`, compact raw dense tensors (non-expert, non-engram-table) are cached in CPU RAM
    (~6.6 GiB for 40-layer 1214) so multi-step decode avoids re-reading dense weights over NFS while keeping
    GPU VRAM bounded to one block at a time.
    """

    MAX_OPEN_SHARDS = 2

    def __init__(self, dir: Path | str, *, cache_dense_cpu: bool = False):
        self.dir = Path(dir)
        self.cache_dense_cpu = cache_dense_cpu
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.is_file():
            self._weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        else:
            single = self.dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no model.safetensors.index.json or model.safetensors in {self.dir}")
            with safe_open(str(single), framework="pt") as f:
                self._weight_map = {k: "model.safetensors" for k in f.keys()}
        self._shards: OrderedDict[str, object] = OrderedDict()
        self._dense_cache: dict[str, torch.Tensor] = {}
        self._engram: dict[int, tuple[mmap.mmap, np.ndarray, np.ndarray]] = {}

    def config(self) -> ModelArgs:
        return load_config(self.dir)

    def _stored(self, name: str) -> torch.Tensor:
        is_dense = self.cache_dense_cpu and ".experts." not in name and "engram.embed." not in name
        if is_dense and name in self._dense_cache:
            return self._dense_cache[name]
        shard = self._weight_map[name]
        if shard in self._shards:
            self._shards.move_to_end(shard)
        else:
            if len(self._shards) == self.MAX_OPEN_SHARDS:
                self._shards.popitem(last=False)
            self._shards[shard] = safe_open(str(self.dir / shard), framework="pt")
        t = self._shards[shard].get_tensor(name)
        if is_dense:
            t = t.clone()
            self._dense_cache[name] = t
        return t

    def tensor(self, name: str, *, device: torch.device | str | None = None) -> torch.Tensor:
        """Read and dequantize `name` onto `device` (default CPU)."""
        if name.endswith((".scale", "engram.embed.weight")) or name not in self._weight_map:
            raise KeyError(f"{name}: not a tensor() name of this checkpoint")
        dev = torch.device("cpu") if device is None else torch.device(device)
        w = self._stored(name)
        if w.dtype in (torch.bfloat16, torch.float32):
            return w.to(dev, copy=True)
        scale = self._stored(name.removesuffix(".weight") + ".scale")
        if w.dtype == torch.float8_e4m3fn:
            block = _fp8_block(tuple(w.shape), tuple(scale.shape))
            return kernels.dequant_fp8(w.to(dev), scale.to(dev), block)
        if w.dtype == torch.int8:
            return kernels.dequant_fp4(w.to(dev).view(torch.float4_e2m1fn_x2), scale.to(dev))
        raise TypeError(f"{name}: unexpected stored dtype {w.dtype}")

    def expert(
        self, layer: int, e: int, *, device: torch.device | str | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.tensor(f"layers.{layer}.ffn.experts.{e}.w1.weight", device=device),
            self.tensor(f"layers.{layer}.ffn.experts.{e}.w2.weight", device=device),
            self.tensor(f"layers.{layer}.ffn.experts.{e}.w3.weight", device=device),
        )

    def _engram_table(self, layer: int) -> tuple[np.ndarray, np.ndarray]:
        if layer not in self._engram:
            stem = f"layers.{layer}.engram.embed"
            path = self.dir / self._weight_map[f"{stem}.weight"]
            with open(path, "rb") as f:
                (length,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(length))
                mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            mapped.madvise(mmap.MADV_RANDOM)

            def view(name: str) -> np.ndarray:
                begin, end = header[name]["data_offsets"]
                return np.frombuffer(mapped, np.uint8, end - begin, 8 + length + begin).reshape(header[name]["shape"])

            self._engram[layer] = (mapped, view(f"{stem}.weight"), view(f"{stem}.scale"))
        _, table, scale = self._engram[layer]
        return table, scale

    def engram_rows_bulk(
        self, layer: int, unique_rows: np.ndarray, *, max_workers: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Gather unique Engram (weight_u8, scale_u8) rows via parallel `os.pread` (25x faster than mmap over NFS)."""
        stem = f"layers.{layer}.engram.embed"
        path = self.dir / self._weight_map[f"{stem}.weight"]
        fd = os.open(str(path), os.O_RDONLY)
        try:
            (length,) = struct.unpack("<Q", _pread_exact(fd, 8, 0))
            header = json.loads(_pread_exact(fd, length, 8))
            w_info, s_info = header[f"{stem}.weight"], header[f"{stem}.scale"]
            n_rows, w_dim = int(w_info["shape"][0]), int(w_info["shape"][1])
            s_dim = int(s_info["shape"][1])
            w_off = 8 + length + int(w_info["data_offsets"][0])
            s_off = 8 + length + int(s_info["data_offsets"][0])

            u = np.asarray(unique_rows, dtype=np.int64).reshape(-1)
            if u.size == 0:
                return np.empty((0, w_dim), dtype=np.uint8), np.empty((0, s_dim), dtype=np.uint8)
            if u.min() < 0 or u.max() >= n_rows:
                raise IndexError(f"Engram rows of layer {layer} must be in [0, {n_rows})")

            def _fetch(chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                n_c = len(chunk)
                w_buf = bytearray(n_c * w_dim)
                s_buf = bytearray(n_c * s_dim)
                w_mv, s_mv = memoryview(w_buf), memoryview(s_buf)
                for j, r in enumerate(chunk.tolist()):
                    wo = j * w_dim
                    so = j * s_dim
                    w_mv[wo : wo + w_dim] = _pread_exact(fd, w_dim, w_off + r * w_dim)
                    s_mv[so : so + s_dim] = _pread_exact(fd, s_dim, s_off + r * s_dim)
                return (
                    np.frombuffer(w_buf, dtype=np.uint8).reshape(n_c, w_dim),
                    np.frombuffer(s_buf, dtype=np.uint8).reshape(n_c, s_dim),
                )

            n_workers = min(max_workers, max(1, len(u)))
            if n_workers == 1 or len(u) < 512:
                return _fetch(u)
            parts = [p for p in np.array_split(u, n_workers) if len(p) > 0]
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                results = list(pool.map(_fetch, parts))
            return (
                np.concatenate([r[0] for r in results], axis=0),
                np.concatenate([r[1] for r in results], axis=0),
            )
        finally:
            os.close(fd)

    def engram_rows(
        self, layer: int, rows: torch.Tensor, *, device: torch.device | str | None = None
    ) -> torch.Tensor:
        """Gather unique Engram rows on host by byte range, transfer to `device`, and dequantize to bf16."""
        dev = torch.device("cpu") if device is None else torch.device(device)
        flat = rows.detach().cpu().reshape(-1).numpy()
        unique, inverse = np.unique(flat, return_inverse=True)
        if len(unique) >= 4096:
            w_arr, s_arr = self.engram_rows_bulk(layer, unique)
            w_u8 = torch.from_numpy(np.ascontiguousarray(w_arr)).to(dev)
            s_u8 = torch.from_numpy(np.ascontiguousarray(s_arr)).to(dev)
            ehd = w_arr.shape[1]
        else:
            table, scale = self._engram_table(layer)
            if flat.size and (flat.min() < 0 or flat.max() >= table.shape[0]):
                raise IndexError(f"Engram rows of layer {layer} must be in [0, {table.shape[0]})")
            w_u8 = torch.from_numpy(np.ascontiguousarray(table[unique])).to(dev)
            s_u8 = torch.from_numpy(np.ascontiguousarray(scale[unique])).to(dev)
            ehd = table.shape[1]
        values = kernels.dequant_fp8(w_u8, s_u8, block=(1, 32))
        inv = torch.from_numpy(np.ascontiguousarray(inverse)).to(dev)
        return values[inv].reshape(*rows.shape, ehd)

    def close(self) -> None:
        self._shards.clear()
        self._dense_cache.clear()
        maps = [mapped for mapped, _, _ in self._engram.values()]
        self._engram.clear()
        for mapped in maps:
            mapped.close()
