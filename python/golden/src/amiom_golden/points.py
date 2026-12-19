# SPDX-License-Identifier: Apache-2.0
"""Hook point metadata matching src/ttiom.ds41/python/src/ttiom/ref/points.py and dump.py."""

from collections.abc import Iterable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Point:
    name: str
    dtype: torch.dtype
    shape: tuple[str, ...]


_BF16, _F32, _I64, _I32, _BOOL = torch.bfloat16, torch.float32, torch.int64, torch.int32, torch.bool
_MIX = (("pre", ("T", "hc_mult")), ("post", ("T", "hc_mult")), ("comb", ("T", "hc_mult", "hc_mult")))

POINTS: dict[str, Point] = {
    p.name: p
    for p in [
        Point("engram.in", _BF16, ("T", "hc_mult", "dim")),
        Point("engram.hash", _I64, ("T", "n_hash_cols")),
        Point("engram.rows", _BF16, ("T", "n_hash_cols", "engram_head_dim")),
        Point("engram.kv", _BF16, ("T", "engram_kv")),
        Point("engram.gate", _F32, ("T", "hc_mult")),
        Point("in", _BF16, ("T", "hc_mult", "dim")),
        Point("attn.pre_mix", _F32, ("T", "hc_mult")),
        *(Point(f"attn.mix.{k}", _F32, s) for k, s in _MIX),
        Point("attn.x", _BF16, ("T", "dim")),
        Point("attn.qr", _BF16, ("T", "q_lora_rank")),
        Point("attn.q", _BF16, ("T", "n_heads", "head_dim")),
        Point("attn.kv", _BF16, ("T", "head_dim")),
        Point("attn.latent", _BF16, ("C", "head_dim")),
        Point("attn.compress_kv", _BF16, ("C", "head_dim")),
        Point("indexer.k", _BF16, ("C", "index_head_dim")),
        Point("indexer.q", _BF16, ("T", "index_n_heads", "index_head_dim")),
        Point("indexer.weights", _BF16, ("T", "index_n_heads")),
        Point("indexer.score", _F32, ("T", "Ctot")),
        Point("indexer.candidates", _BOOL, ("T", "Ctot")),
        Point("attn.topk", _I32, ("T", "WK")),
        Point("attn.o", _BF16, ("T", "n_heads", "head_dim")),
        Point("attn.o_a", _BF16, ("T", "o_groups", "o_lora_rank")),
        Point("attn.out", _BF16, ("T", "dim")),
        Point("attn.stream", _BF16, ("T", "hc_mult", "dim")),
        *(Point(f"ffn.mix.{k}", _F32, s) for k, s in _MIX),
        Point("ffn.x", _BF16, ("T", "dim")),
        Point("router.scores", _F32, ("T", "n_routed_experts")),
        Point("router.picks", _I64, ("T", "n_activated_experts")),
        Point("router.weights", _F32, ("T", "n_activated_experts")),
        Point("shared.out", _BF16, ("T", "dim")),
        Point("routed.h", _BF16, ("T", "n_activated_experts", "moe_inter_dim")),
        Point("routed.each", _BF16, ("T", "n_activated_experts", "dim")),
        Point("routed.out", _F32, ("T", "dim")),
        Point("ffn.out", _BF16, ("T", "dim")),
        Point("out", _BF16, ("T", "hc_mult", "dim")),
        Point("cache.window", _BF16, ("window_size", "head_dim")),
        Point("cache.compress_kv", _BF16, ("Ctot", "head_dim")),
        Point("cache.index_k", _BF16, ("Ctot", "index_head_dim")),
        Point("cache.kv_state", _F32, ("r", "head_dim")),
        Point("cache.score_state", _F32, ("r", "head_dim")),
        Point("ids", _I64, ("T",)),
        Point("embed", _BF16, ("T", "dim")),
        Point("final.x", _BF16, ("T", "dim")),
        Point("final.norm", _BF16, ("T", "dim")),
        Point("logits", _F32, ("Tp", "vocab_size")),
        Point("argmax", _I64, ("Tp",)),
    ]
}

POINT_SETS: dict[str, frozenset[str]] = {
    "all": frozenset(POINTS),
    "core": frozenset(
        {
            "in",
            "out",
            "attn.topk",
            "attn.out",
            "router.scores",
            "router.picks",
            "router.weights",
            "ffn.out",
            "engram.gate",
            "ids",
            "final.x",
            "final.norm",
            "logits",
            "argmax",
        }
    ),
}


def positional(name: str) -> bool:
    """Whether the point's leading dim is positions (T or Tp) and sliced by `last_n`."""
    return POINTS[name].shape[0] in ("T", "Tp")


def expand(names: Iterable[str]) -> frozenset[str]:
    out: set[str] = set()
    for n in names:
        if n in POINT_SETS:
            out.update(POINT_SETS[n])
        elif n in POINTS:
            out.add(n)
        else:
            raise ValueError(f"unknown point or set {n!r}")
    return frozenset(out)
