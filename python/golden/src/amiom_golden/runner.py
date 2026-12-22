# SPDX-License-Identifier: Apache-2.0
"""Unified GPU-native DeepSeek-V4.1-Flash-1214 runner: exact Model (with hooks) and layer-major ChunkedPrefill."""

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from sympy import isprime

from amiom_golden import kernels
from amiom_golden import points as _points
from amiom_golden.weights import CheckpointSource, ModelArgs, Tokenizer, checkpoint_dtype, checkpoint_layout

_QUANTIZED = ("F8_E4M3", "I8")


@dataclass(frozen=True)
class HookContext:
    layer: int | None
    phase: Literal["prefill", "decode"]
    start_pos: int


Hook = Callable[[HookContext, str, torch.Tensor], torch.Tensor | None]


class _Handle:
    def __init__(self, hooks: "_Hooks", entry: list):
        self._hooks = hooks
        self._entry = entry

    def remove(self) -> None:
        for i, entry in enumerate(self._hooks.entries):
            if entry is self._entry:
                del self._hooks.entries[i]
                return


class _Hooks:
    def __init__(self):
        self.entries: list[list] = []

    def add(self, fn: Hook, names: frozenset[str] | None) -> _Handle:
        entry = [fn, names]
        self.entries.append(entry)
        return _Handle(self, entry)

    def wants(self, name: str) -> bool:
        return any(names is None or name in names for _, names in self.entries)

    def fire(self, ctx: HookContext, name: str, value: torch.Tensor) -> torch.Tensor:
        for fn, names in self.entries:
            if names is not None and name not in names:
                continue
            got = fn(ctx, name, value)
            if got is None:
                continue
            if not isinstance(got, torch.Tensor) or got.shape != value.shape or got.dtype != value.dtype:
                what = (
                    type(got).__name__
                    if not isinstance(got, torch.Tensor)
                    else f"{got.dtype} {tuple(got.shape)}"
                )
                raise ValueError(
                    f"hook for {name} at layer {ctx.layer} returned {what}, not {value.dtype} {tuple(value.shape)}"
                )
            value = got.to(value.device).contiguous()
        return value


# --- Engram hashing (exact port of inference/engram.py)


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer: Tokenizer) -> tuple[list[int], int]:
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(values * 2 + 1, dtype=torch.int64))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args: ModelArgs) -> "EngramLayout | None":
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], args.engram_vocab_size - 1
                for _ in range(n_heads):
                    current = find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=args.engram_head_dim,
        )


_TOKEN_MAPS: dict[Path, tuple[list[int], int]] = {}


def compressed_token_map(tokenizer: Tokenizer) -> tuple[list[int], int]:
    path = getattr(tokenizer, "path", None)
    if path is None:
        return build_compressed_token_map(tokenizer)
    key = Path(path).resolve()
    if key not in _TOKEN_MAPS:
        _TOKEN_MAPS[key] = build_compressed_token_map(tokenizer)
    return _TOKEN_MAPS[key]


class NgramHash:
    """CPU int64 n-gram hash state across prefill and decode steps."""

    def __init__(self, args: ModelArgs, layout: EngramLayout, tokenizer: Tokenizer):
        self.layout = layout
        token_map, vocab_size = compressed_token_map(tokenizer)
        assert vocab_size == args.engram_compressed_vocab_size, (vocab_size, args.engram_compressed_vocab_size)
        self.pad_id = token_map[args.engram_pad_id]
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        self.primes = torch.tensor(layout.primes, dtype=torch.int64)
        self.offsets = torch.tensor(np.array(offsets), dtype=torch.int64)
        self.multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.token_map = torch.tensor(token_map, dtype=torch.int64)
        self.reset()

    def reset(self) -> None:
        self.history: torch.Tensor | None = None

    def __call__(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        ids_cpu = input_ids.detach().cpu().long()
        batch, seqlen = ids_cpu.shape
        compressed = self.token_map[ids_cpu]
        if start_pos == 0:
            history = compressed
        else:
            have = None if self.history is None else tuple(self.history.shape)
            if have != (batch, start_pos):
                raise ValueError(f"start_pos {start_pos} with B = {batch} does not continue history {have}")
            history = torch.cat([self.history, compressed], dim=1)
        self.history = history

        positions = torch.arange(start_pos, start_pos + seqlen, dtype=torch.int64).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = history.gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens_t = torch.stack(tokens, dim=-1)

        products = tokens_t.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


# --- Model math primitives


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    dtype = x.dtype if out_dtype is None else out_dtype
    xf = x.float()
    var = xf.square().mean(-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    return (weight * xf).to(dtype)


def precompute_freqs_cis(
    dim: int,
    start: int,
    end: int,
    original_seq_len: int,
    base: float,
    factor: float,
    beta_fast: float,
    beta_slow: float,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:

        def corrected_dim(rotations: float) -> float:
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1.0 - ramp
        freqs = freqs / factor * (1.0 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(start, end, dtype=torch.float32), freqs)
    cis = torch.polar(torch.ones_like(freqs), freqs)
    return cis if device is None else cis.to(device)


def apply_rotary_emb(x: torch.Tensor, rd: int, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    head, tail = x[..., :-rd], x[..., -rd:]
    t = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if t.ndim == 3:
        freqs_cis = freqs_cis.view(1, t.size(1), t.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, t.size(1), 1, t.size(-1))
    t = torch.view_as_real(t * freqs_cis).flatten(-2)
    return torch.cat([head, t.to(x.dtype)], dim=-1)


def get_window_topk_idxs(
    window_size: int, bsz: int, seqlen: int, start_pos: int, *, device: torch.device
) -> torch.Tensor:
    if start_pos == 0:
        end = torch.arange(seqlen, device=device).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=device)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat(
            [torch.arange(oldest, window_size, device=device), torch.arange(oldest, device=device)]
        )
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def _stable_topk(x: torch.Tensor, k: int, *, sorted: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic top-k breaking finite ties to lowest index (avoids ROCm GPU parallel topk non-determinism)."""
    lead = x.shape[:-1]
    if k == 0:
        return x.new_empty((*lead, 0)), torch.empty((*lead, 0), dtype=torch.int64, device=x.device)
    x2 = x.reshape(-1, x.size(-1))
    vals, idx = x2.topk(k, dim=-1, sorted=True)
    kth = vals[:, -1:]
    tied = kth.isfinite() & ((x2 >= kth).sum(dim=-1, keepdim=True) > k)
    if sorted and k > 1:
        tied = tied | ((vals[:, :-1] == vals[:, 1:]) & vals[:, :-1].isfinite()).any(dim=-1, keepdim=True)
    if tied.any():
        mask = tied.squeeze(-1)
        s_vals, s_idx = x2[mask].sort(dim=-1, descending=True, stable=True)
        vals = vals.clone()
        idx = idx.clone()
        vals[mask] = s_vals[:, :k]
        idx[mask] = s_idx[:, :k]
    return vals.view(*lead, k), idx.view(*lead, k)


def _select_candidate_block_indices(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top_values, top_indices = _stable_topk(scores, min(topk_blocks, num_blocks), sorted=True)
    return top_indices, top_values, num_blocks


def select_candidate_blocks(
    logits: torch.Tensor, compress_lens: torch.Tensor | int, topk_blocks: int, block_size: int
) -> torch.Tensor:
    width = logits.size(-1)
    top_indices, top_values, num_blocks = _select_candidate_block_indices(
        logits, compress_lens, topk_blocks, block_size
    )
    keep = torch.zeros((*logits.shape[:-1], num_blocks), dtype=torch.bool, device=logits.device)
    keep.scatter_(-1, top_indices, top_values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def make_identity_pre_mix(x: torch.Tensor, hc_mult: int) -> torch.Tensor:
    pre_mix = x.new_zeros(x.size(0), x.size(1), hc_mult, dtype=torch.float32)
    pre_mix[:, :, 0] = 1.0
    return pre_mix


def hc_pre(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    y = torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2)
    return y.to(x.dtype)


def hc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
    return y.type_as(x) if out_dtype is None else y.to(out_dtype)


def _apply_swiglu(
    gate: torch.Tensor, up: torch.Tensor, limit: float, weights: torch.Tensor | None, out_dtype: torch.dtype
) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    if limit > 0:
        u = torch.clamp(u, min=-limit, max=limit)
        g = torch.clamp(g, max=limit)
    h = F.silu(g) * u
    if weights is not None:
        h = weights * h
    return h.to(out_dtype)


def _read_weight(source: CheckpointSource, args: ModelArgs, name: str, device: torch.device) -> torch.Tensor:
    t = source.tensor(name, device=device)
    stored = checkpoint_dtype(name)
    fp32 = name == "head.weight" or (
        ".compressor.w" in name and args.compress_ratios[int(name.split(".")[1])] > 1
    )
    if stored == "F32" or fp32:
        return t.float()
    if stored == "BF16" or name.endswith("wo_a.weight"):
        return t.bfloat16()
    return t


def _quant_linear(x: torch.Tensor, name: str, w: torch.Tensor, *, fp32_matmul: bool) -> torch.Tensor:
    if checkpoint_dtype(name) in _QUANTIZED:
        x = kernels.fp8_e8m0(x, 32)[0]
        return kernels.matmul(x, w, fp32=fp32_matmul)
    return F.linear(x, w)


def _load_block_weights(
    source: CheckpointSource,
    args: ModelArgs,
    layout: Mapping[str, object],
    layer: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    prefix = f"layers.{layer}."
    names = [
        n
        for n in layout
        if n.startswith(prefix) and ".experts." not in n and not n.endswith((".scale", "bias_vl"))
    ]
    return {n.removeprefix(prefix): _read_weight(source, args, n, device) for n in names}


def _hc_mixes(
    x: torch.Tensor, w: Mapping[str, torch.Tensor], part: str, args: ModelArgs
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    xf = x.flatten(2).float()
    rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + args.norm_eps)
    mixes = F.linear(xf, w[f"hc_{part}_fn"]) * rsqrt
    return kernels.hc_split_sinkhorn(
        mixes, w[f"hc_{part}_scale"], w[f"hc_{part}_base"], args.hc_mult, args.hc_sinkhorn_iters, args.hc_eps
    )


def _apply_engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    weight: torch.Tensor,
    args: ModelArgs,
    *,
    on_gate: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    dim, hc_mult, eps = args.dim, args.hc_mult, args.norm_eps
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    h = x.float()
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if on_gate is not None:
        gate = on_gate(gate)
    return (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)


def _attn_output_proj(
    o: torch.Tensor,
    wo_a: torch.Tensor,
    wo_b: torch.Tensor,
    wo_b_name: str,
    args: ModelArgs,
    *,
    fp32_matmul: bool,
    on_o_a: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    bsz, seqlen = o.shape[:2]
    groups = args.o_groups
    o = kernels.fp8_e8m0(o.view(bsz, seqlen, groups, -1), 32)[0]
    o = torch.einsum("bsgd,grd->bsgr", o, wo_a.view(groups, args.o_lora_rank, -1))
    if on_o_a is not None:
        o = on_o_a(o)
    return _quant_linear(o.flatten(2), wo_b_name, wo_b, fp32_matmul=fp32_matmul)


def _route_gate(
    x_flat: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    args: ModelArgs,
    *,
    on_scores: Callable[[torch.Tensor], torch.Tensor] | None = None,
    on_picks: Callable[[torch.Tensor], torch.Tensor] | None = None,
    on_weights: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = F.linear(x_flat.float(), gate_weight.float()) / args.gate_temp
    if args.score_func == "softmax":
        scores = scores.softmax(dim=-1)
    elif args.score_func == "sigmoid":
        scores = scores.sigmoid()
    else:
        scores = F.softplus(scores).sqrt()
    if on_scores is not None:
        scores = on_scores(scores)
    _, indices = _stable_topk(scores + gate_bias, args.n_activated_experts, sorted=True)
    if on_picks is not None:
        indices = on_picks(indices)
    weights = scores.gather(1, indices)
    if args.norm_topk_prob and args.n_activated_experts > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * args.route_scale
    if on_weights is not None:
        weights = on_weights(weights)
    return weights, indices


def _expert_hidden(
    x: torch.Tensor,
    weights: torch.Tensor | None,
    w1: torch.Tensor,
    w3: torch.Tensor,
    names: Sequence[str],
    args: ModelArgs,
    *,
    fp32_matmul: bool,
) -> torch.Tensor:
    gate = _quant_linear(x, names[0], w1, fp32_matmul=fp32_matmul)
    up = _quant_linear(x, names[2], w3, fp32_matmul=fp32_matmul)
    return _apply_swiglu(gate, up, args.swiglu_limit, weights, x.dtype)


def _expert_mlp(
    x: torch.Tensor,
    weights: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    names: Sequence[str],
    args: ModelArgs,
    *,
    fp32_matmul: bool,
) -> torch.Tensor:
    h = _expert_hidden(x, weights, w1, w3, names, args, fp32_matmul=fp32_matmul)
    return _quant_linear(h, names[1], w2, fp32_matmul=fp32_matmul)


# --- Exact Model with hooks (selfcheck + s1/s2/c1/cs1/l1 capture + ~5K Teacher)


class _Call:
    def __init__(self, phase: Literal["prefill", "decode"], start_pos: int):
        self.phase = phase
        self.start_pos = start_pos
        self.bsz = 0
        self.seqlen = 0
        self.chunks: list[slice] = []
        self.compress_kv: torch.Tensor | None = None
        self.index_k: torch.Tensor | None = None
        self.topk_idxs: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None
        self.engram_hash: torch.Tensor | None = None


class _Layer:
    def __init__(self, model: "Model", layer: int):
        self.model = model
        self.layer = layer
        self.args = model.args
        self.prefix = f"layers.{layer}."
        self.w: dict[str, torch.Tensor] | None = None

    def load(self) -> None:
        if self.w is None:
            self.w = _load_block_weights(
                self.model.source, self.args, self.model._layout, self.layer, self.model.device
            )

    def unload(self) -> None:
        self.w = None

    def linear(self, x: torch.Tensor, key: str) -> torch.Tensor:
        assert self.w is not None
        return self.model._linear(x, self.prefix + key, self.w[key])

    def wants(self, name: str) -> bool:
        return self.model._hooks.wants(name)

    def fire(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        if not self.model._hooks.wants(name):
            return value
        return self.model._hooks.fire(HookContext(self.layer, call.phase, call.start_pos), name, value)


class Engram:
    _DENSE = ("wkv.weight", "q_weight", "k_weight")

    def __init__(self, layer: _Layer, layout: EngramLayout):
        self.L = layer
        self.index = layout.layer_ids.index(layer.layer)
        self.prefix = f"layers.{layer.layer}.engram."
        self.w: dict[str, torch.Tensor] | None = None

    def load(self) -> None:
        if self.w is None:
            self.w = {k: self.L.model._read(self.prefix + k) for k in self._DENSE}

    def unload(self) -> None:
        self.w = None

    def forward(self, call: _Call, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        L, model = self.L, self.L.model
        self.load()
        try:
            assert self.w is not None
            x = L.fire(call, "engram.in", x)
            h_ids = hash_ids[:, :, self.index].to(model.device).contiguous()
            h_ids = L.fire(call, "engram.hash", h_ids)
            rows = L.fire(call, "engram.rows", model.source.engram_rows(L.layer, h_ids, device=model.device))
            kv = model._linear(rows.flatten(-2), self.prefix + "wkv.weight", self.w["wkv.weight"])
            kv = L.fire(call, "engram.kv", kv)
            weight = self.w["q_weight"].float() * self.w["k_weight"].float()
            return _apply_engram_gate(
                x, kv, weight, L.args, on_gate=lambda gate: L.fire(call, "engram.gate", gate)
            )
        finally:
            if model.stream_weights:
                self.unload()


class Attention:
    def __init__(self, layer: _Layer):
        self.L = layer
        self.args = layer.args
        args = layer.args
        self.n_heads, self.head_dim, self.rd = args.n_heads, args.head_dim, args.rope_head_dim
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer.layer]
        self.softmax_scale = self.head_dim**-0.5
        if self.compress_ratio:
            self.rope = (args.original_seq_len, args.compress_rope_theta)
        else:
            self.rope = (0, args.rope_theta)
        lid = layer.layer
        self.is_kv_source = lid in args.kv_source_layers
        self.is_index_source = lid in args.index_source_layers
        self.owns_k = self.is_index_source and self.is_kv_source
        self.is_candidate_source = lid == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < lid
        self.reset()

    def reset(self) -> None:
        self.window: torch.Tensor | None = None
        self.compress_kv: torch.Tensor | None = None
        self.index_k: torch.Tensor | None = None
        self.kv_state: torch.Tensor | None = None
        self.score_state: torch.Tensor | None = None

    def _group_freqs(self, call: _Call, seqlen: int) -> torch.Tensor:
        ratio, start_pos = self.compress_ratio, call.start_pos
        table = self.L.model._freqs(self.rope, start_pos + seqlen)
        if start_pos == 0:
            return table[: seqlen - seqlen % ratio : ratio]
        return table[start_pos + 1 - ratio].unsqueeze(0)

    def _compressor(self, call: _Call, x: torch.Tensor) -> torch.Tensor | None:
        L, args = self.L, self.args
        assert L.w is not None
        bsz, seqlen, _ = x.size()
        ratio, dtype, start_pos = self.compress_ratio, x.dtype, call.start_pos
        norm = L.w["attn.compressor.norm.weight"]
        if ratio == 1:
            return rms_norm(F.linear(x, L.w["attn.compressor.wkv.weight"]), norm, args.norm_eps)

        xf = x.float()
        kv = F.linear(xf, L.w["attn.compressor.wkv.weight"])
        score = F.linear(xf, L.w["attn.compressor.wgate.weight"])
        if start_pos == 0:
            self.kv_state = torch.zeros(bsz, ratio, self.head_dim, dtype=torch.float32, device=x.device)
            self.score_state = torch.full(
                (bsz, ratio, self.head_dim), -torch.inf, dtype=torch.float32, device=x.device
            )
            should_compress = seqlen >= ratio
            remainder = seqlen % ratio
            cutoff = seqlen - remainder
            if remainder:
                kv, self.kv_state[:, :remainder] = kv.split([cutoff, remainder], dim=1)
                score, self.score_state[:, :remainder] = score.split([cutoff, remainder], dim=1)
            if not should_compress:
                return None
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            assert self.kv_state is not None and self.score_state is not None
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:, slot] = kv.squeeze(1)
            self.score_state[:, slot] = score.squeeze(1)
            if not should_compress:
                return None
            kv = (self.kv_state * self.score_state.softmax(dim=1)).sum(dim=1, keepdim=True)
        return rms_norm(kv.to(dtype), norm, args.norm_eps)

    def _index_keys(self, call: _Call, latent: torch.Tensor) -> None:
        L, args = self.L, self.args
        assert L.w is not None and self.index_k is not None
        k = rms_norm(
            F.linear(latent, L.w["attn.indexer.wk.weight"]), L.w["attn.indexer.k_norm.weight"], args.norm_eps
        )
        if k.size(1):
            k = apply_rotary_emb(k, self.rd, self._group_freqs(call, call.seqlen))
            k = kernels.fp4_e8m0(k, 32)[0]
        k = L.fire(call, "indexer.k", k)
        self.index_k = torch.cat([self.index_k, k], dim=1)

    def _indexer(self, call: _Call, x: torch.Tensor, qr: torch.Tensor, offset: int) -> torch.Tensor:
        L, args = self.L, self.args
        assert L.w is not None and call.index_k is not None
        bsz, seqlen, _ = x.size()
        ratio, start_pos = self.compress_ratio, call.start_pos
        end_pos = start_pos + seqlen
        dev = x.device
        freqs = L.model._freqs(self.rope, end_pos)[start_pos:end_pos]

        q = L.linear(qr, "attn.indexer.wq_b.weight").unflatten(-1, (args.index_n_heads, args.index_head_dim))
        q = apply_rotary_emb(q, self.rd, freqs)
        q = kernels.fp4_e8m0(q, 32)[0]
        q = L.fire(call, "indexer.q", q)

        index_k = call.index_k[:, : end_pos // ratio]
        scale = args.index_head_dim**-0.5 * args.index_n_heads**-0.5
        weights = L.fire(call, "indexer.weights", F.linear(x, L.w["attn.indexer.weights_proj.weight"]) * scale)

        def compress_lens(c: slice) -> torch.Tensor | int:
            if start_pos == 0:
                return (torch.arange(c.start + 1, c.stop + 1, device=dev) // ratio).unsqueeze(-1)
            return end_pos // ratio

        def score(c: slice) -> torch.Tensor:
            idx_score = torch.einsum("bshd,btd->bsht", q[:, c], index_k)
            idx_score = (idx_score.relu_() * weights[:, c].unsqueeze(-1)).sum(dim=2)
            if start_pos == 0:
                idx_score.masked_fill_(torch.arange(seqlen // ratio, device=dev) >= compress_lens(c), -torch.inf)
            if self.uses_candidates:
                assert call.candidates is not None
                idx_score = idx_score.masked_fill(~call.candidates[:, c].to(dev), -torch.inf)
            return idx_score

        def candidates(c: slice, idx_score: torch.Tensor) -> torch.Tensor:
            return select_candidate_blocks(
                idx_score, compress_lens(c), args.candidate_topk_blocks, args.candidate_block_size
            )

        chunks = call.chunks
        get = score
        if L.wants("indexer.score"):
            full = L.fire(call, "indexer.score", torch.cat([score(c) for c in chunks], dim=1).float()).bfloat16()
            get = lambda c: full[:, c]  # noqa: E731
        assemble_candidates = self.is_candidate_source and L.wants("indexer.candidates")
        if self.is_candidate_source:
            call.candidates = torch.empty(bsz, seqlen, index_k.size(1), dtype=torch.bool, device=dev)
            if assemble_candidates:
                for c in chunks:
                    call.candidates[:, c] = candidates(c, get(c))
                call.candidates = L.fire(call, "indexer.candidates", call.candidates)

        topk = min(args.index_topk, end_pos // ratio)
        out = []
        for c in chunks:
            idx_score = get(c)
            if self.is_candidate_source and not assemble_candidates:
                assert call.candidates is not None
                call.candidates[:, c] = candidates(c, idx_score)
            _, top_i = _stable_topk(idx_score, topk, sorted=False)
            idxs = top_i.sort(dim=-1).values
            out.append(torch.where(idxs < compress_lens(c), idxs + offset, -1).int())
        return torch.cat(out, dim=1)

    def _compress_kv(self, call: _Call, x: torch.Tensor, qr: torch.Tensor, offset: int):
        L = self.L
        bsz, seqlen, _ = x.size()
        ratio, start_pos = self.compress_ratio, call.start_pos
        compress_len = (start_pos + seqlen) // ratio
        if self.is_kv_source:
            if start_pos == 0:
                self.compress_kv = x.new_zeros(bsz, 0, self.head_dim)
                self.index_k = x.new_zeros(bsz, 0, self.args.index_head_dim)
            latent = self._compressor(call, x)
            if latent is None:
                latent = x.new_zeros(bsz, 0, self.head_dim)
            latent = L.fire(call, "attn.latent", latent)
            if self.owns_k:
                self._index_keys(call, latent)
                call.index_k = self.index_k

        if not self.is_index_source:
            assert call.topk_idxs is not None
            idxs = call.topk_idxs
        else:
            if compress_len == 0:
                idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
            else:
                idxs = self._indexer(call, x, qr, offset)
            call.topk_idxs = idxs

        if self.is_kv_source:
            assert self.compress_kv is not None
            if latent.size(1):
                latent = apply_rotary_emb(latent, self.rd, self._group_freqs(call, seqlen))
                latent = kernels.fp4_e4m3(latent, 16)[0]
            latent = L.fire(call, "attn.compress_kv", latent)
            self.compress_kv = torch.cat([self.compress_kv, latent], dim=1)
            call.compress_kv = self.compress_kv
        assert call.compress_kv is not None
        return call.compress_kv[:, :compress_len], idxs

    def _window_kv(self, call: _Call, x: torch.Tensor, freqs: torch.Tensor):
        L, (bsz, seqlen, _) = self.L, x.size()
        assert L.w is not None
        win = self.window_size
        kv = rms_norm(L.linear(x, "attn.wkv.weight"), L.w["attn.kv_norm.weight"], self.args.norm_eps)
        kv = apply_rotary_emb(kv, self.rd, freqs)
        kv = kernels.fp8_e8m0(kv, 32)[0]
        kv = L.fire(call, "attn.kv", kv)
        if call.start_pos == 0:
            self.window = kv.new_zeros(bsz, win, self.head_dim)
            if seqlen <= win:
                self.window[:, :seqlen] = kv
            else:
                cutoff = seqlen % win
                self.window[:, cutoff:win], self.window[:, :cutoff] = kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            window_kv = kv
        else:
            assert self.window is not None
            self.window[:, call.start_pos % win] = kv.squeeze(1)
            window_kv = self.window
        return window_kv, get_window_topk_idxs(win, bsz, seqlen, call.start_pos, device=x.device)

    def forward(self, call: _Call, x: torch.Tensor) -> torch.Tensor:
        L, args = self.L, self.args
        assert L.w is not None
        bsz, seqlen, _ = x.size()
        start_pos = call.start_pos
        freqs = L.model._freqs(self.rope, start_pos + seqlen)[start_pos : start_pos + seqlen]

        qr = rms_norm(L.linear(x, "attn.wq_a.weight"), L.w["attn.q_norm.weight"], args.norm_eps)
        qr = L.fire(call, "attn.qr", qr)
        q = L.linear(qr, "attn.wq_b.weight").unflatten(-1, (self.n_heads, self.head_dim))
        q = L.fire(call, "attn.q", apply_rotary_emb(q, self.rd, freqs))

        kv, topk_idxs = self._window_kv(call, x, freqs)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(call, x, qr, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)
        topk_idxs = L.fire(call, "attn.topk", topk_idxs)

        sink = L.w["attn.attn_sink"]
        o = kernels.sparse_attn(q, kv, sink, topk_idxs, self.softmax_scale, q_chunk=L.model.query_chunk)
        o = L.fire(call, "attn.o", apply_rotary_emb(o, self.rd, freqs, inverse=True))
        return _attn_output_proj(
            o,
            L.w["attn.wo_a.weight"],
            L.w["attn.wo_b.weight"],
            L.prefix + "attn.wo_b.weight",
            args,
            fp32_matmul=L.model.fp32_matmul,
            on_o_a=lambda oa: L.fire(call, "attn.o_a", oa),
        )


class MoE:
    def __init__(self, layer: _Layer):
        self.L = layer
        self.args = layer.args

    def _hidden(self, x, weights, w1, w3, names):
        return _expert_hidden(x, weights, w1, w3, names, self.args, fp32_matmul=self.L.model.fp32_matmul)

    def _names(self, stem: str) -> list[str]:
        return [f"{self.L.prefix}ffn.{stem}.{w}.weight" for w in ("w1", "w2", "w3")]

    def _fire_rows(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        if not self.L.wants(name):
            return value
        rows = self.L.fire(call, name, value.view(call.bsz, call.seqlen, *value.shape[1:]))
        return rows.reshape(value.shape)

    def _gate(self, call: _Call, x: torch.Tensor):
        L, args = self.L, self.args
        assert L.w is not None
        return _route_gate(
            x,
            L.w["ffn.gate.weight"],
            L.w["ffn.gate.bias"],
            args,
            on_scores=lambda s: self._fire_rows(call, "router.scores", s),
            on_picks=lambda p: self._fire_rows(call, "router.picks", p),
            on_weights=lambda w: self._fire_rows(call, "router.weights", w),
        )

    def forward(self, call: _Call, x: torch.Tensor) -> torch.Tensor:
        L, args = self.L, self.args
        assert L.w is not None
        model = L.model
        source = model.source
        shape = x.size()
        x_flat = x.view(-1, args.dim)
        weights, indices = self._gate(call, x_flat)
        y = torch.zeros_like(x_flat, dtype=torch.float32)

        idx_cpu = indices.detach().cpu()
        counts = torch.bincount(idx_cpu.flatten(), minlength=args.n_routed_experts).tolist()
        picked = []
        for i in range(args.n_routed_experts):
            if counts[i]:
                row_idx, slot_idx = torch.where(idx_cpu == i)
                picked.append((i, row_idx.to(x.device), slot_idx.to(x.device)))

        want_h, want_each = L.wants("routed.h"), L.wants("routed.each")
        n, k = indices.shape

        def outputs():
            if not want_h:
                for i, idx, top in picked:
                    names = self._names(f"experts.{i}")
                    w1, w2, w3 = source.expert(L.layer, i, device=model.device)
                    h = self._hidden(x_flat[idx], weights[idx, top, None], w1, w3, names)
                    del w1, w3
                    yield idx, top, model._linear(h, names[1], w2)
                    del w2
                return
            h_all = x_flat.new_empty(n, k, args.moe_inter_dim)
            w2s = {}
            for i, idx, top in picked:
                w1, w2s[i], w3 = source.expert(L.layer, i, device=model.device)
                h_all[idx, top] = self._hidden(
                    x_flat[idx], weights[idx, top, None], w1, w3, self._names(f"experts.{i}")
                )
                del w1, w3
            h_all = self._fire_rows(call, "routed.h", h_all)
            for i, idx, top in picked:
                yield idx, top, model._linear(h_all[idx, top], self._names(f"experts.{i}")[1], w2s.pop(i))

        if want_each:
            each = x_flat.new_empty(n, k, args.dim)
            for idx, top, out in outputs():
                each[idx, top] = out
            each = self._fire_rows(call, "routed.each", each)
            for _, idx, top in picked:
                y[idx] += each[idx, top]
        else:
            for idx, _, out in outputs():
                y[idx] += out

        y = self._fire_rows(call, "routed.out", y)
        names = self._names("shared_experts")
        w1, w2, w3 = (L.w[n.removeprefix(L.prefix)] for n in names)
        shared = _expert_mlp(x_flat, None, w1, w2, w3, names, args, fp32_matmul=model.fp32_matmul)
        shared = self._fire_rows(call, "shared.out", shared)
        y = y + shared
        return y.type_as(x).view(shape)


class Block:
    def __init__(self, model: "Model", layer: int):
        self.L = _Layer(model, layer)
        self.attn = Attention(self.L)
        self.ffn = MoE(self.L)

    def reset(self) -> None:
        self.attn.reset()

    def _mixes(self, call: _Call, x: torch.Tensor, part: str):
        L = self.L
        assert L.w is not None
        mix = _hc_mixes(x, L.w, part, L.args)
        return [L.fire(call, f"{part}.mix.{k}", m) for k, m in zip(("pre", "post", "comb"), mix, strict=True)]

    def _fire_cache(self, call: _Call, name: str, cache: torch.Tensor) -> torch.Tensor:
        if not self.L.wants(name):
            return cache
        return self.L.fire(call, name, cache.clone()).clone()

    def _fire_caches(self, call: _Call) -> None:
        a = self.attn
        assert a.window is not None
        a.window = self._fire_cache(call, "cache.window", a.window)
        if a.is_kv_source:
            assert a.compress_kv is not None
            a.compress_kv = call.compress_kv = self._fire_cache(call, "cache.compress_kv", a.compress_kv)
            if a.owns_k:
                assert a.index_k is not None
                a.index_k = call.index_k = self._fire_cache(call, "cache.index_k", a.index_k)
            if a.compress_ratio > 1:
                assert a.kv_state is not None and a.score_state is not None
                a.kv_state = self._fire_cache(call, "cache.kv_state", a.kv_state)
                a.score_state = self._fire_cache(call, "cache.score_state", a.score_state)

    def forward(self, call: _Call, x: torch.Tensor, pre_mix: torch.Tensor):
        L, eps = self.L, self.L.args.norm_eps
        L.load()
        try:
            assert L.w is not None
            x = L.fire(call, "in", x)
            pre_mix = L.fire(call, "attn.pre_mix", pre_mix)
            residual = x
            attn_pre, attn_post, attn_comb = self._mixes(call, x, "attn")
            x = L.fire(call, "attn.x", rms_norm(hc_pre(x, pre_mix), L.w["attn_norm.weight"], eps))
            x = L.fire(call, "attn.out", self.attn.forward(call, x))
            x = L.fire(call, "attn.stream", hc_post(x, residual, attn_post, attn_comb))

            residual = x
            ffn_pre, ffn_post, ffn_comb = self._mixes(call, x, "ffn")
            x = L.fire(call, "ffn.x", rms_norm(hc_pre(x, attn_pre), L.w["ffn_norm.weight"], eps))
            x = L.fire(call, "ffn.out", self.ffn.forward(call, x))
            x = L.fire(call, "out", hc_post(x, residual, ffn_post, ffn_comb))
            if call.phase == "prefill":
                self._fire_caches(call)
            return x, ffn_pre
        finally:
            if L.model.stream_weights:
                L.unload()


class Model:
    """Layer-streamed ROCm/CPU DeepSeek-V4.1-Flash model with full hook support."""

    def __init__(
        self,
        source: CheckpointSource,
        *,
        device: torch.device | str = "cuda",
        n_layers: int | None = None,
        query_chunk: int = 256,
        tokenizer: Tokenizer | None = None,
        stream_weights: bool = True,
        fp32_matmul: bool = False,
    ):
        args = source.config()
        n = args.n_layers if n_layers is None else n_layers
        if not 1 <= n <= args.n_layers:
            raise ValueError(f"n_layers must be in 1..{args.n_layers}, not {n}")
        self.source = source
        self.device = torch.device(device)
        self._args = args
        self.n_layers = n
        self.query_chunk = query_chunk
        self.stream_weights = stream_weights
        self.fp32_matmul = fp32_matmul
        self._layout = checkpoint_layout(dataclasses.replace(args, engram_layer_ids=(), engram_num_embeddings=()))
        self._hooks = _Hooks()
        self._layer_end_callbacks: list[Callable[[HookContext, int | str], None]] = []
        self._top: dict[str, torch.Tensor] = {}
        self._rope: dict[tuple[int, float], torch.Tensor] = {}
        self._blocks = [Block(self, layer) for layer in range(n)]
        self._ngram: NgramHash | None = None
        self._engrams: dict[int, Engram] = {}
        if any(layer < n for layer in args.engram_layer_ids):
            layout = EngramLayout.from_args(args)
            assert layout is not None
            tok = tokenizer if tokenizer is not None else Tokenizer.from_file(source.dir / "tokenizer.json")
            self._ngram = NgramHash(args, layout, tok)
            self._engrams = {
                layer: Engram(self._blocks[layer].L, layout) for layer in args.engram_layer_ids if layer < n
            }
        self.reset()

    @property
    def args(self) -> ModelArgs:
        return self._args

    def add_hook(self, fn: Hook, points: Iterable[str] | None = None) -> _Handle:
        names = None if points is None else _points.expand(points)
        return self._hooks.add(fn, names)

    def add_layer_end_callback(self, fn: Callable[[HookContext, int | str], None]) -> Callable[[], None]:
        self._layer_end_callbacks.append(fn)

        def remove() -> None:
            if fn in self._layer_end_callbacks:
                self._layer_end_callbacks.remove(fn)

        return remove

    def reset(self) -> None:
        for b in self._blocks:
            b.reset()
        if self._ngram is not None:
            self._ngram.reset()
        self._bsz: int | None = None
        self._pos = 0

    def _read(self, name: str, *, device: torch.device | None = None) -> torch.Tensor:
        return _read_weight(self.source, self._args, name, self.device if device is None else device)

    def _top_weight(self, name: str, *, device: torch.device | None = None) -> torch.Tensor:
        if name not in self._top:
            self._top[name] = self._read(name, device=device)
        return self._top[name]

    def _linear(self, x: torch.Tensor, name: str, w: torch.Tensor) -> torch.Tensor:
        return _quant_linear(x, name, w, fp32_matmul=self.fp32_matmul)

    def _freqs(self, rope: tuple[int, float], end: int) -> torch.Tensor:
        table = self._rope.get(rope)
        have = 0 if table is None else table.size(0)
        if have < end:
            a = self._args
            new = max(end, 2 * have)
            rows = precompute_freqs_cis(
                a.rope_head_dim, have, new, rope[0], rope[1], a.rope_factor, a.beta_fast, a.beta_slow,
                device=self.device,
            )
            table = rows if table is None else torch.cat([table, rows])
            self._rope[rope] = table
        return table

    def _fire_top(self, call: _Call, name: str, value: torch.Tensor) -> torch.Tensor:
        if not self._hooks.wants(name):
            return value
        return self._hooks.fire(HookContext(None, call.phase, call.start_pos), name, value)

    def _forward(self, call: _Call, ids: torch.Tensor, logits: Literal["all", "none"] | int) -> torch.Tensor | None:
        args = self._args
        ids_dev = ids.to(self.device)
        bsz, seqlen = ids_dev.size()
        call.bsz, call.seqlen = bsz, seqlen
        call.chunks = [slice(i, min(i + self.query_chunk, seqlen)) for i in range(0, seqlen, self.query_chunk)]
        ids_dev = self._fire_top(call, "ids", ids_dev)
        if self._ngram is not None:
            call.engram_hash = self._ngram(ids_dev, call.start_pos)
        embed_cpu = self._top_weight("embed.weight", device=torch.device("cpu"))
        h = F.embedding(ids_dev.cpu(), embed_cpu).to(self.device)
        h = self._fire_top(call, "embed", h)
        h = h.unsqueeze(2).repeat(1, 1, args.hc_mult, 1)
        pre_mix = make_identity_pre_mix(h, args.hc_mult)
        for block in self._blocks:
            step = self._engrams.get(block.L.layer)
            if step is not None:
                assert call.engram_hash is not None
                h = step.forward(call, h, call.engram_hash)
            h, pre_mix = block.forward(call, h, pre_mix)
            ctx = HookContext(block.L.layer, call.phase, call.start_pos)
            for cb in self._layer_end_callbacks:
                cb(ctx, block.L.layer)
        if logits == "none" and not (self._hooks.wants("final.x") or self._hooks.wants("final.norm")):
            return None
        x = self._fire_top(call, "final.x", hc_pre(h, pre_mix))
        norm_w = self._top_weight("norm.weight")
        x = rms_norm(x, norm_w, args.norm_eps)
        x = self._fire_top(call, "final.norm", x)
        if logits == "none":
            for cb in self._layer_end_callbacks:
                cb(HookContext(None, call.phase, call.start_pos), "top")
            return None
        if logits != "all":
            x = x[:, -logits:]
        head_w = self._read("head.weight") if self.stream_weights else self._top_weight("head.weight")
        out = F.linear(x.float(), head_w)
        if self.stream_weights:
            del head_w
        out = self._fire_top(call, "logits", out)
        self._fire_top(call, "argmax", out.argmax(dim=-1))
        for cb in self._layer_end_callbacks:
            cb(HookContext(None, call.phase, call.start_pos), "top")
        return out

    def prefill(self, ids: torch.Tensor, logits: Literal["all", "none"] | int = "all") -> torch.Tensor | None:
        if ids.ndim != 2 or ids.size(1) < 1:
            raise ValueError(f"ids must be [B, T] with T >= 1, not {tuple(ids.shape)}")
        if not (logits in ("all", "none") or (isinstance(logits, int) and 1 <= logits <= ids.size(1))):
            raise ValueError(f'logits must be "all", "none" or 1..{ids.size(1)}, not {logits!r}')
        self.reset()
        with torch.inference_mode():
            out = self._forward(_Call("prefill", 0), ids, logits)
        self._bsz, self._pos = ids.size(0), ids.size(1)
        return out

    def decode(self, ids: torch.Tensor) -> torch.Tensor:
        if self._bsz is None:
            raise RuntimeError("decode needs a prefill first")
        if tuple(ids.shape) != (self._bsz, 1):
            raise ValueError(f"ids must be [{self._bsz}, 1], not {tuple(ids.shape)}")
        try:
            with torch.inference_mode():
                out = self._forward(_Call("decode", self._pos), ids, "all")
        except BaseException:
            self._bsz = None
            raise
        self._pos += 1
        assert out is not None
        return out


# --- Layer-major ChunkedPrefill (for T = 262,144 coding-256k in single NFS weight pass)


@dataclass
class _ChunkedWorkBufs:
    h_cpu: torch.Tensor
    pre_mix_cpu: torch.Tensor
    ffn_x_cpu: torch.Tensor
    shared_out_cpu: torch.Tensor
    routed_acc_cpu: torch.Tensor
    ffn_post_cpu: torch.Tensor
    ffn_comb_cpu: torch.Tensor
    picks_cpu: torch.Tensor
    rweights_cpu: torch.Tensor


@dataclass
class _ChunkedAttnState:
    compress_kv: torch.Tensor | None = None
    index_k: torch.Tensor | None = None
    topk_idxs_cpu: torch.Tensor | None = None
    cand_blocks_cpu: torch.Tensor | None = None


class ChunkedPrefill:
    """Layer-major chunked prefill streaming each layer's checkpoint weights from disk once.

    Keeps full-sequence hidden states (`h_cpu`) and compact L20 candidate blocks (`int32 [T, candidate_topk_blocks]`,
    `-1` sentinel) in host RAM, and executes each routed expert once across all tokens routed to it in ascending
    expert ID order. Peak GPU VRAM < 6 GiB and host RAM ~24 GiB at T = 262,144.
    """

    def __init__(
        self,
        source: CheckpointSource,
        *,
        device: torch.device | str = "cuda",
        tokenizer: Tokenizer | None = None,
        fp32_matmul: bool = False,
        progress: Callable[[str], None] | None = None,
    ):
        self.source = source
        self.args = source.config()
        self.device = torch.device(device)
        self.fp32_matmul = fp32_matmul
        self.progress = progress
        self._layout = checkpoint_layout(
            dataclasses.replace(self.args, engram_layer_ids=(), engram_num_embeddings=())
        )
        self._engram_layout = EngramLayout.from_args(self.args)
        self._ngram: NgramHash | None = None
        if self._engram_layout is not None:
            tok = tokenizer if tokenizer is not None else Tokenizer.from_file(source.dir / "tokenizer.json")
            self._ngram = NgramHash(self.args, self._engram_layout, tok)

    def _read(self, name: str, *, device: torch.device | None = None) -> torch.Tensor:
        return _read_weight(self.source, self.args, name, self.device if device is None else device)

    def _linear(self, x: torch.Tensor, name: str, w: torch.Tensor) -> torch.Tensor:
        return _quant_linear(x, name, w, fp32_matmul=self.fp32_matmul)

    def _run_engram_layer(
        self, layer: int, h_cpu: torch.Tensor, engram_hash_cpu: torch.Tensor, chunk_size: int
    ) -> None:
        assert self._engram_layout is not None
        dev = self.device
        idx = self._engram_layout.layer_ids.index(layer)
        prefix = f"layers.{layer}.engram."
        wkv = self._read(prefix + "wkv.weight")
        weight = self._read(prefix + "q_weight").float() * self._read(prefix + "k_weight").float()
        T = h_cpu.size(0)
        # Deduplicate Engram rows across the entire sequence once and bulk-gather in parallel.
        layer_hashes = engram_hash_cpu[0, :, idx].numpy()
        unique, inverse = np.unique(layer_hashes.reshape(-1), return_inverse=True)
        inverse = inverse.reshape(layer_hashes.shape)
        w_all, s_all = self.source.engram_rows_bulk(layer, unique)
        ehd = w_all.shape[1]
        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            h_chunk = h_cpu[s:e].unsqueeze(0).to(dev)
            u_c, loc_inv = np.unique(inverse[s:e].reshape(-1), return_inverse=True)
            w_u8 = torch.from_numpy(np.ascontiguousarray(w_all[u_c])).to(dev)
            s_u8 = torch.from_numpy(np.ascontiguousarray(s_all[u_c])).to(dev)
            vals = kernels.dequant_fp8(w_u8, s_u8, block=(1, 32))
            rows = vals[torch.from_numpy(np.ascontiguousarray(loc_inv)).to(dev)].reshape(1, e - s, -1, ehd)
            kv = self._linear(rows.flatten(-2), prefix + "wkv.weight", wkv)
            out = _apply_engram_gate(h_chunk, kv, weight, self.args)
            h_cpu[s:e] = out[0].cpu()
        del wkv, weight, w_all, s_all, unique, inverse

    def _compress_kv_chunk(
        self,
        ax: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        freqs_table: torch.Tensor,
        *,
        ratio: int,
        owns_k: bool,
        pending_kv: torch.Tensor,
        pending_sc: torch.Tensor,
        c_written: int,
        attn_state: _ChunkedAttnState,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        args = self.args
        assert attn_state.compress_kv is not None
        if ratio == 1:
            latent = rms_norm(
                F.linear(ax, w["attn.compressor.wkv.weight"]),
                w["attn.compressor.norm.weight"],
                args.norm_eps,
            )
        else:
            axf = ax.float()
            c_kv = F.linear(axf, w["attn.compressor.wkv.weight"])
            c_sc = F.linear(axf, w["attn.compressor.wgate.weight"])
            if pending_kv.size(1) > 0:
                c_kv = torch.cat([pending_kv, c_kv], dim=1)
                c_sc = torch.cat([pending_sc, c_sc], dim=1)
            n_grp = c_kv.size(1) // ratio
            cut = n_grp * ratio
            pending_kv = c_kv[:, cut:]
            pending_sc = c_sc[:, cut:]
            if n_grp > 0:
                kv_g = c_kv[:, :cut].unflatten(1, (n_grp, ratio))
                sc_g = c_sc[:, :cut].unflatten(1, (n_grp, ratio))
                pooled = (kv_g * sc_g.softmax(dim=2)).sum(dim=2)
                latent = rms_norm(pooled.to(ax.dtype), w["attn.compressor.norm.weight"], args.norm_eps)
            else:
                latent = ax.new_zeros(1, 0, args.head_dim)

        n_new = latent.size(1)
        if n_new > 0:
            rd = args.rope_head_dim
            grp_freqs = freqs_table[c_written * ratio : (c_written + n_new) * ratio : ratio]
            if owns_k:
                assert attn_state.index_k is not None
                ik = rms_norm(
                    F.linear(latent, w["attn.indexer.wk.weight"]),
                    w["attn.indexer.k_norm.weight"],
                    args.norm_eps,
                )
                ik = kernels.fp4_e8m0(apply_rotary_emb(ik, rd, grp_freqs), 32)[0]
                attn_state.index_k[:, c_written : c_written + n_new] = ik
            lat_rot = kernels.fp4_e4m3(apply_rotary_emb(latent, rd, grp_freqs), 16)[0]
            attn_state.compress_kv[:, c_written : c_written + n_new] = lat_rot
            c_written += n_new
        return pending_kv, pending_sc, c_written

    def _indexer_chunk(
        self,
        ax: torch.Tensor,
        qr: torch.Tensor,
        w: Mapping[str, torch.Tensor],
        prefix: str,
        freqs_c: torch.Tensor,
        *,
        s: int,
        c_len: int,
        c_end: int,
        ratio: int,
        topk_width: int,
        idx_chunk: int,
        is_cand_source: bool,
        uses_cand: bool,
        attn_state: _ChunkedAttnState,
    ) -> None:
        args, dev = self.args, self.device
        assert attn_state.topk_idxs_cpu is not None and attn_state.index_k is not None
        if c_end == 0:
            return
        iq = self._linear(qr, prefix + "attn.indexer.wq_b.weight", w["attn.indexer.wq_b.weight"]).unflatten(
            -1, (args.index_n_heads, args.index_head_dim)
        )
        iq = kernels.fp4_e8m0(apply_rotary_emb(iq, args.rope_head_dim, freqs_c), 32)[0]
        iscale = args.index_head_dim**-0.5 * args.index_n_heads**-0.5
        iw = F.linear(ax, w["attn.indexer.weights_proj.weight"]) * iscale
        ik_avail = attn_state.index_k[:, :c_end]

        num_blks_cur = -(-c_end // args.candidate_block_size) if (is_cand_source or uses_cand) else 0
        k_cur = min(topk_width, c_end)
        for sub_s in range(0, c_len, idx_chunk):
            sub_e = min(sub_s + idx_chunk, c_len)
            g_s, g_e = s + sub_s, s + sub_e
            clens = (torch.arange(g_s + 1, g_e + 1, device=dev) // ratio).unsqueeze(-1)
            iscore = torch.einsum("bshd,btd->bsht", iq[:, sub_s:sub_e], ik_avail)
            iscore = (iscore.relu_() * iw[:, sub_s:sub_e].unsqueeze(-1)).sum(dim=2)
            iscore.masked_fill_(torch.arange(c_end, device=dev) >= clens, -torch.inf)
            if uses_cand:
                assert attn_state.cand_blocks_cpu is not None
                b_idx = attn_state.cand_blocks_cpu[g_s:g_e].to(dev)
                keep_b = torch.zeros((sub_e - sub_s, num_blks_cur + 1), dtype=torch.bool, device=dev)
                safe_b = torch.where((b_idx >= 0) & (b_idx < num_blks_cur), b_idx.long(), num_blks_cur)
                keep_b.scatter_(-1, safe_b, True)
                cmask = keep_b[:, :num_blks_cur].repeat_interleave(args.candidate_block_size, dim=-1)[:, :c_end]
                iscore = iscore.masked_fill(~cmask.unsqueeze(0), -torch.inf)
            if is_cand_source:
                assert attn_state.cand_blocks_cpu is not None
                top_idx, top_val, _ = _select_candidate_block_indices(
                    iscore, clens, args.candidate_topk_blocks, args.candidate_block_size
                )
                sel_b = torch.where(top_val > -torch.inf, top_idx, -1).to(torch.int32)[0]
                attn_state.cand_blocks_cpu[g_s:g_e, : sel_b.size(-1)] = sel_b.cpu()
            _, top_raw = _stable_topk(iscore, k_cur, sorted=False)
            top_i = top_raw.sort(dim=-1).values
            valid_i = torch.where(top_i < clens, top_i, -1).int()[0]
            attn_state.topk_idxs_cpu[g_s:g_e, :k_cur] = valid_i.cpu()

    def _run_layer_chunk_pass(
        self,
        layer: int,
        w: Mapping[str, torch.Tensor],
        freqs_table: torch.Tensor,
        bufs: _ChunkedWorkBufs,
        attn_state: _ChunkedAttnState,
        *,
        T: int,
        chunk_size: int,
        idx_chunk: int,
        attn_q_chunk: int,
    ) -> None:
        args, dev = self.args, self.device
        prefix = f"layers.{layer}."
        ratio = args.compress_ratios[layer]
        is_kv_source = layer in args.kv_source_layers
        is_index_source = layer in args.index_source_layers
        owns_k = is_kv_source and is_index_source
        is_cand_source = layer == args.candidate_source_layer
        uses_cand = 0 <= args.candidate_source_layer < layer

        topk_width = min(args.index_topk, T // ratio) if ratio else 0
        if is_kv_source:
            c_total = T // ratio
            attn_state.compress_kv = torch.empty((1, c_total, args.head_dim), dtype=torch.bfloat16, device=dev)
            if owns_k:
                attn_state.index_k = torch.empty((1, c_total, args.index_head_dim), dtype=torch.bfloat16, device=dev)
        if is_index_source and ratio:
            attn_state.topk_idxs_cpu = torch.full((T, topk_width), -1, dtype=torch.int32)
        if is_cand_source:
            attn_state.cand_blocks_cpu = torch.full((T, args.candidate_topk_blocks), -1, dtype=torch.int32)

        win = args.window_size
        win_width = min(T, win)
        rd = args.rope_head_dim
        softmax_scale = args.head_dim**-0.5
        sh_names = [f"{prefix}ffn.shared_experts.{k}.weight" for k in ("w1", "w2", "w3")]

        prev_win_kv: torch.Tensor | None = None
        pending_kv = torch.empty((1, 0, args.head_dim), dtype=torch.float32, device=dev)
        pending_sc = torch.empty((1, 0, args.head_dim), dtype=torch.float32, device=dev)
        c_written = 0

        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            c_len = e - s
            h_c = bufs.h_cpu[s:e].unsqueeze(0).to(dev)
            pm_c = bufs.pre_mix_cpu[s:e].unsqueeze(0).to(dev)
            residual = h_c

            attn_pre, attn_post, attn_comb = _hc_mixes(h_c, w, "attn", args)
            ax = rms_norm(hc_pre(h_c, pm_c), w["attn_norm.weight"], args.norm_eps)
            freqs_c = freqs_table[s:e]

            qr = rms_norm(
                self._linear(ax, prefix + "attn.wq_a.weight", w["attn.wq_a.weight"]),
                w["attn.q_norm.weight"],
                args.norm_eps,
            )
            q = self._linear(qr, prefix + "attn.wq_b.weight", w["attn.wq_b.weight"]).unflatten(
                -1, (args.n_heads, args.head_dim)
            )
            q = apply_rotary_emb(q, rd, freqs_c)

            wkv = rms_norm(
                self._linear(ax, prefix + "attn.wkv.weight", w["attn.wkv.weight"]),
                w["attn.kv_norm.weight"],
                args.norm_eps,
            )
            wkv = kernels.fp8_e8m0(apply_rotary_emb(wkv, rd, freqs_c), 32)[0]
            if prev_win_kv is None:
                local_win_kv = wkv
                win_start = s
            else:
                local_win_kv = torch.cat([prev_win_kv, wkv], dim=1)
                win_start = s - prev_win_kv.size(1)
            keep_tail = min(win - 1, local_win_kv.size(1))
            prev_win_kv = local_win_kv[:, -keep_tail:].contiguous() if keep_tail > 0 else None

            pos_g = torch.arange(s, e, device=dev).unsqueeze(1)
            g_idxs = (pos_g - win + 1).clamp(0) + torch.arange(win_width, device=dev)
            local_win_idxs = torch.where(g_idxs > pos_g, -1, g_idxs - win_start).int().unsqueeze(0)

            if ratio:
                assert attn_state.compress_kv is not None
                if is_kv_source:
                    pending_kv, pending_sc, c_written = self._compress_kv_chunk(
                        ax,
                        w,
                        freqs_table,
                        ratio=ratio,
                        owns_k=owns_k,
                        pending_kv=pending_kv,
                        pending_sc=pending_sc,
                        c_written=c_written,
                        attn_state=attn_state,
                    )
                c_end = e // ratio
                if is_index_source:
                    self._indexer_chunk(
                        ax,
                        qr,
                        w,
                        prefix,
                        freqs_c,
                        s=s,
                        c_len=c_len,
                        c_end=c_end,
                        ratio=ratio,
                        topk_width=topk_width,
                        idx_chunk=idx_chunk,
                        is_cand_source=is_cand_source,
                        uses_cand=uses_cand,
                        attn_state=attn_state,
                    )
                assert attn_state.topk_idxs_cpu is not None
                comp_idxs = attn_state.topk_idxs_cpu[s:e].to(dev).unsqueeze(0)
                shifted_comp = torch.where(comp_idxs >= 0, comp_idxs + local_win_kv.size(1), -1)
                kv_all = torch.cat([local_win_kv, attn_state.compress_kv[:, :c_end]], dim=1)
                topk_all = torch.cat([local_win_idxs, shifted_comp], dim=-1)
            else:
                kv_all = local_win_kv
                topk_all = local_win_idxs

            o = kernels.sparse_attn(q, kv_all, w["attn.attn_sink"], topk_all, softmax_scale, q_chunk=attn_q_chunk)
            o = apply_rotary_emb(o, rd, freqs_c, inverse=True)
            attn_out = _attn_output_proj(
                o,
                w["attn.wo_a.weight"],
                w["attn.wo_b.weight"],
                prefix + "attn.wo_b.weight",
                args,
                fp32_matmul=self.fp32_matmul,
            )
            attn_stream = hc_post(attn_out, residual, attn_post, attn_comb)
            bufs.h_cpu[s:e] = attn_stream[0].cpu()

            ffn_pre, ffn_post, ffn_comb = _hc_mixes(attn_stream, w, "ffn", args)
            bufs.pre_mix_cpu[s:e] = ffn_pre[0].cpu()
            bufs.ffn_post_cpu[s:e] = ffn_post[0].cpu()
            bufs.ffn_comb_cpu[s:e] = ffn_comb[0].cpu()

            fx = rms_norm(hc_pre(attn_stream, attn_pre), w["ffn_norm.weight"], args.norm_eps)
            bufs.ffn_x_cpu[s:e] = fx[0].cpu()
            fx_flat = fx.view(c_len, args.dim)

            p_w, p_idx = _route_gate(fx_flat, w["ffn.gate.weight"], w["ffn.gate.bias"], args)
            bufs.picks_cpu[s:e] = p_idx.cpu()
            bufs.rweights_cpu[s:e] = p_w.cpu()

            sh_out = _expert_mlp(
                fx_flat,
                None,
                w["ffn.shared_experts.w1.weight"],
                w["ffn.shared_experts.w2.weight"],
                w["ffn.shared_experts.w3.weight"],
                sh_names,
                args,
                fp32_matmul=self.fp32_matmul,
            )
            bufs.shared_out_cpu[s:e] = sh_out.cpu()

    def _run_routed_experts(self, layer: int, bufs: _ChunkedWorkBufs, *, expert_batch: int) -> None:
        args, dev = self.args, self.device
        prefix = f"layers.{layer}."
        bufs.routed_acc_cpu.zero_()
        flat_picks = bufs.picks_cpu.reshape(-1)
        order = torch.argsort(flat_picks, stable=True)
        counts = torch.bincount(flat_picks[order], minlength=args.n_routed_experts).tolist()
        k_act = args.n_activated_experts
        offset = 0
        for e_id, cnt in enumerate(counts):
            if cnt == 0:
                continue
            pos_slice = order[offset : offset + cnt]
            offset += cnt
            tok_idx = pos_slice // k_act
            slot_idx = pos_slice % k_act
            w1, w2, w3 = self.source.expert(layer, e_id, device=dev)
            e_names = [f"{prefix}ffn.experts.{e_id}.{k}.weight" for k in ("w1", "w2", "w3")]
            for b_s in range(0, cnt, expert_batch):
                b_e = min(b_s + expert_batch, cnt)
                t_sub = tok_idx[b_s:b_e]
                s_sub = slot_idx[b_s:b_e]
                x_in = bufs.ffn_x_cpu[t_sub].to(dev)
                w_in = bufs.rweights_cpu[t_sub, s_sub].unsqueeze(-1).to(dev)
                e_out = _expert_mlp(x_in, w_in, w1, w2, w3, e_names, args, fp32_matmul=self.fp32_matmul)
                bufs.routed_acc_cpu[t_sub] += e_out.float().cpu()
            del w1, w2, w3

    def _finalize_ffn_stream(self, bufs: _ChunkedWorkBufs, *, T: int, chunk_size: int) -> None:
        for s in range(0, T, chunk_size):
            e = min(s + chunk_size, T)
            ffn_out = (bufs.routed_acc_cpu[s:e] + bufs.shared_out_cpu[s:e].float()).bfloat16().unsqueeze(0)
            res = bufs.h_cpu[s:e].unsqueeze(0)
            post = bufs.ffn_post_cpu[s:e].unsqueeze(0)
            comb = bufs.ffn_comb_cpu[s:e].unsqueeze(0)
            bufs.h_cpu[s:e] = hc_post(ffn_out, res, post, comb)[0]

    def prefill(
        self,
        ids: Sequence[int],
        *,
        logits_rows: int = 1025,
        chunk_size: int = 2048,
        idx_chunk: int = 64,
        attn_q_chunk: int = 128,
        expert_batch: int = 4096,
    ) -> torch.Tensor:
        """Compute fp32 logits `[1, logits_rows, vocab_size]` for `ids` via single-pass layer-major prefill."""
        args, dev = self.args, self.device
        T = len(ids)
        if T < 1:
            raise ValueError("ids must be non-empty")
        logits_rows = min(logits_rows, T)
        ids_t = torch.tensor([list(ids)], dtype=torch.int64)

        with torch.inference_mode():
            engram_hash_cpu = self._ngram(ids_t, 0) if self._ngram is not None else None

            embed_w = self._read("embed.weight", device=torch.device("cpu"))
            emb = F.embedding(ids_t[0], embed_w)
            del embed_w
            h_cpu = emb.unsqueeze(1).repeat(1, args.hc_mult, 1).contiguous()
            del emb
            pre_mix_cpu = torch.zeros((T, args.hc_mult), dtype=torch.float32)
            pre_mix_cpu[:, 0] = 1.0

            rope_cache: dict[tuple[int, float], torch.Tensor] = {}

            def get_freqs(rope_cfg: tuple[int, float]) -> torch.Tensor:
                if rope_cfg not in rope_cache:
                    rope_cache[rope_cfg] = precompute_freqs_cis(
                        args.rope_head_dim,
                        0,
                        T,
                        rope_cfg[0],
                        rope_cfg[1],
                        args.rope_factor,
                        args.beta_fast,
                        args.beta_slow,
                        device=dev,
                    )
                return rope_cache[rope_cfg]

            bufs = _ChunkedWorkBufs(
                h_cpu=h_cpu,
                pre_mix_cpu=pre_mix_cpu,
                ffn_x_cpu=torch.empty((T, args.dim), dtype=torch.bfloat16),
                shared_out_cpu=torch.empty((T, args.dim), dtype=torch.bfloat16),
                routed_acc_cpu=torch.empty((T, args.dim), dtype=torch.float32),
                ffn_post_cpu=torch.empty((T, args.hc_mult), dtype=torch.float32),
                ffn_comb_cpu=torch.empty((T, args.hc_mult, args.hc_mult), dtype=torch.float32),
                picks_cpu=torch.empty((T, args.n_activated_experts), dtype=torch.int64),
                rweights_cpu=torch.empty((T, args.n_activated_experts), dtype=torch.float32),
            )
            attn_state = _ChunkedAttnState()

            for layer in range(args.n_layers):
                if self.progress is not None:
                    self.progress(f"layer {layer:02d}/{args.n_layers - 1:02d}")
                if self._engram_layout is not None and layer in self._engram_layout.layer_ids:
                    assert engram_hash_cpu is not None
                    self._run_engram_layer(layer, bufs.h_cpu, engram_hash_cpu, chunk_size)

                w = _load_block_weights(self.source, args, self._layout, layer, dev)
                ratio = args.compress_ratios[layer]
                rope_cfg = (args.original_seq_len, args.compress_rope_theta) if ratio else (0, args.rope_theta)
                self._run_layer_chunk_pass(
                    layer,
                    w,
                    get_freqs(rope_cfg),
                    bufs,
                    attn_state,
                    T=T,
                    chunk_size=chunk_size,
                    idx_chunk=idx_chunk,
                    attn_q_chunk=attn_q_chunk,
                )
                del w
                self._run_routed_experts(layer, bufs, expert_batch=expert_batch)
                self._finalize_ffn_stream(bufs, T=T, chunk_size=chunk_size)

            tail_h = bufs.h_cpu[-logits_rows:].unsqueeze(0).to(dev)
            tail_pm = bufs.pre_mix_cpu[-logits_rows:].unsqueeze(0).to(dev)
            x_final = rms_norm(hc_pre(tail_h, tail_pm), self._read("norm.weight"), args.norm_eps)
            head_w = self._read("head.weight")
            logits_out = F.linear(x_final.float(), head_w)
            del head_w
            return logits_out
