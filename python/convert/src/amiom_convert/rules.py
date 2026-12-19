# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash-1214 portable GGUF v3 tensor rules and metadata KVs.

Supports --engram-mode {embed,standalone,none}, 3-stage mtp.0..2 DSpark weights
matching standalone Unsloth DSpark schema under the `mtp.` prefix, vision tensor
stripping, and chat_template.jinja fallback.
"""

import dataclasses
import json
import math
import re
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFValueType

from amiom_convert.config import ModelArgs
from amiom_convert.sources import Checkpoint

QT = GGMLQuantizationType
VT = GGUFValueType

ARCH = "deepseek41"
MODEL_NAME = "DeepSeek-V4.1-Flash-1214"
ENGRAM_MODEL_NAME = "DeepSeek-V4.1-Flash-1214-Engram"
ENGRAM_MODES = ("embed", "standalone", "none")

CHECKPOINT_METADATA = (
    Checkpoint.INDEX,
    "config.json",
    "inference/config.json",
    "tokenizer.json",
)

# 34 backbone dense tensor mappings: checkpoint pattern -> (gguf pattern, target ggml_type).
_DENSE_RULES: dict[str, tuple[str, GGMLQuantizationType]] = {
    "embed.weight": ("token_embd.weight", QT.BF16),
    "head.weight": ("output.weight", QT.BF16),
    "norm.weight": ("output_norm.weight", QT.F32),
    "layers.L.attn_norm.weight": ("blk.L.attn_norm.weight", QT.F32),
    "layers.L.attn.q_norm.weight": ("blk.L.attn_q_a_norm.weight", QT.F32),
    "layers.L.attn.kv_norm.weight": ("blk.L.attn_kv_a_norm.weight", QT.F32),
    "layers.L.attn.attn_sink": ("blk.L.attn_sinks.weight", QT.F32),
    "layers.L.attn.wq_a.weight": ("blk.L.attn_q_a.weight", QT.BF16),
    "layers.L.attn.wq_b.weight": ("blk.L.attn_q_b.weight", QT.BF16),
    "layers.L.attn.wkv.weight": ("blk.L.attn_kv.weight", QT.BF16),
    "layers.L.attn.wo_a.weight": ("blk.L.attn_output_a.weight", QT.BF16),
    "layers.L.attn.wo_b.weight": ("blk.L.attn_output_b.weight", QT.BF16),
    "layers.L.ffn_norm.weight": ("blk.L.ffn_norm.weight", QT.F32),
    "layers.L.ffn.gate.weight": ("blk.L.ffn_gate_inp.weight", QT.BF16),
    "layers.L.ffn.gate.bias": ("blk.L.exp_probs_b.bias", QT.F32),
    "layers.L.ffn.shared_experts.w1.weight": ("blk.L.ffn_gate_shexp.weight", QT.BF16),
    "layers.L.ffn.shared_experts.w3.weight": ("blk.L.ffn_up_shexp.weight", QT.BF16),
    "layers.L.ffn.shared_experts.w2.weight": ("blk.L.ffn_down_shexp.weight", QT.BF16),
    "layers.L.hc_attn_base": ("blk.L.hc_attn_base.weight", QT.F32),
    "layers.L.hc_attn_fn": ("blk.L.hc_attn_fn.weight", QT.F32),
    "layers.L.hc_attn_scale": ("blk.L.hc_attn_scale.weight", QT.F32),
    "layers.L.hc_ffn_base": ("blk.L.hc_ffn_base.weight", QT.F32),
    "layers.L.hc_ffn_fn": ("blk.L.hc_ffn_fn.weight", QT.F32),
    "layers.L.hc_ffn_scale": ("blk.L.hc_ffn_scale.weight", QT.F32),
    "layers.L.attn.compressor.norm.weight": ("blk.L.attn_compressor_norm.weight", QT.F32),
    "layers.L.attn.compressor.wgate.weight": ("blk.L.attn_compressor_gate.weight", QT.BF16),
    "layers.L.attn.compressor.wkv.weight": ("blk.L.attn_compressor_kv.weight", QT.BF16),
    "layers.L.attn.indexer.k_norm.weight": ("blk.L.indexer.k_norm.weight", QT.F32),
    "layers.L.attn.indexer.weights_proj.weight": ("blk.L.indexer.proj.weight", QT.BF16),
    "layers.L.attn.indexer.wk.weight": ("blk.L.indexer.attn_k.weight", QT.BF16),
    "layers.L.attn.indexer.wq_b.weight": ("blk.L.indexer.attn_q_b.weight", QT.BF16),
    "layers.L.engram.wkv.weight": ("blk.L.engram_wkv.weight", QT.BF16),
    "layers.L.engram.q_weight": ("blk.L.engram_q.weight", QT.BF16),
    "layers.L.engram.k_weight": ("blk.L.engram_k.weight", QT.BF16),
}

# 21 per-stage DSpark dense tensor mappings matching standalone dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf
# under the `mtp.` prefix (note ffn_gate_inp.weight is F32 in standalone DSpark).
_MTP_STAGE_DENSE_RULES: dict[str, tuple[str, GGMLQuantizationType]] = {
    "mtp.S.attn_norm.weight": ("mtp.S.attn_norm.weight", QT.F32),
    "mtp.S.attn.q_norm.weight": ("mtp.S.attn_q_a_norm.weight", QT.F32),
    "mtp.S.attn.kv_norm.weight": ("mtp.S.attn_kv_a_norm.weight", QT.F32),
    "mtp.S.attn.attn_sink": ("mtp.S.attn_sinks.weight", QT.F32),
    "mtp.S.attn.wq_a.weight": ("mtp.S.attn_q_a.weight", QT.BF16),
    "mtp.S.attn.wq_b.weight": ("mtp.S.attn_q_b.weight", QT.BF16),
    "mtp.S.attn.wkv.weight": ("mtp.S.attn_kv.weight", QT.BF16),
    "mtp.S.attn.wo_a.weight": ("mtp.S.attn_output_a.weight", QT.BF16),
    "mtp.S.attn.wo_b.weight": ("mtp.S.attn_output_b.weight", QT.BF16),
    "mtp.S.ffn_norm.weight": ("mtp.S.ffn_norm.weight", QT.F32),
    "mtp.S.ffn.gate.weight": ("mtp.S.ffn_gate_inp.weight", QT.F32),
    "mtp.S.ffn.gate.bias": ("mtp.S.exp_probs_b.bias", QT.F32),
    "mtp.S.ffn.shared_experts.w1.weight": ("mtp.S.ffn_gate_shexp.weight", QT.BF16),
    "mtp.S.ffn.shared_experts.w3.weight": ("mtp.S.ffn_up_shexp.weight", QT.BF16),
    "mtp.S.ffn.shared_experts.w2.weight": ("mtp.S.ffn_down_shexp.weight", QT.BF16),
    "mtp.S.hc_attn_base": ("mtp.S.hc_attn_base.weight", QT.F32),
    "mtp.S.hc_attn_fn": ("mtp.S.hc_attn_fn.weight", QT.F32),
    "mtp.S.hc_attn_scale": ("mtp.S.hc_attn_scale.weight", QT.F32),
    "mtp.S.hc_ffn_base": ("mtp.S.hc_ffn_base.weight", QT.F32),
    "mtp.S.hc_ffn_fn": ("mtp.S.hc_ffn_fn.weight", QT.F32),
    "mtp.S.hc_ffn_scale": ("mtp.S.hc_ffn_scale.weight", QT.F32),
}

_VISION_PREFIXES = ("vision.", "aligner.")
_VISION_NAMES = frozenset({"image_start", "image_end", "image_newline"})
_VISION_PATTERNS = frozenset({"layers.L.ffn.gate.bias_vl", "mtp.S.ffn.gate.bias_vl"})
_ENGRAM_PATTERNS = frozenset({"layers.L.engram.embed.weight", "layers.L.engram.embed.scale"})

_EXPERT_MATS = (
    ("gate", "w1"),
    ("up", "w3"),
    ("down", "w2"),
)

_SCORE_FUNC_ID = {
    "softmax": 1,
    "sigmoid": 2,
    "sqrtsoftplus": 4,
}

_LAYER_RE = re.compile(r"layers\.(\d+)\.(.*)")
_MTP_RE = re.compile(r"mtp\.(\d+)\.(.*)")
_EXPERT_RE = re.compile(r"ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")

# GGUF llama_token_type codes.
_TOKEN_NORMAL = 1
_TOKEN_CONTROL = 3
_TOKEN_USER_DEFINED = 4


@dataclasses.dataclass(frozen=True)
class TensorSpec:
    """One output tensor in the portable GGUF."""

    name: str
    kind: str  # "dense" | "engram_hash" | "mxfp4_exps" | "engram_embed"
    ggml_type: GGMLQuantizationType
    ne: tuple[int, ...]  # GGUF order: ne[0] fastest
    nbytes: int
    sources: tuple[str, ...] = ()
    layer: int | None = None
    matrix: str | None = None  # "w1" | "w3" | "w2" for mxfp4_exps
    source_prefix: str = "layers"  # "layers" | "mtp" for mxfp4_exps


def _split_name(name: str) -> tuple[str, str | None, int | None, int | None, str | None, str | None]:
    """Return (pattern, section, layer_or_stage, expert, matrix, part)."""
    m = _LAYER_RE.fullmatch(name)
    if m:
        layer, rest = int(m.group(1)), m.group(2)
        e = _EXPERT_RE.fullmatch(rest)
        if e:
            return (
                f"layers.L.ffn.experts.E.{e.group(2)}.{e.group(3)}",
                "layers",
                layer,
                int(e.group(1)),
                e.group(2),
                e.group(3),
            )
        return f"layers.L.{rest}", "layers", layer, None, None, None

    mm = _MTP_RE.fullmatch(name)
    if mm:
        stage, rest = int(mm.group(1)), mm.group(2)
        e = _EXPERT_RE.fullmatch(rest)
        if e:
            return (
                f"mtp.S.ffn.experts.E.{e.group(2)}.{e.group(3)}",
                "mtp",
                stage,
                int(e.group(1)),
                e.group(2),
                e.group(3),
            )
        return f"mtp.S.{rest}", "mtp", stage, None, None, None

    return name, None, None, None, None, None


def _is_vision(name: str, pattern: str) -> bool:
    return name.startswith(_VISION_PREFIXES) or name in _VISION_NAMES or pattern in _VISION_PATTERNS


def _dense_nbytes(ggml_type: GGMLQuantizationType, ne: tuple[int, ...]) -> int:
    item = {QT.F32: 4, QT.BF16: 2}[ggml_type]
    return math.prod(ne) * item


def _mtp_global_rules(n_mtp_layers: int) -> dict[str, tuple[str, GGMLQuantizationType]]:
    if n_mtp_layers <= 0:
        return {}
    last = n_mtp_layers - 1
    return {
        "mtp.0.main_norm.weight": ("mtp.enc.output_norm.weight", QT.F32),
        "mtp.0.main_proj.weight": ("mtp.fc.weight", QT.BF16),
        f"mtp.{last}.confidence_head.proj.weight": ("mtp.conf_proj.weight", QT.F32),
        f"mtp.{last}.markov_head.embed.weight": ("mtp.markov_w1.weight", QT.BF16),
        f"mtp.{last}.markov_head.head.weight": ("mtp.markov_w2.weight", QT.BF16),
        f"mtp.{last}.norm.weight": ("mtp.output_norm.weight", QT.F32),
    }


def _make_dense_spec(
    checkpoint: Checkpoint,
    name: str,
    gguf_name: str,
    target_type: GGMLQuantizationType,
    layer: int | None,
    used_scales: set[str],
) -> TensorSpec:
    info = checkpoint.tensors[name]
    ne = tuple(reversed(info.shape))
    if info.dtype == "F8_E4M3":
        scale_name = name.removesuffix(".weight") + ".scale"
        if scale_name not in checkpoint.tensors:
            raise ValueError(f"{name}: FP8 weight missing companion scale {scale_name}")
        scale_info = checkpoint.tensors[scale_name]
        if scale_info.dtype != "F8_E8M0":
            raise ValueError(f"{scale_name}: expected F8_E8M0 scale, got {scale_info.dtype}")
        if target_type != QT.BF16:
            raise ValueError(f"{name}: FP8 weight must fold to BF16, not {target_type.name}")
        used_scales.add(scale_name)
        sources: tuple[str, ...] = (name, scale_name)
    elif info.dtype in ("BF16", "F32"):
        if info.dtype == "F32" and target_type == QT.BF16:
            raise ValueError(f"{name}: cannot narrow F32 dense weight to BF16")
        sources = (name,)
    else:
        raise ValueError(f"{name}: unsupported dense dtype {info.dtype}")

    return TensorSpec(
        name=gguf_name,
        kind="dense",
        ggml_type=target_type,
        ne=ne,
        nbytes=_dense_nbytes(target_type, ne),
        sources=sources,
        layer=layer,
    )


def _engram_hash_specs(args: ModelArgs) -> list[TensorSpec]:
    if not args.engram_layer_ids:
        return []
    n_eng = len(args.engram_layer_ids)
    n_cols = args.engram_n_heads * (args.engram_max_ngram_size - 1)
    return [
        TensorSpec("engram_token_map.weight", "engram_hash", QT.I32, (args.vocab_size,), 4 * args.vocab_size),
        TensorSpec("engram_primes.weight", "engram_hash", QT.I64, (n_cols, n_eng), 8 * n_cols * n_eng),
        TensorSpec("engram_offsets.weight", "engram_hash", QT.I64, (n_cols, n_eng), 8 * n_cols * n_eng),
        TensorSpec(
            "engram_multipliers.weight",
            "engram_hash",
            QT.I64,
            (args.engram_max_ngram_size, n_eng),
            8 * args.engram_max_ngram_size * n_eng,
        ),
    ]


def _engram_embed_specs(checkpoint: Checkpoint, args: ModelArgs) -> list[TensorSpec]:
    specs: list[TensorSpec] = []
    row_values = args.engram_head_dim
    if row_values <= 0 or row_values % 32 != 0:
        raise ValueError(f"engram_head_dim {row_values} must be a positive multiple of 32")
    row_scales = row_values // 32
    row_bytes = row_values + row_scales
    for layer, n_rows in zip(args.engram_layer_ids, args.engram_num_embeddings, strict=True):
        w_name = f"layers.{layer}.engram.embed.weight"
        s_name = f"layers.{layer}.engram.embed.scale"
        if w_name not in checkpoint.tensors or s_name not in checkpoint.tensors:
            raise ValueError(f"layers.{layer}.engram.embed: missing weight or scale in checkpoint")
        w_info = checkpoint.tensors[w_name]
        s_info = checkpoint.tensors[s_name]
        if w_info.dtype != "F8_E4M3" or w_info.shape != (n_rows, row_values):
            raise ValueError(f"{w_name}: expected F8_E4M3 {(n_rows, row_values)}, got {w_info.dtype} {w_info.shape}")
        if s_info.dtype != "F8_E8M0" or s_info.shape != (n_rows, row_scales):
            raise ValueError(f"{s_name}: expected F8_E8M0 {(n_rows, row_scales)}, got {s_info.dtype} {s_info.shape}")
        specs.append(
            TensorSpec(
                name=f"blk.{layer}.engram_embed.weight",
                kind="engram_embed",
                ggml_type=QT.I8,
                ne=(row_bytes, n_rows),
                nbytes=row_bytes * n_rows,
                sources=(w_name, s_name),
                layer=layer,
            )
        )
    return specs


def _expert_specs(
    checkpoint: Checkpoint,
    expert_present: set[tuple[str, int, int, str, str]],
    source_prefix: str,
    gguf_prefix: str,
    n_layers: int,
    n_experts: int,
    dim: int,
    inter: int,
) -> list[TensorSpec]:
    specs: list[TensorSpec] = []
    for layer in range(n_layers):
        for mat, w in _EXPERT_MATS:
            k = inter if mat == "down" else dim
            n = dim if mat == "down" else inter
            if k % 32 != 0:
                raise ValueError(f"{gguf_prefix}.{layer}.ffn_{mat}_exps.weight: K={k} is not a multiple of 32")
            for e in range(n_experts):
                w_name = f"{source_prefix}.{layer}.ffn.experts.{e}.{w}.weight"
                s_name = f"{source_prefix}.{layer}.ffn.experts.{e}.{w}.scale"
                if (source_prefix, layer, e, w, "weight") not in expert_present:
                    raise ValueError(f"{w_name}: missing in checkpoint")
                if (source_prefix, layer, e, w, "scale") not in expert_present:
                    raise ValueError(f"{s_name}: missing in checkpoint")
                w_info = checkpoint.tensors[w_name]
                s_info = checkpoint.tensors[s_name]
                if w_info.dtype != "I8" or w_info.shape != (n, k // 2):
                    raise ValueError(f"{w_name}: expected I8 {(n, k // 2)}, got {w_info.dtype} {w_info.shape}")
                if s_info.dtype != "F8_E8M0" or s_info.shape != (n, k // 32):
                    raise ValueError(f"{s_name}: expected F8_E8M0 {(n, k // 32)}, got {s_info.dtype} {s_info.shape}")
            slice_bytes = (k // 32) * 17 * n
            specs.append(
                TensorSpec(
                    name=f"{gguf_prefix}.{layer}.ffn_{mat}_exps.weight",
                    kind="mxfp4_exps",
                    ggml_type=QT.MXFP4,
                    ne=(k, n, n_experts),
                    nbytes=slice_bytes * n_experts,
                    layer=layer,
                    matrix=w,
                    source_prefix=source_prefix,
                )
            )
    return specs


def tensor_specs(
    checkpoint: Checkpoint,
    args: ModelArgs,
    *,
    engram_mode: str = "embed",
    include_mtp: bool = True,
) -> list[TensorSpec]:
    """Validate checkpoint tensors and return portable GGUF TensorSpecs in deterministic order."""
    if engram_mode not in ENGRAM_MODES:
        raise ValueError(f"unsupported engram_mode {engram_mode!r}; expected one of {ENGRAM_MODES}")

    if engram_mode == "standalone":
        if not args.engram_layer_ids:
            raise ValueError("engram_mode='standalone' requires non-empty engram_layer_ids in config")
        return [*_engram_hash_specs(args), *_engram_embed_specs(checkpoint, args)]

    dense_global: list[TensorSpec] = []
    dense_by_layer: dict[int, list[TensorSpec]] = {layer: [] for layer in range(args.n_layers)}
    mtp_global_specs: list[TensorSpec] = []
    mtp_by_stage: dict[int, list[TensorSpec]] = {stage: [] for stage in range(args.n_mtp_layers)}
    seen_scales: set[str] = set()
    used_scales: set[str] = set()
    expert_present: set[tuple[str, int, int, str, str]] = set()

    mtp_global_map = _mtp_global_rules(args.n_mtp_layers) if include_mtp else {}
    n_mtp_experts = args.dspark_n_routed_experts or args.n_routed_experts

    for name in checkpoint.tensors:
        pattern, section, idx, expert, w, part = _split_name(name)
        if _is_vision(name, pattern):
            continue
        if section == "mtp":
            if not include_mtp:
                continue
            if idx is not None and idx >= args.n_mtp_layers:
                raise ValueError(f"{name}: MTP stage {idx} >= n_mtp_layers ({args.n_mtp_layers})")
            if expert is not None:
                if expert >= n_mtp_experts:
                    raise ValueError(f"{name}: MTP expert {expert} >= dspark_n_routed_experts ({n_mtp_experts})")
                assert idx is not None and w is not None and part is not None
                expert_present.add(("mtp", idx, expert, w, part))
                continue
            if name.endswith(".scale"):
                seen_scales.add(name)
                continue
            if name in mtp_global_map:
                gguf_name, target_type = mtp_global_map[name]
                mtp_global_specs.append(_make_dense_spec(checkpoint, name, gguf_name, target_type, idx, used_scales))
                continue
            if pattern in _MTP_STAGE_DENSE_RULES:
                assert idx is not None
                gguf_pat, target_type = _MTP_STAGE_DENSE_RULES[pattern]
                gguf_name = gguf_pat.replace("mtp.S.", f"mtp.{idx}.")
                mtp_by_stage[idx].append(_make_dense_spec(checkpoint, name, gguf_name, target_type, idx, used_scales))
                continue
            raise ValueError(f"{name}: unrecognized MTP checkpoint tensor (pattern {pattern!r})")

        if section == "layers":
            assert idx is not None
            if idx >= args.n_layers:
                raise ValueError(f"{name}: layer {idx} >= n_layers ({args.n_layers})")
            if expert is not None:
                if expert >= args.n_routed_experts:
                    raise ValueError(f"{name}: expert {expert} >= n_routed_experts ({args.n_routed_experts})")
                assert w is not None and part is not None
                expert_present.add(("layers", idx, expert, w, part))
                continue
            if pattern in _ENGRAM_PATTERNS:
                if idx not in args.engram_layer_ids:
                    raise ValueError(f"{name}: layer {idx} not in engram_layer_ids {list(args.engram_layer_ids)}")
                continue
            if pattern.endswith(".scale"):
                seen_scales.add(name)
                continue
            if pattern not in _DENSE_RULES:
                raise ValueError(f"{name}: unrecognized checkpoint tensor (pattern {pattern!r})")
            gguf_pat, target_type = _DENSE_RULES[pattern]
            gguf_name = gguf_pat.replace("blk.L.", f"blk.{idx}.")
            dense_by_layer[idx].append(_make_dense_spec(checkpoint, name, gguf_name, target_type, idx, used_scales))
            continue

        if pattern.endswith(".scale"):
            seen_scales.add(name)
            continue
        if pattern not in _DENSE_RULES:
            raise ValueError(f"{name}: unrecognized checkpoint tensor (pattern {pattern!r})")
        gguf_name, target_type = _DENSE_RULES[pattern]
        dense_global.append(_make_dense_spec(checkpoint, name, gguf_name, target_type, None, used_scales))

    if orphan_scales := sorted(seen_scales - used_scales):
        raise ValueError(f"{orphan_scales[0]}: orphan scale tensor with no matching FP8 weight")

    global_order = {"token_embd.weight": 0, "output_norm.weight": 1, "output.weight": 2}
    dense_global.sort(key=lambda s: (global_order.get(s.name, 99), s.name))
    dense_specs = list(dense_global)
    for layer in range(args.n_layers):
        dense_specs.extend(sorted(dense_by_layer[layer], key=lambda s: s.name))

    mtp_dense_specs: list[TensorSpec] = []
    if include_mtp and args.n_mtp_layers > 0:
        got_global = {s.name for s in mtp_global_specs}
        want_global = {g for g, _ in mtp_global_map.values()}
        if missing := sorted(want_global - got_global):
            raise ValueError(f"missing required MTP global tensor(s): {', '.join(missing)}")
        mtp_global_order = {
            "mtp.enc.output_norm.weight": 0,
            "mtp.fc.weight": 1,
            "mtp.conf_proj.weight": 2,
            "mtp.markov_w1.weight": 3,
            "mtp.markov_w2.weight": 4,
            "mtp.output_norm.weight": 5,
        }
        mtp_dense_specs.extend(sorted(mtp_global_specs, key=lambda s: (mtp_global_order.get(s.name, 99), s.name)))
        for stage in range(args.n_mtp_layers):
            mtp_dense_specs.extend(sorted(mtp_by_stage[stage], key=lambda s: s.name))

    hash_specs = _engram_hash_specs(args)
    expert_specs = _expert_specs(
        checkpoint,
        expert_present,
        "layers",
        "blk",
        args.n_layers,
        args.n_routed_experts,
        args.dim,
        args.moe_inter_dim,
    )
    mtp_expert_specs: list[TensorSpec] = []
    if include_mtp and args.n_mtp_layers > 0:
        mtp_expert_specs = _expert_specs(
            checkpoint,
            expert_present,
            "mtp",
            "mtp",
            args.n_mtp_layers,
            n_mtp_experts,
            args.dim,
            args.moe_inter_dim,
        )

    engram_specs = _engram_embed_specs(checkpoint, args) if (engram_mode == "embed" and args.engram_layer_ids) else []
    return [*dense_specs, *mtp_dense_specs, *hash_specs, *expert_specs, *mtp_expert_specs, *engram_specs]


def _token_string(val: object) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, dict) and isinstance(val.get("content"), str):
        return val["content"]
    return None


def _tokenizer_kvs(checkpoint_dir: Path, args: ModelArgs, hf_config: dict) -> list[tuple]:
    tok_json = json.loads((checkpoint_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg_path = checkpoint_dir / "tokenizer_config.json"
    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}

    vocab_map: dict[str, int] = tok_json["model"]["vocab"]
    id_to_token: dict[int, str] = {idx: tok for tok, idx in vocab_map.items()}
    added_types: dict[int, int] = {}
    for entry in tok_json.get("added_tokens", []):
        tid = int(entry["id"])
        id_to_token[tid] = entry["content"]
        added_types[tid] = _TOKEN_CONTROL if entry.get("special", False) else _TOKEN_USER_DEFINED

    vocab_size = len(id_to_token)
    if vocab_size != args.vocab_size:
        raise ValueError(f"tokenizer.json has {vocab_size} tokens, but args.vocab_size is {args.vocab_size}")
    tokens: list[str] = []
    token_types: list[int] = []
    for tid in range(vocab_size):
        if tid not in id_to_token:
            raise ValueError(f"tokenizer.json is missing token id {tid}")
        tokens.append(id_to_token[tid])
        token_types.append(added_types.get(tid, _TOKEN_NORMAL))

    raw_merges = tok_json["model"].get("merges", [])
    merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]

    token_to_id = {tok: tid for tid, tok in enumerate(tokens)}

    def resolve_id(cfg_key: str, hf_key: str, default: int) -> int:
        tok_str = _token_string(tok_cfg.get(cfg_key))
        if tok_str is not None and tok_str in token_to_id:
            return token_to_id[tok_str]
        if hf_key in hf_config and hf_config[hf_key] is not None:
            return int(hf_config[hf_key])
        return default

    bos_id = resolve_id("bos_token", "bos_token_id", 0)
    eos_id = resolve_id("eos_token", "eos_token_id", 1)
    pad_id = resolve_id("pad_token", "pad_token_id", eos_id)

    kvs: list[tuple] = [
        ("tokenizer.ggml.model", VT.STRING, "gpt2"),
        ("tokenizer.ggml.pre", VT.STRING, "joyai-llm"),
        ("tokenizer.ggml.tokens", VT.ARRAY, tokens, VT.STRING),
        ("tokenizer.ggml.token_type", VT.ARRAY, token_types, VT.INT32),
        ("tokenizer.ggml.merges", VT.ARRAY, merges, VT.STRING),
        ("tokenizer.ggml.bos_token_id", VT.UINT32, bos_id),
        ("tokenizer.ggml.eos_token_id", VT.UINT32, eos_id),
        ("tokenizer.ggml.padding_token_id", VT.UINT32, pad_id),
        ("tokenizer.ggml.add_bos_token", VT.BOOL, bool(tok_cfg.get("add_bos_token", False))),
        ("tokenizer.ggml.add_eos_token", VT.BOOL, bool(tok_cfg.get("add_eos_token", False))),
    ]
    chat_template = tok_cfg.get("chat_template")
    if not (isinstance(chat_template, str) and chat_template):
        jinja_path = checkpoint_dir / "chat_template.jinja"
        if jinja_path.is_file():
            chat_template = jinja_path.read_text(encoding="utf-8")
    if isinstance(chat_template, str) and chat_template:
        kvs.append(("tokenizer.chat_template", VT.STRING, chat_template))
    return kvs


def _engram_kvs(args: ModelArgs) -> list[tuple]:
    p = f"{ARCH}."
    return [
        (p + "engram.present", VT.BOOL, bool(args.engram_layer_ids)),
        (p + "engram.layer_ids", VT.ARRAY, [int(x) for x in args.engram_layer_ids], VT.INT32),
        (p + "engram.num_embeddings", VT.ARRAY, [int(x) for x in args.engram_num_embeddings], VT.INT32),
        (p + "engram_head_dim", VT.UINT32, int(args.engram_head_dim)),
        (p + "engram_n_heads", VT.UINT32, int(args.engram_n_heads)),
        (p + "engram_max_ngram_size", VT.UINT32, int(args.engram_max_ngram_size)),
        (p + "engram_vocab_size", VT.UINT32, int(args.engram_vocab_size)),
        (p + "engram_compressed_vocab_size", VT.UINT32, int(args.engram_compressed_vocab_size)),
        (p + "engram_pad_token_id", VT.UINT32, int(args.engram_pad_id)),
    ]


def metadata_kvs(
    checkpoint_dir: Path | str,
    args: ModelArgs,
    *,
    engram_mode: str = "embed",
    include_mtp: bool = True,
) -> list[tuple]:
    """Shard-0 metadata KVs (excluding general.alignment and split.*)."""
    if engram_mode not in ENGRAM_MODES:
        raise ValueError(f"unsupported engram_mode {engram_mode!r}; expected one of {ENGRAM_MODES}")

    p = f"{ARCH}."
    if engram_mode == "standalone":
        return [
            ("general.architecture", VT.STRING, ARCH),
            ("general.type", VT.STRING, "engram"),
            ("general.name", VT.STRING, ENGRAM_MODEL_NAME),
            (p + "vocab_size", VT.UINT32, int(args.vocab_size)),
            *_engram_kvs(args),
        ]

    root = Path(checkpoint_dir)
    hf_cfg_path = root / "config.json"
    hf_config = json.loads(hf_cfg_path.read_text(encoding="utf-8")) if hf_cfg_path.is_file() else {}

    context_length = int(hf_config.get("max_position_embeddings", args.max_seq_len))
    if args.score_func not in _SCORE_FUNC_ID:
        raise ValueError(f"unsupported score_func {args.score_func!r}; expected one of {sorted(_SCORE_FUNC_ID)}")
    gating_func = _SCORE_FUNC_ID[args.score_func]
    swiglu_array = [float(args.swiglu_limit)] * args.n_layers

    dspark_present = bool(include_mtp and args.n_mtp_layers > 0)
    dspark_experts = int(args.dspark_n_routed_experts or args.n_routed_experts)
    dspark_used = int(args.dspark_n_activated_experts or args.n_activated_experts)
    dspark_targets = [int(x) for x in args.dspark_target_layer_ids]

    kvs: list[tuple] = [
        ("general.architecture", VT.STRING, ARCH),
        ("general.type", VT.STRING, "model"),
        ("general.name", VT.STRING, MODEL_NAME),
        (p + "vocab_size", VT.UINT32, int(args.vocab_size)),
        (p + "context_length", VT.UINT32, context_length),
        (p + "embedding_length", VT.UINT32, int(args.dim)),
        (p + "block_count", VT.UINT32, int(args.n_layers)),
        (p + "attention.head_count", VT.UINT32, int(args.n_heads)),
        (p + "attention.head_count_kv", VT.UINT32, 1),
        (p + "attention.key_length", VT.UINT32, int(args.head_dim)),
        (p + "attention.value_length", VT.UINT32, int(args.head_dim)),
        (p + "attention.q_lora_rank", VT.UINT32, int(args.q_lora_rank)),
        (p + "attention.output_group_count", VT.UINT32, int(args.o_groups)),
        (p + "attention.output_lora_rank", VT.UINT32, int(args.o_lora_rank)),
        (p + "attention.sliding_window", VT.UINT32, int(args.window_size)),
        (p + "attention.compress_ratios", VT.ARRAY, [int(x) for x in args.compress_ratios], VT.INT32),
        (p + "attention.layer_norm_rms_epsilon", VT.FLOAT32, float(args.norm_eps)),
        (p + "attention.compress_rope_freq_base", VT.FLOAT32, float(args.compress_rope_theta)),
        (p + "attention.indexer.head_count", VT.UINT32, int(args.index_n_heads)),
        (p + "attention.indexer.key_length", VT.UINT32, int(args.index_head_dim)),
        (p + "attention.indexer.top_k", VT.UINT32, int(args.index_topk)),
        (p + "attention.candidate_block_size", VT.UINT32, int(args.candidate_block_size)),
        (p + "attention.candidate_topk_blocks", VT.UINT32, int(args.candidate_topk_blocks)),
        (p + "kv_source_layer_ids", VT.ARRAY, [int(x) for x in args.kv_source_layers], VT.INT32),
        (p + "index_source_layer_ids", VT.ARRAY, [int(x) for x in args.index_source_layers], VT.INT32),
        (p + "rope.dimension_count", VT.UINT32, int(args.rope_head_dim)),
        (p + "rope.freq_base", VT.FLOAT32, float(args.rope_theta)),
        (p + "rope.scaling.type", VT.STRING, "yarn"),
        (p + "rope.scaling.factor", VT.FLOAT32, float(args.rope_factor)),
        (p + "rope.scaling.original_context_length", VT.UINT32, int(args.original_seq_len)),
        (p + "rope.scaling.yarn_beta_fast", VT.FLOAT32, float(args.beta_fast)),
        (p + "rope.scaling.yarn_beta_slow", VT.FLOAT32, float(args.beta_slow)),
        (p + "expert_count", VT.UINT32, int(args.n_routed_experts)),
        (p + "expert_used_count", VT.UINT32, int(args.n_activated_experts)),
        (p + "expert_shared_count", VT.UINT32, int(args.n_shared_experts)),
        (p + "expert_feed_forward_length", VT.UINT32, int(args.moe_inter_dim)),
        (p + "expert_weights_scale", VT.FLOAT32, float(args.route_scale)),
        (p + "expert_weights_norm", VT.BOOL, bool(args.norm_topk_prob)),
        (p + "expert_gating_func", VT.UINT32, gating_func),
        (p + "expert_scoring_func", VT.STRING, str(args.score_func)),
        (p + "swiglu_clamp_shexp", VT.ARRAY, swiglu_array, VT.FLOAT32),
        (p + "swiglu_clamp_exp", VT.ARRAY, swiglu_array, VT.FLOAT32),
        (p + "hyper_connection.count", VT.UINT32, int(args.hc_mult)),
        (p + "hyper_connection.sinkhorn_iterations", VT.UINT32, int(args.hc_sinkhorn_iters)),
        (p + "hyper_connection.epsilon", VT.FLOAT32, float(args.hc_eps)),
        (p + "hash_layer_count", VT.UINT32, 0),
        (p + "dspark_target_layer_ids", VT.ARRAY, dspark_targets, VT.INT32),
        (p + "dspark.present", VT.BOOL, dspark_present),
        (p + "dspark.block_count", VT.UINT32, int(args.n_mtp_layers)),
        (p + "dspark.block_size", VT.UINT32, int(args.dspark_block_size)),
        (p + "dspark.noise_token_id", VT.UINT32, int(args.dspark_noise_token_id)),
        (p + "dspark.target_layers", VT.ARRAY, dspark_targets, VT.INT32),
        (p + "dspark.markov_rank", VT.UINT32, int(args.dspark_markov_rank)),
        (p + "dspark.expert_count", VT.UINT32, dspark_experts),
        (p + "dspark.expert_used_count", VT.UINT32, dspark_used),
        (p + "dspark.has_confidence_head", VT.BOOL, True),
        (p + "dspark.sample_from_anchor", VT.BOOL, True),
        (p + "dspark.hyper_connection.single_pass", VT.BOOL, True),
    ]
    if args.candidate_source_layer >= 0:
        kvs.append((p + "attention.candidate_source_layer_id", VT.UINT32, int(args.candidate_source_layer)))

    kvs.extend(_engram_kvs(args))
    kvs.extend(_tokenizer_kvs(root, args, hf_config))
    return kvs
