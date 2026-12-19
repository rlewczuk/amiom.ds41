# SPDX-License-Identifier: Apache-2.0
"""Pure-numpy synthetic miniature DeepSeek-V4.1-Flash-1214 checkpoints and safetensors writer (zero torch)."""

import functools
import json
import struct
from pathlib import Path

import numpy as np
import tokenizers
from tokenizers import AddedToken, decoders, models, pre_tokenizers

from amiom_convert.config import ModelArgs
from amiom_convert.engram import EngramLayout, build_compressed_token_map

ENGRAM_HEAD_DIM = 256
ENGRAM_PAD_ID = 2

SPECIAL_TOKENS = ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>")
_MERGES = [
    ("t", "h"),
    ("th", "e"),
    ("T", "h"),
    ("Th", "e"),
    ("T", "H"),
    ("TH", "E"),
    ("Ġ", "the"),
    ("Ã", "©"),
    ("th", "Ã©"),
    ("Ġ", "Ġ"),
    ("ĠĠ", "ĠĠ"),
    ("Ċ", "Ċ"),
]


def _bytes_to_unicode() -> list[str]:
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars, extra = {}, 0
    for b in range(256):
        if b in printable:
            chars[b] = chr(b)
        else:
            chars[b] = chr(256 + extra)
            extra += 1
    return [chars[b] for b in range(256)]


def make_tokenizer() -> tokenizers.Tokenizer:
    tokens = [*SPECIAL_TOKENS, *_bytes_to_unicode(), *(a + b for a, b in _MERGES)]
    vocab = {token: i for i, token in enumerate(tokens)}
    tok = tokenizers.Tokenizer(models.BPE(vocab, list(_MERGES)))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL_TOKENS])
    return tok


@functools.cache
def _compressed_vocab() -> tuple[int, int]:
    tok = make_tokenizer()
    _, comp = build_compressed_token_map(tok)
    return tok.get_vocab_size(with_added_tokens=True), comp


def tiny_1214_args() -> ModelArgs:
    """Miniature DeepSeek-V4.1-Flash-1214 ModelArgs with 3 MTP stages and 264 B/row Engram."""
    vocab, compressed = _compressed_vocab()
    eng_args = ModelArgs(
        engram_layer_ids=(0, 1),
        engram_max_ngram_size=2,
        engram_n_heads=2,
        engram_vocab_size=16,
    )
    layout = EngramLayout.from_args(eng_args)
    assert layout is not None
    engram_rows = tuple(sum(p for per_ngram in layer for p in per_ngram) for layer in layout.primes)
    return ModelArgs(
        vocab_size=vocab,
        dim=64,
        moe_inter_dim=64,
        n_layers=4,
        n_mtp_layers=3,
        n_heads=4,
        n_routed_experts=2,
        n_activated_experts=2,
        q_lora_rank=32,
        head_dim=32,
        o_groups=2,
        o_lora_rank=32,
        compress_ratios=(0, 2, 1, 1, 0, 0, 0),
        kv_source_layers=(1, 2),
        index_source_layers=(1, 2, 3),
        candidate_source_layer=2,
        index_n_heads=2,
        index_head_dim=32,
        hc_mult=2,
        engram_layer_ids=(0, 1),
        engram_num_embeddings=engram_rows,
        engram_max_ngram_size=2,
        engram_vocab_size=16,
        engram_n_heads=2,
        engram_head_dim=ENGRAM_HEAD_DIM,
        engram_pad_id=ENGRAM_PAD_ID,
        engram_compressed_vocab_size=compressed,
        dspark_block_size=5,
        dspark_noise_token_id=2,
        dspark_target_layer_ids=(1, 2, 3),
        dspark_markov_rank=16,
        dspark_n_routed_experts=2,
        dspark_n_activated_experts=1,
    )


def save_safetensors(tensors: dict[str, tuple[str, tuple[int, ...], bytes]], path: Path) -> int:
    """Write a safetensors file from {name: (dtype_str, shape, raw_bytes)}. Returns data bytes."""
    header: dict[str, object] = {}
    payloads: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        dtype, shape, raw = tensors[name]
        end = offset + len(raw)
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, end]}
        payloads.append(raw)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payloads:
            f.write(chunk)
    return offset


def _ceil32(n: int) -> int:
    return -(-n // 32)


def _rand_bf16(rng: np.random.Generator, shape: tuple[int, ...]) -> bytes:
    arr = rng.standard_normal(shape).astype("<f4")
    u16 = (arr.view("<u4") >> 16).astype("<u2")
    return u16.tobytes()


def _rand_f32(rng: np.random.Generator, shape: tuple[int, ...]) -> bytes:
    return rng.standard_normal(shape).astype("<f4").tobytes()


def _rand_fp8(rng: np.random.Generator, shape: tuple[int, ...]) -> bytes:
    x = rng.integers(0, 256, shape, dtype=np.uint8)
    while (nan := (x & 0x7F) == 0x7F).any():
        x[nan] = rng.integers(0, 256, int(nan.sum()), dtype=np.uint8)
    return x.tobytes()


def _rand_e8m0(rng: np.random.Generator, shape: tuple[int, ...], low: int = 120, high: int = 131) -> bytes:
    return rng.integers(low, high, shape, dtype=np.uint8).tobytes()


def _rand_fp4(rng: np.random.Generator, shape: tuple[int, ...]) -> bytes:
    return rng.integers(0, 256, shape, dtype=np.uint8).tobytes()


TensorMap = dict[str, tuple[str, tuple[int, ...], bytes]]


def _model_tensors(args: ModelArgs, seed: int) -> tuple[TensorMap, TensorMap]:
    """Return (backbone_and_mtp_tensors, vision_tensors)."""
    rng = np.random.default_rng(seed)
    main: dict[str, tuple[str, tuple[int, ...], bytes]] = {}

    def bf16(name: str, *shape: int) -> None:
        main[name] = ("BF16", shape, _rand_bf16(rng, shape))

    def f32(name: str, *shape: int) -> None:
        main[name] = ("F32", shape, _rand_f32(rng, shape))

    def fp8(stem: str, r: int, c: int) -> None:
        main[f"{stem}.weight"] = ("F8_E4M3", (r, c), _rand_fp8(rng, (r, c)))
        main[f"{stem}.scale"] = ("F8_E8M0", (_ceil32(r), _ceil32(c)), _rand_e8m0(rng, (_ceil32(r), _ceil32(c))))

    def fp4(stem: str, r: int, c: int) -> None:
        main[f"{stem}.weight"] = ("I8", (r, c // 2), _rand_fp4(rng, (r, c // 2)))
        main[f"{stem}.scale"] = ("F8_E8M0", (r, c // 32), _rand_e8m0(rng, (r, c // 32)))

    d, inter, hc = args.dim, args.moe_inter_dim, args.hc_mult
    hd, q, o = args.head_dim, args.q_lora_rank, args.o_groups * args.o_lora_rank
    m = (2 + hc) * hc

    bf16("embed.weight", args.vocab_size, d)
    for layer in range(args.n_layers):
        ratio = args.compress_ratios[layer]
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
        main[p + "embed.weight"] = ("F8_E4M3", (rows, ehd), _rand_fp8(rng, (rows, ehd)))
        main[p + "embed.scale"] = ("F8_E8M0", (rows, ehd // 32), _rand_e8m0(rng, (rows, ehd // 32)))
        fp8(p + "wkv", d * (hc + 1), (args.engram_max_ngram_size - 1) * args.engram_n_heads * ehd)
        bf16(p + "q_weight", hc, d)
        bf16(p + "k_weight", hc, d)

    bf16("head.weight", args.vocab_size, d)
    bf16("norm.weight", d)

    # 3-stage MTP / DSpark tensors
    n_mtp_experts = args.dspark_n_routed_experts or args.n_routed_experts
    for stage in range(args.n_mtp_layers):
        p = f"mtp.{stage}."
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
        bf16(p + "ffn.gate.weight", n_mtp_experts, d)
        f32(p + "ffn.gate.bias", n_mtp_experts)
        f32(p + "ffn.gate.bias_vl", n_mtp_experts)
        for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
            fp8(p + f"ffn.shared_experts.{w}", r, c)
        for expert in range(n_mtp_experts):
            for w, (r, c) in (("w1", (inter, d)), ("w2", (d, inter)), ("w3", (inter, d))):
                fp4(p + f"ffn.experts.{expert}.{w}", r, c)

    if args.n_mtp_layers > 0:
        last = args.n_mtp_layers - 1
        n_targets = len(args.dspark_target_layer_ids) or 1
        bf16("mtp.0.main_norm.weight", d)
        fp8("mtp.0.main_proj", d, n_targets * d)
        bf16(f"mtp.{last}.confidence_head.proj.weight", 1, d + args.dspark_markov_rank)
        bf16(f"mtp.{last}.markov_head.embed.weight", args.vocab_size, args.dspark_markov_rank)
        bf16(f"mtp.{last}.markov_head.head.weight", args.vocab_size, args.dspark_markov_rank)
        bf16(f"mtp.{last}.norm.weight", d)

    vision: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "vision.patch_embed.proj.weight": ("BF16", (16, 12), _rand_bf16(rng, (16, 12))),
        "aligner.w1.weight": ("BF16", (d, 16), _rand_bf16(rng, (d, 16))),
        "aligner.w1.bias": ("BF16", (d,), _rand_bf16(rng, (d,))),
        "image_start": ("BF16", (d,), _rand_bf16(rng, (d,))),
        "image_end": ("BF16", (d,), _rand_bf16(rng, (d,))),
        "image_newline": ("BF16", (d,), _rand_bf16(rng, (d,))),
    }
    return main, vision


def write_tiny_1214_checkpoint(
    dir: Path | str,
    *,
    seed: int = 0,
    args: ModelArgs | None = None,
    use_jinja_fallback: bool = True,
    extra_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] | None = None,
) -> Path:
    """Write a pure-numpy synthetic DeepSeek-V4.1-Flash-1214 safetensors checkpoint."""
    root = Path(dir)
    root.mkdir(parents=True, exist_ok=True)
    if args is None:
        args = tiny_1214_args()

    main, vision = _model_tensors(args, seed)
    if extra_tensors:
        main.update(extra_tensors)

    shard1_name = "model-00001-of-00002.safetensors"
    shard2_name = "model-00002-of-00002.safetensors"
    sz1 = save_safetensors(main, root / shard1_name)
    sz2 = save_safetensors(vision, root / shard2_name)

    weight_map = {k: shard1_name for k in main} | {k: shard2_name for k in vision}
    index = {"metadata": {"total_size": sz1 + sz2}, "weight_map": dict(sorted(weight_map.items()))}
    (root / "model.safetensors.index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")

    (root / "inference").mkdir(exist_ok=True)
    inf_cfg = {k: list(v) if isinstance(v, tuple) else v for k, v in args.__dict__.items()}
    (root / "inference" / "config.json").write_text(json.dumps(inf_cfg, indent=2), encoding="utf-8")

    hf_cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "vocab_size": args.vocab_size,
        "hidden_size": args.dim,
        "moe_intermediate_size": args.moe_inter_dim,
        "num_hidden_layers": args.n_layers,
        "num_nextn_predict_layers": args.n_mtp_layers,
        "num_attention_heads": args.n_heads,
        "n_routed_experts": args.n_routed_experts,
        "num_experts_per_tok": args.n_activated_experts,
        "max_position_embeddings": args.max_seq_len,
        "torch_dtype": "bfloat16",
    }
    (root / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")
    (root / "tokenizer.json").write_text(make_tokenizer().to_str(), encoding="utf-8")

    tok_cfg: dict[str, object] = {
        "bos_token": {"__type": "AddedToken", "content": SPECIAL_TOKENS[0]},
        "eos_token": {"__type": "AddedToken", "content": SPECIAL_TOKENS[1]},
        "pad_token": {"__type": "AddedToken", "content": SPECIAL_TOKENS[2]},
        "add_bos_token": False,
        "add_eos_token": False,
    }
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    if use_jinja_fallback:
        (root / "chat_template.jinja").write_text(template, encoding="utf-8")
    else:
        tok_cfg["chat_template"] = template
    (root / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2), encoding="utf-8")
    return root
