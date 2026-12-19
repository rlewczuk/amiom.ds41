# SPDX-License-Identifier: Apache-2.0
"""Portable DeepSeek-V4.1-Flash-1214 GGUF v3 verifier.

Validates headers, alignment, sharding, zero vision tensors, strict UE8M0 <= 246,
optional safetensors numerical equivalence, and optional standalone Unsloth DSpark schema/value parity.
"""

import argparse
import concurrent.futures
import dataclasses
import os
import re
from pathlib import Path

import gguf
import numpy as np

from amiom_convert import engram, gguf_io, pack, plan, quant, rules
from amiom_convert.config import load_config
from amiom_convert.sources import Checkpoint

QT = gguf.GGMLQuantizationType
_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")
_CHUNK_BYTES = 16 << 20
_FULL_DENSE_LIMIT = 4 << 20  # Compare 100% of dense tensors <= 4 MiB, sample stripes for larger ones
_ENGRAM_SAMPLE_ROWS = 4096

_REQUIRED_DEEPSEEK_KEYS = (
    "deepseek41.vocab_size",
    "deepseek41.embedding_length",
    "deepseek41.block_count",
    "deepseek41.attention.head_count",
    "deepseek41.attention.key_length",
    "deepseek41.attention.q_lora_rank",
    "deepseek41.attention.output_group_count",
    "deepseek41.attention.output_lora_rank",
    "deepseek41.attention.sliding_window",
    "deepseek41.attention.compress_ratios",
    "deepseek41.attention.layer_norm_rms_epsilon",
    "deepseek41.attention.compress_rope_freq_base",
    "deepseek41.attention.indexer.head_count",
    "deepseek41.attention.indexer.key_length",
    "deepseek41.kv_source_layer_ids",
    "deepseek41.index_source_layer_ids",
    "deepseek41.rope.dimension_count",
    "deepseek41.rope.freq_base",
    "deepseek41.rope.scaling.factor",
    "deepseek41.rope.scaling.original_context_length",
    "deepseek41.rope.scaling.yarn_beta_fast",
    "deepseek41.rope.scaling.yarn_beta_slow",
    "deepseek41.expert_count",
    "deepseek41.expert_used_count",
    "deepseek41.expert_feed_forward_length",
    "deepseek41.expert_weights_scale",
    "deepseek41.swiglu_clamp_shexp",
    "deepseek41.hyper_connection.count",
    "deepseek41.hyper_connection.sinkhorn_iterations",
    "deepseek41.hyper_connection.epsilon",
    "deepseek41.engram.present",
    "deepseek41.engram.layer_ids",
    "deepseek41.engram.num_embeddings",
    "deepseek41.engram_head_dim",
    "deepseek41.engram_n_heads",
    "deepseek41.engram_max_ngram_size",
    "deepseek41.engram_vocab_size",
    "deepseek41.engram_compressed_vocab_size",
    "deepseek41.engram_pad_token_id",
)

_REQUIRED_ENGRAM_KEYS = (
    "deepseek41.vocab_size",
    "deepseek41.engram.present",
    "deepseek41.engram.layer_ids",
    "deepseek41.engram.num_embeddings",
    "deepseek41.engram_head_dim",
    "deepseek41.engram_n_heads",
    "deepseek41.engram_max_ngram_size",
    "deepseek41.engram_vocab_size",
    "deepseek41.engram_compressed_vocab_size",
    "deepseek41.engram_pad_token_id",
)

_REQUIRED_TOKENIZER_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token",
)

_REQUIRED_DSPARK_KEYS = (
    "deepseek41.dspark.present",
    "deepseek41.dspark.block_count",
    "deepseek41.dspark.block_size",
    "deepseek41.dspark.noise_token_id",
    "deepseek41.dspark.target_layers",
    "deepseek41.dspark.markov_rank",
    "deepseek41.dspark.expert_count",
    "deepseek41.dspark.expert_used_count",
)


class VerifyError(ValueError):
    """Portable GGUF verification failed."""


@dataclasses.dataclass(frozen=True)
class VerifySummary:
    shard_count: int
    tensor_count: int
    total_bytes: int
    engram_tables: int
    mtp_tensors: int


def _user_keys(reader: gguf.GGUFReader) -> list[str]:
    return [k for k in reader.fields if not k.startswith("GGUF.")]


def _get(reader: gguf.GGUFReader, key: str, path: Path):
    field = reader.get_field(key)
    if field is None:
        raise VerifyError(f"{path.name}: missing required metadata key {key!r}")
    return field.contents()


def _discover_shards(path: Path) -> tuple[list[Path], list[gguf.GGUFReader]]:
    if not path.is_file():
        raise VerifyError(f"{path}: file does not exist")
    try:
        initial = gguf.GGUFReader(path)
    except Exception as err:
        raise VerifyError(f"{path.name}: failed to parse GGUF header: {err}") from err

    split_count_field = initial.get_field("split.count")
    if split_count_field is None:
        return [path], [initial]

    count = int(split_count_field.contents())
    if count <= 1:
        raise VerifyError(f"{path.name}: single-file portable GGUF must omit split.count (found {count})")

    m = _SHARD_RE.match(path.name)
    if not m:
        raise VerifyError(f"{path.name}: multi-shard filename must match <prefix>-<NNNNN>-of-<MMMMM>.gguf")
    prefix, one_based, total = m.group(1), int(m.group(2)), int(m.group(3))
    if total != count:
        raise VerifyError(f"{path.name}: filename shard count {total} != split.count {count}")
    if not (1 <= one_based <= total):
        raise VerifyError(f"{path.name}: filename shard index {one_based} out of range 1..{total}")

    paths: list[Path] = []
    readers: list[gguf.GGUFReader] = []
    for idx in range(count):
        shard_path = path.parent / f"{prefix}-{idx + 1:05d}-of-{count:05d}.gguf"
        if not shard_path.is_file():
            raise VerifyError(f"{shard_path.name}: missing shard {idx + 1} of {count}")
        paths.append(shard_path)
        if idx == one_based - 1:
            readers.append(initial)
        else:
            try:
                readers.append(gguf.GGUFReader(shard_path))
            except Exception as err:
                raise VerifyError(f"{shard_path.name}: failed to parse GGUF header: {err}") from err
    return paths, readers


def _is_vision_tensor_name(name: str) -> bool:
    return (
        name.startswith(("vision.", "aligner."))
        or name in ("image_start", "image_end", "image_newline")
        or "bias_vl" in name
    )


def _check_tensor_values(path: Path, tensor, head_dim: int) -> None:
    """Stream-verify finite, canonical values and strict UE8M0 <= 246 for one tensor."""
    ttype = tensor.tensor_type
    nbytes = int(tensor.n_bytes)
    offset = int(tensor.data_offset)
    name = tensor.name

    with open(path, "rb") as f:
        f.seek(offset)
        remaining = nbytes
        if ttype == QT.BF16:
            chunk_sz = (_CHUNK_BYTES // 2) * 2
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 2 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u16 = np.frombuffer(raw, dtype="<u2")
                if ((u16 & 0x7F80) == 0x7F80).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite BF16 value")
                if (u16 == 0x8000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 BF16 value")
                remaining -= len(raw)
        elif ttype == QT.F32:
            chunk_sz = (_CHUNK_BYTES // 4) * 4
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 4 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                u32 = np.frombuffer(raw, dtype="<u4")
                if ((u32 & 0x7F800000) == 0x7F800000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-finite F32 value")
                if (u32 == 0x80000000).any():
                    raise VerifyError(f"{path.name}: {name}: contains non-canonical -0 F32 value")
                remaining -= len(raw)
        elif ttype == QT.MXFP4:
            if nbytes % 17 != 0:
                raise VerifyError(f"{path.name}: {name}: MXFP4 byte size {nbytes} is not a multiple of 17")
            chunk_sz = (_CHUNK_BYTES // 17) * 17
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % 17 != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 17)
                try:
                    quant.validate_ue8m0(blocks[:, 0], name=f"{path.name}: {name}")
                except ValueError as err:
                    raise VerifyError(str(err)) from err
                packed = blocks[:, 1:]
                if ((packed & 0x0F) == 0x8).any() or (((packed >> 4) & 0x0F) == 0x8).any():
                    raise VerifyError(f"{path.name}: {name}: MXFP4 contains non-canonical -0 nibble (0x8)")
                remaining -= len(raw)
        elif ttype == QT.I8 and name.endswith(".engram_embed.weight"):
            if head_dim <= 0 or head_dim % 32 != 0:
                raise VerifyError(f"{path.name}: {name}: invalid engram_head_dim {head_dim}")
            row_bytes = head_dim + head_dim // 32
            if nbytes % row_bytes != 0:
                raise VerifyError(f"{path.name}: {name}: byte size {nbytes} is not a multiple of {row_bytes}")
            chunk_sz = max(row_bytes, (_CHUNK_BYTES // row_bytes) * row_bytes)
            while remaining > 0:
                raw = f.read(min(remaining, chunk_sz))
                if not raw or len(raw) % row_bytes != 0:
                    raise VerifyError(f"{path.name}: {name}: unexpected EOF ({remaining} bytes remaining)")
                rows = np.frombuffer(raw, dtype=np.uint8).reshape(-1, row_bytes)
                try:
                    quant.validate_fp8(rows[:, :head_dim], name=f"{path.name}: {name}")
                    quant.validate_ue8m0(rows[:, head_dim:], name=f"{path.name}: {name}")
                except ValueError as err:
                    raise VerifyError(str(err)) from err
                remaining -= len(raw)


def _pread_bytes(path: Path, offset: int, size: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    if len(data) != size:
        raise VerifyError(f"{path.name}: short read at {offset} ({len(data)} != {size})")
    return data


def _verify_against_checkpoint(
    checkpoint_dir: Path,
    tensors_by_name: dict[str, tuple[Path, object]],
    *,
    engram_mode: str,
    include_mtp: bool,
) -> None:
    """Numerically verify converted GGUF tensors against source safetensors."""
    ckpt = Checkpoint(checkpoint_dir, metadata=plan.checkpoint_metadata_files(checkpoint_dir))
    args = load_config(checkpoint_dir)
    specs = rules.tensor_specs(ckpt, args, engram_mode=engram_mode, include_mtp=include_mtp)

    spec_names = {s.name for s in specs}
    got_names = set(tensors_by_name)
    if missing := sorted(spec_names - got_names):
        raise VerifyError(f"checkpoint comparison: missing GGUF tensor(s): {missing[:5]}")
    if extra := sorted(got_names - spec_names):
        raise VerifyError(f"checkpoint comparison: unexpected GGUF tensor(s): {extra[:5]}")

    hash_cache = engram.hash_tables(checkpoint_dir, args) if args.engram_layer_ids else {}

    for spec in specs:
        sp, t = tensors_by_name[spec.name]
        base_off = int(t.data_offset)
        if spec.kind == "engram_hash":
            _, _, expected = hash_cache[spec.name]
            got = _pread_bytes(sp, base_off, spec.nbytes)
            if got != expected:
                raise VerifyError(f"{sp.name}: {spec.name}: hash table bytes do not match checkpoint")
        elif spec.kind == "dense":
            w_name = spec.sources[0]
            w_info = ckpt.tensors[w_name]
            if w_info.dtype == "F8_E4M3":
                s_name = spec.sources[1]
                n_rows, n_cols = w_info.shape
                scales = ckpt.read(s_name)
                if spec.nbytes <= _FULL_DENSE_LIMIT:
                    row_ranges = [range(0, n_rows)]
                else:
                    mid = (n_rows // 2) // 32 * 32
                    tail = max(0, (n_rows - 32) // 32 * 32)
                    row_ranges = [range(0, min(32, n_rows)), range(mid, min(mid + 32, n_rows)), range(tail, n_rows)]
                row_bytes = n_cols * 2
                for r in row_ranges:
                    w_chunk = ckpt.read(w_name, rows=r)
                    s_chunk = scales[r.start // 32 : -(-r.stop // 32)]
                    expected = pack.fold_fp8_to_bf16(w_chunk, s_chunk, name=spec.name)
                    got = _pread_bytes(sp, base_off + r.start * row_bytes, len(expected))
                    if got != expected:
                        raise VerifyError(f"{sp.name}: {spec.name}: FP8->BF16 mismatch in rows {r.start}..{r.stop}")
            elif len(w_info.shape) >= 2:
                n_rows = w_info.shape[0]
                out_item = 4 if spec.ggml_type == QT.F32 else 2
                row_elems = w_info.nbytes // n_rows // (2 if w_info.dtype == "BF16" else 4)
                row_bytes = row_elems * out_item
                if spec.nbytes <= _FULL_DENSE_LIMIT:
                    row_ranges = [range(0, n_rows)]
                else:
                    mid = n_rows // 2
                    row_ranges = [
                        range(0, min(32, n_rows)),
                        range(mid, min(mid + 32, n_rows)),
                        range(max(0, n_rows - 32), n_rows),
                    ]
                for r in row_ranges:
                    raw = ckpt.read(w_name, rows=r)
                    expected = pack.encode_dense_float(raw, w_info.dtype, spec.ggml_type, name=spec.name)
                    got = _pread_bytes(sp, base_off + r.start * row_bytes, len(expected))
                    if got != expected:
                        raise VerifyError(f"{sp.name}: {spec.name}: dense mismatch in rows {r.start}..{r.stop}")
            else:
                raw = ckpt.read(w_name)
                expected = pack.encode_dense_float(raw, w_info.dtype, spec.ggml_type, name=spec.name)
                got = _pread_bytes(sp, base_off, len(expected))
                if got != expected:
                    raise VerifyError(f"{sp.name}: {spec.name}: 1D dense mismatch against checkpoint")
        elif spec.kind == "mxfp4_exps":
            k, n, n_experts = spec.ne
            slice_bytes = (k // 32) * 17 * n
            sample_ids = sorted({0, n_experts // 2, n_experts - 1})
            for e in sample_ids:
                w_name = f"{spec.source_prefix}.{spec.layer}.ffn.experts.{e}.{spec.matrix}.weight"
                s_name = f"{spec.source_prefix}.{spec.layer}.ffn.experts.{e}.{spec.matrix}.scale"
                w_src = ckpt.read(w_name)
                s_src = ckpt.read(s_name)
                expected = pack.pack_mxfp4_slice(w_src, s_src, name=f"{spec.name}[{e}]")
                got = _pread_bytes(sp, base_off + e * slice_bytes, slice_bytes)
                if got != expected:
                    raise VerifyError(f"{sp.name}: {spec.name}[{e}]: packed MXFP4 bytes mismatch checkpoint")
                if not np.array_equal(quant.dequant_mxfp4_blocks(got, (n, k)), quant.dequant_fp4(w_src, s_src)):
                    raise VerifyError(f"{sp.name}: {spec.name}[{e}]: dequantized MXFP4 values mismatch checkpoint")
        elif spec.kind == "engram_embed":
            w_name, s_name = spec.sources
            row_bytes, n_rows = spec.ne
            head_dim = ckpt.tensors[w_name].shape[1]
            if n_rows <= _ENGRAM_SAMPLE_ROWS * 3:
                row_ranges = [range(0, n_rows)]
            else:
                mid = n_rows // 2
                row_ranges = [
                    range(0, _ENGRAM_SAMPLE_ROWS),
                    range(mid, mid + _ENGRAM_SAMPLE_ROWS),
                    range(n_rows - _ENGRAM_SAMPLE_ROWS, n_rows),
                ]
            for r in row_ranges:
                w = ckpt.read(w_name, rows=r)
                s = ckpt.read(s_name, rows=r)
                exp = np.empty((len(r), row_bytes), dtype=np.uint8)
                exp[:, :head_dim] = w
                exp[:, head_dim:] = s
                got = _pread_bytes(sp, base_off + r.start * row_bytes, len(r) * row_bytes)
                if got != exp.tobytes():
                    raise VerifyError(f"{sp.name}: {spec.name}: Engram rows {r.start}..{r.stop} mismatch checkpoint")


def _decode_to_f32(raw: bytes, ttype: QT, shape_ne: list[int]) -> np.ndarray:
    if ttype == QT.F32:
        return np.frombuffer(raw, dtype="<f4")
    if ttype == QT.BF16:
        u16 = np.frombuffer(raw, dtype="<u2")
        return (u16.astype("<u4") << 16).view("<f4")
    if ttype == QT.MXFP4:
        return quant.dequant_mxfp4_blocks(raw, tuple(reversed(shape_ne)))
    raise VerifyError(f"unsupported DSpark comparison dtype {ttype.name}")


def _verify_against_dspark_ref(
    dspark_ref: Path,
    tensors_by_name: dict[str, tuple[Path, object]],
) -> None:
    """Verify embedded mtp.* tensors match standalone Unsloth DSpark GGUF schema and values."""
    if not dspark_ref.is_file():
        raise VerifyError(f"dspark ref does not exist: {dspark_ref}")
    ref_reader = gguf.GGUFReader(dspark_ref)

    embedded_mtp = {name: v for name, v in tensors_by_name.items() if name.startswith("mtp.")}
    if len(embedded_mtp) != len(ref_reader.tensors):
        raise VerifyError(
            f"embedded mtp tensor count ({len(embedded_mtp)}) != standalone DSpark ({len(ref_reader.tensors)})"
        )

    for rt in ref_reader.tensors:
        if rt.name.startswith("blk."):
            emb_name = "mtp." + rt.name.removeprefix("blk.")
        else:
            emb_name = "mtp." + rt.name
        if emb_name not in embedded_mtp:
            raise VerifyError(f"dspark-ref: missing embedded tensor {emb_name!r} (for standalone {rt.name!r})")
        sp, et = embedded_mtp[emb_name]
        if et.tensor_type != rt.tensor_type:
            raise VerifyError(
                f"dspark-ref: {emb_name}: type {et.tensor_type.name} != standalone {rt.tensor_type.name}"
            )
        emb_ne = [int(x) for x in et.shape]
        ref_ne = [int(x) for x in rt.shape]
        if emb_ne != ref_ne:
            raise VerifyError(f"dspark-ref: {emb_name}: shape {emb_ne} != standalone {ref_ne}")

        # Numerical equality check (sample up to 4 MiB or 1 expert slice for huge tensors)
        nbytes = int(et.n_bytes)
        if et.tensor_type == QT.MXFP4:
            k, n, n_exp = emb_ne
            slice_bytes = (k // 32) * 17 * n
            for e in sorted({0, n_exp // 2, n_exp - 1}):
                emb_raw = _pread_bytes(sp, int(et.data_offset) + e * slice_bytes, slice_bytes)
                ref_raw = _pread_bytes(dspark_ref, int(rt.data_offset) + e * slice_bytes, slice_bytes)
                if not np.array_equal(
                    quant.dequant_mxfp4_blocks(emb_raw, (n, k)),
                    quant.dequant_mxfp4_blocks(ref_raw, (n, k)),
                ):
                    raise VerifyError(f"dspark-ref: {emb_name}[{e}]: MXFP4 values differ from {dspark_ref.name}")
        elif nbytes <= _FULL_DENSE_LIMIT:
            emb_raw = _pread_bytes(sp, int(et.data_offset), nbytes)
            ref_raw = _pread_bytes(dspark_ref, int(rt.data_offset), nbytes)
            if not np.array_equal(
                _decode_to_f32(emb_raw, et.tensor_type, emb_ne),
                _decode_to_f32(ref_raw, rt.tensor_type, ref_ne),
            ):
                raise VerifyError(f"dspark-ref: {emb_name}: values differ from {dspark_ref.name}")
        else:
            chunk = _FULL_DENSE_LIMIT
            for off in (0, nbytes - chunk):
                emb_raw = _pread_bytes(sp, int(et.data_offset) + off, chunk)
                ref_raw = _pread_bytes(dspark_ref, int(rt.data_offset) + off, chunk)
                if not np.array_equal(
                    _decode_to_f32(emb_raw, et.tensor_type, [chunk // (4 if et.tensor_type == QT.F32 else 2)]),
                    _decode_to_f32(ref_raw, rt.tensor_type, [chunk // (4 if rt.tensor_type == QT.F32 else 2)]),
                ):
                    raise VerifyError(f"dspark-ref: {emb_name}@{off}: values differ from {dspark_ref.name}")


def verify(
    path: Path | str,
    *,
    check_values: bool = True,
    checkpoint_dir: Path | str | None = None,
    dspark_ref: Path | str | None = None,
    jobs: int = 1,
) -> VerifySummary:
    """Verify a portable DeepSeek-V4.1-Flash-1214 GGUF v3 file or shard set."""
    paths, readers = _discover_shards(Path(path))
    n_shards = len(paths)
    total_bytes = sum(p.stat().st_size for p in paths)

    declared_total: int | None = None
    actual_total = 0
    for idx, (sp, r) in enumerate(zip(paths, readers, strict=True)):
        ver = r.get_field("GGUF.version")
        if ver is None or int(ver.contents()) != 3:
            raise VerifyError(f"{sp.name}: expected GGUF version 3, got {ver.contents() if ver else None}")
        align = r.get_field("general.alignment")
        if align is None or int(align.contents()) != gguf_io.ALIGNMENT:
            got_align = align.contents() if align else None
            raise VerifyError(f"{sp.name}: expected general.alignment == {gguf_io.ALIGNMENT}, got {got_align}")
        keys = _user_keys(r)
        for k in keys:
            if k.startswith(("ttiom-", "ttiom.")) or "header_pad" in k:
                raise VerifyError(f"{sp.name}: forbidden key {k!r} in portable GGUF")
        if n_shards == 1:
            for sk in ("split.no", "split.count", "split.tensors.count"):
                if r.get_field(sk) is not None:
                    raise VerifyError(f"{sp.name}: single-file portable GGUF must omit {sk}")
        else:
            if int(_get(r, "split.no", sp)) != idx:
                raise VerifyError(f"{sp.name}: split.no != {idx}")
            if int(_get(r, "split.count", sp)) != n_shards:
                raise VerifyError(f"{sp.name}: split.count != {n_shards}")
            tc = int(_get(r, "split.tensors.count", sp))
            if declared_total is None:
                declared_total = tc
            elif tc != declared_total:
                raise VerifyError(f"{sp.name}: split.tensors.count {tc} != shard 0 value {declared_total}")
        if idx > 0:
            for k in keys:
                if k == "general.architecture" or k.startswith(("deepseek41.", "tokenizer.")):
                    raise VerifyError(f"{sp.name}: metadata key {k!r} is only allowed on shard 0")
        actual_total += len(r.tensors)

    if n_shards > 1 and actual_total != declared_total:
        raise VerifyError(f"{paths[0].name}: total tensors {actual_total} != split.tensors.count {declared_total}")

    p0, r0 = paths[0], readers[0]
    arch = _get(r0, "general.architecture", p0)
    if arch != rules.ARCH:
        raise VerifyError(f"{p0.name}: general.architecture is {arch!r}, expected {rules.ARCH!r}")

    tensors_by_name: dict[str, tuple[Path, object]] = {}
    for sp, r in zip(paths, readers, strict=True):
        fsize = sp.stat().st_size
        for t in r.tensors:
            if _is_vision_tensor_name(t.name):
                raise VerifyError(f"{sp.name}: forbidden vision tensor {t.name!r}")
            if t.name in tensors_by_name:
                raise VerifyError(f"{sp.name}: duplicate tensor {t.name!r}")
            off = int(t.data_offset)
            nb = int(t.n_bytes)
            if off % gguf_io.ALIGNMENT != 0:
                raise VerifyError(f"{sp.name}: {t.name}: data_offset {off} is not {gguf_io.ALIGNMENT}-byte aligned")
            if off + nb > fsize:
                raise VerifyError(f"{sp.name}: {t.name}: extends past file end ({off + nb} > {fsize})")
            tensors_by_name[t.name] = (sp, t)

    expected_names: set[str] = set()

    def expect_tensor(name: str, ttype: QT, ne: list[int]) -> None:
        expected_names.add(name)
        if name not in tensors_by_name:
            raise VerifyError(f"{p0.name}: missing required tensor {name!r}")
        sp, t = tensors_by_name[name]
        if t.tensor_type != ttype:
            raise VerifyError(f"{sp.name}: {name}: type {t.tensor_type.name}, expected {ttype.name}")
        got_ne = [int(x) for x in t.shape]
        if got_ne != ne:
            raise VerifyError(f"{sp.name}: {name}: ne {got_ne}, expected {ne}")

    gtype_field = r0.get_field("general.type")
    gtype = gtype_field.contents() if gtype_field is not None else "model"
    is_standalone_engram = gtype == "engram"

    engram_head_dim = int(_get(r0, "deepseek41.engram_head_dim", p0))
    engram_tables_found = 0
    mtp_tensors_found = 0

    if is_standalone_engram:
        for key in _REQUIRED_ENGRAM_KEYS:
            _get(r0, key, p0)
        if engram_head_dim <= 0 or engram_head_dim % 32 != 0:
            raise VerifyError(f"{p0.name}: invalid engram_head_dim {engram_head_dim}")
        vocab_size = int(_get(r0, "deepseek41.vocab_size", p0))
        engram_layers = [int(x) for x in _get(r0, "deepseek41.engram.layer_ids", p0)]
        engram_rows = [int(x) for x in _get(r0, "deepseek41.engram.num_embeddings", p0)]
        if len(engram_layers) != len(engram_rows):
            raise VerifyError(
                f"{p0.name}: engram.layer_ids length {len(engram_layers)} != "
                f"engram.num_embeddings length {len(engram_rows)}"
            )
        n_eng = len(engram_layers)
        n_heads_eng = int(_get(r0, "deepseek41.engram_n_heads", p0))
        max_ng = int(_get(r0, "deepseek41.engram_max_ngram_size", p0))
        n_cols = n_heads_eng * (max_ng - 1)
        row_bytes = engram_head_dim + engram_head_dim // 32
        expect_tensor(engram.HASH_TABLES[0], QT.I32, [vocab_size])
        expect_tensor(engram.HASH_TABLES[1], QT.I64, [n_cols, n_eng])
        expect_tensor(engram.HASH_TABLES[2], QT.I64, [n_cols, n_eng])
        expect_tensor(engram.HASH_TABLES[3], QT.I64, [max_ng, n_eng])
        for layer, n_rows in zip(engram_layers, engram_rows, strict=True):
            expect_tensor(f"blk.{layer}.engram_embed.weight", QT.I8, [row_bytes, n_rows])
            engram_tables_found += 1
        detected_engram_mode = "standalone"
        detected_include_mtp = False
    else:
        for key in _REQUIRED_DEEPSEEK_KEYS:
            _get(r0, key, p0)
        for key in _REQUIRED_TOKENIZER_KEYS:
            _get(r0, key, p0)

        n_layers = int(_get(r0, "deepseek41.block_count", p0))
        n_experts = int(_get(r0, "deepseek41.expert_count", p0))
        dim = int(_get(r0, "deepseek41.embedding_length", p0))
        inter = int(_get(r0, "deepseek41.expert_feed_forward_length", p0))
        vocab_size = int(_get(r0, "deepseek41.vocab_size", p0))
        n_heads = int(_get(r0, "deepseek41.attention.head_count", p0))
        head_dim = int(_get(r0, "deepseek41.attention.key_length", p0))
        q_lora_rank = int(_get(r0, "deepseek41.attention.q_lora_rank", p0))
        o_groups = int(_get(r0, "deepseek41.attention.output_group_count", p0))
        o_lora_rank = int(_get(r0, "deepseek41.attention.output_lora_rank", p0))
        index_n_heads = int(_get(r0, "deepseek41.attention.indexer.head_count", p0))
        index_head_dim = int(_get(r0, "deepseek41.attention.indexer.key_length", p0))
        hc = int(_get(r0, "deepseek41.hyper_connection.count", p0))
        compress_ratios = [int(x) for x in _get(r0, "deepseek41.attention.compress_ratios", p0)]
        kv_source_layers = {int(x) for x in _get(r0, "deepseek41.kv_source_layer_ids", p0)}
        index_source_layers = {int(x) for x in _get(r0, "deepseek41.index_source_layer_ids", p0)}
        if o_groups <= 0 or (n_heads * head_dim) % o_groups != 0:
            raise VerifyError(
                f"{p0.name}: invalid attention.output_group_count {o_groups} for n_heads={n_heads}, head_dim={head_dim}"
            )
        if len(compress_ratios) < n_layers:
            raise VerifyError(
                f"{p0.name}: attention.compress_ratios length {len(compress_ratios)} < block_count {n_layers}"
            )

        tokens = _get(r0, "tokenizer.ggml.tokens", p0)
        token_types = _get(r0, "tokenizer.ggml.token_type", p0)
        if len(tokens) != vocab_size or len(token_types) != vocab_size:
            raise VerifyError(f"{p0.name}: tokenizer length mismatch with vocab_size ({vocab_size})")

        expect_tensor("token_embd.weight", QT.BF16, [dim, vocab_size])
        expect_tensor("output.weight", QT.BF16, [dim, vocab_size])
        expect_tensor("output_norm.weight", QT.F32, [dim])
        o_dim = o_groups * o_lora_rank
        wo_a_in = n_heads * head_dim // o_groups
        hc_m = (2 + hc) * hc
        for layer in range(n_layers):
            p = f"blk.{layer}."
            expect_tensor(p + "attn_norm.weight", QT.F32, [dim])
            expect_tensor(p + "attn_q_a_norm.weight", QT.F32, [q_lora_rank])
            expect_tensor(p + "attn_kv_a_norm.weight", QT.F32, [head_dim])
            expect_tensor(p + "attn_sinks.weight", QT.F32, [n_heads])
            expect_tensor(p + "attn_q_a.weight", QT.BF16, [dim, q_lora_rank])
            expect_tensor(p + "attn_q_b.weight", QT.BF16, [q_lora_rank, n_heads * head_dim])
            expect_tensor(p + "attn_kv.weight", QT.BF16, [dim, head_dim])
            expect_tensor(p + "attn_output_a.weight", QT.BF16, [wo_a_in, o_dim])
            expect_tensor(p + "attn_output_b.weight", QT.BF16, [o_dim, dim])
            expect_tensor(p + "ffn_norm.weight", QT.F32, [dim])
            expect_tensor(p + "ffn_gate_inp.weight", QT.BF16, [dim, n_experts])
            expect_tensor(p + "exp_probs_b.bias", QT.F32, [n_experts])
            expect_tensor(p + "ffn_gate_shexp.weight", QT.BF16, [dim, inter])
            expect_tensor(p + "ffn_up_shexp.weight", QT.BF16, [dim, inter])
            expect_tensor(p + "ffn_down_shexp.weight", QT.BF16, [inter, dim])
            for part in ("attn", "ffn"):
                expect_tensor(p + f"hc_{part}_base.weight", QT.F32, [hc_m])
                expect_tensor(p + f"hc_{part}_fn.weight", QT.F32, [hc * dim, hc_m])
                expect_tensor(p + f"hc_{part}_scale.weight", QT.F32, [3])

            kv_source = layer in kv_source_layers
            if kv_source:
                expect_tensor(p + "attn_compressor_norm.weight", QT.F32, [head_dim])
                expect_tensor(p + "attn_compressor_kv.weight", QT.BF16, [dim, head_dim])
                if compress_ratios[layer] > 1:
                    expect_tensor(p + "attn_compressor_gate.weight", QT.BF16, [dim, head_dim])
            if layer in index_source_layers:
                expect_tensor(p + "indexer.proj.weight", QT.BF16, [dim, index_n_heads])
                expect_tensor(p + "indexer.attn_q_b.weight", QT.BF16, [q_lora_rank, index_n_heads * index_head_dim])
                if kv_source:
                    expect_tensor(p + "indexer.k_norm.weight", QT.F32, [index_head_dim])
                    expect_tensor(p + "indexer.attn_k.weight", QT.BF16, [head_dim, index_head_dim])

            expect_tensor(p + "ffn_gate_exps.weight", QT.MXFP4, [dim, inter, n_experts])
            expect_tensor(p + "ffn_up_exps.weight", QT.MXFP4, [dim, inter, n_experts])
            expect_tensor(p + "ffn_down_exps.weight", QT.MXFP4, [inter, dim, n_experts])

        # Engram checks (either all engram_embed present -> embed mode, or all absent -> none mode)
        detected_engram_mode = "none"
        if bool(_get(r0, "deepseek41.engram.present", p0)):
            if engram_head_dim <= 0 or engram_head_dim % 32 != 0:
                raise VerifyError(f"{p0.name}: invalid engram_head_dim {engram_head_dim}")
            engram_layers = [int(x) for x in _get(r0, "deepseek41.engram.layer_ids", p0)]
            engram_rows = [int(x) for x in _get(r0, "deepseek41.engram.num_embeddings", p0)]
            if len(engram_layers) != len(engram_rows):
                raise VerifyError(
                    f"{p0.name}: engram.layer_ids length {len(engram_layers)} != "
                    f"engram.num_embeddings length {len(engram_rows)}"
                )
            n_eng = len(engram_layers)
            n_heads_eng = int(_get(r0, "deepseek41.engram_n_heads", p0))
            max_ng = int(_get(r0, "deepseek41.engram_max_ngram_size", p0))
            n_cols = n_heads_eng * (max_ng - 1)
            row_bytes = engram_head_dim + engram_head_dim // 32
            wkv_in = n_cols * engram_head_dim
            wkv_out = dim * (hc + 1)

            present_embeds = [layer for layer in engram_layers if f"blk.{layer}.engram_embed.weight" in tensors_by_name]
            if present_embeds and len(present_embeds) != len(engram_layers):
                raise VerifyError(
                    f"{p0.name}: partial engram_embed tables present ({present_embeds} vs {engram_layers})"
                )
            if present_embeds:
                detected_engram_mode = "embed"
            for layer, n_rows in zip(engram_layers, engram_rows, strict=True):
                if present_embeds:
                    expect_tensor(f"blk.{layer}.engram_embed.weight", QT.I8, [row_bytes, n_rows])
                    engram_tables_found += 1
                expect_tensor(f"blk.{layer}.engram_wkv.weight", QT.BF16, [wkv_in, wkv_out])
                expect_tensor(f"blk.{layer}.engram_q.weight", QT.BF16, [dim, hc])
                expect_tensor(f"blk.{layer}.engram_k.weight", QT.BF16, [dim, hc])
            expect_tensor(engram.HASH_TABLES[0], QT.I32, [vocab_size])
            expect_tensor(engram.HASH_TABLES[1], QT.I64, [n_cols, n_eng])
            expect_tensor(engram.HASH_TABLES[2], QT.I64, [n_cols, n_eng])
            expect_tensor(engram.HASH_TABLES[3], QT.I64, [max_ng, n_eng])

        # DSpark / MTP checks
        dspark_present_field = r0.get_field("deepseek41.dspark.present")
        detected_include_mtp = bool(dspark_present_field.contents()) if dspark_present_field is not None else False
        if detected_include_mtp:
            for key in _REQUIRED_DSPARK_KEYS:
                _get(r0, key, p0)
            n_mtp = int(_get(r0, "deepseek41.dspark.block_count", p0))
            dspark_experts = int(_get(r0, "deepseek41.dspark.expert_count", p0))
            markov_rank = int(_get(r0, "deepseek41.dspark.markov_rank", p0))
            target_layers = [int(x) for x in _get(r0, "deepseek41.dspark.target_layers", p0)]
            expect_tensor("mtp.enc.output_norm.weight", QT.F32, [dim])
            expect_tensor("mtp.fc.weight", QT.BF16, [len(target_layers) * dim, dim])
            expect_tensor("mtp.conf_proj.weight", QT.F32, [dim + markov_rank, 1])
            expect_tensor("mtp.markov_w1.weight", QT.BF16, [markov_rank, vocab_size])
            expect_tensor("mtp.markov_w2.weight", QT.BF16, [markov_rank, vocab_size])
            expect_tensor("mtp.output_norm.weight", QT.F32, [dim])
            for s in range(n_mtp):
                mp = f"mtp.{s}."
                expect_tensor(mp + "attn_norm.weight", QT.F32, [dim])
                expect_tensor(mp + "attn_q_a_norm.weight", QT.F32, [q_lora_rank])
                expect_tensor(mp + "attn_kv_a_norm.weight", QT.F32, [head_dim])
                expect_tensor(mp + "attn_sinks.weight", QT.F32, [n_heads])
                expect_tensor(mp + "attn_q_a.weight", QT.BF16, [dim, q_lora_rank])
                expect_tensor(mp + "attn_q_b.weight", QT.BF16, [q_lora_rank, n_heads * head_dim])
                expect_tensor(mp + "attn_kv.weight", QT.BF16, [dim, head_dim])
                expect_tensor(mp + "attn_output_a.weight", QT.BF16, [wo_a_in, o_dim])
                expect_tensor(mp + "attn_output_b.weight", QT.BF16, [o_dim, dim])
                expect_tensor(mp + "ffn_norm.weight", QT.F32, [dim])
                expect_tensor(mp + "ffn_gate_inp.weight", QT.F32, [dim, dspark_experts])
                expect_tensor(mp + "exp_probs_b.bias", QT.F32, [dspark_experts])
                expect_tensor(mp + "ffn_gate_shexp.weight", QT.BF16, [dim, inter])
                expect_tensor(mp + "ffn_up_shexp.weight", QT.BF16, [dim, inter])
                expect_tensor(mp + "ffn_down_shexp.weight", QT.BF16, [inter, dim])
                for part in ("attn", "ffn"):
                    expect_tensor(mp + f"hc_{part}_base.weight", QT.F32, [hc_m])
                    expect_tensor(mp + f"hc_{part}_fn.weight", QT.F32, [hc * dim, hc_m])
                    expect_tensor(mp + f"hc_{part}_scale.weight", QT.F32, [3])
                expect_tensor(mp + "ffn_gate_exps.weight", QT.MXFP4, [dim, inter, dspark_experts])
                expect_tensor(mp + "ffn_up_exps.weight", QT.MXFP4, [dim, inter, dspark_experts])
                expect_tensor(mp + "ffn_down_exps.weight", QT.MXFP4, [inter, dim, dspark_experts])
            mtp_tensors_found = sum(1 for name in tensors_by_name if name.startswith("mtp."))
        else:
            if any(name.startswith("mtp.") for name in tensors_by_name):
                raise VerifyError(f"{p0.name}: mtp.* tensors present while deepseek41.dspark.present is false")

    if extra := sorted(set(tensors_by_name) - expected_names):
        raise VerifyError(f"{p0.name}: unexpected tensor(s) in GGUF: {', '.join(extra[:5])}")

    if check_values:
        items = list(tensors_by_name.values())
        if jobs <= 1 or len(items) <= 1:
            for sp, t in items:
                _check_tensor_values(sp, t, engram_head_dim)
        else:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(items)))
            try:
                futs = [pool.submit(_check_tensor_values, sp, t, engram_head_dim) for sp, t in items]
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                pool.shutdown(wait=True)

    if checkpoint_dir is not None:
        _verify_against_checkpoint(
            Path(checkpoint_dir),
            tensors_by_name,
            engram_mode=detected_engram_mode,
            include_mtp=detected_include_mtp,
        )

    if dspark_ref is not None:
        if not detected_include_mtp:
            raise VerifyError(f"{p0.name}: --dspark-ref passed, but GGUF has no embedded mtp.* tensors")
        _verify_against_dspark_ref(Path(dspark_ref), tensors_by_name)

    return VerifySummary(
        shard_count=n_shards,
        tensor_count=actual_total,
        total_bytes=total_bytes,
        engram_tables=engram_tables_found,
        mtp_tensors=mtp_tensors_found,
    )


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "verify a portable DeepSeek-V4.1-Flash-1214 GGUF v3 file or shard set"
    parser = subparsers.add_parser("verify", help=text, description=text)
    parser.add_argument("path", type=Path, help="path to the .gguf file or any shard")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="source safetensors directory for numerical verification",
    )
    parser.add_argument(
        "--dspark-ref",
        type=Path,
        default=None,
        help="standalone Unsloth DSpark GGUF to cross-check embedded mtp.* schema and values",
    )
    parser.add_argument("--no-values", action="store_true", help="skip full tensor payload value/UE8M0 scan")
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="parallel threads for tensor payload scanning",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    summary = verify(
        args.path,
        check_values=not args.no_values,
        checkpoint_dir=args.checkpoint_dir,
        dspark_ref=args.dspark_ref,
        jobs=args.jobs,
    )
    print(
        f"verified {args.path}: {summary.shard_count} shard(s), {summary.tensor_count} tensors, "
        f"{summary.engram_tables} engram table(s), {summary.mtp_tensors} mtp tensor(s), {summary.total_bytes} B"
    )
    return 0
