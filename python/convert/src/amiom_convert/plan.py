# SPDX-License-Identifier: Apache-2.0
"""Deterministic planner and sharder for DeepSeek-V4.1-Flash-1214 portable GGUF v3 output."""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from gguf import GGUFValueType

from amiom_convert import gguf_io, rules
from amiom_convert.config import ModelArgs, load_config
from amiom_convert.rules import TensorSpec
from amiom_convert.sources import Checkpoint

DEFAULT_SPLIT_MAX_SIZE = 128 << 30  # 128 GiB
VT = GGUFValueType


class PlanError(ValueError):
    """The checkpoint or sharding configuration cannot produce a valid portable GGUF plan."""


@dataclasses.dataclass(frozen=True)
class PlannedTensor:
    """A tensor assigned to a specific shard and aligned byte offset."""

    spec: TensorSpec
    shard: int
    index: int
    offset: int


@dataclasses.dataclass(frozen=True)
class ShardPlan:
    """One output GGUF shard with its KVs, aligned tensors, and exact file size."""

    index: int
    path: Path
    kvs: list[tuple]
    tensors: list[PlannedTensor]
    data_offset: int
    file_size: int


@dataclasses.dataclass(frozen=True)
class PortablePlan:
    """Complete deterministic build plan for a portable GGUF (1 or more shards)."""

    checkpoint_dir: Path
    output: Path
    split_max_size: int
    engram_mode: str
    include_mtp: bool
    plan_hash: str
    args: ModelArgs
    shards: list[ShardPlan]

    @property
    def total_tensors(self) -> int:
        return sum(len(s.tensors) for s in self.shards)


def _align_up(n: int, alignment: int = gguf_io.ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


def checkpoint_metadata_files(ckpt_dir: Path) -> tuple[str, ...]:
    """Metadata files included in checkpoint stat() / plan_hash."""
    files = list(rules.CHECKPOINT_METADATA)
    for opt in ("tokenizer_config.json", "chat_template.jinja"):
        if (ckpt_dir / opt).is_file():
            files.append(opt)
    return tuple(files)


def assign_shards(
    specs: Sequence[TensorSpec],
    split_max_size: int,
    alignment: int = gguf_io.ALIGNMENT,
) -> list[list[TensorSpec]]:
    """Partition tensors into shards without exceeding `split_max_size` (0 = monolithic)."""
    if split_max_size < 0:
        raise PlanError(f"split_max_size must be >= 0, got {split_max_size}")
    if split_max_size == 0 or not specs:
        return [list(specs)]

    shards: list[list[TensorSpec]] = []
    current: list[TensorSpec] = []
    current_bytes = 0
    for spec in specs:
        padded = _align_up(spec.nbytes, alignment)
        if current and current_bytes + padded > split_max_size:
            shards.append(current)
            current = [spec]
            current_bytes = padded
        else:
            current.append(spec)
            current_bytes += padded
    if current:
        shards.append(current)
    return shards


def make_plan(
    checkpoint_dir: Path | str,
    output: Path | str,
    split_max_size: int | None = None,
    alignment: int = gguf_io.ALIGNMENT,
    *,
    engram_mode: str = "embed",
    include_mtp: bool = True,
    checkpoint: Checkpoint | None = None,
) -> PortablePlan:
    """Inspect `checkpoint_dir` headers and build a deterministic PortablePlan."""
    if engram_mode not in rules.ENGRAM_MODES:
        raise PlanError(f"unsupported engram_mode {engram_mode!r}; expected one of {rules.ENGRAM_MODES}")
    if split_max_size is None:
        split_max_size = 0 if engram_mode == "standalone" else DEFAULT_SPLIT_MAX_SIZE
    if split_max_size < 0:
        raise PlanError(f"split_max_size must be >= 0, got {split_max_size}")

    effective_mtp = False if engram_mode == "standalone" else bool(include_mtp)
    ckpt_dir = Path(checkpoint_dir)
    out = Path(output)

    if checkpoint is None:
        checkpoint = Checkpoint(ckpt_dir, metadata=checkpoint_metadata_files(ckpt_dir))
    args = load_config(ckpt_dir)
    try:
        specs = rules.tensor_specs(checkpoint, args, engram_mode=engram_mode, include_mtp=effective_mtp)
        shard0_base_kvs = rules.metadata_kvs(ckpt_dir, args, engram_mode=engram_mode, include_mtp=effective_mtp)
    except ValueError as err:
        raise PlanError(str(err)) from err

    grouped = assign_shards(specs, split_max_size, alignment=alignment)
    shard_count = len(grouped)
    paths = gguf_io.shard_paths(out, shard_count)
    total_tensors = len(specs)

    shards: list[ShardPlan] = []
    for idx, (path, group) in enumerate(zip(paths, grouped, strict=True)):
        kvs: list[tuple] = list(shard0_base_kvs) if idx == 0 else []
        if shard_count > 1:
            kvs.extend(
                [
                    ("split.no", VT.UINT16, idx),
                    ("split.count", VT.UINT16, shard_count),
                    ("split.tensors.count", VT.INT32, total_tensors),
                ]
            )
        header_tensors = [(s.name, s.ggml_type, s.ne, s.nbytes) for s in group]
        data_offset, offsets, file_size = gguf_io.portable_layout(kvs, header_tensors, alignment=alignment)
        planned = [
            PlannedTensor(spec=s, shard=idx, index=t_idx, offset=off)
            for t_idx, (s, off) in enumerate(zip(group, offsets, strict=True))
        ]
        shards.append(
            ShardPlan(
                index=idx,
                path=path,
                kvs=kvs,
                tensors=planned,
                data_offset=data_offset,
                file_size=file_size,
            )
        )

    plan_key = {
        "version": 1,
        "engram_mode": engram_mode,
        "include_mtp": effective_mtp,
        "split_max_size": split_max_size,
        "alignment": alignment,
        "stat": checkpoint.stat(),
        "shards": [
            {
                "name": s.path.name,
                "tensors": [(t.spec.name, int(t.spec.ggml_type), list(t.spec.ne), t.offset) for t in s.tensors],
            }
            for s in shards
        ],
    }
    plan_hash = gguf_io.cs_hex(json.dumps(plan_key, sort_keys=True).encode("utf-8"))
    return PortablePlan(
        checkpoint_dir=ckpt_dir,
        output=out,
        split_max_size=split_max_size,
        engram_mode=engram_mode,
        include_mtp=effective_mtp,
        plan_hash=plan_hash,
        args=args,
        shards=shards,
    )
