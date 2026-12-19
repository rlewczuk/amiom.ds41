# SPDX-License-Identifier: Apache-2.0
"""Pieced XXH3-128 digests and portable GGUF v3 header layout/writing (4096-byte aligned)."""

import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import xxhash

PIECE = 1 << 28  # 256 MiB piece boundary for XXH3-128
ALIGNMENT = 4096
_READ = 1 << 24


def combine_pieces(digests: Iterable[bytes]) -> bytes:
    """Combine per-piece 16-byte XXH3-128 digests into one canonical 16-byte digest."""
    digests = list(digests)
    if not digests:
        raise ValueError("combine_pieces needs at least one piece digest")
    return digests[0] if len(digests) == 1 else xxhash.xxh3_128_digest(b"".join(digests))


class Hasher:
    """Streaming pieced XXH3-128 hasher."""

    def __init__(self) -> None:
        self._done: list[bytes] = []
        self._piece = xxhash.xxh3_128()
        self._fill = 0

    def update(self, data) -> None:
        view = memoryview(data).cast("B")
        while len(view):
            if self._fill == PIECE:
                self._done.append(self._piece.digest())
                self._piece = xxhash.xxh3_128()
                self._fill = 0
            take = min(PIECE - self._fill, len(view))
            self._piece.update(view[:take])
            self._fill += take
            view = view[take:]

    def digest(self) -> bytes:
        return combine_pieces([*self._done, self._piece.digest()])


def cs(data) -> bytes:
    """Canonical 16-byte pieced XXH3-128 digest of a bytes-like object."""
    hasher = Hasher()
    hasher.update(data)
    return hasher.digest()


def cs_hex(data) -> str:
    return cs(data).hex()


def cs_file(path: Path | str, offset: int = 0, size: int | None = None) -> bytes:
    """Pieced XXH3-128 digest of `path` bytes `[offset, offset + size)`."""
    hasher = Hasher()
    with open(path, "rb") as f:
        end = os.fstat(f.fileno()).st_size
        if size is None:
            size = end - offset
        if offset < 0 or size < 0 or offset + size > end:
            raise ValueError(f"{path}: range [{offset}, +{size}) ends past the file end ({end} B)")
        f.seek(offset)
        left = size
        while left:
            chunk = f.read(min(left, _READ))
            if not chunk:
                raise ValueError(f"{path}: range [{offset}, +{size}) ends past the file end (short read)")
            hasher.update(chunk)
            left -= len(chunk)
    return hasher.digest()


class Writer(gguf.GGUFWriter):
    """GGUFWriter supporting empty ARRAY values with explicit sub_type."""

    def _pack_val(self, val: Any, vtype: gguf.GGUFValueType, add_vtype: bool, sub_type: Any = None) -> bytes:
        if vtype == gguf.GGUFValueType.ARRAY and len(val) == 0:
            if sub_type is None:
                raise ValueError("an empty array needs its sub_type")
            return (self._pack("I", vtype) if add_vtype else b"") + self._pack("I", sub_type) + self._pack("Q", 0)
        return super()._pack_val(val, vtype, add_vtype, sub_type)


def add_kvs(writer: Writer, kvs: Sequence[tuple]) -> None:
    """Add (key, GGUFValueType, value[, sub_type]) entries in order."""
    for key, vtype, value, *sub in kvs:
        writer.add_key_value(key, value, vtype, sub[0] if sub else None)


def _tensor_nbytes(name: str, ttype: gguf.GGMLQuantizationType, ne: Sequence[int]) -> int:
    block_elems, block_bytes = gguf.GGML_QUANT_SIZES[ttype]
    if ne[0] % block_elems:
        raise ValueError(f"{name}: ne0 {ne[0]} is not a multiple of {block_elems}")
    return math.prod(ne) // block_elems * block_bytes


def _size(writer: Writer) -> int:
    size = 4 + 4 + 8 + 8
    for key, value in writer.kv_data[0].items():
        size += len(writer._pack_val(key, gguf.GGUFValueType.STRING, add_vtype=False))
        size += len(writer._pack_val(value.value, value.type, add_vtype=True, sub_type=value.sub_type))
    for name, info in writer.tensors[0].items():
        size += 8 + len(name.encode()) + 4 + 8 * len(info.shape) + 4 + 8
    return size


def _padded(n: int, alignment: int = ALIGNMENT) -> int:
    return (n + alignment - 1) // alignment * alignment


def shard_paths(output: Path | str, shard_count: int) -> list[Path]:
    """Output file path(s): <output> for 1 shard, <stem>-00001-of-0000N.gguf for N > 1."""
    if shard_count < 1:
        raise ValueError(f"shard_count must be >= 1, got {shard_count}")
    out = Path(output)
    if shard_count == 1:
        return [out]
    stem = out.name[:-5] if out.name.endswith(".gguf") else out.name
    return [out.parent / f"{stem}-{i:05d}-of-{shard_count:05d}.gguf" for i in range(1, shard_count + 1)]


def _portable_writer(
    path: Path | str | None,
    kvs: Sequence[tuple],
    tensors: Sequence[tuple],
    alignment: int = ALIGNMENT,
) -> Writer:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    writer = Writer(path, "")
    writer.kv_data[0].pop("general.architecture", None)
    writer.add_custom_alignment(alignment)
    add_kvs(writer, [kv for kv in kvs if kv[0] != "general.alignment"])
    for name, ttype, ne, nbytes in tensors:
        expected = _tensor_nbytes(name, ttype, ne)
        if nbytes != expected:
            raise ValueError(f"{name}: nbytes is {nbytes}, but {ttype.name} {list(ne)} takes {expected}")
        # Pass int8 (not uint8) so gguf-py preserves element shape with raw_dtype.
        writer.add_tensor_info(name, list(reversed(ne)), np.dtype(np.int8), nbytes, raw_dtype=ttype)
    return writer


def portable_layout(
    kvs: Sequence[tuple],
    tensors: Sequence[tuple],
    alignment: int = ALIGNMENT,
) -> tuple[int, list[int], int]:
    """Return (data_offset, tensor_offsets, file_size) for a portable GGUF v3 shard."""
    writer = _portable_writer(None, kvs, tensors, alignment=alignment)
    data_offset = _padded(_size(writer), alignment)
    offsets: list[int] = []
    end = data_offset
    for *_, nbytes in tensors:
        offsets.append(end)
        end += _padded(nbytes, alignment)
    return data_offset, offsets, end


def write_portable_header(
    path: Path | str,
    kvs: Sequence[tuple],
    tensors: Sequence[tuple],
    alignment: int = ALIGNMENT,
) -> list[int]:
    """Write a standard portable GGUF v3 header (no header_pad) and pre-size the file."""
    writer = _portable_writer(path, kvs, tensors, alignment=alignment)
    data_offset = _padded(_size(writer), alignment)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    writer.close()

    offsets: list[int] = []
    end = data_offset
    for *_, nbytes in tensors:
        offsets.append(end)
        end += _padded(nbytes, alignment)
    os.truncate(path, end)
    return offsets
