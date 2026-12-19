# SPDX-License-Identifier: Apache-2.0
"""Pure-numpy DeepSeek-V4.1-Flash Engram hash-table generator (zero torch dependency).

Matches DeepSeek-V4.1-Flash-1214 inference/engram.py bit-for-bit.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tokenizers
from gguf import GGMLQuantizationType
from sympy import isprime
from tokenizers import Regex, normalizers

from amiom_convert.config import ModelArgs, load_config

HASH_TABLES = (
    "engram_token_map.weight",
    "engram_primes.weight",
    "engram_offsets.weight",
    "engram_multipliers.weight",
)

_GGML = {
    np.dtype("<i4"): GGMLQuantizationType.I32,
    np.dtype("<i8"): GGMLQuantizationType.I64,
}


def find_next_prime(start: int, seen_primes: set[int]) -> int:
    """Return the smallest prime above `start` that has not been handed out yet."""
    candidate = start + 1
    while not isprime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(backend: tokenizers.Tokenizer) -> tuple[list[int], int]:
    """Map every token id onto a compressed normalized id space matching inference/engram.py."""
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

    vocab_len = backend.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_len
    for token_id in range(vocab_len):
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
) -> np.ndarray:
    """Return [len(layer_ids), max_ngram_size] odd int64 multipliers matching inference/engram.py."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(values * 2 + 1)
    return np.stack(rows).astype("<i8")


@dataclass(frozen=True)
class EngramLayout:
    """Bucket layout of the n-gram hash tables across Engram layers."""

    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][ngram_idx][head]
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args: ModelArgs) -> "EngramLayout | None":
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes: list[tuple[tuple[int, ...], ...]] = []
        seen: set[int] = set()
        for _ in layer_ids:
            per_ngram: list[tuple[int, ...]] = []
            for _ in range(max_ngram_size - 1):
                sizes: list[int] = []
                current = args.engram_vocab_size - 1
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


def hash_tables(
    checkpoint_dir: Path | str,
    args: ModelArgs | None = None,
) -> dict[str, tuple[GGMLQuantizationType, tuple[int, ...], bytes]]:
    """Compute the four Engram hash-table tensors directly from tokenizer.json and ModelArgs.

    Returns {name: (ggml_type, ne, little_endian_bytes)} in HASH_TABLES order.
    """
    root = Path(checkpoint_dir)
    if args is None:
        args = load_config(root)
    layout = EngramLayout.from_args(args)
    if layout is None:
        raise ValueError("checkpoint config has no engram_layer_ids")

    tok = tokenizers.Tokenizer.from_file(str(root / "tokenizer.json"))
    token_map, compressed_size = build_compressed_token_map(tok)
    if compressed_size != args.engram_compressed_vocab_size:
        raise ValueError(
            f"engram_compressed_vocab_size is {args.engram_compressed_vocab_size}, "
            f"but tokenizer.json compresses to {compressed_size}"
        )

    n = len(layout.layer_ids)
    flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
    offsets = np.array([np.cumsum([0, *sizes[:-1]], dtype=np.int64) for sizes in flat], dtype="<i8")
    primes = np.array(layout.primes, dtype="<i8").reshape(n, -1)
    multipliers = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, compressed_size)

    arrays = {
        "engram_token_map.weight": np.array(token_map, dtype="<i4"),
        "engram_primes.weight": primes,
        "engram_offsets.weight": offsets.reshape(n, -1),
        "engram_multipliers.weight": multipliers,
    }
    return {name: (_GGML[arr.dtype], tuple(reversed(arr.shape)), arr.tobytes()) for name, arr in arrays.items()}
