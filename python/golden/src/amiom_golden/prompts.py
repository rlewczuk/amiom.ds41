# SPDX-License-Identifier: Apache-2.0
"""Prompt recipes for 1214 golden sets (s1, s2, c1, cs1, l1), 5-segment Teacher, and coding-256k."""

import hashlib
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

from amiom_golden import DATA_DIR, overlap, upstream
from amiom_golden.weights import Tokenizer

SEGMENTS = ("code", "docs", "english", "multilingual", "agent")
MODEL_PROMPT_NAMES = ("s1", "s2", "c1", "cs1", "l1")
ALL_PROMPT_NAMES = (*MODEL_PROMPT_NAMES, *(f"teacher-{s}" for s in SEGMENTS))

_S1_TEXT = "What is the capital of France? Answer in one word."
_PARITY_TEXT = {
    "s2": (("inference/README.md",), 200),
    "l1": (("inference/model.py", "inference/kernel.py", "encoding/encoding.py"), 17000),
}
COMPLETION_LEN = 2000
SEGMENT_LEN = 1000
CODING_256K_LEN = 262144

STRATA_COMMIT = "46c152a1310f77cd2f0ce2c7cd213962df14fe83"
STRATA_TEXTS: dict[str, str] = {
    "code": "771c273db1143780056f5fe02083114d305380578407095acf9ee08cacf3a10c",
    "docs": "ccc3b5154a1e42d5f7b0722cf115cc517ff00d5694c093795f9f63e9119a47e1",
    "english": "4672c132cf32da85dcfccf366517b56e8b1383884650e35da3a336a2a10419ef",
    "multilingual": "36d84363d86cebed04412309d94b696d6cffb1c56af1b25411e7fb6d7dbb0e69",
    "agent": "6fca56b41ecf5ef3b2ddec29b3d19633e2b9df18f1a21795911a00b8c7fa0206",
}
CS1_SHA256 = "16f33a3ffb5622657bc64e6a2cbfcb835c9c57b16736411d625808da869c1bd7"

_CODING_EXTS = frozenset({".hpp", ".h", ".cpp", ".cc", ".hip", ".cmake", ".sh", ".py", ".md", ".txt", ".json"})
_CODING_SKIP_DIRS = frozenset(
    {".git", ".cache", ".cswd", ".venv", "__pycache__", ".pytest_cache", "third_party", "generated", "data"}
)
_CODING_SKIP_FILES = frozenset({"uv.lock"})


def _load_encoding_module(checkpoint_dir: Path) -> ModuleType:
    upstream.check(checkpoint_dir, files=("encoding/encoding.py",))
    path = checkpoint_dir / "encoding" / "encoding.py"
    spec = importlib.util.spec_from_file_location("_amiom_golden_deepseek_encoding", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bytes_sha(path: Path) -> tuple[bytes, str]:
    data = path.read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _pinned_data(filename: str, expected_sha: str) -> tuple[bytes, str]:
    path = DATA_DIR / filename
    data, actual = _bytes_sha(path)
    if actual != expected_sha:
        raise ValueError(f"{path}: sha256 {actual}, expected pinned {expected_sha}")
    return data, actual


def _first(ids: list[int], n: int, label: str) -> list[int]:
    if len(ids) < n:
        raise ValueError(f"{label} produced only {len(ids)} tokens (< {n})")
    return ids[:n]


def build_prompt(name: str, checkpoint_dir: Path, *, tokenizer: Tokenizer | None = None) -> dict:
    """Build `{ids, source_files, n_tokens, logits_only}` for a golden or Teacher segment prompt."""
    root = Path(checkpoint_dir)
    upstream.check(root, files=("tokenizer.json",))
    tok = tokenizer if tokenizer is not None else Tokenizer.from_file(root / "tokenizer.json")
    tok_sha = upstream.PINS["tokenizer.json"]

    def entry(ids: list[int], sources: dict[str, str], logits_only: bool = False) -> dict:
        return {"ids": ids, "source_files": sources, "n_tokens": len(ids), "logits_only": logits_only}

    if name == "s1":
        enc = _load_encoding_module(root)
        text = enc.encode_messages([{"role": "user", "content": _S1_TEXT}], thinking_mode="chat")
        ids = tok.encode(text)
        return entry(
            ids,
            {
                "$CHECKPOINT/encoding/encoding.py": upstream.PINS["encoding/encoding.py"],
                "$CHECKPOINT/tokenizer.json": tok_sha,
            },
        )
    if name in _PARITY_TEXT:
        files, target_len = _PARITY_TEXT[name]
        pinned = tuple(f for f in files if f in upstream.PINS)
        if pinned:
            upstream.check(root, files=pinned)
        sources = {"$CHECKPOINT/tokenizer.json": tok_sha}
        chunks = []
        for rel in files:
            data, digest = _bytes_sha(root / rel)
            sources[f"$CHECKPOINT/{rel}"] = digest
            chunks.append(data.decode("utf-8"))
        src_ids = tok.encode("".join(chunks))
        ids = [0, *_first(src_ids, target_len - 1, name)]
        return entry(ids, sources)
    if name == "c1":
        rel = "inference/kernel.py"
        upstream.check(root, files=(rel,))
        data, digest = _bytes_sha(root / rel)
        ids = [0, *_first(tok.encode(data.decode("utf-8")), COMPLETION_LEN - 1, rel)]
        return entry(ids, {f"$CHECKPOINT/{rel}": digest, "$CHECKPOINT/tokenizer.json": tok_sha})
    if name == "cs1":
        data, digest = _pinned_data("cs1.json", CS1_SHA256)
        case = json.loads(data.decode("utf-8"))
        messages = [{**case["messages"][0], "tools": case["tools"]}, *case["messages"][1:]]
        enc = _load_encoding_module(root)
        text = enc.encode_messages(messages, thinking_mode="thinking")
        ids = tok.encode(text)
        return entry(
            ids,
            {
                "python/golden/data/cs1.json": digest,
                "$CHECKPOINT/encoding/encoding.py": upstream.PINS["encoding/encoding.py"],
                "$CHECKPOINT/tokenizer.json": tok_sha,
            },
        )
    if name.startswith("teacher-") and name.removeprefix("teacher-") in STRATA_TEXTS:
        seg = name.removeprefix("teacher-")
        data, digest = _pinned_data(f"{seg}.txt", STRATA_TEXTS[seg])
        ids = _first(tok.encode(data.decode("utf-8")), SEGMENT_LEN, f"teacher-{seg}")
        return entry(
            ids,
            {
                f"Strata@{STRATA_COMMIT}/data/quant_quality/v1/{seg}.txt": digest,
                "$CHECKPOINT/tokenizer.json": tok_sha,
            },
            logits_only=True,
        )
    raise ValueError(f"unknown prompt {name!r}; known: {', '.join(ALL_PROMPT_NAMES)}")


def build_all_prompts(checkpoint_dir: Path | str) -> dict[str, dict]:
    root = Path(checkpoint_dir)
    tok = Tokenizer.from_file(root / "tokenizer.json")
    return {name: build_prompt(name, root, tokenizer=tok) for name in ALL_PROMPT_NAMES}


def dumps_prompts(entries: dict[str, dict]) -> bytes:
    return (json.dumps(entries, indent=2) + "\n").encode("utf-8")


def _iter_source_files(source_repo: Path) -> list[Path]:
    files: list[Path] = []
    for p in source_repo.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(source_repo)
        parts = rel.parts
        if any(
            part in _CODING_SKIP_DIRS or part.startswith(("build", "cmake-build-"))
            for part in parts[:-1]
        ):
            continue
        if p.name in _CODING_SKIP_FILES or p.suffix not in _CODING_EXTS:
            continue
        files.append(p)
    files.sort(key=lambda x: x.relative_to(source_repo).as_posix())
    return files


def assemble_coding_sample(
    source_repo: Path | str,
    encode: Callable[[str], list[int]],
    *,
    target_tokens: int = CODING_256K_LEN,
    cal_grams: overlap.Grams | None = None,
) -> tuple[list[int], list[str]]:
    """Deterministically assemble `target_tokens` tokens from sorted source files, strictly 13-gram disjoint."""
    repo = Path(source_repo)
    collected: list[int] = []
    used_files: list[str] = []
    gram = cal_grams.gram if cal_grams is not None else overlap.GRAM

    for path in _iter_source_files(repo):
        rel = path.relative_to(repo).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        # Strip leading SPDX license boilerplate lines (which otherwise share a 13-gram with Apache-2.0 GitHub files).
        lines = text.splitlines(keepends=True)
        body = [ln for idx, ln in enumerate(lines) if not (idx < 3 and "SPDX-License-Identifier" in ln)]
        block_text = f"\n# === FILE: {rel} ===\n{''.join(body)}\n"
        file_ids = encode(block_text)
        if not file_ids:
            continue
        if cal_grams is not None:
            # Check both the file itself and the boundary join with the previous tail.
            tail = collected[-(gram - 1) :] if collected else []
            if cal_grams.positions(tail + file_ids):
                continue
        collected.extend(file_ids)
        used_files.append(rel)
        if len(collected) >= target_tokens:
            break

    if len(collected) < target_tokens:
        raise ValueError(
            f"{repo}: assembled only {len(collected)} disjoint tokens (< {target_tokens}) from {len(used_files)} files"
        )
    final_ids = collected[:target_tokens]
    if cal_grams is not None:
        hits = cal_grams.positions(final_ids)
        if hits:
            raise ValueError(f"assembled coding sample has {len(hits)} shared {gram}-grams with calibration")
    return final_ids, used_files
