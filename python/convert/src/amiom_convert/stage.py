# SPDX-License-Identifier: Apache-2.0
"""Dual-host staged model directory checker (gpu4 full profile / gpu3 runtime profile)."""

import argparse
import dataclasses
import hashlib
import os
import re
import shutil
import stat
from pathlib import Path

PROFILES = ("full", "runtime")
_SHA256_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_SHARD_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$")
_CHUNK_BYTES = 16 << 20

_NATIVE_DIR_REL = "deepseek-v4.1-flash-1214-mxfp4"
_ENGRAM_REL = "engram/deepseek-v4.1-flash-1214-engram-fp8.gguf"
_DSPARK_BF16_REL = "dspark/dspark-DeepSeek-V4.1-Flash-1214-BF16.gguf"
_DSPARK_Q8_REL = "dspark/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"


class StageError(ValueError):
    """Staged model directory failed validation."""


@dataclasses.dataclass(frozen=True)
class StageSummary:
    profile: str
    file_count: int
    total_bytes: int
    free_gib: float


def parse_sha256sums(path: Path) -> dict[str, str]:
    """Parse a sha256sum manifest into {relative_path: hex_digest}."""
    if not path.is_file():
        raise StageError(f"missing checksum manifest: {path}")
    sums: dict[str, str] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            continue
        m = _SHA256_RE.fullmatch(line)
        if not m:
            raise StageError(f"{path}:{lineno}: invalid sha256sum line: {line!r}")
        digest, rel = m.group(1), m.group(2)
        if rel in sums:
            raise StageError(f"{path}:{lineno}: duplicate entry for {rel!r}")
        sums[rel] = digest
    if not sums:
        raise StageError(f"{path}: empty checksum manifest")
    return sums


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def _is_leftover(name: str) -> bool:
    return name.startswith(".") or name.endswith((".journal", ".journal.tmp", ".tmp", ".part"))


def _native_required_files(models_dir: Path) -> set[str]:
    native_dir = models_dir / _NATIVE_DIR_REL
    if not native_dir.is_dir():
        raise StageError(f"missing native model directory: {native_dir}")
    native_ggufs = sorted(p.name for p in native_dir.iterdir() if p.is_file() and p.name.endswith(".gguf"))
    if not native_ggufs:
        raise StageError(f"no .gguf shards found in {native_dir}")

    matches = [_SHARD_RE.fullmatch(name) for name in native_ggufs]
    if not any(matches):
        if len(native_ggufs) != 1:
            raise StageError(
                f"{native_dir}: expected one monolithic .gguf or a sharded set, found: {', '.join(native_ggufs)}"
            )
        return {f"{_NATIVE_DIR_REL}/{native_ggufs[0]}"}

    if not all(matches):
        raise StageError(f"{native_dir}: mixed sharded and non-sharded .gguf files: {', '.join(native_ggufs)}")

    parsed = [(m.group(1), int(m.group(2)), int(m.group(3))) for m in matches if m is not None]
    stems = {stem for stem, _, _ in parsed}
    totals = {total for _, _, total in parsed}
    if len(stems) != 1 or len(totals) != 1:
        raise StageError(f"{native_dir}: inconsistent native shard naming: {', '.join(native_ggufs)}")
    stem = next(iter(stems))
    total = next(iter(totals))
    if total < 2:
        raise StageError(f"{native_dir}: invalid shard count {total} in {native_ggufs[0]!r}")

    expected = {f"{stem}-{i:05d}-of-{total:05d}.gguf" for i in range(1, total + 1)}
    got = set(native_ggufs)
    if invalid := sorted(got - expected):
        raise StageError(f"{native_dir}: out-of-range native shard(s): {', '.join(invalid)}")
    if missing := sorted(expected - got):
        raise StageError(f"{native_dir}: incomplete native shard set, missing: {', '.join(missing)}")
    return {f"{_NATIVE_DIR_REL}/{name}" for name in expected}


def _required_files(models_dir: Path, profile: str) -> set[str]:
    required: set[str] = {_ENGRAM_REL, _DSPARK_BF16_REL}
    if profile == "full":
        required.add(_DSPARK_Q8_REL)
    n_iq3 = 7 if profile == "full" else 6
    for i in range(1, n_iq3 + 1):
        required.add(f"unsloth-ud-iq3-xxs/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-{i:05d}-of-00007.gguf")
    required.update(_native_required_files(models_dir))
    return required


def stage_check(
    models_dir: Path | str,
    *,
    profile: str = "full",
    verify_sha256: bool = False,
    compare_sums: Path | str | None = None,
    min_free_gib: float | None = None,
) -> StageSummary:
    """Validate staged model files, read-only permissions, checksums, and disk headroom."""
    if profile not in PROFILES:
        raise StageError(f"unsupported profile {profile!r}; expected one of {PROFILES}")
    root = Path(models_dir)
    if not root.is_dir():
        raise StageError(f"staged models directory does not exist: {root}")

    # 1. Check permissions and absence of leftover temp/journal files across the entire tree.
    all_files: set[str] = set()
    total_bytes = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        dmode = stat.S_IMODE(dp.stat().st_mode)
        if dmode != 0o555:
            raise StageError(f"{dp}: directory permission is {oct(dmode)}, expected 0o555 (read-only)")
        for dn in dirnames:
            if _is_leftover(dn):
                raise StageError(f"{dp / dn}: leftover temp/hidden directory")
        for fn in filenames:
            fp = dp / fn
            if _is_leftover(fn):
                raise StageError(f"{fp}: leftover temp/journal file")
            fmode = stat.S_IMODE(fp.stat().st_mode)
            if fmode != 0o444:
                raise StageError(f"{fp}: file permission is {oct(fmode)}, expected 0o444 (read-only)")
            rel = fp.relative_to(root).as_posix()
            if rel != "SHA256SUMS":
                size = fp.stat().st_size
                if size <= 0:
                    raise StageError(f"{fp}: empty staged file")
                all_files.add(rel)
                total_bytes += size

    # 2. Profile membership checks.
    required = _required_files(root, profile)
    if missing := sorted(required - all_files):
        raise StageError(f"{root}: missing required staged file(s): {', '.join(missing)}")
    if extra := sorted(all_files - required):
        raise StageError(f"{root}: unexpected staged file(s) for {profile} profile: {', '.join(extra)}")

    # 3. SHA256SUMS coverage & optional verification / cross-host comparison.
    sums = parse_sha256sums(root / "SHA256SUMS")
    sum_keys = set(sums)
    if missing_sums := sorted(all_files - sum_keys):
        raise StageError(f"{root / 'SHA256SUMS'}: missing checksum entries for: {', '.join(missing_sums)}")
    if extra_sums := sorted(sum_keys - all_files):
        raise StageError(f"{root / 'SHA256SUMS'}: lists non-existent file(s): {', '.join(extra_sums)}")

    if compare_sums is not None:
        ref_sums = parse_sha256sums(Path(compare_sums))
        ref_native = {rel for rel in ref_sums if rel.startswith(f"{_NATIVE_DIR_REL}/")}
        if missing_ref_native := sorted(ref_native - sum_keys):
            raise StageError(
                f"compare-sums: missing native shard(s) from reference {compare_sums}: {', '.join(missing_ref_native)}"
            )
        for rel, digest in sorted(sums.items()):
            if rel not in ref_sums:
                raise StageError(f"compare-sums: {rel!r} missing from reference {compare_sums}")
            if ref_sums[rel] != digest:
                raise StageError(f"compare-sums: {rel!r} hash {digest} != reference {ref_sums[rel]}")

    if verify_sha256:
        for rel, expected in sorted(sums.items()):
            got = _sha256_file(root / rel)
            if got != expected:
                raise StageError(f"{root / rel}: sha256 mismatch ({got} != {expected})")

    # 4. Free disk headroom check.
    free_gib = shutil.disk_usage(root).free / (1 << 30)
    if min_free_gib is not None and free_gib < min_free_gib:
        raise StageError(f"{root}: only {free_gib:.1f} GiB free, below required {min_free_gib:.1f} GiB")

    return StageSummary(
        profile=profile,
        file_count=len(all_files),
        total_bytes=total_bytes,
        free_gib=free_gib,
    )


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "verify staged model directory layout, permissions, SHA256SUMS, and disk headroom"
    parser = subparsers.add_parser("stage-check", help=text, description=text)
    parser.add_argument("models_dir", type=Path, help="path to staged models directory (e.g. /v/data1/amiom/models)")
    parser.add_argument("--profile", choices=PROFILES, required=True, help="full (gpu4) or runtime (gpu3)")
    parser.add_argument("--verify-sha256", action="store_true", help="re-hash every file against SHA256SUMS")
    parser.add_argument(
        "--compare-sums",
        type=Path,
        default=None,
        help="reference SHA256SUMS (e.g. gpu4 manifest) to assert identical hashes",
    )
    parser.add_argument("--min-free-gib", type=float, default=None, help="minimum required free GiB on filesystem")
    return parser


def run(args: argparse.Namespace) -> int:
    summary = stage_check(
        args.models_dir,
        profile=args.profile,
        verify_sha256=args.verify_sha256,
        compare_sums=args.compare_sums,
        min_free_gib=args.min_free_gib,
    )
    print(
        f"stage-check PASS ({summary.profile}): {summary.file_count} files, "
        f"{summary.total_bytes / (1 << 30):.2f} GiB staged, {summary.free_gib:.1f} GiB free"
    )
    return 0
