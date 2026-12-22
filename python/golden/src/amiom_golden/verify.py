# SPDX-License-Identifier: Apache-2.0
"""Offline integrity and 13-gram disjointness verifier for staged 1214 golden dumps & Teacher logits.

Zero torch / safetensors / tokenizers dependency so it runs cleanly on both gpu4 (/v/data1/amiom) and
gpu3 (/nfs/data1/amiom) without GPU locks or ROCm PyTorch wheels.
"""

import json
import os
import struct
from pathlib import Path

from amiom_golden import overlap, upstream

EXPECTED_MODEL_SETS: dict[str, tuple[int, int]] = {
    "s1": (16, 4),
    "s2": (200, 4),
    "c1": (2000, 32),
    "cs1": (3000, 32),  # minimum expected tokens (~3,800)
    "l1": (17000, 4),
}
EXPECTED_MODEL_LAYERS = list(range(40))
EXPECTED_TEACHER_SEGMENTS = ("code", "docs", "english", "multilingual", "agent")
TEACHER_FIELDS = 72
EXPECTED_DSPARK_SETS = ("s1", "s2", "c1")
DSPARK_TENSOR_KEYS = {
    "taps",
    "main_x",
    "stage.0.out",
    "stage.1.out",
    "stage.2.out",
    "h_pre_norm",
    "base_logits",
    "markov_logits",
    "draft_tokens",
    "top2_margins",
    "conf_logits",
}


class VerifyError(RuntimeError):
    pass


def _read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise VerifyError(f"{path}: truncated safetensors header")
        (n,) = struct.unpack("<Q", raw_len)
        return json.loads(f.read(n).decode("utf-8"))


def _verify_sums_and_perms(root: Path, *, root_must_be_ro: bool, problems: list[str]) -> int:
    sums_path = root / "SHA256SUMS"
    if not sums_path.is_file():
        problems.append(f"{root}: missing SHA256SUMS")
        return 0
    entries: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2:
            problems.append(f"{sums_path}: malformed line: {line!r}")
            continue
        entries[parts[1]] = parts[0]

    present: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        for d in dirnames:
            sub = dp / d
            if d.endswith(".tmp"):
                problems.append(f"{sub}: leftover temporary directory")
        for fn in filenames:
            p = dp / fn
            rel = p.relative_to(root).as_posix()
            if fn.endswith(".tmp"):
                problems.append(f"{p}: leftover temporary file")
                continue
            if rel != "SHA256SUMS":
                present.add(rel)

    for rel in sorted(present - entries.keys()):
        problems.append(f"{root / rel}: unlisted in SHA256SUMS")
    for rel in sorted(entries):
        if rel not in present:
            problems.append(f"{root / rel}: missing file listed in SHA256SUMS")
        else:
            actual = upstream.sha256_file(root / rel)
            if actual != entries[rel]:
                problems.append(f"{root / rel}: sha256 mismatch ({actual} != {entries[rel]})")

    if root_must_be_ro:
        if root.stat().st_mode & 0o222:
            problems.append(f"{root}: directory is writable")
        for dirpath, dirnames, filenames in os.walk(root):
            dp = Path(dirpath)
            for name in dirnames + filenames:
                p = dp / name
                if p.stat().st_mode & 0o222:
                    problems.append(f"{p}: writable")
    else:
        for manifest in sorted(root.rglob("manifest.json")):
            set_dir = manifest.parent
            if set_dir.stat().st_mode & 0o222:
                problems.append(f"{set_dir}: set directory is writable")
            for dirpath, dirnames, filenames in os.walk(set_dir):
                dp = Path(dirpath)
                for name in dirnames + filenames:
                    p = dp / name
                    if p.stat().st_mode & 0o222:
                        problems.append(f"{p}: writable")
    return len(entries)


def verify_tree(root: Path | str, *, root_must_be_ro: bool = False) -> int:
    """Verify `<root>/SHA256SUMS`, zero leftover `*.tmp`, and read-only permissions under `root`."""
    p = Path(root)
    problems: list[str] = []
    count = _verify_sums_and_perms(p, root_must_be_ro=root_must_be_ro, problems=problems)
    if problems:
        raise VerifyError(f"{p}:\n  " + "\n  ".join(problems))
    return count


def _check_upstream_pins(manifest: dict, where: str, problems: list[str]) -> None:
    pins = manifest.get("provenance", {}).get("upstream_sha256")
    if pins != upstream.PINS:
        problems.append(f"{where}: upstream_sha256 does not match pinned 1214 hashes")


def _check_tsv(path: Path, expected_min_rows: int, exact: bool, problems: list[str]) -> int:
    if not path.is_file():
        problems.append(f"{path}: missing")
        return 0
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != TEACHER_FIELDS:
                problems.append(f"{path}:{lineno}: expected {TEACHER_FIELDS} fields, got {len(fields)}")
                break
            count += 1
    if exact and count != expected_min_rows:
        problems.append(f"{path}: expected exactly {expected_min_rows} rows, got {count}")
    elif not exact and count < expected_min_rows:
        problems.append(f"{path}: expected >= {expected_min_rows} rows, got {count}")
    return count


def verify_dspark_tree(root: Path | str, *, expected_sets: tuple[str, ...] = EXPECTED_DSPARK_SETS) -> int:
    """Verify `<root>/SHA256SUMS`, read-only set dirs, manifests, and dspark.safetensors headers."""
    p = Path(root)
    if not p.is_dir():
        raise VerifyError(f"{p}: missing directory")
    problems: list[str] = []
    _verify_sums_and_perms(p, root_must_be_ro=False, problems=problems)
    checked = 0
    for name in expected_sets:
        sdir = p / name
        weights_path = sdir / "dspark.safetensors"
        man_path = sdir / "manifest.json"
        if not sdir.is_dir():
            problems.append(f"{sdir}: missing set directory")
            continue
        if not weights_path.is_file():
            problems.append(f"{weights_path}: missing")
            continue
        if not man_path.is_file():
            problems.append(f"{man_path}: missing")
            continue
        try:
            manifest = json.loads(man_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            problems.append(f"{man_path}: invalid JSON ({exc})")
            continue
        prompt = manifest.get("prompt", {})
        for field in ("name", "n_tokens", "context_rows", "anchor_token", "anchor_pos"):
            if field not in prompt:
                problems.append(f"{man_path}: missing prompt.{field}")
        if manifest.get("deterministic_repeat") is not True and name == "s1":
            problems.append(f"{man_path}: s1 deterministic_repeat is not true")
        header = _read_safetensors_header(weights_path)
        keys = {k for k in header if k != "__metadata__"}
        missing = DSPARK_TENSOR_KEYS - keys
        extra = keys - DSPARK_TENSOR_KEYS
        if missing:
            problems.append(f"{weights_path}: missing tensors {sorted(missing)}")
        if extra:
            problems.append(f"{weights_path}: unexpected tensors {sorted(extra)}")
        checked += 1
    if problems:
        raise VerifyError(f"{p}:\n  " + "\n  ".join(problems))
    return checked


def verify_all(data_dir: Path | str) -> dict:
    """Verify staged `refdata/model/real-1214/` and `teacher-1214/` plus live 13-gram disjointness."""
    root = Path(data_dir)
    problems: list[str] = []

    real_root = root / "refdata" / "model" / "real-1214"
    teacher_root = root / "teacher-1214"
    cal_dir = root / "calibration"

    if not real_root.is_dir():
        problems.append(f"{real_root}: missing directory")
    if not teacher_root.is_dir():
        problems.append(f"{teacher_root}: missing directory")
    if not (cal_dir / "ids.u32").is_file() or not (cal_dir / "calibration.json").is_file():
        problems.append(f"{cal_dir}: missing ids.u32 or calibration.json")

    if problems:
        raise VerifyError("Verification failed:\n  " + "\n  ".join(problems))

    real_files = _verify_sums_and_perms(real_root, root_must_be_ro=False, problems=problems)
    teacher_files = _verify_sums_and_perms(teacher_root, root_must_be_ro=True, problems=problems)

    # Check real-1214 sets
    prompts_path = real_root / "prompts.json"
    if not prompts_path.is_file():
        problems.append(f"{prompts_path}: missing")
    elif prompts_path.stat().st_mode & 0o222:
        problems.append(f"{prompts_path}: writable")

    for name, (min_tok, n_dec) in EXPECTED_MODEL_SETS.items():
        sdir = real_root / name
        if not sdir.is_dir():
            problems.append(f"{sdir}: missing set")
            continue
        ids_path = sdir / "ids.json"
        man_path = sdir / "manifest.json"
        if not ids_path.is_file() or not man_path.is_file():
            problems.append(f"{sdir}: missing ids.json or manifest.json")
            continue
        ids_obj = json.loads(ids_path.read_text(encoding="utf-8"))
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        _check_upstream_pins(manifest, str(man_path), problems)
        layers = manifest.get("layers")
        if layers != EXPECTED_MODEL_LAYERS:
            problems.append(f"{man_path}: layers {layers!r} != 0..{EXPECTED_MODEL_LAYERS[-1]}")
        expected_layers = layers if isinstance(layers, list) and layers else EXPECTED_MODEL_LAYERS
        n_tok = len(ids_obj.get("prompt", []))
        if name == "cs1":
            if n_tok < min_tok:
                problems.append(f"{ids_path}: cs1 prompt has {n_tok} tokens (< {min_tok})")
        elif n_tok != min_tok:
            problems.append(f"{ids_path}: {name} prompt has {n_tok} tokens (expected {min_tok})")
        if len(ids_obj.get("decode", [])) != n_dec + 1:
            problems.append(f"{ids_path}: expected {n_dec + 1} decode ids, got {len(ids_obj.get('decode', []))}")
        if not (sdir / "prefill" / "top.safetensors").is_file():
            problems.append(f"{sdir / 'prefill' / 'top.safetensors'}: missing")
        for layer in expected_layers:
            if not (sdir / "prefill" / f"L{layer:02d}.safetensors").is_file():
                problems.append(f"{sdir / 'prefill' / f'L{layer:02d}.safetensors'}: missing")
        for k in range(n_dec):
            ddir = sdir / "decode" / f"{k:02d}"
            if not (ddir / "top.safetensors").is_file():
                problems.append(f"{ddir / 'top.safetensors'}: missing")
            for layer in expected_layers:
                if not (ddir / f"L{layer:02d}.safetensors").is_file():
                    problems.append(f"{ddir / f'L{layer:02d}.safetensors'}: missing")
        if name == "l1":
            l20 = sdir / "prefill" / "L20.safetensors"
            if l20.is_file():
                hdr = _read_safetensors_header(l20)
                cand = hdr.get("indexer.candidates")
                if cand is None:
                    problems.append(f"{l20}: missing indexer.candidates tensor")
                elif cand.get("dtype") != "BOOL" or cand.get("shape") != [64, 17000]:
                    problems.append(f"{l20}: unexpected indexer.candidates descriptor {cand}")

    # Check teacher-1214
    t_man_path = teacher_root / "manifest.json"
    if not t_man_path.is_file():
        problems.append(f"{t_man_path}: missing")
    else:
        t_man = json.loads(t_man_path.read_text(encoding="utf-8"))
        _check_upstream_pins(t_man, str(t_man_path), problems)
        cal_sha = upstream.sha256_file(cal_dir / "calibration.json")
        if t_man.get("calibration_sha256") != cal_sha:
            problems.append(
                f"{t_man_path}: calibration_sha256 {t_man.get('calibration_sha256')} != {cal_sha}"
            )
        if t_man.get("shared_13grams") != 0:
            problems.append(f"{t_man_path}: shared_13grams is {t_man.get('shared_13grams')}, expected 0")

    rows_5k = _check_tsv(teacher_root / "teacher.tsv", 4995, True, problems)
    rows_256k = _check_tsv(teacher_root / "teacher-256k.tsv", 1024, False, problems)

    for seg_file, expected_n in (
        (teacher_root / "teacher.tsv.seg.json", rows_5k),
        (teacher_root / "teacher-256k.tsv.seg.json", rows_256k),
    ):
        if not seg_file.is_file():
            problems.append(f"{seg_file}: missing")
        else:
            segs = json.loads(seg_file.read_text(encoding="utf-8")).get("segments", [])
            if sum(s.get("n", 0) for s in segs) != expected_n:
                problems.append(f"{seg_file}: segment row sum != {expected_n}")
            if seg_file.name == "teacher.tsv.seg.json":
                names = tuple(s.get("name") for s in segs)
                if names != EXPECTED_TEACHER_SEGMENTS:
                    problems.append(f"{seg_file}: segments {names} != {EXPECTED_TEACHER_SEGMENTS}")

    set_ids_path = teacher_root / "set.ids.json"
    c256_ids_path = teacher_root / "coding-256k.ids.json"
    shared_5k = 0
    shared_256k = 0
    if not set_ids_path.is_file() or not c256_ids_path.is_file():
        problems.append(f"{teacher_root}: missing set.ids.json or coding-256k.ids.json")
    else:
        set_ids = json.loads(set_ids_path.read_text(encoding="utf-8"))
        c256_ids = json.loads(c256_ids_path.read_text(encoding="utf-8"))
        segs_5k = set_ids.get("segments", [])
        if tuple(s["name"] for s in segs_5k) != EXPECTED_TEACHER_SEGMENTS:
            problems.append(f"{set_ids_path}: unexpected segments")
        for s in segs_5k:
            if len(s["ids"]) != 1000:
                problems.append(f"{set_ids_path}: segment {s['name']} has {len(s['ids'])} tokens (expected 1000)")
        c256_tokens = c256_ids["segments"][0]["ids"] if c256_ids.get("segments") else c256_ids.get("ids", [])
        if len(c256_tokens) < 262144:
            problems.append(f"{c256_ids_path}: only {len(c256_tokens)} tokens (< 262144)")

        # Live 13-gram disjointness verification against calibration/ids.u32
        cal_ids = overlap.load_u32(cal_dir / "ids.u32")
        cal_grams = overlap.Grams([cal_ids], gram=overlap.GRAM)
        for s in segs_5k:
            hits = cal_grams.positions(s["ids"])
            shared_5k += len(hits)
        shared_256k = len(cal_grams.positions(c256_tokens))
        if shared_5k != 0:
            problems.append(f"{set_ids_path}: {shared_5k} shared 13-grams with calibration/ids.u32")
        if shared_256k != 0:
            problems.append(f"{c256_ids_path}: {shared_256k} shared 13-grams with calibration/ids.u32")

    dspark_sets = 0
    dspark_dir = root / "refdata" / "dspark-1214"
    if dspark_dir.is_dir():
        try:
            dspark_sets = verify_dspark_tree(dspark_dir)
        except VerifyError as exc:
            problems.append(str(exc))

    if problems:
        raise VerifyError(f"{root}:\n  " + "\n  ".join(problems))

    return {
        "data_dir": str(root),
        "real_1214_files_verified": real_files,
        "teacher_1214_files_verified": teacher_files,
        "teacher_5k_rows": rows_5k,
        "teacher_256k_rows": rows_256k,
        "shared_13grams_5k": shared_5k,
        "shared_13grams_256k": shared_256k,
        "dspark_1214_sets_verified": dspark_sets,
    }
