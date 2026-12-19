# SPDX-License-Identifier: Apache-2.0
"""Parallel, deterministic, resumable safetensors -> portable GGUF v3 builder for DeepSeek-V4.1-Flash-1214."""

import argparse
import concurrent.futures
import multiprocessing
import os
import re
import time
from pathlib import Path

from amiom_convert import engram, gguf_io, journal, pack, plan, rules
from amiom_convert.sources import Checkpoint


class BuildError(ValueError):
    """The build cannot start or resume cleanly."""


def journal_path(output: Path | str) -> Path:
    """Per-output journal path: <output.parent>/.<stem>.amiom-convert.journal."""
    out = Path(output)
    stem = out.name[:-5] if out.name.endswith(".gguf") else out.name
    return out.parent / f".{stem}.amiom-convert.journal"


def _cleanup_outputs(output: Path) -> None:
    """Remove prior single-file output, matching shard files, and journal files."""
    jpath = journal_path(output)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    stem = output.name[:-5] if output.name.endswith(".gguf") else output.name
    shard_re = re.compile(rf"^{re.escape(stem)}-\d{{5}}-of-\d{{5}}\.gguf$")
    if output.parent.is_dir():
        for entry in output.parent.iterdir():
            if shard_re.match(entry.name):
                entry.unlink(missing_ok=True)


_WORKER_CHECKPOINT: Checkpoint | None = None


def _init_worker(checkpoint: Checkpoint) -> None:
    global _WORKER_CHECKPOINT
    _WORKER_CHECKPOINT = checkpoint


def _worker_task(
    shard_path: Path,
    spec: rules.TensorSpec,
    index: int,
    offset: int,
) -> tuple[str, int, str, bytes, int]:
    assert _WORKER_CHECKPOINT is not None
    digest = pack.write_tensor_to_file(_WORKER_CHECKPOINT, shard_path, spec, offset)
    return shard_path.name, index, spec.name, digest, spec.nbytes


def build(
    checkpoint_dir: Path | str,
    output: Path | str,
    split_max_size: int | None = None,
    jobs: int = 1,
    restart: bool = False,
    *,
    engram_mode: str = "embed",
    include_mtp: bool = True,
    verbose: bool = False,
) -> list[Path]:
    """Convert `checkpoint_dir` into portable GGUF v3 file(s) at `output`.

    Resumes cleanly from an existing journal when `restart=False`; wipes prior outputs when `restart=True`.
    """
    if jobs < 1:
        raise BuildError(f"jobs must be >= 1, got {jobs}")
    ckpt_dir = Path(checkpoint_dir)
    out = Path(output)
    jpath = journal_path(out)

    if restart:
        _cleanup_outputs(out)

    checkpoint = Checkpoint(ckpt_dir, metadata=plan.checkpoint_metadata_files(ckpt_dir))
    p = plan.make_plan(
        ckpt_dir,
        out,
        split_max_size=split_max_size,
        engram_mode=engram_mode,
        include_mtp=include_mtp,
        checkpoint=checkpoint,
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    done_headers: set[str] = set()
    done_tensors: set[tuple[str, str]] = set()
    if jpath.is_file():
        j = journal.read(jpath)
        if j.plan_hash != p.plan_hash:
            raise BuildError(
                f"{jpath.name}: plan hash mismatch (inputs or flags changed); pass --restart to rebuild"
            )
        if j.torn:
            journal.cut_torn(jpath, j)
        shard_by_name = {s.path.name: s for s in p.shards}
        for line in j.lines:
            if isinstance(line, journal.Header):
                if line.file not in shard_by_name:
                    raise BuildError(f"{jpath.name}: unexpected shard {line.file}; pass --restart")
                sp = shard_by_name[line.file]
                if not sp.path.is_file() or sp.path.stat().st_size != sp.file_size:
                    raise BuildError(f"{sp.path}: missing or wrong size on resume; pass --restart")
                done_headers.add(line.file)
            elif isinstance(line, journal.Tensor):
                done_tensors.add((line.file, line.name))
    else:
        journal.rewrite(jpath, p.plan_hash, [])

    t0 = time.monotonic()
    total_payload = sum(t.spec.nbytes for s in p.shards for t in s.tensors)
    written_bytes = sum(
        t.spec.nbytes for s in p.shards for t in s.tensors if (s.path.name, t.spec.name) in done_tensors
    )

    with journal.Writer(jpath) as jw:
        # Phase 1: write missing shard headers and pre-size shards.
        for shard in p.shards:
            if shard.path.name not in done_headers:
                header_tensors = [(t.spec.name, t.spec.ggml_type, t.spec.ne, t.spec.nbytes) for t in shard.tensors]
                gguf_io.write_portable_header(shard.path, shard.kvs, header_tensors)
                jw.append(journal.Header(shard.path.name))
                done_headers.add(shard.path.name)
        jw.sync(force=True)

        # Phase 2: write Engram hash tables in parent (computed once).
        hash_pending = [
            (shard, t)
            for shard in p.shards
            for t in shard.tensors
            if t.spec.kind == "engram_hash" and (shard.path.name, t.spec.name) not in done_tensors
        ]
        if hash_pending:
            tables = engram.hash_tables(ckpt_dir, p.args)
            for shard, t in hash_pending:
                ttype, ne, payload = tables[t.spec.name]
                if ttype != t.spec.ggml_type or ne != t.spec.ne or len(payload) != t.spec.nbytes:
                    raise BuildError(f"{t.spec.name}: hash table shape/type mismatch with plan")
                fd = os.open(shard.path, os.O_RDWR)
                try:
                    pack.pwrite_all(fd, payload, t.offset)
                finally:
                    os.close(fd)
                jw.append(journal.Tensor(shard.path.name, t.index, t.spec.name, gguf_io.cs(payload)))
                done_tensors.add((shard.path.name, t.spec.name))
                written_bytes += t.spec.nbytes

        # Phase 3: write remaining dense, stacked MXFP4, and Engram row tensors.
        pending = [
            (shard.path, t.spec, t.index, t.offset)
            for shard in p.shards
            for t in shard.tensors
            if t.spec.kind != "engram_hash" and (shard.path.name, t.spec.name) not in done_tensors
        ]
        # Schedule largest tensors first so tail stragglers don't dominate multi-worker runtime.
        pending.sort(key=lambda item: item[1].nbytes, reverse=True)
        done_count = 0
        last_report = time.monotonic()

        def _maybe_log(name: str, nbytes: int) -> None:
            nonlocal written_bytes, done_count, last_report
            written_bytes += nbytes
            done_count += 1
            if not verbose:
                return
            now = time.monotonic()
            if done_count == len(pending) or nbytes >= (256 << 20) or (now - last_report) >= 15.0:
                pct = (100.0 * written_bytes / total_payload) if total_payload else 100.0
                elapsed = now - t0
                print(
                    f"[{elapsed:6.1f}s] {done_count}/{len(pending)} ({pct:5.1f}%, "
                    f"{written_bytes / (1 << 30):.2f}/{total_payload / (1 << 30):.2f} GiB): {name}",
                    flush=True,
                )
                last_report = now

        if pending:
            if jobs == 1 or len(pending) == 1:
                for shard_path, spec, index, offset in pending:
                    digest = pack.write_tensor_to_file(checkpoint, shard_path, spec, offset)
                    jw.append(journal.Tensor(shard_path.name, index, spec.name, digest))
                    _maybe_log(spec.name, spec.nbytes)
            else:
                ctx = multiprocessing.get_context("spawn")
                pool = concurrent.futures.ProcessPoolExecutor(
                    max_workers=min(jobs, len(pending)),
                    mp_context=ctx,
                    initializer=_init_worker,
                    initargs=(checkpoint,),
                )
                try:
                    futures = [
                        pool.submit(_worker_task, shard_path, spec, index, offset)
                        for shard_path, spec, index, offset in pending
                    ]
                    for fut in concurrent.futures.as_completed(futures):
                        fname, idx, name, digest, nbytes = fut.result()
                        jw.append(journal.Tensor(fname, idx, name, digest))
                        _maybe_log(name, nbytes)
                except BaseException:
                    pool.shutdown(wait=True, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True)

    # Phase 4: fsync every shard and directory, then remove journal.
    for shard in p.shards:
        fd = os.open(shard.path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    journal.sync_dir(out.parent)
    jpath.unlink(missing_ok=True)
    jpath.with_name(jpath.name + ".tmp").unlink(missing_ok=True)
    return [s.path for s in p.shards]


def add_parser(subparsers) -> argparse.ArgumentParser:
    text = "convert a DeepSeek-V4.1-Flash-1214 safetensors checkpoint into portable GGUF v3 file(s)"
    parser = subparsers.add_parser("build", help=text, description=text)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="safetensors checkpoint directory")
    parser.add_argument("--output", type=Path, required=True, help="output .gguf path (stem for sharded output)")
    parser.add_argument(
        "--engram-mode",
        choices=rules.ENGRAM_MODES,
        default="embed",
        help="embed: include Engram tables in main GGUF; standalone: emit Engram-only GGUF; none: omit Engram tables",
    )
    mtp_group = parser.add_mutually_exclusive_group()
    mtp_group.add_argument(
        "--include-mtp",
        action="store_true",
        dest="include_mtp",
        help="embed 3-stage mtp.0..2 DSpark weights (default; ignored in standalone engram mode)",
    )
    mtp_group.add_argument(
        "--no-mtp",
        action="store_false",
        dest="include_mtp",
        help="omit 3-stage mtp.0..2 DSpark weights",
    )
    parser.set_defaults(include_mtp=True)
    parser.add_argument(
        "--split-max-size",
        type=int,
        default=None,
        help=(
            "maximum bytes per shard (0 = monolithic; "
            f"default: 0 for standalone, {plan.DEFAULT_SPLIT_MAX_SIZE} otherwise)"
        ),
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(os.cpu_count() or 1, 8),
        help="number of parallel worker processes",
    )
    parser.add_argument("--restart", action="store_true", help="wipe prior outputs and journal before building")
    parser.add_argument("--quiet", action="store_true", help="suppress progress output")
    return parser


def run(args: argparse.Namespace) -> int:
    shards = build(
        args.checkpoint_dir,
        args.output,
        split_max_size=args.split_max_size,
        jobs=args.jobs,
        restart=args.restart,
        engram_mode=args.engram_mode,
        include_mtp=args.include_mtp,
        verbose=not args.quiet,
    )
    for path in shards:
        print(f"wrote {path} ({path.stat().st_size} B)")
    return 0
