# SPDX-License-Identifier: Apache-2.0
"""`cache-restore` subcommand: Prompt Cache host/SSD tier restore, staging, and parity verification."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from amiom_eval.cli import engine_options_from_args
from amiom_eval.client import EngineClient, find_binary
from amiom_eval.http_client import ManagedServer, ServerClient
from amiom_eval.rows import Row

MAX_STAGING_BYTES = 8 * 1024 * 1024  # 8 MiB
MAX_LOGIT_DIFF = 1e-3
MAX_KL = 1e-3


def _build_prefix_tokens(length: int, salt: int = 0) -> list[int]:
    n = max(4, length)
    return [0] + [65 + ((i * 7 + salt) % 26) for i in range(1, n)]


def _extract_tokens(res: dict[str, Any]) -> list[int]:
    return [int(t["token"]) for t in res.get("tokens") or []]


def _extract_staging_bytes(memory_ledger: dict[str, Any] | None, cstats: dict[str, Any]) -> int | None:
    ssd_tier = ((cstats.get("tiers") or {}).get("ssd") or {}) if isinstance(cstats, dict) else {}
    if "peak_staging_bytes" in ssd_tier and ssd_tier["peak_staging_bytes"] is not None:
        return int(ssd_tier["peak_staging_bytes"])
    if isinstance(memory_ledger, dict):
        for entry in memory_ledger.get("entries") or []:
            if isinstance(entry, dict) and entry.get("name") == "promotion_staging":
                val = entry.get("bytes")
                if val is not None:
                    return int(val)
    if "peak_staging_bytes" in cstats and cstats["peak_staging_bytes"] is not None:
        return int(cstats["peak_staging_bytes"])
    return None


def _compare_score_rows(ref_rows: list[Row], test_rows: list[Row]) -> tuple[float, float]:
    """Return (max_abs_logp_diff, mean_top64_kl) between two score windows."""
    if not ref_rows or len(ref_rows) != len(test_rows):
        return float("inf"), float("inf")
    max_diff = 0.0
    kl_sum = 0.0
    for r, t in zip(ref_rows, test_rows):
        tmap = {tid: lp for tid, lp in t.top64}
        kl = 0.0
        for tid, lp_ref in r.top64:
            lp_test = tmap.get(tid, -30.0)
            if tid in tmap:
                max_diff = max(max_diff, abs(lp_ref - lp_test))
            p = math.exp(lp_ref)
            kl += p * (lp_ref - lp_test)
        kl_sum += max(0.0, kl)
    return max_diff, kl_sum / float(len(ref_rows))


def run_cache_restore(args: argparse.Namespace, out_dir: Path) -> dict[str, Any]:
    prefix_len = max(4, int(args.prefix_tokens))
    decode_tokens = max(1, int(args.decode_tokens))
    if args.via == "server":
        return _run_server_cache_restore(args, out_dir, prefix_len, decode_tokens)
    return _run_engine_cache_restore(args, out_dir, prefix_len, decode_tokens)


def _run_engine_cache_restore(
    args: argparse.Namespace,
    out_dir: Path,
    prefix_len: int,
    decode_tokens: int,
) -> dict[str, Any]:
    prefix = _build_prefix_tokens(prefix_len)
    full_prompt = prefix + [97, 98, 99]

    default_sets: list[str] = []
    if args.fake_backend:
        default_sets.append("prompt_cache.host.mib=64")
    ssd_dir: Path | None = None
    if args.check_ssd_restart or getattr(args, "check_spill", False):
        ssd_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "ssd_cache")
        ssd_dir.mkdir(parents=True, exist_ok=True)
        ssd_dirs_json = json.dumps([{"path": str(ssd_dir), "max_gib": 16}], separators=(",", ":"))
        default_sets.append(f"prompt_cache.ssd.dirs={ssd_dirs_json}")

    opts = engine_options_from_args(args, default_sets=default_sets)

    # Pass 1: Cold prefill (also warms host tier) + immediate host-tier restore
    with EngineClient(opts) as client:
        t0 = time.monotonic()
        cold = client.generate(
            req_id="cold",
            tokens=full_prompt,
            max_tokens=decode_tokens,
            temperature=0.0,
            cache={"entry": "eval-prefix", "history_end": len(prefix)},
        )
        cold_ms = (time.monotonic() - t0) * 1000.0
        cold_tokens = _extract_tokens(cold)

        # Displace the device session so warm_host restores from the Host Tier at history_end.
        client.generate(req_id="displace_host", tokens=_build_prefix_tokens(64, salt=97), max_tokens=1, temperature=0.0)

        t1 = time.monotonic()
        warm = client.generate(
            req_id="warm_host",
            tokens=full_prompt,
            max_tokens=decode_tokens,
            temperature=0.0,
            cache={"entry": "eval-prefix"},
        )
        host_restore_ms = (time.monotonic() - t1) * 1000.0
        warm_tokens = _extract_tokens(warm)

        # Optional >=2x prefix population + forced eviction / spill pressure
        if getattr(args, "check_spill", False):
            for k in range(8):
                spill_p = _build_prefix_tokens(prefix_len, salt=100 + k * 13) + [97, 98, 99]
                client.generate(
                    req_id=f"spill_{k}",
                    tokens=spill_p,
                    max_tokens=2,
                    temperature=0.0,
                    cache={"entry": f"spill-entry-{k}", "history_end": prefix_len},
                )

        cstats = client.cache_stats(req_id="cstats")["final"].get("result") or {}
        memory_ledger = client.memory_ledger

    pass1_staging = _extract_staging_bytes(memory_ledger, cstats)
    pass1_evictions = int(((cstats.get("counters") or {}).get("evictions", 0)) or 0)
    pass1_ssd_used = int((((cstats.get("tiers") or {}).get("ssd") or {}).get("used_bytes", 0)) or 0)

    host_cached_tokens = int(warm["final"].get("cached_tokens", 0) or 0)
    cold_ok = cold["final"].get("finish_reason") != "error" and len(cold_tokens) > 0
    warm_ok = warm["final"].get("finish_reason") != "error"
    parity_host = cold_ok and warm_ok and host_cached_tokens > 0 and (cold_tokens == warm_tokens)
    ssd_restore_ms: float | None = None
    parity_ssd = True
    ssd_cached_tokens = 0
    ssd_ok = True
    pass2_staging: int | None = None
    pass2_ssd_used = 0

    # Optional Pass 2: Fresh engine restart to verify SSD Tier restore
    if args.check_ssd_restart:
        with EngineClient(opts) as client2:
            t2 = time.monotonic()
            warm_ssd = client2.generate(
                req_id="warm_ssd",
                tokens=full_prompt,
                max_tokens=decode_tokens,
                temperature=0.0,
                cache={"entry": "eval-prefix"},
            )
            ssd_restore_ms = (time.monotonic() - t2) * 1000.0
            ssd_tokens = _extract_tokens(warm_ssd)
            ssd_ok = warm_ssd["final"].get("finish_reason") != "error"
            ssd_cached_tokens = int(warm_ssd["final"].get("cached_tokens", 0) or 0)
            parity_ssd = cold_ok and ssd_ok and ssd_cached_tokens > 0 and (cold_tokens == ssd_tokens)
            cstats_after = client2.cache_stats(req_id="cstats2")["final"].get("result") or {}
            if cstats_after:
                pass2_staging = _extract_staging_bytes(None, cstats_after)
                pass2_ssd_used = int((((cstats_after.get("tiers") or {}).get("ssd") or {}).get("used_bytes", 0)) or 0)
                cstats = cstats_after

    staging_samples = [v for v in (pass1_staging, pass2_staging) if v is not None]
    peak_staging_bytes = max(staging_samples) if staging_samples else None
    ssd_used_bytes = max(pass1_ssd_used, pass2_ssd_used)
    parity_match = parity_host and parity_ssd
    failures: list[str] = []
    checks: dict[str, bool] = {"host_restore_parity": parity_host}
    if not cold_ok:
        failures.append(
            f"cold prefill failed: finish_reason={cold['final'].get('finish_reason')}, tokens={len(cold_tokens)}"
        )
    if not warm_ok:
        failures.append(f"host restore failed: finish_reason={warm['final'].get('finish_reason')}")
    elif host_cached_tokens <= 0:
        failures.append(f"host restore did not hit cache: cached_tokens={host_cached_tokens}")
    elif not parity_host:
        failures.append(f"host restore token mismatch: {warm_tokens} != {cold_tokens}")
    if getattr(args, "check_spill", False):
        ok_evict = pass1_evictions > 0
        ok_ssd_used = ssd_used_bytes > 0
        checks["spill_evictions_positive"] = ok_evict
        checks["spill_ssd_used_positive"] = ok_ssd_used
        if not ok_evict:
            failures.append(f"check-spill expected counters.evictions > 0, got {pass1_evictions}")
        if not ok_ssd_used:
            failures.append(f"check-spill expected tiers.ssd.used_bytes > 0, got {ssd_used_bytes}")
    if args.check_ssd_restart:
        checks["ssd_restore_parity"] = parity_ssd
        if not ssd_ok:
            failures.append("ssd restore request ended with error")
        elif ssd_cached_tokens <= 0:
            failures.append(f"ssd restore did not hit cache: cached_tokens={ssd_cached_tokens}")
        elif not parity_ssd:
            failures.append("ssd restore token mismatch vs cold prefill")
    if (args.check_ssd_restart or getattr(args, "check_spill", False)) and peak_staging_bytes is not None:
        ok_staging = peak_staging_bytes <= MAX_STAGING_BYTES
        checks["peak_staging_within_8mib"] = ok_staging
        if not ok_staging:
            failures.append(f"peak_staging_bytes={peak_staging_bytes} > {MAX_STAGING_BYTES}")

    # Optional Pass 3: Even and odd Restore Point logit + token parity in Reproducible Mode
    # Compares device, host, and (when --check-ssd-restart) post-restart SSD restores against cold full prefill.
    even_odd_metrics: dict[str, Any] | None = None
    if getattr(args, "check_even_odd", False):
        even_len = max(512, (prefix_len // 2) * 2)
        odd_len = even_len + 1
        eo_ok = True
        eo_details: dict[str, Any] = {}
        eo_prompts = {
            "even": (even_len, _build_prefix_tokens(even_len, salt=17)),
            "odd": (odd_len, _build_prefix_tokens(odd_len, salt=31)),
        }
        cold_opts = engine_options_from_args(
            args,
            default_sets=[],
            extra_sets=["reproducible=true", "prompt_cache.host.mib=0"],
        )
        cold_refs: dict[str, tuple[list[int], list[Row]]] = {}
        with EngineClient(cold_opts) as c_cold:
            for label, (plen, p_ids) in eo_prompts.items():
                score_seq = p_ids + [97, 98, 99, 100, 101, 102, 103, 104]
                cg = c_cold.generate(req_id=f"cold_g_{label}", tokens=p_ids + [97, 98], max_tokens=decode_tokens)
                cs = c_cold.score(req_id=f"cold_s_{label}", tokens=score_seq, start=plen)
                cold_refs[label] = (_extract_tokens(cg), cs["rows"])

        eo_default_sets = [kv for kv in default_sets if not kv.startswith("prompt_cache.ssd.dirs=")]
        if args.check_ssd_restart:
            eo_ssd_dir = (Path(args.cache_dir) if args.cache_dir else (out_dir / "ssd_cache")) / "even_odd"
            eo_ssd_dir.mkdir(parents=True, exist_ok=True)
            eo_ssd_json = json.dumps([{"path": str(eo_ssd_dir), "max_gib": 16}], separators=(",", ":"))
            eo_default_sets.append(f"prompt_cache.ssd.dirs={eo_ssd_json}")

        warm_opts = engine_options_from_args(
            args,
            default_sets=eo_default_sets,
            extra_sets=["reproducible=true", "prompt_cache.reproducible=true"],
        )

        def _eval_tier(
            label: str, plen: int, tier_name: str, gen_res: dict[str, Any], score_res: dict[str, Any]
        ) -> dict[str, Any]:
            ref_toks, ref_rows = cold_refs[label]
            tok_match = _extract_tokens(gen_res) == ref_toks
            max_diff, kl = _compare_score_rows(ref_rows, score_res["rows"])
            gen_cached = int(gen_res["final"].get("cached_tokens", 0) or 0)
            score_cached = int(score_res["final"].get("cached_tokens", 0) or 0)
            tier_ok = (
                tok_match
                and max_diff <= MAX_LOGIT_DIFF
                and kl <= MAX_KL
                and gen_cached == plen
                and score_cached == plen
            )
            if not tier_ok:
                failures.append(
                    f"even/odd {tier_name} parity failed at {label} ({plen}): tok_match={tok_match}, "
                    f"max_diff={max_diff:.6g}, kl={kl:.6g}, gen_cached={gen_cached}, score_cached={score_cached}"
                )
            return {
                "position": plen,
                "cached_tokens": gen_cached,
                "score_cached_tokens": score_cached,
                "token_match": tok_match,
                "max_logit_diff": max_diff,
                "mean_top64_kl": kl,
                "passed": tier_ok,
            }

        with EngineClient(warm_opts) as c_warm:
            for label, (plen, p_ids) in eo_prompts.items():
                score_seq = p_ids + [97, 98, 99, 100, 101, 102, 103, 104]
                c_warm.generate(
                    req_id=f"seed_{label}",
                    tokens=p_ids + [120, 121],
                    max_tokens=2,
                    cache={"entry": f"eo-{label}", "history_end": plen},
                )
                # Device-tier restore: generate first (keeps device session resident), then score (forgets session).
                dev_g = c_warm.generate(
                    req_id=f"dev_g_{label}",
                    tokens=p_ids + [97, 98],
                    max_tokens=decode_tokens,
                    cache={"entry": f"eo-{label}"},
                )
                dev_s = c_warm.score(req_id=f"dev_s_{label}", tokens=score_seq, start=plen)
                # Displace device session so subsequent restore comes from Host Tier.
                c_warm.generate(req_id=f"displace_{label}", tokens=_build_prefix_tokens(64, salt=99), max_tokens=1)
                host_s = c_warm.score(req_id=f"host_s_{label}", tokens=score_seq, start=plen)
                host_g = c_warm.generate(
                    req_id=f"host_g_{label}",
                    tokens=p_ids + [97, 98],
                    max_tokens=decode_tokens,
                    cache={"entry": f"eo-{label}"},
                )
                dev_info = _eval_tier(label, plen, "device", dev_g, dev_s)
                host_info = _eval_tier(label, plen, "host", host_g, host_s)
                eo_details[label] = {
                    "position": plen,
                    "device": dev_info,
                    "host": host_info,
                    "passed": dev_info["passed"] and host_info["passed"],
                }

        if args.check_ssd_restart:
            with EngineClient(warm_opts) as c_ssd:
                for label, (plen, p_ids) in eo_prompts.items():
                    score_seq = p_ids + [97, 98, 99, 100, 101, 102, 103, 104]
                    ssd_s = c_ssd.score(req_id=f"ssd_s_{label}", tokens=score_seq, start=plen)
                    ssd_g = c_ssd.generate(
                        req_id=f"ssd_g_{label}",
                        tokens=p_ids + [97, 98],
                        max_tokens=decode_tokens,
                        cache={"entry": f"eo-{label}"},
                    )
                    ssd_info = _eval_tier(label, plen, "ssd", ssd_g, ssd_s)
                    eo_details[label]["ssd"] = ssd_info
                    eo_details[label]["passed"] = eo_details[label]["passed"] and ssd_info["passed"]

        eo_ok = all(v["passed"] for v in eo_details.values())
        checks["even_odd_parity"] = eo_ok
        even_odd_metrics = eo_details

    # Optional Pass 4: 4-way leader-follower prefill coalescing
    coalescing_metrics: dict[str, Any] | None = None
    if getattr(args, "check_coalescing", False):
        shared_len = max(512, (prefix_len // 512) * 512)
        shared = _build_prefix_tokens(shared_len, salt=77)
        prompts = [shared + [65 + ((i * 7 + j) % 26) for j in range(16)] for i in range(4)]
        coal_opts = engine_options_from_args(
            args,
            default_sets=default_sets,
            extra_sets=["sessions=4"],
        )
        with EngineClient(coal_opts) as c_coal:
            req_ids = []
            for i in range(4):
                rid = f"coal_{i}"
                c_coal.submit(
                    {
                        "type": "generate",
                        "id": rid,
                        "tokens": [int(t) for t in prompts[i]],
                        "max_tokens": min(decode_tokens, 8),
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "top_k": 0,
                    }
                )
                req_ids.append(rid)
            coal_res = [c_coal.wait(rid) for rid in req_ids]
        cached_counts = [int(r["final"].get("cached_tokens", 0) or 0) for r in coal_res]
        coal_errors = [r for r in coal_res if r["final"].get("finish_reason") == "error"]
        followers_hit = sum(1 for c in cached_counts if c >= 512)
        coal_ok = len(coal_errors) == 0 and followers_hit >= 3
        checks["coalescing_4way"] = coal_ok
        coalescing_metrics = {
            "shared_prefix_tokens": shared_len,
            "cached_tokens": cached_counts,
            "followers_coalesced": followers_hit,
        }
        if not coal_ok:
            failures.append(
                f"4-way coalescing failed: errors={len(coal_errors)}, followers_coalesced={followers_hit}, "
                f"cached_tokens={cached_counts}"
            )

    # Optional Pass 5: Smart Restore Point capture (head, pre-answer, learned fork below[] DAG)
    smart_points_metrics: dict[str, Any] | None = None
    if getattr(args, "check_smart_points", False):
        unit = 512 if prefix_len >= 1024 else max(16, (prefix_len // 2) * 2)
        half = max(8, unit // 2)
        sys_toks = _build_prefix_tokens(unit, salt=41)
        user_toks = [65 + ((i * 11 + 43) % 26) for i in range(unit)]
        think_toks = [65 + ((i * 13 + 47) % 26) for i in range(half)]
        ans_toks = [65 + ((i * 17 + 53) % 26) for i in range(half)]
        smart_prompt = sys_toks + user_toks + think_toks + ans_toks
        head_end = unit
        pre_ans_end = 2 * unit
        think_end = 2 * unit + half
        total_end = len(smart_prompt)
        smart_segments = [
            {"end": head_end, "kind": "system"},
            {"end": pre_ans_end, "kind": "user"},
            {"end": think_end, "kind": "reasoning"},
            {"end": total_end, "kind": "generated"},
        ]

        fork_shared = _build_prefix_tokens(2 * unit, salt=67)
        fork_a_prompt = fork_shared + [65 + ((i * 3 + 1) % 26) for i in range(half)]
        fork_b_prompt = fork_shared + [65 + ((i * 3 + 2) % 26) for i in range(half)]
        fork_c_prompt = fork_shared + [65 + ((i * 3 + 3) % 26) for i in range(half)]

        smart_sets = [kv for kv in default_sets if not kv.startswith("prompt_cache.ssd.dirs=")]
        smart_opts = engine_options_from_args(args, default_sets=smart_sets)
        with EngineClient(smart_opts) as c_smart:
            c_smart.generate(
                req_id="smart_seed",
                tokens=smart_prompt,
                max_tokens=2,
                temperature=0.0,
                cache={"entry": "smart-chat", "segments": smart_segments},
            )
            c_smart.generate(req_id="smart_disp1", tokens=_build_prefix_tokens(64, salt=191), max_tokens=1)
            head_res = c_smart.generate(
                req_id="smart_head",
                tokens=sys_toks + [65 + ((i * 19 + 59) % 26) for i in range(half)],
                max_tokens=2,
                temperature=0.0,
            )
            c_smart.generate(req_id="smart_disp2", tokens=_build_prefix_tokens(64, salt=192), max_tokens=1)
            pre_ans_res = c_smart.generate(
                req_id="smart_pre_answer",
                tokens=sys_toks + user_toks + [65 + ((i * 23 + 61) % 26) for i in range(half)],
                max_tokens=2,
                temperature=0.0,
            )
            c_smart.generate(req_id="smart_disp3", tokens=_build_prefix_tokens(64, salt=193), max_tokens=1)
            c_smart.generate(
                req_id="smart_fork_a",
                tokens=fork_a_prompt,
                max_tokens=2,
                temperature=0.0,
                cache={"entry": "smart-fork-a"},
            )
            c_smart.generate(
                req_id="smart_fork_b",
                tokens=fork_b_prompt,
                max_tokens=2,
                temperature=0.0,
                cache={"entry": "smart-fork-b"},
            )
            c_smart.generate(req_id="smart_disp4", tokens=_build_prefix_tokens(64, salt=194), max_tokens=1)
            fork_c_res = c_smart.generate(
                req_id="smart_fork_c",
                tokens=fork_c_prompt,
                max_tokens=2,
                temperature=0.0,
                cache={"entry": "smart-fork-c"},
            )
            smart_stats = c_smart.cache_stats(req_id="smart_stats")["final"].get("result") or {}

        head_cached = int(head_res["final"].get("cached_tokens", 0) or 0)
        pre_ans_cached = int(pre_ans_res["final"].get("cached_tokens", 0) or 0)
        fork_cached = int(fork_c_res["final"].get("cached_tokens", 0) or 0)
        host_points = int((((smart_stats.get("tiers") or {}).get("host") or {}).get("points", 0)) or 0)
        ssd_points = int((((smart_stats.get("tiers") or {}).get("ssd") or {}).get("points", 0)) or 0)
        total_points = host_points + ssd_points
        smart_ok = (
            head_cached >= head_end
            and pre_ans_cached >= pre_ans_end
            and fork_cached >= 2 * unit
            and total_points > 0
        )
        checks["smart_points"] = smart_ok
        smart_points_metrics = {
            "head_expected": head_end,
            "head_cached_tokens": head_cached,
            "pre_answer_expected": pre_ans_end,
            "pre_answer_cached_tokens": pre_ans_cached,
            "fork_expected": 2 * unit,
            "fork_cached_tokens": fork_cached,
            "total_points": total_points,
        }
        if not smart_ok:
            failures.append(
                f"smart points failed: head={head_cached}/{head_end}, "
                f"pre_answer={pre_ans_cached}/{pre_ans_end}, fork={fork_cached}/{2 * unit}, points={total_points}"
            )

    return {
        "passed": len(failures) == 0,
        "metrics": {
            "via": "engine",
            "prefix_tokens": prefix_len,
            "cold_ms": cold_ms,
            "host_restore_ms": host_restore_ms,
            "host_cached_tokens": host_cached_tokens,
            "ssd_restore_ms": ssd_restore_ms,
            "ssd_cached_tokens": ssd_cached_tokens,
            "pass1_evictions": pass1_evictions,
            "ssd_used_bytes": ssd_used_bytes,
            "peak_staging_bytes": peak_staging_bytes,
            "parity_match": parity_match,
            "even_odd": even_odd_metrics,
            "coalescing": coalescing_metrics,
            "smart_points": smart_points_metrics,
            "cache_stats": cstats,
        },
        "gates": {"passed": len(failures) == 0, "checks": checks, "failures": failures},
        "memory_ledger": memory_ledger,
    }


def _run_server_cache_restore(
    args: argparse.Namespace,
    out_dir: Path,
    prefix_len: int,
    decode_tokens: int,
) -> dict[str, Any]:
    default_sets = ["prompt_cache.host.mib=64"] if args.fake_backend else []
    if args.check_ssd_restart:
        ssd_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / "ssd_cache_server")
        ssd_dir.mkdir(parents=True, exist_ok=True)
        ssd_dirs_json = json.dumps([{"path": str(ssd_dir), "max_gib": 16}], separators=(",", ":"))
        default_sets.append(f"prompt_cache.ssd.dirs={ssd_dirs_json}")
    opts = engine_options_from_args(args, default_sets=default_sets)
    server_bin = find_binary("amiom-server", args.server)
    shared_prefix = "Prefix " + ("hello " * max(4, prefix_len // 2))

    with ManagedServer(server_bin=server_bin, engine_opts=opts) as srv:
        cli = ServerClient(srv.base_url, timeout_s=float(args.timeout))
        _, _, models = cli.models()
        model_id = (models.get("data") or [{"id": "deepseek-v4.1-flash"}])[0]["id"]
        headers = {"X-Ttiom-Cache-Entry": "eval-http-entry"}

        t0 = time.monotonic()
        st1, _, r1 = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": shared_prefix + "question 1"}],
                "max_tokens": decode_tokens,
                "temperature": 0.0,
            },
            stream=False,
            headers=headers,
        )
        cold_ms = (time.monotonic() - t0) * 1000.0

        t1 = time.monotonic()
        st2, _, r2 = cli.chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": shared_prefix + "question 1"}],
                "max_tokens": decode_tokens,
                "temperature": 0.0,
            },
            stream=False,
            headers=headers,
        )
        warm_ms = (time.monotonic() - t1) * 1000.0

        st_list, _, cache_list = cli.cache_list()

    text1 = (((r1.get("choices") or [{}])[0].get("message") or {}).get("content")) if isinstance(r1, dict) else None
    text2 = (((r2.get("choices") or [{}])[0].get("message") or {}).get("content")) if isinstance(r2, dict) else None
    parity_match = st1 == 200 and st2 == 200 and text1 == text2
    cache_ok = st_list == 200

    failures: list[str] = []
    checks: dict[str, bool] = {"http_parity": parity_match, "cache_api": cache_ok}
    if st1 != 200 or st2 != 200:
        failures.append(f"chat status failed: st1={st1}, st2={st2}")
    if not parity_match:
        failures.append("server cache-restore output mismatch")
    if not cache_ok:
        failures.append(f"/v1/ttiom/cache returned HTTP {st_list}")

    restart_cached_tokens: int | None = None
    if args.check_ssd_restart:
        with ManagedServer(server_bin=server_bin, engine_opts=opts) as srv2:
            cli2 = ServerClient(srv2.base_url, timeout_s=float(args.timeout))
            st_list2, _, cache_list2 = cli2.cache_list()
            st3, _, r3 = cli2.chat_completions(
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": shared_prefix + "question 1"}],
                    "max_tokens": decode_tokens,
                    "temperature": 0.0,
                },
                stream=False,
                headers=headers,
            )
        text3 = (((r3.get("choices") or [{}])[0].get("message") or {}).get("content")) if isinstance(r3, dict) else None
        usage3 = r3.get("usage") if isinstance(r3, dict) else {}
        ptd = (usage3.get("prompt_tokens_details") or {}) if isinstance(usage3, dict) else {}
        restart_cached_tokens = int(ptd.get("cached_tokens", 0) or 0)
        restart_ok = st_list2 == 200 and st3 == 200 and text3 == text1 and restart_cached_tokens > 0
        checks["server_ssd_restart"] = restart_ok
        if not restart_ok:
            failures.append(
                f"server SSD restart failed: st_list={st_list2}, st3={st3}, "
                f"cached_tokens={restart_cached_tokens}, match={text3 == text1}"
            )
        cache_list = cache_list2

    return {
        "passed": len(failures) == 0,
        "metrics": {
            "via": "server",
            "prefix_tokens": prefix_len,
            "cold_ms": cold_ms,
            "host_restore_ms": warm_ms,
            "restart_cached_tokens": restart_cached_tokens,
            "parity_match": parity_match,
            "cache_list": cache_list,
        },
        "gates": {
            "passed": len(failures) == 0,
            "checks": checks,
            "failures": failures,
        },
    }
