# SPDX-License-Identifier: Apache-2.0
"""RefDump-compatible capture plans and hook recorder for s1, s2, c1, cs1, l1."""

from dataclasses import dataclass

import torch

from amiom_golden import points as _points
from amiom_golden.points import POINT_SETS
from amiom_golden.runner import HookContext, Model
from amiom_golden.store import SetWriter


@dataclass(frozen=True)
class Plan:
    points: frozenset[str]
    n_decode: int
    last_n: int | None = None
    prompt: str | None = None


ALL = POINT_SETS["all"]
CORE = POINT_SETS["core"]

PLANS: dict[str, Plan] = {
    "s1": Plan(ALL, n_decode=4),
    "s2": Plan(ALL, n_decode=4),
    "c1": Plan(ALL, n_decode=32),
    "cs1": Plan(ALL, n_decode=32),
    "l1": Plan(CORE | {"indexer.candidates"}, n_decode=4, last_n=64),
}


@dataclass
class CaptureResult:
    decode: list[int]
    logits_rows: int | None


def _call_dir(phase: str, step: int | None) -> str:
    return "prefill" if phase == "prefill" else f"decode/{step:02d}"


def capture_prompt(
    model: Model,
    ids: list[int],
    plan: Plan,
    *,
    writer: SetWriter,
    fixed: dict[str, str],
) -> CaptureResult:
    """Run prefill + `plan.n_decode` greedy decode steps, streaming RefDump safetensors files layer-by-layer."""
    t = len(ids)
    wanted = plan.points
    logits_rows = None if plan.last_n is None else min(plan.last_n, t)
    buffer: dict[int | str, dict[str, torch.Tensor]] = {}
    call_meta: dict[str, str] = {}
    state = {"phase": "prefill", "step": None, "next_step": 0, "t": t}

    def hook(ctx: HookContext, name: str, value: torch.Tensor) -> None:
        if name == "ids":
            if ctx.phase == "prefill":
                state["phase"] = "prefill"
                state["step"] = None
                state["next_step"] = 0
            else:
                state["phase"] = "decode"
                state["step"] = state["next_step"]
                state["next_step"] += 1
            state["t"] = value.size(1)
            step_str = "" if state["step"] is None else str(state["step"])
            call_meta.clear()
            call_meta.update({"phase": state["phase"], "step": step_str, "start_pos": str(ctx.start_pos)})
        if name not in wanted:
            return
        if value.size(0) != 1:
            raise ValueError(f"captures require B = 1, got {value.size(0)} for {name}")
        v = value.detach()[0]
        if ctx.phase == "prefill" and plan.last_n is not None and _points.positional(name):
            v = v[-plan.last_n :]
        key: int | str = "top" if ctx.layer is None else ctx.layer
        buffer.setdefault(key, {})[name] = v.to("cpu", copy=True)

    def flush(ctx: HookContext, key: int | str) -> None:
        tensors = buffer.pop(key, None)
        if not tensors:
            return
        start = int(call_meta["start_pos"])
        call_t = int(state["t"])
        firsts = {n: start + call_t - v.size(0) if _points.positional(n) else None for n, v in sorted(tensors.items())}
        first = min((f for f in firsts.values() if f is not None), default=start)
        stem = "top" if key == "top" else f"L{key:02d}"
        meta = {**fixed, **call_meta, "first_pos": str(first), "layer": str(key)}
        meta |= {f"first_pos.{n}": str(f) for n, f in firsts.items() if f is not None and f > first}
        writer.add(f"{_call_dir(state['phase'], state['step'])}/{stem}.safetensors", tensors, meta)

    handle = model.add_hook(hook, wanted | {"ids"})
    unreg_cb = model.add_layer_end_callback(flush)
    try:
        logits = model.prefill(torch.tensor([ids], dtype=torch.int64), logits="all" if logits_rows is None else logits_rows)
        assert logits is not None
        decoded = [int(logits[0, -1].argmax().item())]
        for _ in range(plan.n_decode):
            logits = model.decode(torch.tensor([[decoded[-1]]], dtype=torch.int64))
            decoded.append(int(logits[0, -1].argmax().item()))
    finally:
        handle.remove()
        unreg_cb()

    writer.add_json("ids.json", {"prompt": list(ids), "decode": decoded})
    return CaptureResult(decode=decoded, logits_rows=logits_rows)
