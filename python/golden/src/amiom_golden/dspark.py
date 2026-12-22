# SPDX-License-Identifier: Apache-2.0
"""Offline 1214 DSpark draft-forward reference and capture support (s1, s2, c1)."""

import dataclasses
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from amiom_golden import kernels, runner, store, upstream
from amiom_golden.weights import CheckpointSource, ModelArgs

DSPARK_TARGET_LAYERS = (37, 38, 39)
DSPARK_SETS = ("s1", "s2", "c1")
DSPARK_TENSOR_KEYS = (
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
)


class DeterminismError(RuntimeError):
    pass


def dspark_root(data_dir: Path | str) -> Path:
    return Path(data_dir) / "refdata" / "dspark-1214"


def read_prompts(data_dir: Path | str) -> tuple[dict, str]:
    root = Path(data_dir) / "refdata" / "model" / "real-1214"
    path = root / "prompts.json"
    raw = path.read_bytes()
    import json

    return json.loads(raw.decode("utf-8")), upstream.sha256_file(path)


def build_draft_topk_row(
    committed_pos: int, valid_len: int, window_size: int, block_size: int = 5
) -> list[int]:
    """Mirror build_dspark_draft_topk_idxs: context slots (or -1) followed by draft block slots."""
    if window_size <= 0 or block_size <= 0 or committed_pos < 0 or valid_len < 0:
        raise ValueError("invalid topk row parameters")
    valid = min(valid_len, window_size)
    row: list[int] = []
    for c in range(window_size):
        age = (committed_pos - 1 - c) % window_size
        row.append(c if age < valid else -1)
    row.extend(window_size + j for j in range(block_size))
    return row


def build_ring_slot_matrix(kv_tail: torch.Tensor, start_pos: int, window_size: int) -> torch.Tensor:
    """Place tail rows at (start_pos + j) % window_size in a zeroed [window_size, width] matrix."""
    if kv_tail.ndim != 2 or kv_tail.shape[0] > window_size:
        raise ValueError("kv_tail must be [R<=window, width]")
    if start_pos < 0:
        raise ValueError("start_pos must be >= 0")
    out = torch.zeros((window_size, kv_tail.shape[1]), dtype=kv_tail.dtype, device=kv_tail.device)
    for j in range(kv_tail.shape[0]):
        out[(start_pos + j) % window_size] = kv_tail[j]
    return out


def read_taps(
    data_dir: Path | str,
    prompt_name: str,
    n_tokens: int,
    dim: int,
    window_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Read L37-39 prefill 'in' dumps and build the BF16 [R, 3*dim] tap tail (R = min(window, T))."""
    if n_tokens <= 0 or dim <= 0 or window_size <= 0:
        raise ValueError("invalid tap parameters")
    rows = min(window_size, n_tokens)
    layer_root = Path(data_dir) / "refdata" / "model" / "real-1214" / prompt_name / "prefill"
    parts = []
    for layer in DSPARK_TARGET_LAYERS:
        path = layer_root / f"L{layer:02d}.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if "in" not in f.keys():
                raise ValueError(f"{path}: missing 'in' tensor")
            tensor = f.get_tensor("in")
        if tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != (n_tokens, 4, dim):
            raise ValueError(
                f"{path}: expected BF16 in [{n_tokens}, 4, {dim}], got {tensor.dtype} {tuple(tensor.shape)}"
            )
        tail = tensor[n_tokens - rows :].float().mean(dim=1)
        parts.append(tail)
    return torch.cat(parts, dim=-1).bfloat16().to(device)


def _pow2_ceil_f32(p: torch.Tensor) -> torch.Tensor:
    bits = p.view(torch.int32)
    k = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    return ((k + 127) << 23).view(torch.float32)


def _fp8_dequant_f32(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    """Fp8E8m0(block) quantization of F32 values, returning dequantized F32 values (no BF16 cast)."""
    if block != 32:
        raise ValueError("block must be 32")
    xf = x.float()
    xb = xf.reshape(*xf.shape[:-1], -1, block)
    amax = xb.abs().amax(dim=-1)
    s = _pow2_ceil_f32(torch.maximum(amax, torch.tensor(1e-4, dtype=torch.float32, device=x.device)) / 448.0)
    code = kernels._e4m3_codes(xb / s.unsqueeze(-1))
    vals = kernels._e4m3_to_float(code) * s.unsqueeze(-1)
    return vals.reshape(xf.shape)


def _fp8_bf16(x: torch.Tensor, block: int = 32) -> torch.Tensor:
    return kernels.fp8_e8m0(x.bfloat16(), block)[0]


class DsparkGeometry:
    def __init__(self, args: ModelArgs):
        self.args = args
        self.dim = int(args.dim)
        self.vocab_size = int(args.vocab_size)
        self.n_heads = int(args.n_heads)
        self.head_dim = int(args.head_dim)
        self.rope_head_dim = int(args.rope_head_dim)
        self.q_lora_rank = int(args.q_lora_rank)
        self.o_groups = int(args.o_groups)
        self.o_lora_rank = int(args.o_lora_rank)
        self.moe_inter_dim = int(args.moe_inter_dim)
        self.route_scale = float(args.route_scale)
        self.norm_eps = float(args.norm_eps)
        self.window_size = int(args.window_size)
        self.hc_mult = int(args.hc_mult)
        self.hc_sinkhorn_iters = int(args.hc_sinkhorn_iters)
        self.hc_eps = float(args.hc_eps)
        self.swiglu_limit = float(args.swiglu_limit) if args.swiglu_limit > 0 else 10.0
        self.block_size = int(args.dspark_block_size or 0)
        self.noise_token_id = int(args.dspark_noise_token_id or 0)
        self.markov_rank = int(args.dspark_markov_rank or 0)
        self.expert_count = int(args.dspark_n_routed_experts or 0)
        self.top_k = int(args.dspark_n_activated_experts or 0)
        if self.block_size != 5:
            raise ValueError(f"DSpark requires dspark_block_size=5, got {self.block_size}")
        if min(
            self.dim,
            self.vocab_size,
            self.n_heads,
            self.head_dim,
            self.rope_head_dim,
            self.q_lora_rank,
            self.o_groups,
            self.o_lora_rank,
            self.moe_inter_dim,
            self.window_size,
            self.markov_rank,
            self.expert_count,
            self.top_k,
        ) <= 0:
            raise ValueError("DSpark geometry has non-positive fields")
        if tuple(args.dspark_target_layer_ids or DSPARK_TARGET_LAYERS) != DSPARK_TARGET_LAYERS:
            raise ValueError(
                f"expected dspark_target_layer_ids={DSPARK_TARGET_LAYERS}, got {args.dspark_target_layer_ids}"
            )
        if self.hc_mult != 4:
            raise ValueError(f"DSpark requires hc_mult=4, got {self.hc_mult}")

    @property
    def group_in(self) -> int:
        return self.n_heads * self.head_dim // self.o_groups


class DsparkCheckpoint:
    """Streamed view of a checkpoint's mtp.* weights for the offline DSpark reference."""

    def __init__(self, source: CheckpointSource, device: torch.device, fp32_matmul: bool = False):
        self.source = source
        self.device = device
        self.fp32_matmul = fp32_matmul
        self.args = source.config()
        self.geo = DsparkGeometry(self.args)
        self.router_args = dataclasses.replace(
            self.args,
            n_activated_experts=self.geo.top_k,
            n_routed_experts=self.geo.expert_count,
        )
        self._embed = None
        self._head = None
        self._main_proj = None
        self._globals = None

    def _tensor(self, name: str, device: torch.device | None = None) -> torch.Tensor:
        return self.source.tensor(name, device=self.device if device is None else device)

    def embed_weight(self) -> torch.Tensor:
        if self._embed is None:
            self._embed = self._tensor("embed.weight").bfloat16()
        return self._embed

    def head_weight(self) -> torch.Tensor:
        if self._head is None:
            self._head = self._tensor("head.weight").float()
        return self._head

    def main_proj_weight(self) -> torch.Tensor:
        if self._main_proj is None:
            self._main_proj = self._tensor("mtp.0.main_proj.weight").bfloat16()
        return self._main_proj

    def globals(self) -> dict[str, torch.Tensor]:
        if self._globals is None:
            self._globals = {
                "main_norm": self._tensor("mtp.0.main_norm.weight").float(),
                "output_norm": self._tensor("mtp.2.norm.weight").float(),
                "conf_proj": self._tensor("mtp.2.confidence_head.proj.weight").float().reshape(-1),
                "markov_w1": self._tensor("mtp.2.markov_head.embed.weight").bfloat16(),
                "markov_w2": self._tensor("mtp.2.markov_head.head.weight").bfloat16(),
            }
        return self._globals

    def stage(self, stage: int) -> dict[str, torch.Tensor]:
        geo = self.geo
        p = f"mtp.{stage}."
        w = {
            "attn_norm": self._tensor(p + "attn_norm.weight").float(),
            "q_norm": self._tensor(p + "attn.q_norm.weight").float(),
            "kv_norm": self._tensor(p + "attn.kv_norm.weight").float(),
            "ffn_norm": self._tensor(p + "ffn_norm.weight").float(),
            "attn_sink": self._tensor(p + "attn.attn_sink").float(),
            "gate_w": self._tensor(p + "ffn.gate.weight").float(),
            "gate_b": self._tensor(p + "ffn.gate.bias").float(),
            "hc_attn_fn": self._tensor(p + "hc_attn_fn").float(),
            "hc_attn_base": self._tensor(p + "hc_attn_base").float(),
            "hc_attn_scale": self._tensor(p + "hc_attn_scale").float(),
            "hc_ffn_fn": self._tensor(p + "hc_ffn_fn").float(),
            "hc_ffn_base": self._tensor(p + "hc_ffn_base").float(),
            "hc_ffn_scale": self._tensor(p + "hc_ffn_scale").float(),
            "wq_a": self._tensor(p + "attn.wq_a.weight").bfloat16(),
            "wq_b": self._tensor(p + "attn.wq_b.weight").bfloat16(),
            "wkv": self._tensor(p + "attn.wkv.weight").bfloat16(),
            "wo_a": self._tensor(p + "attn.wo_a.weight")
            .bfloat16()
            .view(geo.o_groups, geo.o_lora_rank, geo.group_in),
            "wo_b": self._tensor(p + "attn.wo_b.weight").bfloat16(),
            "shared_w1": self._tensor(p + "ffn.shared_experts.w1.weight").bfloat16(),
            "shared_w3": self._tensor(p + "ffn.shared_experts.w3.weight").bfloat16(),
            "shared_w2": self._tensor(p + "ffn.shared_experts.w2.weight").bfloat16(),
        }
        return w

    def expert(self, stage: int, expert: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = f"mtp.{stage}.ffn.experts.{expert}."
        w1 = self._tensor(p + "w1.weight").bfloat16()
        w3 = self._tensor(p + "w3.weight").bfloat16()
        w2 = self._tensor(p + "w2.weight").bfloat16()
        return w1, w3, w2


def _matmul(a: torch.Tensor, w: torch.Tensor, fp32_matmul: bool) -> torch.Tensor:
    return kernels.matmul(a.bfloat16(), w.bfloat16(), fp32=fp32_matmul)


def _dense_round(a: torch.Tensor, w: torch.Tensor, fp32_matmul: bool) -> torch.Tensor:
    return _matmul(_fp8_bf16(a), w, fp32_matmul)


def _vec_matmul(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """F32 matmul for routed-expert F32 gate/up/down accumulators."""
    return torch.nn.functional.linear(a.float(), w.float())


def _routed_experts(
    ckpt: DsparkCheckpoint,
    stage: int,
    w: dict[str, torch.Tensor],
    ffn_x: torch.Tensor,
    pick_weights: torch.Tensor,
    pick_indices: torch.Tensor,
) -> torch.Tensor:
    """Routed experts matching moe_mxfp4: BF16 x Fp8E8m0, F32 gate/up, fused router weight + SwiGLU, Fp8E8m0 h, F32 reduce."""
    geo = ckpt.geo
    dev = ckpt.device
    rows = ffn_x.shape[0]
    dim = geo.dim
    inter = geo.moe_inter_dim
    x_q = _fp8_bf16(ffn_x)  # [R, D] BF16 dequantized FP8 activation
    routed = torch.zeros((rows, dim), dtype=torch.float32, device=dev)
    idx_cpu = pick_indices.detach().cpu()
    for expert in sorted({int(e) for e in idx_cpu.reshape(-1).tolist()}):
        if expert < 0 or expert >= geo.expert_count:
            continue
        mask = pick_indices == expert
        row_idx, slot_idx = torch.where(mask)
        if row_idx.numel() == 0:
            continue
        w1, w3, w2 = ckpt.expert(stage, expert)
        x_e = x_q[row_idx]  # [m, D]
        gate = _vec_matmul(x_e, w1)  # [m, inter] F32
        up = _vec_matmul(x_e, w3)
        pw = pick_weights[row_idx, slot_idx].float().unsqueeze(-1)
        g = torch.clamp(gate, max=geo.swiglu_limit)
        u = torch.clamp(up, min=-geo.swiglu_limit, max=geo.swiglu_limit)
        h = pw * (torch.nn.functional.silu(g) * u)  # F32
        h_q = _fp8_dequant_f32(h)  # F32 dequantized FP8 activation
        down = _vec_matmul(h_q, w2)  # [m, D] F32
        routed.index_add_(0, row_idx, down)
        del w1, w3, w2, x_e, gate, up, h, h_q, down
    return routed.bfloat16()


def greedy_top2(logits: torch.Tensor) -> tuple[int, float]:
    """Return (top1_id, top1 - top2) from F32 logits, breaking exact ties by lowest token ID."""
    if logits.ndim != 1 or logits.numel() < 2:
        raise ValueError("greedy_top2 expects a 1-D logits vector with >= 2 entries")
    vals, idx = runner._stable_topk(logits.unsqueeze(0), 2, sorted=True)
    return int(idx[0, 0].item()), float((vals[0, 0] - vals[0, 1]).item())


def run_reference(
    ckpt: DsparkCheckpoint,
    taps: torch.Tensor,
    *,
    anchor_token: int,
    anchor_pos: int,
) -> dict[str, torch.Tensor]:
    """Run the 3-stage DSpark reference forward for one session and return CPU tensors."""
    geo = ckpt.geo
    dev = ckpt.device
    fp32 = ckpt.fp32_matmul
    dim = geo.dim
    rows = 5
    R = taps.shape[0]
    if taps.ndim != 2 or taps.shape[0] == 0 or taps.shape[1] != 3 * dim:
        raise ValueError(f"taps expected [{R}, {3 * dim}], got {tuple(taps.shape)}")
    if anchor_token < 0 or anchor_token >= geo.vocab_size:
        raise ValueError(f"anchor_token {anchor_token} out of range")
    if anchor_pos < 0 or anchor_pos < R:
        raise ValueError(f"anchor_pos {anchor_pos} must be >= context rows {R}")

    # Context projection: plain BF16 main_proj -> RMSNorm -> BF16 main_x.
    main_proj = ckpt.main_proj_weight()
    main_norm = ckpt.globals()["main_norm"]
    main_proj_out = _matmul(taps, main_proj, fp32)  # BF16 [R, D]
    main_x = runner.rms_norm(main_proj_out, main_norm, geo.norm_eps, torch.bfloat16)

    # Draft block inputs [anchor, noise x 4].
    token_ids = torch.tensor(
        [anchor_token] + [geo.noise_token_id] * (rows - 1), dtype=torch.long, device=dev
    )
    h0 = ckpt.embed_weight()[token_ids].unsqueeze(0)  # [1, 5, D] BF16
    streams = h0.float().unsqueeze(2).repeat(1, 1, 4, 1)  # [1, 5, 4, D] F32
    pre_mix = torch.zeros((1, rows, 4), dtype=torch.float32, device=dev)
    pre_mix[..., 0] = 1.0

    context_start = anchor_pos - R
    topk_row = build_draft_topk_row(anchor_pos, R, geo.window_size, geo.block_size)
    topk = torch.tensor(topk_row, dtype=torch.int32, device=dev).view(1, 1, -1).expand(1, rows, -1).contiguous()
    rd = geo.rope_head_dim
    freqs_draft = runner.precompute_freqs_cis(rd, anchor_pos, anchor_pos + rows, 0, 10000.0, 1.0, 32, 1, device=dev)
    freqs_ctx = runner.precompute_freqs_cis(rd, context_start, anchor_pos, 0, 10000.0, 1.0, 32, 1, device=dev)
    softmax_scale = geo.head_dim**-0.5

    stage_out: list[torch.Tensor] = []
    h_pre_norm: torch.Tensor | None = None
    attn_x: torch.Tensor | None = None

    for s in range(3):
        w = ckpt.stage(s)
        eps = geo.norm_eps
        # Context KV for stage s: plain BF16 wkv -> kv_norm -> window RoPE -> FP8 pack, placed in ring slot order.
        kv_ctx = _matmul(main_x, w["wkv"], fp32)  # BF16 [R, HD]
        kv_ctx = runner.rms_norm(kv_ctx, w["kv_norm"], eps, torch.bfloat16)
        kv_ctx = runner.apply_rotary_emb(kv_ctx.unsqueeze(0), rd, freqs_ctx)  # [1, R, HD]
        kv_ctx = _fp8_bf16(kv_ctx)[0]  # [R, HD] BF16 dequantized FP8
        ctx_slots = build_ring_slot_matrix(kv_ctx, context_start, geo.window_size)  # [W, HD]

        if s == 0:
            attn_x = runner.rms_norm(
                runner.hc_pre(streams, pre_mix), w["attn_norm"], eps, torch.bfloat16
            )
        assert attn_x is not None
        attn_pre, attn_post, attn_comb = runner._hc_mixes(streams, w, "attn", ckpt.args)

        attn_x_rnd = _fp8_bf16(attn_x)
        qr = _matmul(attn_x_rnd, w["wq_a"], fp32)  # BF16 [1, 5, Q]
        qr = runner.rms_norm(qr, w["q_norm"], eps, torch.bfloat16)
        q = _matmul(_fp8_bf16(qr), w["wq_b"], fp32).view(1, rows, geo.n_heads, geo.head_dim)
        q = runner.apply_rotary_emb(q, rd, freqs_draft)

        kv = _matmul(attn_x_rnd, w["wkv"], fp32)  # BF16 [1, 5, HD]
        kv = runner.rms_norm(kv, w["kv_norm"], eps, torch.bfloat16)
        kv = runner.apply_rotary_emb(kv, rd, freqs_draft)
        kv = _fp8_bf16(kv)  # FP8 packed draft KV, BF16 dequantized
        kv_all = torch.cat([ctx_slots.unsqueeze(0), kv], dim=1)  # [1, W + 5, HD]
        o = kernels.sparse_attn(q, kv_all, w["attn_sink"], topk, softmax_scale, q_chunk=rows)
        o = runner.apply_rotary_emb(o, rd, freqs_draft, inverse=True)

        o_rnd = _fp8_bf16(o.view(1, rows, geo.o_groups, geo.group_in))
        oa_groups = [
            _matmul(o_rnd[:, :, g, :], w["wo_a"][g], fp32) for g in range(geo.o_groups)
        ]
        oa = torch.stack(oa_groups, dim=2)  # [1, 5, OG, OL]
        attn_partial = _matmul(_fp8_bf16(oa.reshape(1, rows, -1)), w["wo_b"], fp32)  # BF16 [1,5,D]

        attn_stream = runner.hc_post(attn_partial, streams, attn_post, attn_comb, torch.float32)
        ffn_pre, ffn_post, ffn_comb = runner._hc_mixes(attn_stream, w, "ffn", ckpt.args)
        ffn_x = runner.rms_norm(
            runner.hc_pre(attn_stream, attn_pre), w["ffn_norm"], eps, torch.bfloat16
        )
        ffn_x_flat = ffn_x.reshape(-1, dim)

        pick_weights, pick_indices = runner._route_gate(
            ffn_x_flat, w["gate_w"], w["gate_b"], ckpt.router_args
        )
        shared_gate = _dense_round(ffn_x, w["shared_w1"], fp32)
        shared_up = _dense_round(ffn_x, w["shared_w3"], fp32)
        shared_h = runner._apply_swiglu(
            shared_gate, shared_up, geo.swiglu_limit, None, torch.bfloat16
        )
        shared_out = _dense_round(shared_h, w["shared_w2"], fp32)  # BF16 [1,5,D]
        routed_out = _routed_experts(ckpt, s, w, ffn_x_flat, pick_weights, pick_indices).view(1, rows, dim)
        ffn_partial = (routed_out.float() + shared_out.float()).to(torch.bfloat16)

        if s < 2:
            next_streams = runner.hc_post(ffn_partial, attn_stream, ffn_post, ffn_comb, torch.float32)
            stage_out.append(next_streams[0].float())  # [5,4,D] F32
            next_attn_norm = ckpt._tensor(f"mtp.{s + 1}.attn_norm.weight").float()
            attn_x = runner.rms_norm(
                runner.hc_pre(next_streams, ffn_pre), next_attn_norm, eps, torch.bfloat16
            )
            streams = next_streams
            del next_attn_norm
        else:
            streams_final = runner.hc_post(ffn_partial, attn_stream, ffn_post, ffn_comb, torch.float32)
            stage_out.append(streams_final[0].float())
            h_pre_norm = runner.hc_pre(streams_final, ffn_pre)[0].float()  # [5, D] F32
        del w, ctx_slots, kv_ctx, kv_all, o, attn_stream, ffn_partial

    assert h_pre_norm is not None
    glob = ckpt.globals()
    normed = runner.rms_norm(h_pre_norm, glob["output_norm"], geo.norm_eps, torch.bfloat16)
    head_w = ckpt.head_weight()
    base_logits = torch.nn.functional.linear(normed.float(), head_w).float()  # [5, V] F32

    markov_w1 = glob["markov_w1"]
    markov_w2_f = glob["markov_w2"].float()
    conf_proj = glob["conf_proj"]
    markov_logits = torch.empty((rows, geo.vocab_size), dtype=torch.float32, device=dev)
    conf_logits = torch.empty((rows,), dtype=torch.float32, device=dev)
    tokens = torch.empty((rows,), dtype=torch.int32, device=dev)
    margins = torch.empty((rows,), dtype=torch.float32, device=dev)
    prev_tok = int(anchor_token)
    for step in range(rows):
        w1 = markov_w1[prev_tok].float()  # [markov_rank]
        corr = torch.nn.functional.linear(w1.unsqueeze(0), markov_w2_f)[0]
        logits = base_logits[step] + corr
        markov_logits[step] = logits
        conf = torch.dot(torch.cat([h_pre_norm[step], w1]), conf_proj)
        conf_logits[step] = conf
        top1, margin = greedy_top2(logits)
        tokens[step] = top1
        margins[step] = margin
        prev_tok = top1

    return {
        "taps": taps.detach().to("cpu", copy=True),
        "main_x": main_x.detach().to("cpu", copy=True),
        "stage.0.out": stage_out[0].detach().to("cpu", copy=True),
        "stage.1.out": stage_out[1].detach().to("cpu", copy=True),
        "stage.2.out": stage_out[2].detach().to("cpu", copy=True),
        "h_pre_norm": h_pre_norm.detach().to("cpu", copy=True),
        "base_logits": base_logits.detach().to("cpu", copy=True),
        "markov_logits": markov_logits.detach().to("cpu", copy=True),
        "draft_tokens": tokens.detach().to("cpu", copy=True),
        "top2_margins": margins.detach().to("cpu", copy=True),
        "conf_logits": conf_logits.detach().to("cpu", copy=True),
    }


def assert_bitwise_equal(first: dict[str, torch.Tensor], second: dict[str, torch.Tensor]) -> None:
    if set(first) != set(second):
        raise DeterminismError(f"tensor key mismatch: {sorted(first)} vs {sorted(second)}")
    for key in sorted(first):
        a, b = first[key], second[key]
        if a.dtype != b.dtype or a.shape != b.shape:
            raise DeterminismError(f"{key}: dtype/shape mismatch {a.dtype} {tuple(a.shape)} vs {b.dtype} {tuple(b.shape)}")
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs().max().item()
            raise DeterminismError(f"{key}: tensors differ (max |Δ|={diff})")


def capture_prompt(
    source: CheckpointSource,
    data_dir: Path | str,
    prompt_name: str,
    ids: list[int],
    *,
    device: str | torch.device = "cuda",
    fp32_matmul: bool = False,
    deterministic_repeat: bool = False,
) -> tuple[dict[str, torch.Tensor], dict, float]:
    """Run the reference forward for one prompt; returns (tensors, metadata, wall_seconds)."""
    t0 = time.monotonic()
    dev = torch.device(device)
    ckpt = DsparkCheckpoint(source, dev, fp32_matmul=fp32_matmul)
    if not ids:
        raise ValueError("prompt ids must be non-empty")
    taps = read_taps(data_dir, prompt_name, len(ids), ckpt.geo.dim, ckpt.geo.window_size, dev)
    anchor_token = int(ids[-1])
    anchor_pos = len(ids)
    tensors = run_reference(ckpt, taps, anchor_token=anchor_token, anchor_pos=anchor_pos)
    if deterministic_repeat:
        tensors_second = run_reference(ckpt, taps, anchor_token=anchor_token, anchor_pos=anchor_pos)
        assert_bitwise_equal(tensors, tensors_second)
    wall = time.monotonic() - t0
    meta = {
        "context_rows": int(taps.shape[0]),
        "anchor_token": anchor_token,
        "anchor_pos": anchor_pos,
        "noise_token_id": ckpt.geo.noise_token_id,
        "deterministic_repeat": bool(deterministic_repeat),
    }
    return tensors, meta, wall


def capture_set(
    source: CheckpointSource,
    data_dir: Path,
    prompt_name: str,
    ids: list[int],
    *,
    device: str | torch.device = "cuda",
    fp32_matmul: bool = False,
    force: bool = False,
    provenance: dict | None = None,
    prompts_sha256: str | None = None,
    selfcheck_summary: dict | None = None,
) -> Path:
    """Write refdata/dspark-1214/<prompt_name> via SetWriter (s1 runs twice and must match bitwise)."""
    root = dspark_root(data_dir)
    final = root / prompt_name
    if final.exists() and not force:
        raise FileExistsError(f"{final} exists; pass force=True to replace it")
    writer = store.SetWriter(prompt_name, root=root, source="golden", force=force)
    try:
        deterministic = prompt_name == "s1"
        tensors, meta, wall = capture_prompt(
            source,
            data_dir,
            prompt_name,
            ids,
            device=device,
            fp32_matmul=fp32_matmul,
            deterministic_repeat=deterministic,
        )
        tensors_meta = {
            "fixture": f"dspark-1214/{prompt_name}",
            "prompt": prompt_name,
            "rounding": "official",
            "commit": str((provenance or {}).get("git_commit", "")),
        }
        writer.add("dspark.safetensors", tensors, tensors_meta)
        manifest = {
            "set": f"dspark-1214/{prompt_name}",
            "prompt": {
                "name": prompt_name,
                "n_tokens": len(ids),
                "context_rows": meta["context_rows"],
                "anchor_token": meta["anchor_token"],
                "anchor_pos": meta["anchor_pos"],
                "noise_token_id": meta["noise_token_id"],
            },
            "tensors": sorted(DSPARK_TENSOR_KEYS),
            "rounding": "official",
            "deterministic_repeat": meta["deterministic_repeat"],
            "prompts_sha256": prompts_sha256,
            "wall_seconds": round(wall, 3),
            "provenance": provenance or {},
            "selfcheck": selfcheck_summary,
        }
        writer.finish(manifest)
        return final
    except BaseException:
        writer.abort()
        raise
