# SPDX-License-Identifier: Apache-2.0
"""Tests for Step 3 seams: 1214 rules (mtp.0..2, engram modes, vision stripping, jinja) and planner."""

from pathlib import Path

import gguf
import numpy as np
import pytest

from amiom_convert import plan, rules
from amiom_convert.config import load_config
from amiom_convert.sources import Checkpoint
from tests.synthetic import write_tiny_1214_checkpoint

QT = gguf.GGMLQuantizationType


def test_rules_1214_embed_with_mtp_has_78_mtp_tensors_and_zero_vision(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt", use_jinja_fallback=True)
    args = load_config(ckpt_dir)
    ckpt = Checkpoint(ckpt_dir)

    specs = rules.tensor_specs(ckpt, args, engram_mode="embed", include_mtp=True)
    names = [s.name for s in specs]
    spec_by_name = {s.name: s for s in specs}

    # Zero vision tensors anywhere
    assert not any(
        n.startswith(("vision.", "aligner.")) or "image_" in n or "bias_vl" in n
        for n in names
    )

    # Exactly 78 mtp.* tensors matching standalone Unsloth DSpark schema
    mtp_specs = [s for s in specs if s.name.startswith("mtp.")]
    assert len(mtp_specs) == 78

    # Check global 6 MTP tensors and their exact dtypes/shapes
    assert spec_by_name["mtp.enc.output_norm.weight"].ggml_type == QT.F32
    assert spec_by_name["mtp.enc.output_norm.weight"].ne == (args.dim,)
    assert spec_by_name["mtp.fc.weight"].ggml_type == QT.BF16
    assert spec_by_name["mtp.fc.weight"].ne == (3 * args.dim, args.dim)
    assert spec_by_name["mtp.conf_proj.weight"].ggml_type == QT.F32
    assert spec_by_name["mtp.conf_proj.weight"].ne == (args.dim + args.dspark_markov_rank, 1)
    assert spec_by_name["mtp.markov_w1.weight"].ggml_type == QT.BF16
    assert spec_by_name["mtp.markov_w1.weight"].ne == (args.dspark_markov_rank, args.vocab_size)
    assert spec_by_name["mtp.markov_w2.weight"].ggml_type == QT.BF16
    assert spec_by_name["mtp.markov_w2.weight"].ne == (args.dspark_markov_rank, args.vocab_size)
    assert spec_by_name["mtp.output_norm.weight"].ggml_type == QT.F32
    assert spec_by_name["mtp.output_norm.weight"].ne == (args.dim,)

    # Check per-stage MTP tensors (ffn_gate_inp is F32 in DSpark, experts are MXFP4 with source_prefix="mtp")
    for s in range(3):
        assert spec_by_name[f"mtp.{s}.ffn_gate_inp.weight"].ggml_type == QT.F32
        exp_gate = spec_by_name[f"mtp.{s}.ffn_gate_exps.weight"]
        assert exp_gate.ggml_type == QT.MXFP4
        assert exp_gate.ne == (args.dim, args.moe_inter_dim, args.dspark_n_routed_experts)
        assert exp_gate.source_prefix == "mtp"

    # Both Engram tables + 4 hash tables present in embed mode
    assert "blk.0.engram_embed.weight" in spec_by_name
    assert "blk.1.engram_embed.weight" in spec_by_name
    assert "engram_token_map.weight" in spec_by_name


def test_rules_engram_modes_and_no_mtp(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    args = load_config(ckpt_dir)
    ckpt = Checkpoint(ckpt_dir)

    # engram_mode="none": omits blk.L.engram_embed.weight, keeps hash tables and engram_{wkv,q,k}
    specs_none = rules.tensor_specs(ckpt, args, engram_mode="none", include_mtp=True)
    names_none = {s.name for s in specs_none}
    assert "blk.0.engram_embed.weight" not in names_none
    assert "blk.1.engram_embed.weight" not in names_none
    assert "blk.0.engram_wkv.weight" in names_none
    assert "engram_token_map.weight" in names_none
    assert any(n.startswith("mtp.") for n in names_none)

    # engram_mode="standalone": only 4 hash tables + 2 engram_embed tables
    specs_sa = rules.tensor_specs(ckpt, args, engram_mode="standalone", include_mtp=True)
    assert [s.name for s in specs_sa] == [
        "engram_token_map.weight",
        "engram_primes.weight",
        "engram_offsets.weight",
        "engram_multipliers.weight",
        "blk.0.engram_embed.weight",
        "blk.1.engram_embed.weight",
    ]

    # include_mtp=False: zero mtp.* tensors
    specs_no_mtp = rules.tensor_specs(ckpt, args, engram_mode="none", include_mtp=False)
    assert not any(s.name.startswith("mtp.") for s in specs_no_mtp)


def test_rules_metadata_kvs_jinja_fallback_and_dspark_keys(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt", use_jinja_fallback=True)
    args = load_config(ckpt_dir)

    kvs = dict((k, v) for k, _vt, v, *_ in rules.metadata_kvs(ckpt_dir, args, engram_mode="none", include_mtp=True))
    assert kvs["general.architecture"] == "deepseek41"
    assert kvs["general.name"] == "DeepSeek-V4.1-Flash-1214"
    assert kvs["tokenizer.chat_template"] == "{% for m in messages %}{{ m.content }}{% endfor %}"
    assert kvs["deepseek41.dspark.present"] is True
    assert kvs["deepseek41.dspark.block_count"] == 3
    assert kvs["deepseek41.dspark.block_size"] == 5
    assert kvs["deepseek41.dspark.noise_token_id"] == 2
    assert kvs["deepseek41.dspark.target_layers"] == [1, 2, 3]
    assert kvs["deepseek41.dspark.markov_rank"] == 16
    assert kvs["deepseek41.dspark.expert_count"] == 2
    assert kvs["deepseek41.dspark.expert_used_count"] == 1
    assert kvs["deepseek41.engram.present"] is True

    # Standalone metadata has architecture + engram keys and omits tokenizer
    kvs_sa = dict((k, v) for k, _vt, v, *_ in rules.metadata_kvs(ckpt_dir, args, engram_mode="standalone"))
    assert kvs_sa["general.architecture"] == "deepseek41"
    assert kvs_sa["general.type"] == "engram"
    assert kvs_sa["deepseek41.engram.present"] is True
    assert "tokenizer.ggml.tokens" not in kvs_sa


def test_rules_rejects_unknown_tensor_and_orphan_scale(tmp_path: Path) -> None:
    ckpt_unknown = write_tiny_1214_checkpoint(
        tmp_path / "unknown",
        extra_tensors={"mystery.weight": ("F32", (4,), np.zeros(4, dtype="<f4").tobytes())},
    )
    with pytest.raises(ValueError, match="unrecognized"):
        rules.tensor_specs(Checkpoint(ckpt_unknown), load_config(ckpt_unknown))

    ckpt_unknown_mtp = write_tiny_1214_checkpoint(
        tmp_path / "unknown_mtp",
        extra_tensors={"mtp.0.mystery.weight": ("F32", (4,), np.zeros(4, dtype="<f4").tobytes())},
    )
    with pytest.raises(ValueError, match="unrecognized"):
        rules.tensor_specs(Checkpoint(ckpt_unknown_mtp), load_config(ckpt_unknown_mtp), include_mtp=True)

    ckpt_orphan = write_tiny_1214_checkpoint(
        tmp_path / "orphan",
        extra_tensors={"layers.0.attn.bogus.scale": ("F8_E8M0", (1, 1), b"\x7f")},
    )
    with pytest.raises(ValueError, match="orphan scale"):
        rules.tensor_specs(Checkpoint(ckpt_orphan), load_config(ckpt_orphan))


def test_plan_sharding_and_determinism(tmp_path: Path) -> None:
    ckpt_dir = write_tiny_1214_checkpoint(tmp_path / "ckpt")
    out = tmp_path / "model.gguf"

    p1 = plan.make_plan(ckpt_dir, out, split_max_size=256 * 1024, engram_mode="none", include_mtp=True)
    p2 = plan.make_plan(ckpt_dir, out, split_max_size=256 * 1024, engram_mode="none", include_mtp=True)
    assert p1.plan_hash == p2.plan_hash
    assert len(p1.shards) > 1
    assert p1.shards[0].path.name == f"model-00001-of-{len(p1.shards):05d}.gguf"

    # Changing engram_mode or include_mtp changes plan_hash
    p_embed = plan.make_plan(ckpt_dir, out, split_max_size=256 * 1024, engram_mode="embed", include_mtp=True)
    p_no_mtp = plan.make_plan(ckpt_dir, out, split_max_size=256 * 1024, engram_mode="none", include_mtp=False)
    assert p_embed.plan_hash != p1.plan_hash
    assert p_no_mtp.plan_hash != p1.plan_hash

    # Standalone defaults to monolithic single shard
    p_sa = plan.make_plan(ckpt_dir, tmp_path / "engram.gguf", engram_mode="standalone")
    assert len(p_sa.shards) == 1
    assert p_sa.shards[0].path == tmp_path / "engram.gguf"
