"""CPU-only unit tests verifying surgical LoRA layer targeting and Context-Drop prompts."""

from __future__ import annotations

import os
from pathlib import Path
import random

from peft import LoraConfig, get_peft_model
import torch
from transformers import AutoConfig, Qwen3ASRForConditionalGeneration

from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir
from evals.schemas import UtteranceRecord
from train.train_qwen3_asr_lora import (
    SURGICAL_LORA_TARGET_REGEX,
    SURGICAL_LORA_V2_TOP4_AUDIO_REGEX,
    build_dynamic_context_prompt,
)


def test_surgical_lora_v1_and_v2_presets() -> None:
    cache_dir = resolve_hf_cache_dir(Path("."))
    snap_root = cache_dir / "models--Qwen--Qwen3-ASR-0.6B-hf" / "snapshots"
    if snap_root.exists() and os.listdir(snap_root):
        cfg = AutoConfig.from_pretrained(str(snap_root / os.listdir(snap_root)[0]))
    else:
        return

    # v1 preset: 100% frozen audio_tower + projector + full LM (self_attn + mlp)
    base_v1 = Qwen3ASRForConditionalGeneration(cfg)
    for p in base_v1.parameters():
        p.requires_grad = False
    peft_v1 = get_peft_model(
        base_v1,
        LoraConfig(r=16, lora_alpha=32, target_modules=SURGICAL_LORA_TARGET_REGEX, bias="none"),
    )
    names_v1 = [n for n, p in peft_v1.named_parameters() if p.requires_grad]
    assert not any("audio_tower" in n for n in names_v1)
    assert any("multi_modal_projector" in n for n in names_v1)
    assert any(".mlp." in n for n in names_v1)

    # v2 ablation preset: top-4 audio_tower (14..17 + conv_out) + projector + LM self_attn
    base_v2 = Qwen3ASRForConditionalGeneration(cfg)
    for p in base_v2.parameters():
        p.requires_grad = False
    peft_v2 = get_peft_model(
        base_v2,
        LoraConfig(r=16, lora_alpha=32, target_modules=SURGICAL_LORA_V2_TOP4_AUDIO_REGEX, bias="none"),
    )
    names_v2 = [n for n, p in peft_v2.named_parameters() if p.requires_grad]
    assert not any(f"audio_tower.layers.{idx}." in n for idx in range(14) for n in names_v2)
    assert any("audio_tower.layers.17." in n for n in names_v2)
    assert not any(".mlp." in n for n in names_v2)


def test_dynamic_context_prompt_mixes_entities_and_distractors() -> None:
    rec = UtteranceRecord(
        utt_id="c1",
        audio_path="data/local_train_hybrid/audio/c1.flac",
        raw_text="Desk briefing item 1: analyst modeled MPACT alongside CICT for commercial S-REIT exposure.",
        normalized_text="desk briefing item 1 analyst modeled mpact alongside cict for commercial s-reit exposure",
        duration_sec=4.2,
        sample_rate=16000,
        slice_name="local_train_hybrid",
        source_dataset="sg_glossary_disjoint_expat_carriers_v1",
        audio_sha256="sha_c1",
        target_entities=["mpact", "cict", "s-reit"],
    )
    prompts = [build_dynamic_context_prompt(rec, random.Random(seed)) for seed in range(40)]
    non_null = [p for p in prompts if p is not None]
    nulls = [p for p in prompts if p is None]
    assert non_null and nulls, "Context-Drop should yield both prompted and unprompted examples"
    for p in non_null:
        assert "MPACT" in p and "CICT" in p and "S-REIT" in p
        # Must also include distractors (either subset >= 8 commas or full 25-term glossary)
        assert p.count(",") >= 8
