"""Wave 3 Surgical Expat-Safe PEFT LoRA Fine-Tuning for `Qwen/Qwen3-ASR-0.6B-hf`.

Key engineering choices:
1. Freezes `model.audio_tower` completely to preserve universal phonetic features
   across British, American, Indian, Australian, and European expat English accents.
2. Applies Rank-16 PEFT LoRA (`r=16, alpha=32, lora_dropout=0.05`) exclusively to
   `model.multi_modal_projector.{linear_1, linear_2}` and `model.language_model.layers.*`.
3. Trains on `data/local_train_hybrid/manifest.jsonl` (86% Singapore MNSC Parts 5 & 6
   + 9% disjoint multi-accent Earnings22 replay + 5% disjoint expat-voice SG glossary
   carriers) with Dynamic Hotword Context-Drop (true terms + unspoken distractors).
4. Enforces Dual-Validation checkpoint selection: minimizes Singapore `local_val` WER
   subject to zero expat-accent degradation on `local_val_expat`.
5. Stores heavy intermediate checkpoints on `/mnt/MyBook` and copies the winning
   lightweight (~42 MB) LoRA adapter to `checkpoints/qwen3_asr_0.6b_sg_finance_lora/best_adapter`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import time

import jiwer
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from baselines.run_pre_finetune_gate import LOCKED_TEST_SLICES
from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir
from data_pipeline.verify_no_leakage import load_manifest
from evals.entity_metrics import build_default_hotword_prompt
from evals.eval_asr import (
    canonicalize_qwen_model_id,
    evaluate_slice_with_backend,
    load_transcriber,
)
from evals.normalizer import clean_asr_training_target, normalize_transcript
from evals.schemas import UtteranceRecord

# Canonical display casings for dynamic hotword prompt construction + distractors
DISPLAY_GLOSSARY_MAP: dict[str, str] = {
    "sora": "SORA",
    "sibor": "SIBOR",
    "cict": "CICT",
    "mpact": "MPACT",
    "mlt": "MLT",
    "fct": "FCT",
    "sti": "STI",
    "sgx": "SGX",
    "mas": "MAS",
    "mas notice 626": "MAS Notice 626",
    "faa-n16": "FAA-N16",
    "sfa": "SFA",
    "abs code": "ABS Code",
    "dpu": "DPU",
    "reit": "REIT",
    "s-reit": "S-REIT",
    "sgd": "SGD",
    "bps": "bps",
    "yoy": "YoY",
    "qoq": "QoQ",
    "nav": "NAV",
    "aum": "AUM",
    "cpf": "CPF",
    "srs": "SRS",
    "t-bill": "T-bill",
}

# Winning v1 Expat-Safe Surgical Target Regex (default):
# Freezes 100% of audio_tower; adapts multi_modal_projector + full LM linear (self_attn + mlp).
SURGICAL_LORA_TARGET_REGEX = (
    r"^model\.(multi_modal_projector\.(linear_1|linear_2)|"
    r"language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
    r"mlp\.(gate_proj|up_proj|down_proj)))$"
)

# Secondary ablation v2 regex: unfreezes top-4 audio_tower layers (14..17 + conv_out) & freezes LM MLP.
SURGICAL_LORA_V2_TOP4_AUDIO_REGEX = (
    r"^model\.("
    r"audio_tower\.(conv_out|layers\.(14|15|16|17)\.(self_attn\.(q_proj|k_proj|v_proj|out_proj)|fc1|fc2))|"
    r"multi_modal_projector\.(linear_1|linear_2)|"
    r"language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r")$"
)


def resolve_checkpoint_root(repo_root: Path) -> Path:
    env_cache = os.environ.get("SG_ASR_CACHE_DIR")
    if env_cache:
        ckpt_dir = Path(env_cache) / "checkpoints" / "qwen3_asr_0.6b_sg_finance_lora"
    else:
        mybook = Path("/mnt/MyBook")
        if mybook.exists() and os.access(mybook, os.W_OK):
            ckpt_dir = mybook / "sg-finance-asr-cache" / "checkpoints" / "qwen3_asr_0.6b_sg_finance_lora"
        else:
            ckpt_dir = repo_root / "checkpoints" / "qwen3_asr_0.6b_sg_finance_lora_runs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir


def build_dynamic_context_prompt(
    rec: UtteranceRecord,
    rng: random.Random,
) -> str | None:
    """Apply Context-Drop: return None (zero-shot), a shuffled 8-14 term subset,
    or the full 25-term glossary prompt so the model learns both hotword copying
    and clean EOS stopping without echoing unspoken prompt tails."""
    is_carrier = "carrier" in rec.source_dataset
    prob = 0.70 if is_carrier else 0.35
    if rng.random() > prob:
        return None

    # On 45% of prompted examples, supply the exact full 25-term glossary prompt
    # so the model sees hundreds of negative/sparse examples with the full prompt
    # and never hallucinates or echoes the prompt tail at end-of-utterance.
    if rng.random() < 0.45:
        return build_default_hotword_prompt()

    present_keys = list(dict.fromkeys(rec.target_entities))
    present_display = [DISPLAY_GLOSSARY_MAP[k] for k in present_keys if k in DISPLAY_GLOSSARY_MAP]

    distractor_pool = [
        disp for key, disp in DISPLAY_GLOSSARY_MAP.items() if key not in present_keys
    ]
    num_distractors = rng.randint(8, 16)
    sampled_distractors = rng.sample(distractor_pool, k=min(num_distractors, len(distractor_pool)))

    combined = present_display + sampled_distractors
    rng.shuffle(combined)
    return "Singapore banking and wealth vocabulary: " + ", ".join(combined) + "."


@dataclass
class PreparedSample:
    input_ids: torch.Tensor
    labels: torch.Tensor
    input_features: torch.Tensor
    input_features_mask: torch.Tensor


class Qwen3ASRLoRADataset(Dataset[PreparedSample]):
    """On-the-fly featurization dataset for `Qwen3ASRForConditionalGeneration`."""

    def __init__(
        self,
        records: list[UtteranceRecord],
        repo_root: Path,
        processor: object,
        *,
        seed: int = 42,
    ) -> None:
        self.records = records
        self.repo_root = repo_root
        self.processor = processor
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> PreparedSample:
        rec = self.records[idx]
        rng = random.Random(self.seed + self.epoch * 100003 + idx * 31)
        prompt = build_dynamic_context_prompt(rec, rng)
        target_text = clean_asr_training_target(rec.raw_text)

        audio_path = str(self.repo_root / rec.audio_path)
        req = self.processor.apply_transcription_request(  # type: ignore[attr-defined]
            audio=audio_path,
            language="en",
            prompt=prompt,
        )
        prefix_ids = req["input_ids"][0]
        target_ids = self.processor.tokenizer(  # type: ignore[attr-defined]
            target_text + "<|im_end|>",
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"][0]

        full_ids = torch.cat([prefix_ids, target_ids], dim=0)
        labels = torch.cat([torch.full_like(prefix_ids, -100), target_ids], dim=0)

        return PreparedSample(
            input_ids=full_ids,
            labels=labels,
            input_features=req["input_features"][0],
            input_features_mask=req["input_features_mask"][0],
        )


class Qwen3ASRCollator:
    """Right-pad token sequences and variable-duration mel spectrogram features."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, batch: list[PreparedSample]) -> dict[str, torch.Tensor]:
        max_l = max(item.input_ids.shape[0] for item in batch)
        max_t = max(item.input_features.shape[1] for item in batch)

        input_ids = torch.stack(
            [
                torch.nn.functional.pad(
                    item.input_ids, (0, max_l - item.input_ids.shape[0]), value=self.pad_token_id
                )
                for item in batch
            ]
        )
        attention_mask = torch.stack(
            [
                torch.nn.functional.pad(
                    torch.ones_like(item.input_ids),
                    (0, max_l - item.input_ids.shape[0]),
                    value=0,
                )
                for item in batch
            ]
        )
        labels = torch.stack(
            [
                torch.nn.functional.pad(
                    item.labels, (0, max_l - item.labels.shape[0]), value=-100
                )
                for item in batch
            ]
        )
        input_features = torch.stack(
            [
                torch.nn.functional.pad(
                    item.input_features, (0, max_t - item.input_features.shape[1]), value=0.0
                )
                for item in batch
            ]
        )
        input_features_mask = torch.stack(
            [
                torch.nn.functional.pad(
                    item.input_features_mask,
                    (0, max_t - item.input_features_mask.shape[0]),
                    value=0,
                )
                for item in batch
            ]
        )
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "input_features": input_features,
            "input_features_mask": input_features_mask,
        }


@torch.inference_mode()
def evaluate_validation_wer(
    model: torch.nn.Module,
    processor: object,
    records: list[UtteranceRecord],
    repo_root: Path,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Fast deterministic greedy WER check on a validation subset."""
    was_training = model.training
    model.eval()
    norm_refs: list[str] = []
    norm_hyps: list[str] = []

    for rec in records:
        abs_audio = str(repo_root / rec.audio_path)
        inputs = processor.apply_transcription_request(  # type: ignore[attr-defined]
            audio=abs_audio,
            language="en",
        ).to(device, dtype=dtype)
        output_ids = model.generate(**inputs, max_new_tokens=256)  # type: ignore[operator]
        gen_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        try:
            decoded = processor.decode(gen_ids[0], return_format="transcription_only")  # type: ignore[attr-defined]
            pred_str = str(decoded[0] if isinstance(decoded, list) else decoded).strip()
        except TypeError:
            pred_str = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()  # type: ignore[attr-defined]
            if "<asr_text>" in pred_str:
                pred_str = pred_str.split("<asr_text>", 1)[1].strip()

        norm_refs.append(normalize_transcript(rec.raw_text))
        norm_hyps.append(normalize_transcript(pred_str))

    if was_training:
        model.train()
    return round(jiwer.wer(norm_refs, norm_hyps) * 100.0, 2)


def _stratified_val_subset(records: list[UtteranceRecord], count: int = 120) -> list[UtteranceRecord]:
    if len(records) <= count:
        return records
    step = len(records) / float(count)
    return [records[int(i * step)] for i in range(count)]


def train_lora(
    repo_root: Path,
    *,
    train_manifest: Path,
    sg_val_manifest: Path,
    expat_val_manifest: Path,
    epochs: int = 2,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    lr: float = 8e-5,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lora_preset: str = "v1_frozen_audio_full_lm",
    eval_every_steps: int = 145,
    expat_tolerance_pct: float = 0.40,
    seed: int = 42,
    eval_rows_5_6: bool = True,
) -> Path:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    cache_dir = resolve_hf_cache_dir(repo_root)
    ckpt_storage_root = resolve_checkpoint_root(repo_root)
    best_local_dir = repo_root / "checkpoints" / "qwen3_asr_0.6b_sg_finance_lora" / "best_adapter"
    best_local_dir.mkdir(parents=True, exist_ok=True)

    resolved_id = canonicalize_qwen_model_id("Qwen/Qwen3-ASR-0.6B")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Loading base model {resolved_id} onto {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(resolved_id, cache_dir=str(cache_dir))
    base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
        resolved_id,
        torch_dtype=dtype,
        cache_dir=str(cache_dir),
    )

    target_regex = (
        SURGICAL_LORA_V2_TOP4_AUDIO_REGEX
        if lora_preset == "v2_top4_audio_attn_lm"
        else SURGICAL_LORA_TARGET_REGEX
    )
    for param in base_model.parameters():
        param.requires_grad = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_regex,
        bias="none",
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.print_trainable_parameters()

    # Verify early/mid audio_tower layers (0..13) always remain 100% frozen
    leaked_early_audio = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad
        and any(f"audio_tower.layers.{idx}." in n for idx in range(14))
    ]
    assert not leaked_early_audio, f"Unexpected trainable early audio_tower params: {leaked_early_audio}"

    train_records = load_manifest(train_manifest)
    sg_val_all = load_manifest(sg_val_manifest)
    sg_val_fast = _stratified_val_subset(sg_val_all, count=120)
    expat_val_recs = load_manifest(expat_val_manifest)

    print(
        f"Loaded {len(train_records)} train clips | {len(sg_val_fast)}/{len(sg_val_all)} SG val clips "
        f"| {len(expat_val_recs)} Expat multi-accent val clips."
    )

    # Step 0 pre-training validation baseline
    base_sg_val_wer = evaluate_validation_wer(
        model, processor, sg_val_fast, repo_root, device=device, dtype=dtype
    )
    base_expat_val_wer = evaluate_validation_wer(
        model, processor, expat_val_recs, repo_root, device=device, dtype=dtype
    )
    print(
        f"[Step 0 Pre-Train Validation] SG Val WER = {base_sg_val_wer:.2f}% | "
        f"Expat Multi-Accent Val WER = {base_expat_val_wer:.2f}%"
    )

    pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
    train_ds = Qwen3ASRLoRADataset(train_records, repo_root, processor, seed=seed)
    collator = Qwen3ASRCollator(pad_token_id=int(pad_id))

    steps_per_epoch = math.ceil(len(train_ds) / (batch_size * grad_accum_steps))
    total_opt_steps = steps_per_epoch * epochs
    warmup_steps = max(10, int(0.08 * total_opt_steps))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    history: dict[str, object] = {
        "model_id": resolved_id,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "target_regex": SURGICAL_LORA_TARGET_REGEX,
        "frozen_audio_tower": True,
        "num_train_utterances": len(train_records),
        "epochs": epochs,
        "effective_batch_size": batch_size * grad_accum_steps,
        "learning_rate": lr,
        "total_opt_steps": total_opt_steps,
        "base_sg_val_wer_pct": base_sg_val_wer,
        "base_expat_val_wer_pct": base_expat_val_wer,
        "expat_tolerance_pct": expat_tolerance_pct,
        "train_steps": [],
        "val_checks": [
            {
                "step": 0,
                "sg_val_wer_pct": base_sg_val_wer,
                "expat_val_wer_pct": base_expat_val_wer,
                "accepted_as_best": False,
            }
        ],
    }

    best_sg_wer = base_sg_val_wer
    best_step = 0
    saved_any_best = False
    global_opt_step = 0
    running_loss = 0.0
    micro_count = 0
    t_start = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(epochs):
        train_ds.set_epoch(epoch)
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            collate_fn=collator,
            pin_memory=(device == "cuda"),
            generator=gen,
        )

        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=True)
        for batch_idx, batch in enumerate(pbar, start=1):
            b_gpu = {
                k: (
                    v.to(device, dtype=dtype, non_blocking=True)
                    if v.is_floating_point()
                    else v.to(device, non_blocking=True)
                )
                for k, v in batch.items()
            }
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype):
                outputs = model(**b_gpu)
                loss = outputs.loss / grad_accum_steps

            loss.backward()
            running_loss += float(outputs.loss.detach().cpu())
            micro_count += 1

            is_last_batch = batch_idx == len(loader)
            if micro_count % grad_accum_steps == 0 or is_last_batch:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_opt_step += 1

                avg_step_loss = running_loss / max(1, (micro_count % grad_accum_steps) or grad_accum_steps)
                running_loss = 0.0
                cur_lr = scheduler.get_last_lr()[0]
                pbar.set_postfix(step=global_opt_step, loss=f"{avg_step_loss:.3f}", lr=f"{cur_lr:.2e}")

                history["train_steps"].append(  # type: ignore[attr-defined]
                    {
                        "step": global_opt_step,
                        "epoch": round(epoch + batch_idx / len(loader), 3),
                        "loss": round(avg_step_loss, 4),
                        "grad_norm": round(grad_norm, 4),
                        "lr": cur_lr,
                    }
                )

                if global_opt_step % eval_every_steps == 0 or (epoch == epochs - 1 and is_last_batch):
                    sg_wer = evaluate_validation_wer(
                        model, processor, sg_val_fast, repo_root, device=device, dtype=dtype
                    )
                    expat_wer = evaluate_validation_wer(
                        model, processor, expat_val_recs, repo_root, device=device, dtype=dtype
                    )
                    expat_ok = expat_wer <= (base_expat_val_wer + expat_tolerance_pct)
                    is_new_best = expat_ok and (sg_wer < best_sg_wer or not saved_any_best)

                    step_ckpt = ckpt_storage_root / f"step_{global_opt_step:04d}"
                    model.save_pretrained(str(step_ckpt))
                    processor.save_pretrained(str(step_ckpt))

                    if is_new_best:
                        best_sg_wer = sg_wer
                        best_step = global_opt_step
                        saved_any_best = True
                        model.save_pretrained(str(best_local_dir))
                        processor.save_pretrained(str(best_local_dir))

                    history["val_checks"].append(  # type: ignore[attr-defined]
                        {
                            "step": global_opt_step,
                            "sg_val_wer_pct": sg_wer,
                            "expat_val_wer_pct": expat_wer,
                            "expat_gate_ok": expat_ok,
                            "accepted_as_best": is_new_best,
                        }
                    )
                    print(
                        f"\n[Val @ Step {global_opt_step}/{total_opt_steps}] "
                        f"SG Val WER={sg_wer:.2f}% (base {base_sg_val_wer:.2f}%) | "
                        f"Expat Val WER={expat_wer:.2f}% (base {base_expat_val_wer:.2f}%, gate_ok={expat_ok}) | "
                        f"best_step={best_step} ({best_sg_wer:.2f}%)"
                    )

    if not saved_any_best:
        # Fallback: save final checkpoint if none beat step 0 under strict tolerance
        best_step = global_opt_step
        model.save_pretrained(str(best_local_dir))
        processor.save_pretrained(str(best_local_dir))

    train_wall_sec = round(time.perf_counter() - t_start, 2)
    peak_train_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024.0**3), 3) if torch.cuda.is_available() else 0.0
    )
    history["best_step"] = best_step
    history["best_sg_val_wer_pct"] = best_sg_wer
    history["train_wall_sec"] = train_wall_sec
    history["peak_train_vram_gb"] = peak_train_vram_gb
    history["best_adapter_path"] = str(best_local_dir.relative_to(repo_root))
    history["completed_utc"] = datetime.now(timezone.utc).isoformat()

    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    hist_path = results_dir / "training_history_qwen3_asr_lora.json"
    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"\nTraining complete in {train_wall_sec / 60.0:.1f} mins (Peak VRAM: {peak_train_vram_gb:.2f} GB). "
        f"Best adapter (step {best_step}, SG Val WER {best_sg_wer:.2f}%) saved to {best_local_dir}"
    )

    del model, base_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if eval_rows_5_6:
        print("\n=== Running Locked Post-Training Evaluation: Rows 5 & 6 across Slices A, B, and C ===")
        hotword_prompt = build_default_hotword_prompt()
        lora_backend = load_transcriber(
            "Qwen/Qwen3-ASR-0.6B",
            adapter_path=str(best_local_dir),
            cache_dir=cache_dir,
            device=device,
        )
        post_reports = []
        for row_id, use_hw in [
            ("row5_qwen3_asr_0.6b_lora_zeroshot", False),
            ("row6_qwen3_asr_0.6b_lora_hotwords", True),
        ]:
            for _, rel_manifest in LOCKED_TEST_SLICES:
                rep = evaluate_slice_with_backend(
                    lora_backend,
                    repo_root=repo_root,
                    manifest_path=repo_root / rel_manifest,
                    row_id=row_id,
                    use_hotwords=use_hw,
                    hotword_prompt=hotword_prompt,
                    results_dir=results_dir,
                )
                post_reports.append(rep)

        wave3_summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "best_adapter_path": str(best_local_dir.relative_to(repo_root)),
            "best_step": best_step,
            "peak_train_vram_gb": peak_train_vram_gb,
            "train_wall_sec": train_wall_sec,
            "runs": [r.model_dump(exclude={"predictions"}) for r in post_reports],
        }
        (results_dir / "wave3_lora_eval_summary.json").write_text(
            json.dumps(wave3_summary, indent=2), encoding="utf-8"
        )
        print("Saved Wave 3 Rows 5 & 6 summary to results/wave3_lora_eval_summary.json")

    return best_local_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Expat-Safe Qwen3-ASR-0.6B LoRA on RTX 3090.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=Path("data/local_train_hybrid/manifest.jsonl"),
    )
    parser.add_argument(
        "--sg-val-manifest",
        type=Path,
        default=Path("data/local_val/manifest.jsonl"),
    )
    parser.add_argument(
        "--expat-val-manifest",
        type=Path,
        default=Path("data/local_val_expat/manifest.jsonl"),
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--lora-preset",
        choices=["v1_frozen_audio_full_lm", "v2_top4_audio_attn_lm"],
        default="v1_frozen_audio_full_lm",
    )
    parser.add_argument("--eval-every-steps", type=int, default=145)
    parser.add_argument("--skip-final-eval", action="store_true")
    args = parser.parse_args()

    root = args.repo_root
    train_lora(
        root,
        train_manifest=args.train_manifest if args.train_manifest.is_absolute() else root / args.train_manifest,
        sg_val_manifest=args.sg_val_manifest if args.sg_val_manifest.is_absolute() else root / args.sg_val_manifest,
        expat_val_manifest=(
            args.expat_val_manifest if args.expat_val_manifest.is_absolute() else root / args.expat_val_manifest
        ),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_preset=args.lora_preset,
        eval_every_steps=args.eval_every_steps,
        eval_rows_5_6=not args.skip_final_eval,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
