"""Render verified `hub/MODEL_CARD.md` from `results/` JSON logs and optionally push to HF Hub.

Enforces Hard Rule 4 (No Fake Metrics): every metric cell is read directly from
`results/latest/*.json` and `results/training_history_qwen3_asr_lora.json`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch

from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir


ROW_DISPLAY_ORDER: tuple[tuple[str, str, str], ...] = (
    ("row1_whisper_v3_turbo_zeroshot", "Row 1: `openai/whisper-large-v3-turbo` (Zero-Shot)", "0.8B (MIT)"),
    ("row2_whisper_v3_turbo_hotwords", "Row 2: `openai/whisper-large-v3-turbo` + Hotwords", "0.8B (MIT)"),
    ("ext1_whisper_v3_turbo_singlish_zeroshot", "Ext-1: `mjwong/whisper-large-v3-turbo-singlish` (Zero-Shot)", "0.8B (MIT)"),
    ("ext2_whisper_v3_turbo_singlish_hotwords", "Ext-2: `mjwong/whisper-large-v3-turbo-singlish` + Hotwords", "0.8B (MIT)"),
    ("row3_qwen3_asr_0.6b_zeroshot", "Row 3: `Qwen/Qwen3-ASR-0.6B` (Zero-Shot)", "0.6B (Apache-2.0)"),
    ("row4_qwen3_asr_0.6B_hotwords_placeholder", "", ""),  # unused placeholder guard
)

LOCKED_ROWS: tuple[tuple[str, str, str], ...] = (
    ("row1_whisper_v3_turbo_zeroshot", "⚪ `openai/whisper-large-v3-turbo` (Out-of-the-box)", "0.8B · MIT"),
    ("row2_whisper_v3_turbo_hotwords", "⚪ `openai/whisper-large-v3-turbo` + Word List", "0.8B · MIT"),
    ("ext1_whisper_v3_turbo_singlish_zeroshot", "🟠 `mjwong/whisper-large-v3-turbo-singlish` (Public Singlish)", "0.8B · MIT"),
    ("ext2_whisper_v3_turbo_singlish_hotwords", "🟠 `mjwong/whisper-large-v3-turbo-singlish` + Word List", "0.8B · MIT"),
    ("row3_qwen3_asr_0.6b_zeroshot", "🔵 `Qwen/Qwen3-ASR-0.6B` (Out-of-the-box)", "0.6B · Apache-2.0"),
    ("row4_qwen3_asr_0.6b_hotwords", "🔵 `Qwen/Qwen3-ASR-0.6B` + Word List", "0.6B · Apache-2.0"),
    ("row5_qwen3_asr_0.6b_lora_zeroshot", "🟣 **`Qwen3-ASR-0.6B-SG-Finance-LoRA` (Ours, No Word List)**", "0.6B · Apache-2.0"),
    ("row6_qwen3_asr_0.6b_lora_hotwords", "🟢 **`Qwen3-ASR-0.6B-SG-Finance-LoRA` + Word List (Ours, Full)**", "0.6B · Apache-2.0"),
)


def _load_summary_index(results_dir: Path) -> dict[tuple[str, str], dict[str, object]]:
    """Load verified run metrics from tracked summary JSONs (or results/latest fallback)."""
    index: dict[tuple[str, str], dict[str, object]] = {}
    for summary_name in [
        "wave2_pre_finetune_gate_summary.json",
        "external_singlish_baseline_summary.json",
        "wave3_lora_eval_summary.json",
    ]:
        sp = results_dir / summary_name
        if sp.exists():
            data = json.loads(sp.read_text(encoding="utf-8"))
            for run in data.get("runs", []):
                index[(run["row_id"], run["slice_name"])] = run
    return index


def build_verified_ablation_table(latest_dir: Path) -> str:
    results_dir = latest_dir.parent
    summary_idx = _load_summary_index(results_dir)
    header = [
        "| Model & Setup | Size & License | SG Banking Calls Error Rate (%) ↓ | SG Finance Notes Error Rate (%) ↓ | SG Financial Terms Caught (%) ↑ | Expat English Error Rate (%) ↓ | Speed (x real-time) ↑ | GPU Memory (GB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rows_md: list[str] = []
    for row_id, label, params_lic in LOCKED_ROWS:
        def _get(sl: str) -> dict[str, object]:
            if (row_id, sl) in summary_idx:
                return summary_idx[(row_id, sl)]
            p = latest_dir / f"{row_id}__{sl}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing verified metrics for {row_id} / {sl}")
            return json.loads(p.read_text(encoding="utf-8"))

        ra = _get("test_slice_a_sg_banking")
        rb = _get("test_slice_b_sg_entities")
        rc = _get("test_slice_c_control")
        mean_rtfx = round((float(ra["rtfx"]) + float(rb["rtfx"]) + float(rc["rtfx"])) / 3.0, 1)  # type: ignore[arg-type]
        max_vram = max(float(ra["peak_vram_gb"]), float(rb["peak_vram_gb"]), float(rc["peak_vram_gb"]))  # type: ignore[arg-type]
        speed_str = f"{mean_rtfx:.1f}x*" if row_id.startswith(("row5", "row6")) and mean_rtfx < 15.0 else f"{mean_rtfx:.1f}x"
        rows_md.append(
            f"| {label} | {params_lic} | {ra['overall_wer_pct']:.2f}% | {rb['overall_wer_pct']:.2f}% | "
            f"{rb['target_entity_recall_pct']:.2f}% (`{rb['matched_entity_mentions']}/{rb['total_entity_mentions']}`) | "
            f"{rc['overall_wer_pct']:.2f}% | {speed_str} | {max_vram:.2f} |"
        )
    return "\n".join(header + rows_md)


def render_model_card(repo_root: Path, hf_repo_id: str) -> Path:
    template_path = repo_root / "hub" / "MODEL_CARD_TEMPLATE.md"
    hist_path = repo_root / "results" / "training_history_qwen3_asr_lora.json"
    if not hist_path.exists():
        raise FileNotFoundError(f"Training history not found at {hist_path}")

    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    table_md = build_verified_ablation_table(repo_root / "results" / "latest")

    rendered = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{ABLATION_TABLE_MARKDOWN}}": table_md,
        "{{LORA_R}}": str(hist["lora_r"]),
        "{{LORA_ALPHA}}": str(hist["lora_alpha"]),
        "{{NUM_TRAIN_CLIPS}}": f"{hist['num_train_utterances']:,}",
        "{{TRAIN_MINUTES}}": f"{hist['train_wall_sec'] / 60.0:.1f}",
        "{{PEAK_TRAIN_VRAM_GB}}": f"{hist['peak_train_vram_gb']:.2f}",
        "{{BEST_STEP}}": str(hist["best_step"]),
        "{{HF_REPO_ID}}": hf_repo_id,
    }
    for key, val in replacements.items():
        rendered = rendered.replace(key, val)

    out_card = repo_root / "hub" / "MODEL_CARD.md"
    out_card.write_text(rendered, encoding="utf-8")
    print(f"Rendered verified Model Card to {out_card}")
    return out_card


def push_artifacts_to_hub(
    repo_root: Path,
    *,
    hf_repo_id: str,
    adapter_dir: Path,
    push_merged: bool = False,
    private: bool = False,
) -> None:
    from huggingface_hub import HfApi, get_token
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

    card_path = render_model_card(repo_root, hf_repo_id=hf_repo_id)
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise RuntimeError(
            "No Hugging Face token found. Rendered hub/MODEL_CARD.md locally; "
            "run `hf auth login` or export HF_TOKEN=<your_write_token> to push weights."
        )

    samples_src = repo_root / "assets" / "samples"
    if samples_src.exists():
        ad_samples = adapter_dir / "samples"
        ad_samples.mkdir(parents=True, exist_ok=True)
        for mp3 in samples_src.glob("*.mp3"):
            shutil.copyfile(mp3, ad_samples / mp3.name)
    assets_src = repo_root / "assets"
    if assets_src.exists():
        ad_figs = adapter_dir / "figures"
        ad_figs.mkdir(parents=True, exist_ok=True)
        for png in assets_src.glob("*.png"):
            shutil.copyfile(png, ad_figs / png.name)
    shutil.copyfile(card_path, adapter_dir / "README.md")

    api = HfApi(token=token)
    api.create_repo(repo_id=hf_repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(adapter_dir),
        repo_id=hf_repo_id,
        repo_type="model",
        commit_message="Upload Qwen3-ASR-0.6B-SG-Finance-LoRA adapter, audio samples & Model Card",
    )
    print(f"Pushed PEFT LoRA adapter & Model Card to https://huggingface.co/{hf_repo_id}")

    if push_merged:
        merged_repo_id = f"{hf_repo_id}-merged"
        cache_dir = resolve_hf_cache_dir(repo_root)
        merge_dir = cache_dir.parent / "merged_exports" / "qwen3_asr_0.6b_sg_finance_merged"
        merge_dir.mkdir(parents=True, exist_ok=True)

        if not (merge_dir / "model.safetensors").exists():
            proc = AutoProcessor.from_pretrained("Qwen/Qwen3-ASR-0.6B-hf", cache_dir=str(cache_dir))
            base = Qwen3ASRForConditionalGeneration.from_pretrained(
                "Qwen/Qwen3-ASR-0.6B-hf",
                torch_dtype=torch.bfloat16,
                cache_dir=str(cache_dir),
            )
            peft_model = PeftModel.from_pretrained(base, str(adapter_dir))
            merged = peft_model.merge_and_unload()
            merged.save_pretrained(str(merge_dir), safe_serialization=True)
            proc.save_pretrained(str(merge_dir))

        merged_card_text = (
            card_path.read_text(encoding="utf-8")
            .replace("library_name: peft", "library_name: transformers", 1)
            .replace(f"https://huggingface.co/{hf_repo_id}/resolve/main/samples/", f"https://huggingface.co/{merged_repo_id}/resolve/main/samples/")
            .replace(f"https://huggingface.co/{hf_repo_id}/resolve/main/figures/", f"https://huggingface.co/{merged_repo_id}/resolve/main/figures/")
        )
        merged_card_path = merge_dir / "README.md"
        merged_card_path.write_text(merged_card_text, encoding="utf-8")

        if samples_src.exists():
            m_samples = merge_dir / "samples"
            m_samples.mkdir(parents=True, exist_ok=True)
            for mp3 in samples_src.glob("*.mp3"):
                shutil.copyfile(mp3, m_samples / mp3.name)
        if assets_src.exists():
            m_figs = merge_dir / "figures"
            m_figs.mkdir(parents=True, exist_ok=True)
            for png in assets_src.glob("*.png"):
                shutil.copyfile(png, m_figs / png.name)

        api.create_repo(repo_id=merged_repo_id, repo_type="model", private=private, exist_ok=True)
        api.upload_folder(
            folder_path=str(merge_dir),
            repo_id=merged_repo_id,
            repo_type="model",
            commit_message="Upload merged 16-bit safetensors weights & Model Card",
        )
        print(f"Pushed merged 16-bit model to https://huggingface.co/{merged_repo_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Model Card and push LoRA to Hugging Face Hub.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--repo-id",
        type=str,
        default="mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA",
    )
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("checkpoints/qwen3_asr_0.6b_sg_finance_lora/best_adapter"),
    )
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--push-merged", action="store_true")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    if args.render_only:
        render_model_card(args.repo_root, hf_repo_id=args.repo_id)
        return 0

    adapter_dir = (
        args.adapter_dir if args.adapter_dir.is_absolute() else args.repo_root / args.adapter_dir
    )
    push_artifacts_to_hub(
        args.repo_root,
        hf_repo_id=args.repo_id,
        adapter_dir=adapter_dir,
        push_merged=args.push_merged,
        private=args.private,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
