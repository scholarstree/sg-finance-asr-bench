"""Generate plain-English training curves and benchmark bar charts from `results/` JSON logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hub.push_to_hf import _load_summary_index


def plot_training_curves(history_path: Path, out_png: Path) -> None:
    data = json.loads(history_path.read_text(encoding="utf-8"))
    steps = [pt["step"] for pt in data["train_steps"]]
    losses = [pt["loss"] for pt in data["train_steps"]]

    val_steps = [v["step"] for v in data["val_checks"]]
    sg_val_wers = [v["sg_val_wer_pct"] for v in data["val_checks"]]
    expat_val_wers = [v["expat_val_wer_pct"] for v in data["val_checks"]]
    best_step = data.get("best_step", val_steps[-1])

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
    fig.patch.set_facecolor("white")

    ax1.plot(steps, losses, color="#94a3b8", alpha=0.40, linewidth=1.0, label="Batch Training Error")
    if len(losses) >= 12:
        kernel = np.ones(12) / 12.0
        smooth = np.convolve(losses, kernel, mode="valid")
        ax1.plot(
            steps[11:],
            smooth,
            color="#0f172a",
            linewidth=2.2,
            label="Smoothed Trend",
        )
    ax1.set_title("Training Progress Over 580 Steps (~35 Mins)", fontweight="bold", pad=10)
    ax1.set_xlabel("Training Step")
    ax1.set_ylabel("Training Loss (Lower = Better)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.plot(
        val_steps,
        sg_val_wers,
        marker="o",
        linewidth=2.3,
        color="#0284c7",
        label="Singapore Banking Speech Error (%)",
    )
    ax2.plot(
        val_steps,
        expat_val_wers,
        marker="s",
        linewidth=2.1,
        color="#16a34a",
        label="Expat / International English Error (%)",
    )
    tol_ceiling = data["base_expat_val_wer_pct"] + data["expat_tolerance_pct"]
    ax2.axhline(
        tol_ceiling,
        color="#16a34a",
        linestyle=":",
        alpha=0.65,
        label=f"Expat Safety Limit ({tol_ceiling:.2f}%)",
    )
    ax2.axvline(
        best_step,
        color="#dc2626",
        linestyle="--",
        alpha=0.7,
        label=f"Chosen Model (Step {best_step})",
    )
    ax2.set_title("Both Singapore & Expat Speech Improve Together", fontweight="bold", pad=10)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Word Error Rate (%) — Lower is Better")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.8)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved training curves to {out_png}")


def plot_ablation_bars(latest_dir: Path, out_png: Path) -> None:
    summary_idx = _load_summary_index(latest_dir.parent)
    row_specs = [
        ("row1_whisper_v3_turbo_zeroshot", "Whisper-Turbo\n(Out-of-box)", "#64748b"),
        ("row2_whisper_v3_turbo_hotwords", "Whisper-Turbo\n(+Word List)", "#475569"),
        ("ext1_whisper_v3_turbo_singlish_zeroshot", "Public Singlish\n(Out-of-box)", "#d97706"),
        ("ext2_whisper_v3_turbo_singlish_hotwords", "Public Singlish\n(+Word List)", "#b45309"),
        ("row3_qwen3_asr_0.6b_zeroshot", "Qwen3-ASR\n(Out-of-box)", "#38bdf8"),
        ("row4_qwen3_asr_0.6b_hotwords", "Qwen3-ASR\n(+Word List)", "#0284c7"),
        ("row5_qwen3_asr_0.6b_lora_zeroshot", "Ours (Trained)\n(No Word List)", "#4f46e5"),
        ("row6_qwen3_asr_0.6b_lora_hotwords", "Ours (Trained)\n(+Word List)", "#16a34a"),
    ]

    active_rows = []
    slice_a_wer, slice_b_recall, slice_c_wer, colors = [], [], [], []

    for row_id, label, color in row_specs:
        def _fetch(sl: str) -> dict[str, object] | None:
            if (row_id, sl) in summary_idx:
                return summary_idx[(row_id, sl)]
            p = latest_dir / f"{row_id}__{sl}.json"
            return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

        da = _fetch("test_slice_a_sg_banking")
        db = _fetch("test_slice_b_sg_entities")
        dc = _fetch("test_slice_c_control")
        if not (da and db and dc):
            continue
        active_rows.append(label)
        slice_a_wer.append(float(da["overall_wer_pct"]))  # type: ignore[arg-type]
        slice_b_recall.append(float(db["target_entity_recall_pct"]))  # type: ignore[arg-type]
        slice_c_wer.append(float(dc["overall_wer_pct"]))  # type: ignore[arg-type]
        colors.append(color)

    if not active_rows:
        raise FileNotFoundError("No benchmark summaries found in results/")

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=180)
    fig.patch.set_facecolor("white")
    x = np.arange(len(active_rows))

    panels = [
        (axes[0], slice_a_wer, "SG Banking Calls: Word Error (%) ↓", "Word Error (%) — Lower is Better", True),
        (axes[1], slice_b_recall, "SG Financial Terms Caught (%) ↑", "Terms Caught (%) — Higher is Better", False),
        (axes[2], slice_c_wer, "Expat English Check: Word Error (%) ↓", "Word Error (%) — Lower is Better", True),
    ]

    for ax, vals, title, ylabel, lower_better in panels:
        bars = ax.bar(x, vals, color=colors, width=0.64, edgecolor="none")
        ax.set_title(title, fontweight="bold", pad=12)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(active_rows, rotation=32, ha="right", fontsize=8.3)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ymax = max(vals) * 1.16 if lower_better else 106.0
        ax.set_ylim(0, ymax)
        for bar, v in zip(bars, vals, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + ymax * 0.015,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
            )

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved ablation bar chart to {out_png}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render plain-English training & benchmark charts.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    args = parser.parse_args()

    root = args.repo_root
    hist = root / "results" / "training_history_qwen3_asr_lora.json"
    if hist.exists():
        plot_training_curves(hist, root / "assets" / "training_and_dual_val_curves.png")
    plot_ablation_bars(root / "results" / "latest", root / "assets" / "ablation_benchmark_bars.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
