"""Evaluate external public Singlish ASR baseline (`mjwong/whisper-large-v3-turbo-singlish`).

Runs Zero-Shot (`ext1_mjwong_whisper_turbo_singlish_zeroshot`) and Hotword-Biased
(`ext2_mjwong_whisper_turbo_singlish_hotwords`) evaluations across Locked Test
Slices A, B, and C using the exact same `evals/eval_asr.py` harness.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path

import torch

from baselines.run_pre_finetune_gate import LOCKED_TEST_SLICES
from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir
from evals.entity_metrics import build_default_hotword_prompt
from evals.eval_asr import evaluate_slice_with_backend, load_transcriber
from evals.schemas import SliceBenchmarkReport

EXTERNAL_MODEL_ID = "mjwong/whisper-large-v3-turbo-singlish"


def run_external_singlish(
    repo_root: Path,
    *,
    model_id: str = EXTERNAL_MODEL_ID,
    limit: int | None = None,
) -> list[SliceBenchmarkReport]:
    cache_dir = resolve_hf_cache_dir(repo_root)
    results_dir = repo_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    hotword_prompt = build_default_hotword_prompt()

    print(f"\n=== Loading external Singlish model {model_id} onto GPU ===")
    backend = load_transcriber(model_id, cache_dir=cache_dir)

    configs = [
        ("ext1_whisper_v3_turbo_singlish_zeroshot", False),
        ("ext2_whisper_v3_turbo_singlish_hotwords", True),
    ]

    reports: list[SliceBenchmarkReport] = []
    for row_id, use_hw in configs:
        for _, rel_manifest in LOCKED_TEST_SLICES:
            rep = evaluate_slice_with_backend(
                backend,
                repo_root=repo_root,
                manifest_path=repo_root / rel_manifest,
                row_id=row_id,
                use_hotwords=use_hw,
                hotword_prompt=hotword_prompt,
                results_dir=results_dir,
                limit=limit,
            )
            reports.append(rep)

    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_summary = results_dir / "external_singlish_baseline_summary.json"
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "hotword_prompt": hotword_prompt,
        "runs": [r.model_dump(exclude={"predictions"}) for r in reports],
    }
    out_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved external Singlish summary to {out_summary}")
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark mjwong/whisper-large-v3-turbo-singlish across Slices A, B, and C."
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--model-id", type=str, default=EXTERNAL_MODEL_ID)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    run_external_singlish(args.repo_root, model_id=args.model_id, limit=args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
