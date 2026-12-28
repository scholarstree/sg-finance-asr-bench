"""Unit tests for the deterministic metric aggregator in `evals/eval_asr.py`."""

from __future__ import annotations

from evals.eval_asr import compute_slice_metrics_from_pairs
from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord


def test_compute_slice_metrics_from_pairs_end_to_end() -> None:
    records = [
        UtteranceRecord(
            utt_id="u1",
            audio_path="data/test_slice_b_sg_entities/audio/u1.flac",
            raw_text="[lah] CICT DPU up 25 basis points!",
            normalized_text=normalize_transcript("[lah] CICT DPU up 25 basis points!"),
            duration_sec=5.0,
            sample_rate=16000,
            slice_name="test_slice_b_sg_entities",
            source_dataset="unit_test",
            audio_sha256="sha1",
            target_entities=["cict", "dpu", "bps"],
        ),
        UtteranceRecord(
            utt_id="u2",
            audio_path="data/test_slice_b_sg_entities/audio/u2.flac",
            raw_text="Review MAS Notice 626 and FAA-N16.",
            normalized_text=normalize_transcript("Review MAS Notice 626 and FAA-N16."),
            duration_sec=5.0,
            sample_rate=16000,
            slice_name="test_slice_b_sg_entities",
            source_dataset="unit_test",
            audio_sha256="sha2",
            target_entities=["mas notice 626", "faa-n16"],
        ),
    ]
    # u1 is exact after normalization ("25 bps" == "25 basis points"); u2 misses "FAA-N16" ("fan 16")
    preds = [
        "lah C.I.C.T. DPU up 25 bps",
        "review MAS Notice six two six and fan 16",
    ]
    report = compute_slice_metrics_from_pairs(
        records,
        preds,
        [100.0, 200.0],
        row_id="row_test",
        model_id="Qwen/Qwen3-ASR-0.6B",
        adapter_path=None,
        use_hotwords=False,
        hotword_prompt=None,
        manifest_path="data/test_slice_b_sg_entities/manifest.jsonl",
        total_wall_sec=0.5,
        peak_vram_gb=1.85,
        hardware_name="NVIDIA GeForce RTX 3090",
    )
    assert report.num_utterances == 2
    assert report.total_entity_mentions == 5
    assert report.matched_entity_mentions == 4  # cict, dpu, bps, mas notice 626 matched; faa-n16 missed
    assert report.target_entity_recall_pct == 80.0
    assert report.rtfx == 20.0
    assert report.overall_wer_pct > 0.0
