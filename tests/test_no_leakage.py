"""Unit tests verifying zero-leakage auditor detects audio, text, and speaker collisions."""

from __future__ import annotations

from pathlib import Path

from data_pipeline.verify_no_leakage import audit_splits
from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord


def _write_manifest(path: Path, records: list[UtteranceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")


def _make_record(
    utt_id: str,
    raw_text: str,
    slice_name: str,
    sha: str,
    speaker_id: str | None = None,
) -> UtteranceRecord:
    return UtteranceRecord(
        utt_id=utt_id,
        audio_path=f"data/{slice_name}/audio/{utt_id}.flac",
        raw_text=raw_text,
        normalized_text=normalize_transcript(raw_text),
        duration_sec=3.5,
        sample_rate=16000,
        slice_name=slice_name,
        source_dataset="unit_test",
        speaker_id=speaker_id,
        audio_sha256=sha,
        target_entities=[],
    )


def test_leakage_audit_passes_clean_splits(tmp_path: Path) -> None:
    train_m = tmp_path / "train.jsonl"
    val_m = tmp_path / "val.jsonl"
    test_m = tmp_path / "test_a.jsonl"

    _write_manifest(
        train_m,
        [_make_record("tr_1", "Open savings account lah", "local_train", "sha_tr1", "spk_1")],
    )
    _write_manifest(
        val_m,
        [_make_record("va_1", "Check credit card waiver", "local_val", "sha_va1", "spk_2")],
    )
    _write_manifest(
        test_m,
        [_make_record("te_1", "SORA rose 25 bps today", "test_slice_a_sg_banking", "sha_te1", "spk_3")],
    )

    report = audit_splits(
        tmp_path,
        {"local_train": train_m, "local_val": val_m, "test_slice_a_sg_banking": test_m},
        verify_audio_files=False,
    )
    assert report["passed"] is True
    assert report["violations"] == []


def test_leakage_audit_catches_normalized_text_and_speaker_collisions(tmp_path: Path) -> None:
    train_m = tmp_path / "train.jsonl"
    test_m = tmp_path / "test_b.jsonl"

    # Surface text differs ("25 basis points" vs "25 bps"), but normalized transcript collides!
    _write_manifest(
        train_m,
        [_make_record("tr_1", "SORA rose twenty-five basis points", "local_train", "sha_1", "spk_dup")],
    )
    _write_manifest(
        test_m,
        [_make_record("te_1", "[uh] SORA rose 25 bps!", "test_slice_b_sg_entities", "sha_2", "spk_dup")],
    )

    report = audit_splits(
        tmp_path,
        {"local_train": train_m, "test_slice_b_sg_entities": test_m},
        verify_audio_files=False,
    )
    assert report["passed"] is False
    overlaps = report["train_val_vs_test_overlaps"]["test_slice_b_sg_entities"]  # type: ignore[index]
    assert overlaps["normalized_text_overlap"] == 1
    assert overlaps["speaker_id_overlap"] == 1
