"""Automated zero-leakage auditor across train, validation, and locked test slices.

Verifies:
1. Every manifest record points to an existing 16 kHz audio file matching its SHA-256 hash.
2. Zero audio SHA-256 overlap across train, val, and any test slice.
3. Zero normalized transcript overlap between (train U val) and (test_a U test_b U test_c).
4. Zero speaker ID overlap (when speaker metadata is present) between train/val and test.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import soundfile as sf

from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord

DEFAULT_MANIFESTS: dict[str, str] = {
    "local_train": "data/local_train/manifest.jsonl",
    "local_val": "data/local_val/manifest.jsonl",
    "test_slice_a_sg_banking": "data/test_slice_a_sg_banking/manifest.jsonl",
    "test_slice_b_sg_entities": "data/test_slice_b_sg_entities/manifest.jsonl",
    "test_slice_c_control": "data/test_slice_c_control/manifest.jsonl",
}

OPTIONAL_MANIFESTS: dict[str, str] = {
    "local_train_hybrid": "data/local_train_hybrid/manifest.jsonl",
    "local_val_expat": "data/local_val_expat/manifest.jsonl",
}


def _extract_4grams(norm_text: str) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < 4:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 4]) for i in range(len(toks) - 3)}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: Path) -> list[UtteranceRecord]:
    records: list[UtteranceRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(UtteranceRecord.model_validate_json(stripped))
            except Exception as exc:
                raise ValueError(f"Invalid record at {path}:{line_num}: {exc}") from exc
    return records


def audit_splits(
    repo_root: Path,
    manifest_map: dict[str, Path],
    *,
    verify_audio_files: bool = True,
) -> dict[str, object]:
    """Run deterministic leakage and integrity checks across dataset manifests."""
    loaded: dict[str, list[UtteranceRecord]] = {}
    violations: list[str] = []
    split_stats: dict[str, dict[str, object]] = {}

    for split_name, manifest_path in manifest_map.items():
        if not manifest_path.exists():
            violations.append(f"Missing manifest for {split_name}: {manifest_path}")
            continue
        recs = load_manifest(manifest_path)
        if not recs:
            violations.append(f"Empty manifest for {split_name}: {manifest_path}")
            continue
        loaded[split_name] = recs

        total_dur = 0.0
        for rec in recs:
            total_dur += rec.duration_sec
            recomputed_norm = normalize_transcript(rec.raw_text)
            if recomputed_norm != rec.normalized_text:
                violations.append(
                    f"Normalized text drift in {split_name}/{rec.utt_id}: "
                    f"manifest='{rec.normalized_text}' vs normalizer='{recomputed_norm}'"
                )
            if not rec.normalized_text:
                violations.append(f"Empty normalized_text in {split_name}/{rec.utt_id}")

            if verify_audio_files:
                audio_file = repo_root / rec.audio_path
                if not audio_file.exists():
                    violations.append(f"Missing audio file for {rec.utt_id}: {audio_file}")
                    continue
                actual_sha = compute_file_sha256(audio_file)
                if actual_sha != rec.audio_sha256:
                    violations.append(
                        f"SHA-256 mismatch for {rec.utt_id}: expected {rec.audio_sha256}, got {actual_sha}"
                    )
                info = sf.info(str(audio_file))
                if info.samplerate != 16000:
                    violations.append(
                        f"Sample rate != 16000 Hz for {rec.utt_id}: got {info.samplerate}"
                    )

        split_stats[split_name] = {
            "num_utterances": len(recs),
            "total_hours": round(total_dur / 3600.0, 3),
            "total_duration_sec": round(total_dur, 2),
            "unique_speakers": len({r.speaker_id for r in recs if r.speaker_id}),
        }

    train_split_names = {"local_train", "local_train_hybrid", "local_val", "local_val_expat"}
    train_splits = [k for k in loaded if k in train_split_names]
    test_splits = [k for k in loaded if k not in train_split_names]

    # Pairwise train vs val checks
    if "local_train" in loaded and "local_val" in loaded:
        train_hashes = {r.audio_sha256 for r in loaded["local_train"]}
        val_hashes = {r.audio_sha256 for r in loaded["local_val"]}
        overlap_tv_hash = train_hashes & val_hashes
        if overlap_tv_hash:
            violations.append(
                f"Train vs Val audio SHA-256 overlap: {len(overlap_tv_hash)} clips"
            )

        train_texts = {r.normalized_text for r in loaded["local_train"]}
        val_texts = {r.normalized_text for r in loaded["local_val"]}
        overlap_tv_text = train_texts & val_texts
        if overlap_tv_text:
            violations.append(
                f"Train vs Val normalized transcript overlap: {len(overlap_tv_text)} texts"
            )

        train_spks = {r.speaker_id for r in loaded["local_train"] if r.speaker_id}
        val_spks = {r.speaker_id for r in loaded["local_val"] if r.speaker_id}
        overlap_tv_spk = train_spks & val_spks
        if overlap_tv_spk:
            violations.append(
                f"Train vs Val speaker overlap: {len(overlap_tv_spk)} speakers"
            )

    # Train/Val union vs every Test slice
    train_val_records = [r for k in train_splits for r in loaded[k]]
    tv_hashes = {r.audio_sha256 for r in train_val_records}
    tv_texts = {r.normalized_text for r in train_val_records}
    tv_speakers = {r.speaker_id for r in train_val_records if r.speaker_id}

    overlap_summary: dict[str, dict[str, int]] = {}
    for t_split in test_splits:
        t_recs = loaded[t_split]
        h_ov = tv_hashes & {r.audio_sha256 for r in t_recs}
        txt_ov = tv_texts & {r.normalized_text for r in t_recs}
        spk_ov = tv_speakers & {r.speaker_id for r in t_recs if r.speaker_id}
        overlap_summary[t_split] = {
            "audio_sha256_overlap": len(h_ov),
            "normalized_text_overlap": len(txt_ov),
            "speaker_id_overlap": len(spk_ov),
        }
        if h_ov:
            violations.append(f"{t_split}: {len(h_ov)} audio SHA-256 overlaps with train/val")
        if txt_ov:
            sample = sorted(txt_ov)[:3]
            violations.append(
                f"{t_split}: {len(txt_ov)} normalized transcript overlaps with train/val (e.g. {sample})"
            )
        if spk_ov:
            violations.append(f"{t_split}: {len(spk_ov)} speaker_id overlaps with train/val")

    # Extra strict 4-gram check: synthetic glossary carriers vs Slice B
    if "test_slice_b_sg_entities" in loaded:
        slice_b_4grams: set[tuple[str, ...]] = set()
        for r in loaded["test_slice_b_sg_entities"]:
            slice_b_4grams |= _extract_4grams(r.normalized_text)
        carrier_4gram_hits = 0
        for r in train_val_records:
            if "carrier" in r.source_dataset:
                if _extract_4grams(r.normalized_text) & slice_b_4grams:
                    carrier_4gram_hits += 1
        if "test_slice_b_sg_entities" in overlap_summary:
            overlap_summary["test_slice_b_sg_entities"]["carrier_4gram_overlap"] = carrier_4gram_hits
        if carrier_4gram_hits > 0:
            violations.append(
                f"test_slice_b_sg_entities: {carrier_4gram_hits} glossary carrier clips share a 4-gram with Slice B"
            )

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "passed": len(violations) == 0,
        "split_stats": split_stats,
        "train_val_vs_test_overlaps": overlap_summary,
        "violations": violations,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify zero train/test audio or text leakage.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--output-json", type=Path, default=Path("results/leakage_audit.json"))
    parser.add_argument("--skip-audio-io", action="store_true")
    args = parser.parse_args()

    manifest_map = {
        name: args.repo_root / rel_path for name, rel_path in DEFAULT_MANIFESTS.items()
    }
    for opt_name, opt_rel in OPTIONAL_MANIFESTS.items():
        opt_path = args.repo_root / opt_rel
        if opt_path.exists():
            manifest_map[opt_name] = opt_path
    report = audit_splits(
        args.repo_root,
        manifest_map,
        verify_audio_files=not args.skip_audio_io,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["passed"]:
        print("LEAKAGE AUDIT FAILED!", file=sys.stderr)
        return 1
    print("LEAKAGE AUDIT PASSED: 0 audio, transcript, or speaker overlaps.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
