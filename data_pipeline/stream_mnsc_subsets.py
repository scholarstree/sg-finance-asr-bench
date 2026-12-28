"""Bounded Parquet streaming for MERaLiON IMDA NSC (Parts 5 & 6) and Earnings22 Control.

Materializes 16 kHz mono FLAC audio and locked JSONL manifests while keeping
total local disk usage well under 10 GB (caching raw Parquet shards on
`/mnt/MyBook/sg-finance-asr-cache/hf` when mounted):
  - `data/test_slice_a_sg_banking/` : 400 utterances (200 ASR-PART5-Test + 200 ASR-PART6-Test)
  - `data/local_val/`               : 300 utterances (150 ASR-PART5-Train tail + 150 ASR-PART6-Train tail)
  - `data/local_train/`             : 4,000 utterances (2,000 ASR-PART5-Train head + 2,000 ASR-PART6-Train head)
  - `data/test_slice_c_control/`    : 100 utterances (`distil-whisper/earnings22` chunked test)

Enforces zero audio SHA-256 or normalized transcript overlap across all splits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
from pathlib import Path

import librosa
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

from evals.entity_metrics import extract_entities
from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord

MNSC_REPO = "MERaLiON/Multitask-National-Speech-Corpus-v1"
EARNINGS22_REPO = "distil-whisper/earnings22"


def resolve_hf_cache_dir(repo_root: Path) -> Path:
    env_cache = os.environ.get("SG_ASR_CACHE_DIR")
    if env_cache:
        cache_dir = Path(env_cache) / "hf"
    else:
        mybook = Path("/mnt/MyBook")
        if mybook.exists() and os.access(mybook, os.W_OK):
            cache_dir = mybook / "sg-finance-asr-cache" / "hf"
        else:
            cache_dir = repo_root / "hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    return cache_dir


def _decode_to_16k_mono(
    audio_bytes: bytes,
    *,
    min_dur: float = 1.5,
    max_dur: float = 30.0,
) -> tuple[np.ndarray, float] | None:
    try:
        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size == 0:
        return None
    dur = float(len(wav)) / float(sr)
    if dur < min_dur or dur > max_dur:
        return None
    # Reject completely silent / corrupted clips
    rms = float(np.sqrt(np.mean(wav**2)))
    if rms < 1e-4 or not np.isfinite(rms):
        return None
    if sr != 16000:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        dur = float(len(wav)) / 16000.0
    return wav.astype(np.float32), round(dur, 3)


def _stream_mnsc_shards(
    *,
    shard_filenames: list[str],
    target_count: int,
    slice_name: str,
    id_prefix: str,
    source_tag: str,
    repo_root: Path,
    cache_dir: Path,
    seen_hashes: set[str],
    seen_norm_texts: set[str],
    min_words: int = 3,
) -> list[UtteranceRecord]:
    from huggingface_hub import hf_hub_download

    out_dir = repo_root / "data" / slice_name / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[UtteranceRecord] = []

    for shard_rel in shard_filenames:
        if len(collected) >= target_count:
            break
        print(f"[{slice_name}] Fetching shard {shard_rel} ({len(collected)}/{target_count})...")
        local_parquet = hf_hub_download(
            repo_id=MNSC_REPO,
            filename=shard_rel,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        pf = pq.ParquetFile(local_parquet)
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if len(collected) >= target_count:
                    break
                raw_text = (row.get("answer") or "").strip()
                if not raw_text:
                    continue
                norm_text = normalize_transcript(raw_text)
                if len(norm_text.split()) < min_words:
                    continue
                if norm_text in seen_norm_texts:
                    continue

                ctx = row.get("context")
                if not isinstance(ctx, dict) or not ctx.get("bytes"):
                    continue
                decoded = _decode_to_16k_mono(ctx["bytes"], min_dur=1.5, max_dur=30.0)
                if decoded is None:
                    continue
                wav_16k, dur_sec = decoded

                idx = len(collected) + 1
                utt_id = f"{id_prefix}_{idx:04d}"
                rel_audio = f"data/{slice_name}/audio/{utt_id}.flac"
                abs_audio = repo_root / rel_audio
                sf.write(str(abs_audio), wav_16k, 16000, format="FLAC", subtype="PCM_16")
                sha = hashlib.sha256(abs_audio.read_bytes()).hexdigest()

                if sha in seen_hashes:
                    abs_audio.unlink(missing_ok=True)
                    continue

                seen_hashes.add(sha)
                seen_norm_texts.add(norm_text)
                entities = extract_entities(norm_text, already_normalized=True)

                collected.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        audio_path=rel_audio,
                        raw_text=raw_text,
                        normalized_text=norm_text,
                        duration_sec=dur_sec,
                        sample_rate=16000,
                        slice_name=slice_name,
                        source_dataset=source_tag,
                        speaker_id=None,
                        audio_sha256=sha,
                        target_entities=entities,
                    )
                )
            if len(collected) >= target_count:
                break

    if len(collected) < target_count:
        raise RuntimeError(
            f"Only collected {len(collected)}/{target_count} records for {slice_name} ({id_prefix})."
        )
    return collected


def _stream_earnings22_control(
    *,
    shard_filenames: list[str],
    target_count: int,
    repo_root: Path,
    cache_dir: Path,
    seen_hashes: set[str],
    seen_norm_texts: set[str],
) -> list[UtteranceRecord]:
    from huggingface_hub import hf_hub_download

    slice_name = "test_slice_c_control"
    out_dir = repo_root / "data" / slice_name / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[UtteranceRecord] = []

    for shard_rel in shard_filenames:
        if len(collected) >= target_count:
            break
        print(f"[{slice_name}] Fetching Earnings22 shard {shard_rel}...")
        local_parquet = hf_hub_download(
            repo_id=EARNINGS22_REPO,
            filename=shard_rel,
            repo_type="dataset",
            cache_dir=str(cache_dir),
        )
        pf = pq.ParquetFile(local_parquet)
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                if len(collected) >= target_count:
                    break
                raw_text = (row.get("transcription") or "").strip()
                if not raw_text:
                    continue
                norm_text = normalize_transcript(raw_text)
                if len(norm_text.split()) < 5:
                    continue
                if norm_text in seen_norm_texts:
                    continue

                aud = row.get("audio")
                if not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                decoded = _decode_to_16k_mono(aud["bytes"], min_dur=2.5, max_dur=20.0)
                if decoded is None:
                    continue
                wav_16k, dur_sec = decoded

                idx = len(collected) + 1
                utt_id = f"earnings22_ctrl_{idx:04d}"
                rel_audio = f"data/{slice_name}/audio/{utt_id}.flac"
                abs_audio = repo_root / rel_audio
                sf.write(str(abs_audio), wav_16k, 16000, format="FLAC", subtype="PCM_16")
                sha = hashlib.sha256(abs_audio.read_bytes()).hexdigest()
                if sha in seen_hashes:
                    abs_audio.unlink(missing_ok=True)
                    continue

                seen_hashes.add(sha)
                seen_norm_texts.add(norm_text)
                file_id = str(row.get("file_id") or "unknown")
                entities = extract_entities(norm_text, already_normalized=True)

                collected.append(
                    UtteranceRecord(
                        utt_id=utt_id,
                        audio_path=rel_audio,
                        raw_text=raw_text,
                        normalized_text=norm_text,
                        duration_sec=dur_sec,
                        sample_rate=16000,
                        slice_name=slice_name,
                        source_dataset="distil-whisper/earnings22-chunked",
                        speaker_id=f"e22_call_{file_id}",
                        audio_sha256=sha,
                        target_entities=entities,
                    )
                )
            if len(collected) >= target_count:
                break

    if len(collected) < target_count:
        raise RuntimeError(f"Only collected {len(collected)}/{target_count} Earnings22 clips.")
    return collected


def _write_manifest(path: Path, records: list[UtteranceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(r.model_dump_json() for r in records) + "\n", encoding="utf-8")
    hours = sum(r.duration_sec for r in records) / 3600.0
    print(f"Saved {path}: {len(records)} utterances ({hours:.2f} hours)")


def materialize_all_streamed_splits(
    repo_root: Path,
    *,
    train_per_part: int = 2000,
    val_per_part: int = 150,
    test_per_part: int = 200,
    control_count: int = 100,
) -> None:
    from huggingface_hub import HfApi

    cache_dir = resolve_hf_cache_dir(repo_root)
    api = HfApi()

    mnsc_files = sorted(api.list_repo_files(MNSC_REPO, repo_type="dataset"))
    p5_test_shards = [f for f in mnsc_files if f.startswith("ASR-PART5-Test/") and f.endswith(".parquet")]
    p6_test_shards = [f for f in mnsc_files if f.startswith("ASR-PART6-Test/") and f.endswith(".parquet")]
    p5_train_shards = [f for f in mnsc_files if f.startswith("ASR-PART5-Train/") and f.endswith(".parquet")]
    p6_train_shards = [f for f in mnsc_files if f.startswith("ASR-PART6-Train/") and f.endswith(".parquet")]

    e22_files = sorted(api.list_repo_files(EARNINGS22_REPO, repo_type="dataset"))
    e22_chunk_shards = [f for f in e22_files if f.startswith("chunked/test-") and f.endswith(".parquet")]

    # Global deduplication sets built test-first so train/val NEVER collide with test!
    seen_hashes: set[str] = set()
    seen_norm_texts: set[str] = set()

    # Pre-register Slice B texts/hashes if Slice B already exists
    slice_b_manifest = repo_root / "data" / "test_slice_b_sg_entities" / "manifest.jsonl"
    if slice_b_manifest.exists():
        for line in slice_b_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = UtteranceRecord.model_validate_json(line)
                seen_hashes.add(rec.audio_sha256)
                seen_norm_texts.add(rec.normalized_text)

    # 1. Locked Test Slice A: 200 ASR-PART5-Test + 200 ASR-PART6-Test = 400 clips
    test_p5 = _stream_mnsc_shards(
        shard_filenames=p5_test_shards,
        target_count=test_per_part,
        slice_name="test_slice_a_sg_banking",
        id_prefix="mnsc_p5_test",
        source_tag="MERaLiON/MNSC-ASR-PART5-Test",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    test_p6 = _stream_mnsc_shards(
        shard_filenames=p6_test_shards,
        target_count=test_per_part,
        slice_name="test_slice_a_sg_banking",
        id_prefix="mnsc_p6_test",
        source_tag="MERaLiON/MNSC-ASR-PART6-Test",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    _write_manifest(repo_root / "data/test_slice_a_sg_banking/manifest.jsonl", test_p5 + test_p6)

    # 2. Locked Test Slice C: 100 Earnings22 general financial English clips
    ctrl_c = _stream_earnings22_control(
        shard_filenames=e22_chunk_shards[:3],
        target_count=control_count,
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    _write_manifest(repo_root / "data/test_slice_c_control/manifest.jsonl", ctrl_c)

    # 3. Validation Set: 150 from tail shards of ASR-PART5-Train + 150 from tail shards of ASR-PART6-Train
    val_p5 = _stream_mnsc_shards(
        shard_filenames=list(reversed(p5_train_shards[-3:])),
        target_count=val_per_part,
        slice_name="local_val",
        id_prefix="mnsc_p5_val",
        source_tag="MERaLiON/MNSC-ASR-PART5-Train-ValHoldout",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    val_p6 = _stream_mnsc_shards(
        shard_filenames=list(reversed(p6_train_shards[-3:])),
        target_count=val_per_part,
        slice_name="local_val",
        id_prefix="mnsc_p6_val",
        source_tag="MERaLiON/MNSC-ASR-PART6-Train-ValHoldout",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    _write_manifest(repo_root / "data/local_val/manifest.jsonl", val_p5 + val_p6)

    # 4. Training Set: 2,000 from head shards of ASR-PART5-Train + 2,000 from head shards of ASR-PART6-Train
    train_p5 = _stream_mnsc_shards(
        shard_filenames=p5_train_shards[:-3],
        target_count=train_per_part,
        slice_name="local_train",
        id_prefix="mnsc_p5_train",
        source_tag="MERaLiON/MNSC-ASR-PART5-Train",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    train_p6 = _stream_mnsc_shards(
        shard_filenames=p6_train_shards[:-3],
        target_count=train_per_part,
        slice_name="local_train",
        id_prefix="mnsc_p6_train",
        source_tag="MERaLiON/MNSC-ASR-PART6-Train",
        repo_root=repo_root,
        cache_dir=cache_dir,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    _write_manifest(repo_root / "data/local_train/manifest.jsonl", train_p5 + train_p6)


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize bounded MNSC Part 5/6 & Earnings22 slices.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--train-per-part", type=int, default=2000)
    parser.add_argument("--val-per-part", type=int, default=150)
    parser.add_argument("--test-per-part", type=int, default=200)
    parser.add_argument("--control-count", type=int, default=100)
    args = parser.parse_args()

    materialize_all_streamed_splits(
        args.repo_root,
        train_per_part=args.train_per_part,
        val_per_part=args.val_per_part,
        test_per_part=args.test_per_part,
        control_count=args.control_count,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
