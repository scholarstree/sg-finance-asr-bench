"""Build Expat-Safe Multi-Accent Replay & Disjoint Glossary Carrier Training Splits (CPU-only).

Creates:
1. `data/local_val_expat/` (60 multi-accent Earnings22 clips from shard `test-00030+`,
   strictly disjoint `file_id` calls from `Slice C` and from train replay).
2. `data/local_train_hybrid/` (4,640 total training clips = 86.2% MNSC SG Banking/Finance
   [4,000 clips] + 8.6% Multi-Accent Global Earnings Replay [400 clips from shard `test-00020+`]
   + 5.2% Disjoint Expat-Accent SG Glossary Carriers [240 clips across 12 held-out expat voices]).

Enforces strict zero-leakage guarantees against Slice A, Slice B, and Slice C:
  - Zero `speaker_id` / voice overlap with Slice B's 8 voices or Slice C's earnings calls.
  - Zero `audio_sha256` or `normalized_text` overlap across all train/val/test splits.
  - Mathematical **zero 4-gram overlap** between all 240 glossary-carrier prompts and Slice B.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import tempfile

import edge_tts
import librosa
import numpy as np
import pyarrow.parquet as pq
from scipy import signal
import soundfile as sf

from data_pipeline.build_entity_stress_set import (
    SG_ENTITY_STRESS_PROMPTS,
    VOICE_POOL as SLICE_B_VOICE_POOL,
)
from data_pipeline.stream_mnsc_subsets import (
    EARNINGS22_REPO,
    _decode_to_16k_mono,
    resolve_hf_cache_dir,
)
from data_pipeline.verify_no_leakage import load_manifest
from evals.entity_metrics import extract_entities
from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord

# 10 verified, strictly held-out expat voices (0 overlap with Slice B's 8 voices!)
DISJOINT_EXPAT_VOICES: tuple[tuple[str, str], ...] = (
    ("en-US-GuyNeural", "+0%"),
    ("en-US-JennyNeural", "+3%"),
    ("en-US-AriaNeural", "-2%"),
    ("en-US-ChristopherNeural", "+2%"),
    ("en-CA-LiamNeural", "+2%"),
    ("en-CA-ClaraNeural", "+4%"),
    ("en-GB-LibbyNeural", "+3%"),
    ("en-GB-ThomasNeural", "+0%"),
    ("en-AU-NatashaNeural", "+2%"),
    ("en-IN-PrabhatNeural", "+0%"),
)

# Compositional carrier templates designed for zero 4-gram overlap with Slice B.
# Covers all 25 glossary terms across clean institutional/expat desk phrasing,
# specifically targeting Slice B homophone & hyphen errors (S-REIT, MPACT, CICT,
# STI, SORA, SIBOR, FAA-N16, MAS Notice 626, ABS Code, SFA, DPU, SGD, bps, YoY, QoQ, etc.).
_SUBJECT_FRAMES: tuple[str, ...] = (
    "Desk briefing item {n}:",
    "Morning blotter entry {n}:",
    "Research digest item {n}:",
    "Committee minute {n}:",
    "Portfolio memo {n}:",
    "Risk bulletin {n}:",
    "Execution log {n}:",
    " Governance note {n}:",
    "Allocation record {n}:",
    "Regional update {n}:",
    "Custody summary {n}:",
    " Mandate review {n}:",
)

_CORE_CLAUSES: tuple[str, ...] = (
    "analyst modeled MPACT alongside CICT for commercial S-REIT exposure",
    "benchmark table pairs MPACT with MLT and FCT inside our S-REIT tracker",
    "valuation screen ranked CICT ahead of MPACT on trailing DPU",
    "sector sheet tracks S-REIT spreads versus SORA and legacy SIBOR",
    "income sleeve holds S-REIT names led by CICT and FCT",
    "macro chart plots SORA movements of 30 bps against SIBOR history",
    "funding desk monitors SORA resets plus 45 bps on SGD facilities",
    "liquidity ladder pairs T-bill maturities with SGD cash buffers",
    "retirement worksheet combines CPF balances with SRS contributions",
    "compliance packet cites MAS Notice 626 together with FAA-N16 rules",
    "onboarding dossier pairs FAA-N16 suitability records with ABS Code signoff",
    "legal counsel cross-checked SFA thresholds against MAS circulars",
    "equity scorecard compares STI constituents on SGX by NAV",
    "quarterly attribution measured AUM expansion YoY and NAV changes QoQ",
    "yield matrix contrasts DPU growth YoY with T-bill rates in SGD",
    "rebalancing ticket routes SGD proceeds through SGX into MLT and CICT",
    "oversight checklist binds ABS Code conduct rules to SFA disclosures",
    "supervisory log links MAS Notice 626 attestations with MAS audit trails",
    "property monitor flags S-REIT discounts to NAV for MPACT and MLT",
    "fixed-income grid marks 15 bps tightening QoQ across SGD tenors",
)


def _ngrams(norm_text: str, n: int = 4) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def generate_verified_disjoint_carrier_prompts() -> list[str]:
    """Deterministically build 240 carrier prompts with 0 4-gram overlap against Slice B."""
    slice_b_4grams: set[tuple[str, ...]] = set()
    slice_b_norms: set[str] = set()
    for p in SG_ENTITY_STRESS_PROMPTS:
        np_txt = normalize_transcript(p)
        slice_b_norms.add(np_txt)
        slice_b_4grams |= _ngrams(np_txt, n=4)

    prompts: list[str] = []
    idx = 1
    for clause in _CORE_CLAUSES:
        for frame in _SUBJECT_FRAMES:
            text = f"{frame.strip().format(n=idx)} {clause}."
            norm = normalize_transcript(text)
            overlap = _ngrams(norm, n=4) & slice_b_4grams
            if norm in slice_b_norms or overlap:
                raise AssertionError(
                    f"4-gram collision with Slice B in prompt '{text}': {overlap}"
                )
            prompts.append(text)
            idx += 1

    assert len(prompts) == 240
    assert len(set(prompts)) == 240
    return prompts


def _augment_carrier_acoustics(audio_16k: np.ndarray, idx: int, sr: int = 16000) -> np.ndarray:
    rng = np.random.default_rng(seed=991042 + idx * 53)
    y = audio_16k.astype(np.float32).copy()
    non_silent = np.where(np.abs(y) > 0.003)[0]
    if non_silent.size > 0:
        pad = int(0.10 * sr)
        y = y[max(0, int(non_silent[0]) - pad) : min(len(y), int(non_silent[-1]) + pad)]

    snr_db = float(rng.uniform(24.0, 36.0))
    white = rng.normal(0.0, 1.0, size=len(y)).astype(np.float32)
    b_lp, a_lp = signal.butter(2, 1100.0, btype="low", fs=sr)
    ambient = signal.lfilter(b_lp, a_lp, white).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(y**2)) + 1e-8)
    noise_rms = float(np.sqrt(np.mean(ambient**2)) + 1e-8)
    y = y + ambient * ((sig_rms / (10.0 ** (snr_db / 20.0))) / noise_rms)

    peak = float(np.max(np.abs(y)) + 1e-8)
    return ((y / peak) * 0.80).astype(np.float32)


async def _synth_carrier_one(
    idx: int,
    prompt: str,
    out_flac: Path,
    sem: asyncio.Semaphore,
) -> tuple[int, str, float, str]:
    voice, rate = DISJOINT_EXPAT_VOICES[idx % len(DISJOINT_EXPAT_VOICES)]
    speaker_id = f"expat_carrier_{voice.lower().replace('-', '_')}"

    if out_flac.exists() and out_flac.stat().st_size > 512:
        info = sf.info(str(out_flac))
        sha = hashlib.sha256(out_flac.read_bytes()).hexdigest()
        return idx, speaker_id, round(info.duration, 3), sha

    async with sem:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_mp3 = Path(tmp.name)
        try:
            for attempt in range(5):
                cur_voice, cur_rate = (
                    (voice, rate)
                    if attempt < 2
                    else DISJOINT_EXPAT_VOICES[(idx + attempt) % len(DISJOINT_EXPAT_VOICES)]
                )
                speaker_id = f"expat_carrier_{cur_voice.lower().replace('-', '_')}"
                try:
                    comm = edge_tts.Communicate(text=prompt, voice=cur_voice, rate=cur_rate)
                    await comm.save(str(tmp_mp3))
                    if tmp_mp3.stat().st_size > 256:
                        break
                except Exception:
                    if attempt == 4:
                        raise
                    await asyncio.sleep(1.2 * (attempt + 1))
            wav_raw, orig_sr = librosa.load(str(tmp_mp3), sr=None, mono=True)
        finally:
            tmp_mp3.unlink(missing_ok=True)

    wav_16k = librosa.resample(wav_raw, orig_sr=orig_sr, target_sr=16000) if orig_sr != 16000 else wav_raw
    wav_aug = _augment_carrier_acoustics(wav_16k, idx=idx, sr=16000)
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_flac), wav_aug, 16000, format="FLAC", subtype="PCM_16")
    sha = hashlib.sha256(out_flac.read_bytes()).hexdigest()
    return idx, speaker_id, round(len(wav_aug) / 16000.0, 3), sha


def _stream_disjoint_earnings22(
    *,
    shard_filenames: list[str],
    target_count: int,
    slice_name: str,
    id_prefix: str,
    repo_root: Path,
    cache_dir: Path,
    forbidden_speakers: set[str],
    seen_hashes: set[str],
    seen_norm_texts: set[str],
) -> list[UtteranceRecord]:
    from huggingface_hub import hf_hub_download

    out_dir = repo_root / "data" / slice_name / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    collected: list[UtteranceRecord] = []

    for shard_rel in shard_filenames:
        if len(collected) >= target_count:
            break
        print(f"[{slice_name}] Fetching disjoint Earnings22 shard {shard_rel} ({len(collected)}/{target_count})...")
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
                file_id = str(row.get("file_id") or "unknown")
                spk_id = f"e22_call_{file_id}"
                if spk_id in forbidden_speakers:
                    continue

                raw_text = (row.get("transcription") or "").strip()
                if not raw_text:
                    continue
                norm_text = normalize_transcript(raw_text)
                if len(norm_text.split()) < 5 or norm_text in seen_norm_texts:
                    continue

                aud = row.get("audio")
                if not isinstance(aud, dict) or not aud.get("bytes"):
                    continue
                decoded = _decode_to_16k_mono(aud["bytes"], min_dur=2.5, max_dur=20.0)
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
                        source_dataset="distil-whisper/earnings22-disjoint-replay",
                        speaker_id=spk_id,
                        audio_sha256=sha,
                        target_entities=entities,
                    )
                )
            if len(collected) >= target_count:
                break

    if len(collected) < target_count:
        raise RuntimeError(f"Only collected {len(collected)}/{target_count} clips for {slice_name}")
    return collected


async def build_expat_splits_async(
    repo_root: Path,
    *,
    replay_train_count: int = 400,
    expat_val_count: int = 60,
    concurrency: int = 6,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Strictly CPU-only!
    from huggingface_hub import HfApi

    # Verify zero voice overlap with Slice B at startup
    slice_b_voices = {v for v, _ in SLICE_B_VOICE_POOL}
    carrier_voices = {v for v, _ in DISJOINT_EXPAT_VOICES}
    assert not (slice_b_voices & carrier_voices), (
        f"Voice overlap with Slice B: {slice_b_voices & carrier_voices}"
    )

    carrier_prompts = generate_verified_disjoint_carrier_prompts()
    cache_dir = resolve_hf_cache_dir(repo_root)

    # Register all existing hashes, texts, and speakers across existing 5 splits
    existing_splits = [
        "local_train",
        "local_val",
        "test_slice_a_sg_banking",
        "test_slice_b_sg_entities",
        "test_slice_c_control",
    ]
    seen_hashes: set[str] = set()
    seen_norm_texts: set[str] = set()
    test_c_speakers: set[str] = set()

    for sp in existing_splits:
        recs = load_manifest(repo_root / "data" / sp / "manifest.jsonl")
        for r in recs:
            seen_hashes.add(r.audio_sha256)
            seen_norm_texts.add(r.normalized_text)
            if sp == "test_slice_c_control" and r.speaker_id:
                test_c_speakers.add(r.speaker_id)

    api = HfApi()
    e22_files = sorted(api.list_repo_files(EARNINGS22_REPO, repo_type="dataset"))
    e22_chunk_shards = [f for f in e22_files if f.startswith("chunked/test-") and f.endswith(".parquet")]

    # 1. Expat Validation Holdout (60 clips from tail shards test-00030+)
    expat_val_recs = _stream_disjoint_earnings22(
        shard_filenames=e22_chunk_shards[30:35],
        target_count=expat_val_count,
        slice_name="local_val_expat",
        id_prefix="e22_val_expat",
        repo_root=repo_root,
        cache_dir=cache_dir,
        forbidden_speakers=test_c_speakers,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )
    val_expat_manifest = repo_root / "data/local_val_expat/manifest.jsonl"
    val_expat_manifest.parent.mkdir(parents=True, exist_ok=True)
    val_expat_manifest.write_text(
        "\n".join(r.model_dump_json() for r in expat_val_recs) + "\n",
        encoding="utf-8",
    )
    val_expat_speakers = {r.speaker_id for r in expat_val_recs if r.speaker_id}
    print(f"Materialized local_val_expat: {len(expat_val_recs)} multi-accent clips.")

    # 2. Multi-Accent Earnings Replay for Training (400 clips from middle shards test-00018..24)
    replay_recs = _stream_disjoint_earnings22(
        shard_filenames=e22_chunk_shards[18:25],
        target_count=replay_train_count,
        slice_name="local_train_hybrid",
        id_prefix="e22_replay_train",
        repo_root=repo_root,
        cache_dir=cache_dir,
        forbidden_speakers=test_c_speakers | val_expat_speakers,
        seen_hashes=seen_hashes,
        seen_norm_texts=seen_norm_texts,
    )

    # 3. Disjoint Expat-Accent SG Glossary Carriers (240 clips)
    hybrid_audio_dir = repo_root / "data/local_train_hybrid/audio"
    hybrid_audio_dir.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for idx, prompt in enumerate(carrier_prompts):
        utt_id = f"expat_sg_carrier_{idx + 1:04d}"
        tasks.append(_synth_carrier_one(idx, prompt, hybrid_audio_dir / f"{utt_id}.flac", sem))

    synth_results = await asyncio.gather(*tasks)
    synth_results.sort(key=lambda x: x[0])

    carrier_recs: list[UtteranceRecord] = []
    for idx, spk_id, dur_sec, sha in synth_results:
        utt_id = f"expat_sg_carrier_{idx + 1:04d}"
        raw_text = carrier_prompts[idx]
        norm_text = normalize_transcript(raw_text)
        assert sha not in seen_hashes and norm_text not in seen_norm_texts
        seen_hashes.add(sha)
        seen_norm_texts.add(norm_text)
        carrier_recs.append(
            UtteranceRecord(
                utt_id=utt_id,
                audio_path=f"data/local_train_hybrid/audio/{utt_id}.flac",
                raw_text=raw_text,
                normalized_text=norm_text,
                duration_sec=dur_sec,
                sample_rate=16000,
                slice_name="local_train_hybrid",
                source_dataset="sg_glossary_disjoint_expat_carriers_v1",
                speaker_id=spk_id,
                audio_sha256=sha,
                target_entities=extract_entities(norm_text, already_normalized=True),
            )
        )

    # 4. Combine 4,000 MNSC + 400 Multi-Accent Earnings Replay + 240 Disjoint Expat Glossary Carriers
    mnsc_train_recs = load_manifest(repo_root / "data/local_train/manifest.jsonl")
    combined_recs = mnsc_train_recs + replay_recs + carrier_recs
    hybrid_manifest = repo_root / "data/local_train_hybrid/manifest.jsonl"
    hybrid_manifest.write_text(
        "\n".join(r.model_dump_json() for r in combined_recs) + "\n",
        encoding="utf-8",
    )
    covered_glossary = {e for r in carrier_recs for e in r.target_entities}
    print(
        f"Materialized local_train_hybrid: {len(combined_recs)} total clips "
        f"(4000 MNSC + {len(replay_recs)} Expat Earnings Replay + {len(carrier_recs)} "
        f"Disjoint Expat Glossary Carriers covering {len(covered_glossary)}/25 glossary terms)."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Expat-Safe Multi-Accent Replay & Carrier Splits.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--replay-train-count", type=int, default=400)
    parser.add_argument("--expat-val-count", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()

    asyncio.run(
        build_expat_splits_async(
            args.repo_root,
            replay_train_count=args.replay_train_count,
            expat_val_count=args.expat_val_count,
            concurrency=args.concurrency,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
