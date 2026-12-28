"""Unified deterministic ASR evaluation harness (`eval_asr.py`).

Evaluates `openai/whisper-large-v3-turbo` and `Qwen/Qwen3-ASR-0.6B-hf` (with
optional PEFT LoRA adapters and optional financial hotword context biasing) on
any locked `UtteranceRecord` JSONL manifest. Logs overall WER, CER, 25-term
Singapore Financial Entity Recall, Entity-WER, RTFx throughput, p50/p95
utterance latency, and peak RTX 3090 VRAM to timestamped JSON files in `results/`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Protocol

import jiwer
import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir
from data_pipeline.verify_no_leakage import load_manifest
from evals.entity_metrics import (
    build_default_hotword_prompt,
    score_utterance_entities,
)
from evals.normalizer import normalize_transcript
from evals.schemas import (
    PerUtteranceEvalResult,
    SliceBenchmarkReport,
    UtteranceRecord,
)


def canonicalize_qwen_model_id(model_id: str) -> str:
    """Map `Qwen/Qwen3-ASR-0.6B` to the native HF `transformers` checkpoint."""
    if model_id.strip() == "Qwen/Qwen3-ASR-0.6B":
        return "Qwen/Qwen3-ASR-0.6B-hf"
    return model_id.strip()


class TranscriberBackend(Protocol):
    """Uniform single-utterance inference protocol across ASR model families."""

    model_id: str
    adapter_path: str | None

    def transcribe(
        self,
        audio_path: Path,
        audio_array: np.ndarray,
        *,
        hotword_prompt: str | None = None,
    ) -> str: ...


class WhisperTranscriber:
    """`openai/whisper-large-v3-turbo` runner with optional `prompt_ids` biasing & PEFT LoRA."""

    def __init__(
        self,
        model_id: str = "openai/whisper-large-v3-turbo",
        *,
        adapter_path: str | None = None,
        cache_dir: Path | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoProcessor, WhisperForConditionalGeneration

        self.model_id = model_id
        self.adapter_path = adapter_path
        self.device = device
        self.dtype = dtype if device.startswith("cuda") else torch.float32

        cache_str = str(cache_dir) if cache_dir else None
        self.processor = AutoProcessor.from_pretrained(model_id, cache_dir=cache_str)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            cache_dir=cache_str,
        )
        if adapter_path:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, adapter_path).merge_and_unload()
        self.model = base_model.to(self.device).eval()
        self._sot_id = self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        self._prompt_cache: dict[str, torch.Tensor] = {}

    def _get_prompt_ids(self, prompt: str) -> torch.Tensor:
        if prompt not in self._prompt_cache:
            pids = self.processor.get_prompt_ids(prompt, return_tensors="pt").to(self.device)
            self._prompt_cache[prompt] = pids
        return self._prompt_cache[prompt]

    def transcribe(
        self,
        audio_path: Path,
        audio_array: np.ndarray,
        *,
        hotword_prompt: str | None = None,
    ) -> str:
        del audio_path  # Whisper operates directly on the decoded 16 kHz float32 waveform
        inputs = self.processor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self.device, dtype=self.dtype)

        gen_kwargs: dict[str, object] = {
            "language": "en",
            "task": "transcribe",
            "max_new_tokens": 256,
        }
        if hotword_prompt:
            gen_kwargs["prompt_ids"] = self._get_prompt_ids(hotword_prompt)

        with torch.inference_mode():
            out_ids = self.model.generate(input_features, **gen_kwargs)

        seq = out_ids[0].tolist()
        if isinstance(self._sot_id, int) and self._sot_id in seq:
            sot_pos = seq.index(self._sot_id)
            seq = seq[sot_pos:]
        return self.processor.tokenizer.decode(seq, skip_special_tokens=True).strip()


class Qwen3ASRTranscriber:
    """`Qwen/Qwen3-ASR-0.6B-hf` runner supporting free-form hotword context & PEFT LoRA."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-ASR-0.6B-hf",
        *,
        adapter_path: str | None = None,
        cache_dir: Path | None = None,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

        resolved_id = canonicalize_qwen_model_id(model_id)
        self.model_id = model_id
        self.resolved_id = resolved_id
        self.adapter_path = adapter_path
        self.device = device
        self.dtype = dtype if device.startswith("cuda") else torch.float32

        cache_str = str(cache_dir) if cache_dir else None
        self.processor = AutoProcessor.from_pretrained(resolved_id, cache_dir=cache_str)
        base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
            resolved_id,
            torch_dtype=self.dtype,
            cache_dir=cache_str,
        )
        if adapter_path:
            from peft import PeftModel

            base_model = PeftModel.from_pretrained(base_model, adapter_path).merge_and_unload()
        self.model = base_model.to(self.device).eval()

    def transcribe(
        self,
        audio_path: Path,
        audio_array: np.ndarray,
        *,
        hotword_prompt: str | None = None,
    ) -> str:
        del audio_array
        req_kwargs: dict[str, object] = {
            "audio": str(audio_path),
            "language": "en",
        }
        if hotword_prompt:
            req_kwargs["prompt"] = hotword_prompt

        inputs = self.processor.apply_transcription_request(**req_kwargs)
        inputs = inputs.to(self.device, dtype=self.dtype)

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=256)

        generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        try:
            decoded = self.processor.decode(generated_ids[0], return_format="transcription_only")
            if isinstance(decoded, list):
                return str(decoded[0]).strip()
            return str(decoded).strip()
        except TypeError:
            text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            # Strip Qwen3-ASR language header prefix if present (e.g. "language English<asr_text>...")
            if "<asr_text>" in text:
                text = text.split("<asr_text>", 1)[1]
            return text.strip()


def load_transcriber(
    model_id: str,
    *,
    adapter_path: str | None = None,
    cache_dir: Path | None = None,
    device: str = "cuda",
) -> TranscriberBackend:
    lower = model_id.lower()
    if "whisper" in lower:
        return WhisperTranscriber(
            model_id=model_id,
            adapter_path=adapter_path,
            cache_dir=cache_dir,
            device=device,
        )
    if "qwen3-asr" in lower or "qwen" in lower:
        return Qwen3ASRTranscriber(
            model_id=model_id,
            adapter_path=adapter_path,
            cache_dir=cache_dir,
            device=device,
        )
    raise ValueError(f"Unsupported ASR model family: {model_id}")


def compute_slice_metrics_from_pairs(
    records: list[UtteranceRecord],
    raw_predictions: list[str],
    latencies_ms: list[float],
    *,
    row_id: str,
    model_id: str,
    adapter_path: str | None,
    use_hotwords: bool,
    hotword_prompt: str | None,
    manifest_path: str,
    total_wall_sec: float,
    peak_vram_gb: float,
    hardware_name: str,
) -> SliceBenchmarkReport:
    """Pure deterministic metric aggregator testable offline without GPU."""
    assert len(records) == len(raw_predictions) == len(latencies_ms)

    norm_refs: list[str] = []
    norm_hyps: list[str] = []
    per_utt: list[PerUtteranceEvalResult] = []

    total_entity_mentions = 0
    matched_entity_mentions = 0
    total_ref_entity_tokens = 0
    total_entity_token_errors = 0
    total_spurious_insertions = 0

    for rec, raw_pred, lat_ms in zip(records, raw_predictions, latencies_ms, strict=True):
        norm_ref = normalize_transcript(rec.raw_text)
        norm_hyp = normalize_transcript(raw_pred)
        norm_refs.append(norm_ref)
        norm_hyps.append(norm_hyp)

        utt_wer = (
            round(jiwer.wer(norm_ref, norm_hyp) * 100.0, 2)
            if norm_ref
            else (0.0 if not norm_hyp else 100.0)
        )
        ent_score = score_utterance_entities(norm_ref, norm_hyp)
        total_entity_mentions += len(ent_score.ref_entities)
        matched_entity_mentions += len(ent_score.matched_entities)
        total_ref_entity_tokens += ent_score.ref_entity_tokens
        total_entity_token_errors += ent_score.entity_token_errors
        total_spurious_insertions += ent_score.spurious_entity_insertions

        per_utt.append(
            PerUtteranceEvalResult(
                utt_id=rec.utt_id,
                audio_path=rec.audio_path,
                duration_sec=rec.duration_sec,
                latency_ms=round(lat_ms, 2),
                raw_reference=rec.raw_text,
                raw_prediction=raw_pred,
                normalized_reference=norm_ref,
                normalized_prediction=norm_hyp,
                utt_wer_pct=utt_wer,
                ref_entities=ent_score.ref_entities,
                matched_entities=ent_score.matched_entities,
                missed_entities=ent_score.missed_entities,
            )
        )

    overall_wer_pct = round(jiwer.wer(norm_refs, norm_hyps) * 100.0, 2)
    overall_cer_pct = round(jiwer.cer(norm_refs, norm_hyps) * 100.0, 2)

    if total_entity_mentions > 0:
        entity_recall_pct = round(100.0 * matched_entity_mentions / total_entity_mentions, 2)
    else:
        entity_recall_pct = 100.0

    if total_ref_entity_tokens > 0:
        entity_wer_pct = round(100.0 * total_entity_token_errors / total_ref_entity_tokens, 2)
    else:
        entity_wer_pct = 0.0

    total_audio_sec = round(sum(r.duration_sec for r in records), 3)
    safe_wall_sec = max(total_wall_sec, 1e-6)
    rtfx = round(total_audio_sec / safe_wall_sec, 2)
    p50_ms = round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0
    p95_ms = round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0

    now = datetime.now(timezone.utc)
    slice_name = records[0].slice_name if records else Path(manifest_path).parent.name
    run_id = f"{row_id}__{slice_name}__{now.strftime('%Y%m%dT%H%M%SZ')}"

    return SliceBenchmarkReport(
        run_id=run_id,
        timestamp_utc=now.isoformat(),
        row_id=row_id,
        model_id=model_id,
        adapter_path=adapter_path,
        use_hotwords=use_hotwords,
        hotword_prompt=hotword_prompt if use_hotwords else None,
        slice_name=slice_name,
        manifest_path=manifest_path,
        num_utterances=len(records),
        total_audio_duration_sec=total_audio_sec,
        total_inference_wall_sec=round(total_wall_sec, 3),
        overall_wer_pct=overall_wer_pct,
        overall_cer_pct=overall_cer_pct,
        target_entity_recall_pct=entity_recall_pct,
        entity_wer_pct=entity_wer_pct,
        total_entity_mentions=total_entity_mentions,
        matched_entity_mentions=matched_entity_mentions,
        spurious_entity_insertions=total_spurious_insertions,
        rtfx=rtfx,
        p50_utterance_latency_ms=p50_ms,
        p95_utterance_latency_ms=p95_ms,
        peak_vram_gb=round(peak_vram_gb, 3),
        hardware_name=hardware_name,
        predictions=per_utt,
    )


def evaluate_slice_with_backend(
    backend: TranscriberBackend,
    *,
    repo_root: Path,
    manifest_path: Path,
    row_id: str,
    use_hotwords: bool = False,
    hotword_prompt: str | None = None,
    results_dir: Path | None = None,
    limit: int | None = None,
) -> SliceBenchmarkReport:
    """Run warm-up, timed single-utterance evaluation, and write timestamped JSON."""
    records = load_manifest(manifest_path)
    if limit is not None:
        records = records[:limit]
    if not records:
        raise ValueError(f"No records loaded from {manifest_path}")

    active_prompt = (hotword_prompt or build_default_hotword_prompt()) if use_hotwords else None

    # Pre-warm CUDA kernels on up to 2 utterances so JIT overhead never distorts p95 or RTFx
    for warm_rec in records[: min(2, len(records))]:
        w_path = repo_root / warm_rec.audio_path
        w_wav, _ = sf.read(str(w_path), dtype="float32")
        if w_wav.ndim > 1:
            w_wav = w_wav.mean(axis=1)
        _ = backend.transcribe(w_path, w_wav, hotword_prompt=active_prompt)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        hardware_name = torch.cuda.get_device_name(0)
    else:
        hardware_name = "CPU"

    raw_predictions: list[str] = []
    latencies_ms: list[float] = []

    wall_t0 = time.perf_counter()
    desc = f"{row_id} | {records[0].slice_name}"
    for rec in tqdm(records, desc=desc, leave=True):
        abs_audio = repo_root / rec.audio_path
        wav, sr = sf.read(str(abs_audio), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            raise ValueError(f"Expected 16000 Hz audio at {abs_audio}, got {sr} Hz")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = backend.transcribe(abs_audio, wav, hotword_prompt=active_prompt)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        raw_predictions.append(pred)
        latencies_ms.append(dt_ms)

    total_wall_sec = time.perf_counter() - wall_t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024.0**3) if torch.cuda.is_available() else 0.0
    )

    rel_manifest = (
        str(manifest_path.relative_to(repo_root))
        if manifest_path.is_relative_to(repo_root)
        else str(manifest_path)
    )
    report = compute_slice_metrics_from_pairs(
        records,
        raw_predictions,
        latencies_ms,
        row_id=row_id,
        model_id=backend.model_id,
        adapter_path=backend.adapter_path,
        use_hotwords=use_hotwords,
        hotword_prompt=active_prompt,
        manifest_path=rel_manifest,
        total_wall_sec=total_wall_sec,
        peak_vram_gb=peak_vram_gb,
        hardware_name=hardware_name,
    )

    out_root = results_dir or (repo_root / "results")
    out_root.mkdir(parents=True, exist_ok=True)
    ts_file = out_root / f"{report.run_id}.json"
    latest_dir = out_root / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    latest_file = latest_dir / f"{row_id}__{report.slice_name}.json"

    payload = report.model_dump_json(indent=2)
    ts_file.write_text(payload, encoding="utf-8")
    latest_file.write_text(payload, encoding="utf-8")

    print(
        f"[{row_id} | {report.slice_name}] WER={report.overall_wer_pct:.2f}% | "
        f"CER={report.overall_cer_pct:.2f}% | EntityRecall={report.target_entity_recall_pct:.2f}% "
        f"({report.matched_entity_mentions}/{report.total_entity_mentions}) | "
        f"EntityWER={report.entity_wer_pct:.2f}% | RTFx={report.rtfx:.1f}x | "
        f"p95={report.p95_utterance_latency_ms:.1f}ms | PeakVRAM={report.peak_vram_gb:.2f}GB -> {ts_file.name}"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Unified Singapore Financial ASR Evaluation CLI.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-id", type=str, required=True)
    parser.add_argument("--row-id", type=str, required=True)
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--use-hotwords", action="store_true")
    parser.add_argument("--hotword-prompt", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cache_dir = resolve_hf_cache_dir(args.repo_root)
    backend = load_transcriber(
        args.model_id,
        adapter_path=args.adapter_path,
        cache_dir=cache_dir,
        device=args.device,
    )
    manifest_path = (
        args.manifest if args.manifest.is_absolute() else (args.repo_root / args.manifest)
    )
    evaluate_slice_with_backend(
        backend,
        repo_root=args.repo_root,
        manifest_path=manifest_path,
        row_id=args.row_id,
        use_hotwords=args.use_hotwords,
        hotword_prompt=args.hotword_prompt,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
