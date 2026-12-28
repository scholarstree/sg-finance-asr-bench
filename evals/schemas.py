"""Locked Pydantic schemas for dataset manifests and ASR evaluation results."""

from __future__ import annotations

from pydantic import BaseModel, Field


class UtteranceRecord(BaseModel):
    """Canonical manifest record for a single 16 kHz audio utterance."""

    utt_id: str = Field(..., description="Unique deterministic utterance identifier")
    audio_path: str = Field(..., description="Relative path from repo root to 16 kHz audio file")
    raw_text: str = Field(..., description="Original ground-truth transcript prior to normalization")
    normalized_text: str = Field(..., description="Deterministic normalized reference transcript")
    duration_sec: float = Field(..., gt=0.0, description="Audio duration in seconds")
    sample_rate: int = Field(default=16000, description="Audio sample rate in Hz")
    slice_name: str = Field(..., description="Dataset split or evaluation slice name")
    source_dataset: str = Field(..., description="Upstream corpus or synthetic stress generator ID")
    speaker_id: str | None = Field(default=None, description="Optional upstream speaker identifier")
    audio_sha256: str = Field(..., description="SHA-256 digest of audio file bytes for leakage audit")
    target_entities: list[str] = Field(
        default_factory=list,
        description="Canonical glossary entities present in normalized_text",
    )


class PerUtteranceEvalResult(BaseModel):
    """Detailed prediction and metrics for a single evaluated utterance."""

    utt_id: str
    audio_path: str
    duration_sec: float
    latency_ms: float
    raw_reference: str
    raw_prediction: str
    normalized_reference: str
    normalized_prediction: str
    utt_wer_pct: float
    ref_entities: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    missed_entities: list[str] = Field(default_factory=list)


class SliceBenchmarkReport(BaseModel):
    """Timestamped evaluation summary saved to results/*.json."""

    run_id: str
    timestamp_utc: str
    row_id: str
    model_id: str
    adapter_path: str | None = None
    use_hotwords: bool = False
    hotword_prompt: str | None = None
    slice_name: str
    manifest_path: str
    num_utterances: int
    total_audio_duration_sec: float
    total_inference_wall_sec: float
    overall_wer_pct: float
    overall_cer_pct: float
    target_entity_recall_pct: float
    entity_wer_pct: float
    total_entity_mentions: int
    matched_entity_mentions: int
    spurious_entity_insertions: int
    rtfx: float
    p50_utterance_latency_ms: float
    p95_utterance_latency_ms: float
    peak_vram_gb: float
    hardware_name: str
    predictions: list[PerUtteranceEvalResult] = Field(default_factory=list)
