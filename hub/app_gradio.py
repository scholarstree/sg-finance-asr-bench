"""Minimal light-mode Gradio side-by-side Audio Compare UI for Singapore Financial ASR.

Compares live microphone or uploaded voice notes across:
  1. Stock `openai/whisper-large-v3-turbo`
  2. Stock `Qwen/Qwen3-ASR-0.6B`
  3. `Qwen3-ASR-0.6B-SG-Finance-LoRA` (Ours, with optional Hotwords)

Launch:
    uv run python -m hub.app_gradio --port 7860
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import gradio as gr
import librosa
import soundfile as sf
import torch

from data_pipeline.stream_mnsc_subsets import resolve_hf_cache_dir
from evals.entity_metrics import build_default_hotword_prompt, extract_entities
from evals.eval_asr import TranscriberBackend, load_transcriber
from evals.normalizer import normalize_transcript


class SideBySideComparer:
    """Lazy-loaded GPU/CPU model holder for 3-way ASR comparison."""

    def __init__(self, repo_root: Path, adapter_dir: Path) -> None:
        self.repo_root = repo_root
        self.adapter_dir = adapter_dir
        self.cache_dir = resolve_hf_cache_dir(repo_root)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._backends: dict[str, TranscriberBackend] = {}

    def _get(self, key: str) -> TranscriberBackend:
        if key not in self._backends:
            if key == "whisper":
                self._backends[key] = load_transcriber(
                    "openai/whisper-large-v3-turbo",
                    cache_dir=self.cache_dir,
                    device=self.device,
                )
            elif key == "qwen_base":
                self._backends[key] = load_transcriber(
                    "Qwen/Qwen3-ASR-0.6B",
                    cache_dir=self.cache_dir,
                    device=self.device,
                )
            elif key == "qwen_lora":
                adapter = str(self.adapter_dir) if self.adapter_dir.exists() else None
                self._backends[key] = load_transcriber(
                    "Qwen/Qwen3-ASR-0.6B",
                    adapter_path=adapter,
                    cache_dir=self.cache_dir,
                    device=self.device,
                )
        return self._backends[key]

    def compare(
        self,
        audio_filepath: str | None,
        use_hotwords: bool,
        hotword_text: str,
    ) -> tuple[str, str, str, str]:
        if not audio_filepath:
            return ("Please upload or record an audio clip.", "", "", "")

        wav, sr = librosa.load(audio_filepath, sr=16000, mono=True)
        dur_sec = max(len(wav) / 16000.0, 1e-3)
        prompt = hotword_text.strip() if (use_hotwords and hotword_text.strip()) else None

        with tempfile.NamedTemporaryFile(suffix=".flac", delete=False) as tmp:
            tmp_16k = Path(tmp.name)
        sf.write(str(tmp_16k), wav, 16000, format="FLAC", subtype="PCM_16")

        outputs: dict[str, str] = {}
        metrics_rows: list[str] = []
        try:
            for key, title in [
                ("whisper", "openai/whisper-large-v3-turbo"),
                ("qwen_base", "Qwen/Qwen3-ASR-0.6B (Base)"),
                ("qwen_lora", "Qwen3-ASR-0.6B-SG-Finance-LoRA (Ours)"),
            ]:
                backend = self._get(key)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                raw_txt = backend.transcribe(tmp_16k, wav, hotword_prompt=prompt)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                rtfx = dur_sec / max(dt_ms / 1000.0, 1e-6)

                norm_txt = normalize_transcript(raw_txt)
                ents = extract_entities(norm_txt, already_normalized=True)
                ent_badge = ", ".join(sorted(set(ents))) if ents else "none"
                outputs[key] = f"{raw_txt}\n\n[Normalized]: {norm_txt}\n[Entities]: {ent_badge}"
                metrics_rows.append(
                    f"| `{title}` | {dt_ms:.0f} ms | {rtfx:.1f}x | `{ent_badge}` |"
                )
        finally:
            tmp_16k.unlink(missing_ok=True)

        summary_md = (
            f"**Audio Duration:** `{dur_sec:.2f}s` | **Hotwords Active:** `{bool(prompt)}`\n\n"
            "| Model | Latency | RTFx | Detected SG Financial Entities |\n"
            "| :--- | :---: | :---: | :--- |\n" + "\n".join(metrics_rows)
        )
        return outputs["whisper"], outputs["qwen_base"], outputs["qwen_lora"], summary_md


def build_demo(repo_root: Path, adapter_dir: Path) -> gr.Blocks:
    comparer = SideBySideComparer(repo_root=repo_root, adapter_dir=adapter_dir)
    default_hw = build_default_hotword_prompt()

    sample_files = []
    for rel in [
        "data/test_slice_b_sg_entities/audio/sg_entity_0085.flac",
        "data/test_slice_b_sg_entities/audio/sg_entity_0095.flac",
        "data/test_slice_a_sg_banking/audio/mnsc_p6_test_0001.flac",
    ]:
        p = repo_root / rel
        if p.exists():
            sample_files.append([str(p)])

    theme = gr.themes.Soft(
        primary_hue="sky",
        neutral_hue="slate",
    )

    with gr.Blocks(theme=theme, title="SG Finance ASR Benchmark — Side-by-Side Compare") as demo:
        gr.Markdown(
            "## Singapore Banking & Financial Speech ASR — Live Model Comparison\n"
            "Upload or record a 16 kHz Singapore banking / wealth voice note (Singlish or expat English) "
            "to compare stock **Whisper-v3-Turbo**, stock **Qwen3-ASR-0.6B**, and **Qwen3-ASR-0.6B-SG-Finance-LoRA**."
        )
        with gr.Row():
            audio_in = gr.Audio(
                sources=["microphone", "upload"],
                type="filepath",
                label="Voice Note (16 kHz resampled automatically)",
            )
            with gr.Column():
                use_hw = gr.Checkbox(value=True, label="Enable Singapore Financial Hotword Biasing")
                hw_box = gr.Textbox(
                    value=default_hw,
                    lines=3,
                    label="Domain Hotword Context Prompt",
                )
                run_btn = gr.Button("Transcribe & Compare All 3 Models", variant="primary")

        if sample_files:
            gr.Examples(
                examples=sample_files,
                inputs=[audio_in],
                label="Locked Test Benchmark Audio Samples (Slice B Tickers & Slice A Banking)",
            )

        summary_out = gr.Markdown(label="Latency & Entity Summary")
        with gr.Row():
            out_whisper = gr.Textbox(label="1. openai/whisper-large-v3-turbo", lines=6)
            out_qwen_base = gr.Textbox(label="2. Qwen/Qwen3-ASR-0.6B (Stock)", lines=6)
            out_qwen_lora = gr.Textbox(label="3. Qwen3-ASR-0.6B-SG-Finance-LoRA (Ours)", lines=6)

        run_btn.click(
            fn=comparer.compare,
            inputs=[audio_in, use_hw, hw_box],
            outputs=[out_whisper, out_qwen_base, out_qwen_lora, summary_out],
        )

    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch light-mode SG Finance ASR Gradio Compare UI.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("checkpoints/qwen3_asr_0.6b_sg_finance_lora/best_adapter"),
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    adapter_dir = (
        args.adapter_dir if args.adapter_dir.is_absolute() else args.repo_root / args.adapter_dir
    )
    demo = build_demo(args.repo_root, adapter_dir=adapter_dir)
    demo.launch(server_name=args.host, server_port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
