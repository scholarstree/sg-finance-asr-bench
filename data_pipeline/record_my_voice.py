"""Optional interactive microphone recorder to mix 20 real human clips into Slice B.

Usage (requires local microphone & `pip install sounddevice` or `arecord` on Linux):
    uv run python -m data_pipeline.record_my_voice --count 20
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

import soundfile as sf

from data_pipeline.verify_no_leakage import load_manifest
from evals.schemas import UtteranceRecord


def record_clip_arecord(out_wav: Path, duration_sec: int = 8) -> None:
    cmd = [
        "arecord",
        "-f",
        "S16_LE",
        "-c",
        "1",
        "-r",
        "16000",
        "-d",
        str(duration_sec),
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Record real microphone voice samples for Slice B SG Entity Stress prompts."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/test_slice_b_sg_entities/manifest.jsonl"),
    )
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--duration-sec", type=int, default=9)
    parser.add_argument("--speaker-tag", type=str, default="human_mic_sg_01")
    args = parser.parse_args()

    if not args.manifest.exists():
        raise FileNotFoundError(
            f"Slice B manifest not found at {args.manifest}. Run build_entity_stress_set.py first."
        )

    records = load_manifest(args.manifest)
    limit = min(args.count, len(records))
    print(f"Loaded {len(records)} Slice B prompts. Recording {limit} live clips at 16 kHz mono.")

    for idx in range(limit):
        rec = records[idx]
        print(f"\n[{idx + 1}/{limit}] Prompt ({rec.utt_id}):")
        print(f"  >>> {rec.raw_text}")
        input("Press ENTER to start recording...")
        audio_path = Path(rec.audio_path)
        tmp_wav = audio_path.with_suffix(".mic_tmp.wav")
        record_clip_arecord(tmp_wav, duration_sec=args.duration_sec)

        audio, sr = sf.read(str(tmp_wav), dtype="float32")
        tmp_wav.unlink(missing_ok=True)
        sf.write(str(audio_path), audio, sr, format="FLAC", subtype="PCM_16")

        sha = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        info = sf.info(str(audio_path))
        records[idx] = UtteranceRecord(
            **{
                **rec.model_dump(),
                "duration_sec": round(info.duration, 3),
                "speaker_id": args.speaker_tag,
                "source_dataset": "sg_wealth_stress_v1_human_mic",
                "audio_sha256": sha,
            }
        )
        print(f"  Saved {audio_path} ({info.duration:.2f}s)")

    args.manifest.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"\nUpdated {args.manifest} with {limit} live microphone recordings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
