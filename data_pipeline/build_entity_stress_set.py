"""Build Locked Test Slice B: 120-clip SG Wealth Acronym & Regulatory Stress Set.

Synthesizes 120 distinct, vendor-neutral post-call dictation utterances covering
all 25 Singapore financial glossary terms (SORA, SIBOR, CICT, MPACT, MLT, FCT,
STI, SGX, MAS, MAS Notice 626, FAA-N16, SFA, ABS Code, DPU, REIT, S-REIT, SGD,
bps, YoY, QoQ, NAV, AUM, CPF, SRS, T-bill) across 8 multi-accent English neural
voices (led by Singapore English `en-SG-LunaNeural` and `en-SG-WayneNeural`),
then applies deterministic office room impulse response (RIR) and ambient SNR
augmentation at 16 kHz mono.

Zero templates or audio from Slice B ever appear in training or validation.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from pathlib import Path
import tempfile

import edge_tts
import librosa
import numpy as np
from scipy import signal
import soundfile as sf

from evals.entity_metrics import extract_entities
from evals.normalizer import normalize_transcript
from evals.schemas import UtteranceRecord

# 8 diverse voices weighted toward Singapore English (50% en-SG, 50% regional/global English)
VOICE_POOL: tuple[tuple[str, str], ...] = (
    ("en-SG-LunaNeural", "+0%"),
    ("en-SG-WayneNeural", "+4%"),
    ("en-SG-LunaNeural", "+10%"),
    ("en-SG-WayneNeural", "-3%"),
    ("en-HK-SamNeural", "+2%"),
    ("en-HK-YanNeural", "+6%"),
    ("en-GB-SoniaNeural", "+4%"),
    ("en-GB-RyanNeural", "+0%"),
    ("en-IN-NeerjaNeural", "+3%"),
    ("en-AU-WilliamNeural", "+5%"),
)

# 120 unique, vendor-neutral Singapore banking, wealth, REIT, and MAS compliance utterances.
SG_ENTITY_STRESS_PROMPTS: tuple[str, ...] = (
    # 1-15: SORA, SIBOR, bps, mortgage & treasury rates
    "Three-month compounded SORA eased 25 bps this quarter after the MAS policy review.",
    "Client asked how legacy SIBOR loan margins compare against the new SORA floating package.",
    "We repriced the SGD 1200000 mortgage at three-month SORA plus 65 bps with zero lock-in.",
    "Wait for one-month SORA to settle another 15 bps first lah, then lock the refinancing tranche.",
    "Six-month T-bill cut-off yield compressed 18 bps to 3.15% at the latest MAS auction.",
    "Client prefers rolling SGD 250000 into the upcoming six-month T-bill rather than fixed deposit.",
    "Compare the CPF Ordinary Account floor rate against the latest 12-month T-bill yield.",
    "Using CPF Investment Scheme funds for T-bill bidding saved the household 40 bps over bank deposits.",
    "SORA swap spreads tightened 12 bps QoQ while SGD liquidity stayed ample onshore.",
    "Remind the borrower that SIBOR fallback conversion to SORA carries an adjustment spread.",
    "If SORA drops 50 bps YoY, floating debt service costs on the REIT portfolio will improve.",
    "Treasury quoted SGD 500000 overnight placement at 20 bps below compounded SORA.",
    "Client say T-bill allocation quite small this round lor, want to park excess SGD in money market.",
    "Tenor extension reduced monthly mortgage outlay by SGD 480 after the 30 bps SORA reset.",
    "Overnight SORA printed at 2.85% while the STI gained 1.2% on SGX.",
    # 16-35: CICT, MPACT, MLT, FCT, REIT, S-REIT, DPU, NAV, YoY, QoQ
    "CICT reported DPU growth of 3.4% YoY backed by resilient downtown mall occupancy.",
    "Client rotated SGD 180000 into CICT and FCT to capture suburban retail DPU stability.",
    "MPACT trades at a 14% discount to NAV despite steady VivoCity rental reversions.",
    "Industrial logistics exposure via MLT trimmed portfolio DPU volatility by 20 bps QoQ.",
    "FCT maintained 99.5% committed occupancy and lifted DPU by 2.1% YoY.",
    "Across the S-REIT sector, average gearing rose 60 bps QoQ to 39.2%.",
    "Client keen to accumulate CICT below NAV lah, since SORA headwinds are fading.",
    "MPACT management guided that borrowing costs plateaued at 3.5% this quarter.",
    "MLT completed two warehouse divestments above NAV and recycled SGD 95000 into modern hubs.",
    "Suburban mall footfall helped FCT outperform the broader SGX S-REIT index by 110 bps.",
    "Please log that the REIT mandate caps single-counter concentration in CICT at 15% of AUM.",
    "S-REIT distribution yields still offer a 190 bps spread above six-month T-bill rates.",
    "Quarterly DPU for MPACT dipped 1.8% QoQ due to currency translation on overseas assets.",
    "MLT hedged 82% of debt into fixed rates so SORA spikes won't erode DPU.",
    "Check whether CICT and FCT distributions qualify for tax transparency inside the SRS account.",
    "Net property income across our core REIT holdings climbed 4.6% YoY in SGD terms.",
    "Price-to-NAV on SGX commercial S-REITs recovered 8% after funding spreads narrowed.",
    "Client feels MPACT DPU recovery quite slow leh, asking if should switch half into CICT.",
    "FCT unit price closed up 2.5% on SGX following positive suburban lease renewals.",
    "Portfolio REIT sleeve delivered 5.4% trailing DPU yield with lower drawdown than STI.",
    # 36-55: MAS, MAS Notice 626, FAA-N16, SFA, ABS Code compliance dictations
    "Completed MAS Notice 626 customer due diligence and source-of-wealth corroboration today.",
    "Logged full FAA-N16 suitability rationale before recommending the SGD structured note.",
    "Under the SFA accredited investor opt-in regime, client signed the annual consent renewal.",
    "Reviewed fee disclosure and cooling-off rights strictly in line with the ABS Code.",
    "Compliance flagged an overdue MAS Notice 626 periodic review on the offshore trust account.",
    "Ensure the Product Highlights Sheet is acknowledged per FAA-N16 prior to trade execution.",
    "MAS inspection checklist requires timestamped voice logs for complex SFA capital markets products.",
    "Relationship manager explained risk warnings under the ABS Code without any fee waiver promise.",
    "Verify beneficial ownership documents under MAS Notice 626 before onboarding SGD 2000000 AUM.",
    "Cannot execute the bond switch yet lah, FAA-N16 risk profile questionnaire just expired yesterday.",
    "Client qualifies as an accredited investor under the SFA based on SGD 2500000 verified net financial assets.",
    "Per ABS Code guidelines, vulnerable client call required a supervisor callback confirmation.",
    "MAS Notice 626 screening cleared the cross-border SGD remittance with zero adverse media hits.",
    "Documented under FAA-N16 why a low-volatility T-bill ladder suits the retiree better than equities.",
    "SFA market conduct rules prohibit sharing unverified SGX buyout rumours during client calls.",
    "Updated MAS regulatory reporting tags across discretionary AUM mandates this afternoon.",
    "Audit confirmed 100% adherence to FAA-N16 and ABS Code disclosures across Q4 voice notes.",
    "Escalated unusual cash deposit pattern per MAS Notice 626 transaction monitoring threshold.",
    "Client acknowledged SFA risk statement before subscribing SGD 300000 into the private credit fund.",
    "Keep the ABS Code plain-language summary attached when emailing the REIT rebalance proposal.",
    # 56-75: CPF, SRS, AUM, NAV, STI, SGX portfolio & retirement planning
    "Client topped up SGD 15300 into SRS before year-end for tax relief and bought STI ETF on SGX.",
    "Idle SRS cash earns only 0.05%, so we deployed SGD 45000 into six-month T-bill and CICT.",
    "CPF Special Account shielding strategy is closed, so client kept funds in CPF life annuity planning.",
    "Discretionary wealth AUM grew 11.5% YoY to SGD 4800000 on net inflows and STI gains.",
    "SGX market turnover rose 14% QoQ led by banking heavyweights and S-REIT inflows.",
    "STI dividend yield stands near 4.8%, outpacing compounded SORA by nearly 200 bps.",
    "Client wants monthly CPF and SRS projection showing retirement drawdown in SGD terms.",
    "Fund NAV settled at SGD 1.18 per unit, up 2.4% QoQ net of management fees.",
    "Total household AUM crossed SGD 1500000 after consolidating SGX brokerage holdings.",
    "Better deploy that SRS balance soon lor, leaving SGD sitting at 0.05% quite sayang lah.",
    "Rebalanced 10% of AUM out of US tech into STI blue chips and FCT on SGX.",
    "CPF Ordinary Account balance of SGD 120000 remains reserved as housing mortgage buffer.",
    "Daily NAV pricing on the SGD money market fund tracks overnight SORA minus 15 bps.",
    "SGX retail participation in S-REITs and T-bill auctions hit a three-year high.",
    "Advisory AUM retention reached 97.2% YoY following proactive SORA refinancing outreach.",
    "Check SRS contribution cap of SGD 35700 for foreign executive tax residents in Singapore.",
    "STI closed 35 points higher on SGX after MAS kept the SGD NEER slope unchanged.",
    "Unit trust NAV slipped 45 bps QoQ on mild bond duration headwinds.",
    "Client transferred CPF Investment Scheme holdings back to cash ahead of property completion.",
    "Consolidated AUM report reconciles SGX custody positions, SRS cash, and T-bill maturities.",
    # 76-100: Dense multi-entity stress combinations (3 to 6 target entities per clip)
    "Post-call note: client approved SGD 400000 switch from maturing T-bill into CICT, MPACT, and MLT on SGX.",
    "After MAS kept policy steady, three-month SORA dipped 10 bps while STI and S-REITs rallied.",
    "Logged FAA-N16 suitability and MAS Notice 626 source-of-funds check for SGD 750000 SRS and cash mandate.",
    "CICT and FCT delivered 3.2% YoY DPU growth, beating legacy SIBOR cost benchmarks by 140 bps.",
    "Under SFA and ABS Code standards, we disclosed that MPACT and MLT trade below book NAV.",
    "Client allocated SGD 60000 of CPF and SGD 30000 of SRS into six-month T-bill at 3.1% yield.",
    "Discretionary AUM rose 6.5% QoQ in SGD as SGX S-REIT valuations narrowed their NAV discount.",
    "MAS Notice 626 refresh completed; client remains SFA accredited with SGD 3200000 verified AUM.",
    "Compare CICT DPU yield of 5.3% YoY against compounded SORA and the STI dividend benchmark.",
    "Don't rush into high-beta REITs lah, lock FAA-N16 conservative bucket in SGD T-bill first.",
    "FCT and MLT refinancing spreads tightened 25 bps QoQ over SORA in the SGD loan market.",
    "SGX filings show MPACT bought back units at a 16% discount to NAV, lifting DPU accretion.",
    "Per ABS Code and FAA-N16 rules, client signed the SGD dual-currency risk disclosure sheet.",
    "Shifted 15% of AUM from cash into STI constituents, CICT, and FCT as SORA peaked.",
    "SIBOR-to-SORA loan migration saved the family trust 35 bps YoY across SGD 4000000 debt.",
    "MAS quarterly survey projects steady SGD appreciation while domestic AUM inflows stay robust.",
    "Client asked why MLT DPU fell 2.8% YoY in SGD despite stable warehouse occupancy.",
    "SRS portfolio holds CICT, FCT, and STI index units on SGX with 5.1% blended DPU yield.",
    "Verify CPF Ordinary Account liquidity before committing SGD 150000 to the new T-bill tranche.",
    "SFA institutional desk executed SGD 900000 S-REIT basket across CICT, MPACT, MLT, and FCT.",
    "QoQ NAV gained 1.9% and YoY AUM expanded 12.4% across Singapore balanced mandates.",
    "MAS Notice 626 and FAA-N16 audit passed with zero findings on SGD wealth onboarding files.",
    "Three-month SORA at 2.9% leaves a 220 bps pickup on SGX S-REIT DPU distributions.",
    "Client say STI quite steady this year hor, happy to keep SRS and CPF invested long term.",
    "ABS Code checklist confirmed transparent trailer-fee rebate of 30 bps back to client AUM.",
    # 101-120: Fast conversational & edge-case acronym stress clips
    "Quick voice memo: CICT up 1.5% on SGX, DPU guidance intact, hold full SGD position.",
    "Check MAS website for updated FAA-N16 FAQ on digital advisory suitability controls.",
    "SORA curve bull-steepened 22 bps QoQ, helping S-REIT interest coverage ratios recover.",
    "Client redeemed SGD 110000 money market NAV to fund upcoming SRS and T-bill subscriptions.",
    "MPACT and FCT retail tenant sales rose 3.8% YoY during the school holiday quarter.",
    "Remind operations to tag SFA accredited status and MAS Notice 626 risk tier before settlement.",
    "Legacy SIBOR benchmark is fully retired, so quote every SGD loan spread over compounded SORA.",
    "MLT gearing stood at 38.9% QoQ with SGD 600000000 committed credit lines undrawn.",
    "This client very kiasu one lah, only wants principal-safe SGD T-bill and CPF top-ups.",
    "ABS Code cooling-off window runs seven calendar days from the FAA-N16 trade confirmation.",
    "STI banking weights offset softer manufacturing prints, keeping SGX equity AUM resilient YoY.",
    "DPU payout date for CICT and MPACT falls next month, crediting directly in SGD.",
    "Trimmed 50 bps of management fee on mandates above SGD 5000000 AUM.",
    "Compare QoQ NAV movement between hedged SGD bond funds and unhedged global REITs.",
    "Client topped up CPF Retirement Account and placed spare SGD 80000 into six-month T-bill.",
    "SGX market maker tightened bid-ask spreads on S-REIT ETFs to 15 bps.",
    "MAS Notice 626 beneficial owner declaration signed; proceed with SFA private placement.",
    "YoY DPU resilience makes FCT and CICT core anchors inside conservative SRS portfolios.",
    "SORA eased another 10 bps this week meh, maybe good time to review the REIT allocation.",
    "Final post-call summary: AUM at SGD 2150000, FAA-N16 logged, ABS Code disclosures sent.",
)


def _generate_synthetic_office_rir(rng: np.random.Generator, sr: int = 16000) -> np.ndarray:
    """Create a realistic mild office room impulse response (RT60 ~ 0.12-0.24s)."""
    rt60 = float(rng.uniform(0.12, 0.24))
    length = int(sr * rt60)
    rir = np.zeros(length, dtype=np.float32)
    rir[0] = 1.0
    # 5 discrete early reflections off desk/walls between 6ms and 32ms
    for _ in range(5):
        delay = int(sr * rng.uniform(0.006, 0.032))
        if delay < length:
            rir[delay] += float(rng.uniform(0.08, 0.24)) * float(rng.choice([-1.0, 1.0]))
    # Exponential diffuse tail
    t = np.arange(length, dtype=np.float32) / sr
    decay = np.exp(-6.9 * t / rt60)
    diffuse = rng.normal(0.0, 0.035, size=length).astype(np.float32) * decay
    diffuse[0] = 0.0
    rir += diffuse
    rir /= np.linalg.norm(rir) + 1e-8
    return rir


def augment_office_acoustics(audio_16k: np.ndarray, idx: int, sr: int = 16000) -> np.ndarray:
    """Apply deterministic room reflection, mild HVAC pink noise, and optional mic EQ."""
    rng = np.random.default_rng(seed=20261227 + idx * 97)
    y = audio_16k.astype(np.float32).copy()

    # Trim excessive leading/trailing digital silence while keeping 120ms natural margins
    non_silent = np.where(np.abs(y) > 0.003)[0]
    if non_silent.size > 0:
        pad = int(0.12 * sr)
        start = max(0, int(non_silent[0]) - pad)
        end = min(len(y), int(non_silent[-1]) + pad)
        y = y[start:end]

    # 75% of clips get mild office room impulse response
    if idx % 4 != 3:
        rir = _generate_synthetic_office_rir(rng, sr=sr)
        y = signal.fftconvolve(y, rir, mode="full")[: len(y)].astype(np.float32)

    # 35% of clips simulate headset/voip bandwidth (110 Hz - 7100 Hz)
    if idx % 3 == 1:
        sos = signal.butter(4, [110.0, 7100.0], btype="bandpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)

    # Add subtle office HVAC ambient pink/brown noise at 22-34 dB SNR
    snr_db = float(rng.uniform(22.0, 34.0))
    white = rng.normal(0.0, 1.0, size=len(y)).astype(np.float32)
    b_lp, a_lp = signal.butter(2, 900.0, btype="low", fs=sr)
    ambient = signal.lfilter(b_lp, a_lp, white).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(y**2)) + 1e-8)
    noise_rms = float(np.sqrt(np.mean(ambient**2)) + 1e-8)
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    y = y + ambient * (target_noise_rms / noise_rms)

    # Safe peak normalization (-2.0 dBFS)
    peak = float(np.max(np.abs(y)) + 1e-8)
    y = (y / peak) * 0.79
    return y.astype(np.float32)


async def _synthesize_one(
    idx: int,
    prompt: str,
    out_flac: Path,
    sem: asyncio.Semaphore,
) -> tuple[int, str, float, str]:
    voice, rate = VOICE_POOL[idx % len(VOICE_POOL)]
    speaker_id = f"tts_{voice.lower().replace('-', '_')}"

    async with sem:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_mp3 = Path(tmp.name)
        try:
            for attempt in range(4):
                try:
                    comm = edge_tts.Communicate(text=prompt, voice=voice, rate=rate)
                    await comm.save(str(tmp_mp3))
                    if tmp_mp3.stat().st_size > 256:
                        break
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(1.0 * (attempt + 1))

            wav_raw, orig_sr = librosa.load(str(tmp_mp3), sr=None, mono=True)
        finally:
            tmp_mp3.unlink(missing_ok=True)

    if orig_sr != 16000:
        wav_16k = librosa.resample(wav_raw, orig_sr=orig_sr, target_sr=16000)
    else:
        wav_16k = wav_raw

    wav_aug = augment_office_acoustics(wav_16k, idx=idx, sr=16000)
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_flac), wav_aug, 16000, format="FLAC", subtype="PCM_16")

    sha = hashlib.sha256(out_flac.read_bytes()).hexdigest()
    duration_sec = round(len(wav_aug) / 16000.0, 3)
    return idx, speaker_id, duration_sec, sha


async def build_slice_b_async(repo_root: Path, concurrency: int = 6) -> Path:
    assert len(SG_ENTITY_STRESS_PROMPTS) == 120, (
        f"Expected 120 prompts, got {len(SG_ENTITY_STRESS_PROMPTS)}"
    )
    assert len(set(SG_ENTITY_STRESS_PROMPTS)) == 120, "Duplicate prompts detected in Slice B!"

    slice_dir = repo_root / "data" / "test_slice_b_sg_entities"
    audio_dir = slice_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for idx, prompt in enumerate(SG_ENTITY_STRESS_PROMPTS):
        utt_id = f"sg_entity_{idx + 1:04d}"
        out_flac = audio_dir / f"{utt_id}.flac"
        tasks.append(_synthesize_one(idx, prompt, out_flac, sem))

    results = await asyncio.gather(*tasks)
    results.sort(key=lambda x: x[0])

    records: list[UtteranceRecord] = []
    for idx, speaker_id, duration_sec, sha in results:
        utt_id = f"sg_entity_{idx + 1:04d}"
        raw_text = SG_ENTITY_STRESS_PROMPTS[idx]
        norm_text = normalize_transcript(raw_text)
        entities = extract_entities(norm_text, already_normalized=True)
        rel_audio = f"data/test_slice_b_sg_entities/audio/{utt_id}.flac"
        records.append(
            UtteranceRecord(
                utt_id=utt_id,
                audio_path=rel_audio,
                raw_text=raw_text,
                normalized_text=norm_text,
                duration_sec=duration_sec,
                sample_rate=16000,
                slice_name="test_slice_b_sg_entities",
                source_dataset="sg_wealth_stress_v1_multivoice_aug",
                speaker_id=speaker_id,
                audio_sha256=sha,
                target_entities=entities,
            )
        )

    manifest_path = slice_dir / "manifest.jsonl"
    manifest_path.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )
    covered = {e for r in records for e in r.target_entities}
    total_mentions = sum(len(r.target_entities) for r in records)
    total_dur = sum(r.duration_sec for r in records)
    print(
        f"Materialized Slice B: {len(records)} clips ({total_dur / 60.0:.1f} mins), "
        f"{total_mentions} glossary mentions covering {len(covered)}/25 unique glossary terms."
    )
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 120-clip SG Wealth Entity Stress Set (Slice B).")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--concurrency", type=int, default=6)
    args = parser.parse_args()

    asyncio.run(build_slice_b_async(args.repo_root, concurrency=args.concurrency))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
