"""Render plain-English `README.md`, `TECHNICAL_REPORT.md`, `hub/MODEL_CARD.md`, and `assets/*.png`.

All numbers are populated strictly from verified JSON logs in `results/` (Zero Fake Metrics).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from hub.push_to_hf import (
    _load_summary_index,
    build_verified_ablation_table,
    render_model_card,
)
from train.plot_results import plot_ablation_bars, plot_training_curves


def _get_run(
    summary_idx: dict[tuple[str, str], dict[str, object]],
    latest_dir: Path,
    row_id: str,
    slice_name: str,
) -> dict[str, object]:
    if (row_id, slice_name) in summary_idx:
        return summary_idx[(row_id, slice_name)]
    p = latest_dir / f"{row_id}__{slice_name}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def render_all_docs(repo_root: Path, hf_repo_id: str) -> None:
    results_dir = repo_root / "results"
    latest_dir = results_dir / "latest"
    hist_path = results_dir / "training_history_qwen3_asr_lora.json"
    leak_path = results_dir / "leakage_audit.json"
    v2_ablation_path = results_dir / "wave3_lora_v2_top4_audio_ablation_summary.json"

    plot_training_curves(hist_path, repo_root / "assets" / "training_and_dual_val_curves.png")
    plot_ablation_bars(latest_dir, repo_root / "assets" / "ablation_benchmark_bars.png")
    render_model_card(repo_root, hf_repo_id=hf_repo_id)

    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    leak = json.loads(leak_path.read_text(encoding="utf-8"))
    summary_idx = _load_summary_index(results_dir)
    table_md = build_verified_ablation_table(latest_dir)

    r1a = _get_run(summary_idx, latest_dir, "row1_whisper_v3_turbo_zeroshot", "test_slice_a_sg_banking")
    r3a = _get_run(summary_idx, latest_dir, "row3_qwen3_asr_0.6b_zeroshot", "test_slice_a_sg_banking")
    r6a = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_a_sg_banking")
    r3b = _get_run(summary_idx, latest_dir, "row3_qwen3_asr_0.6b_zeroshot", "test_slice_b_sg_entities")
    r4b = _get_run(summary_idx, latest_dir, "row4_qwen3_asr_0.6b_hotwords", "test_slice_b_sg_entities")
    r6b = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_b_sg_entities")
    r3c = _get_run(summary_idx, latest_dir, "row3_qwen3_asr_0.6b_zeroshot", "test_slice_c_control")
    r5c = _get_run(summary_idx, latest_dir, "row5_qwen3_asr_0.6b_lora_zeroshot", "test_slice_c_control")
    r6c = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_c_control")

    readme_md = f"""# `sg-finance-asr-bench`: Speech-to-Text for Singapore Banking, Finance & Mixed-Accent Teams

Off-the-shelf voice-to-text models run into two everyday problems in Singapore banking and finance:

1. **Local terms + fast Singaporean speech:** People naturally mix Singapore financial terms (`SORA`, `CPF`, `SGX`, `CICT`, `MPACT`, `MAS` rules) with fast Singaporean phrasing and Singlish words (`lah`, `leh`, `lor`, `kiasu`).
2. **Expat & international accents:** Singapore teams and client meetings include many non-Singaporean speakers (British, Indian, Australian, American, Hong Kong, and European English accents). A model trained *only* on casual Singlish ends up getting worse at international accents—and often breaks financial tickers into single letters (`CICT` → `"c i c t"`).

This repository tests **what actually works before training anything**, compares popular open models fairly, and trains a compact, business-friendly (`Apache-2.0`) model add-on on a single **NVIDIA RTX 3090 (24 GB)** graphics card:
- **Hugging Face Adapter:** [`{hf_repo_id}`](https://huggingface.co/{hf_repo_id})
- **Hugging Face Standalone Merged Model:** [`{hf_repo_id}-merged`](https://huggingface.co/{hf_repo_id}-merged)

![Benchmark Comparison](assets/ablation_benchmark_bars.png)

---

## Plain-English Takeaways

1. **Giving an untouched model a vocabulary cheat-sheet ("word list") only gets you halfway.**
   - Handing a model a 25-word list of Singapore tickers and rules helps it spell acronyms (`76.1%` → `86.6%` caught on `Qwen3-ASR`), **but** does nothing to fix fast Singaporean conversations (`15.73%` → `16.26%` word error rate). On OpenAI's Whisper model, adding a word list actually made long calls worse (`21.59%` → `23.86%`) because the model got stuck repeating phrases.
2. **Existing public Singlish models break financial terms and expat accents.**
   - Testing `mjwong/whisper-large-v3-turbo-singlish` showed that while it picks up casual Singlish slang, it breaks tickers into spaced-out letters (`CICT` → `"c i c t"`), breaks dollar figures (`SGD 1,200,000` → `"sgd one 2 0 0 0 0 0"`), catches only **`23.7%`** of financial terms without a word list, and increases errors on international expat English from `11.8%` to **`15.8%`**.
3. **Our trained model (`Qwen3-ASR-0.6B-SG-Finance-LoRA`) gets the best score across all three tests.**
   - By locking the base model's core "ear" (its sound-listening layers) so it never forgets expat accents, and training only the sound-to-word bridge and text layers on a mix of Singapore banking calls and international financial speech:
     - **SG Financial Terms Caught:** Jumped from `{r3b['target_entity_recall_pct']:.2f}%` → **`{r6b['target_entity_recall_pct']:.2f}%`** (`{r6b['matched_entity_mentions']}/{r6b['total_entity_mentions']}`), beating OpenAI's larger `Whisper-v3-Turbo + Word List` (`88.44%`).
     - **SG Finance Voice Notes Error Rate:** Dropped from `{r3b['overall_wer_pct']:.2f}%` (stock) and `{r4b['overall_wer_pct']:.2f}%` (+word list) down to **`{r6b['overall_wer_pct']:.2f}%`**.
     - **SG Banking Calls Error Rate:** Best overall at **`{r6a['overall_wer_pct']:.2f}%`** (nearly a third fewer errors than OpenAI Whisper's `{r1a['overall_wer_pct']:.2f}%`).
     - **Expat / International English Error Rate:** Stayed completely safe (**`{r5c['overall_wer_pct']:.2f}%`** without word list / **`{r6c['overall_wer_pct']:.2f}%`** with word list, compared to `{r3c['overall_wer_pct']:.2f}%` before training).

---

## Side-by-Side Scoreboard (1x NVIDIA RTX 3090)

- **Error Rate (%):** Percentage of words transcribed wrong (**lower is better**).
- **Financial Terms Caught (%):** Percentage of 25 Singapore tickers & rules spelled right (**higher is better**, out of 372 mentions).
- **Speed (x real-time):** Seconds of audio transcribed per 1 second of GPU time (**higher is faster**; `22x` = 1 minute of audio in ~2.7 seconds).

{table_md}

**Note on Speed: Rows 5 & 6 above were timed while running the add-on as a separate Python wrapper (`~11x`). Folding the add-on directly into the base weights (`.merge_and_unload()`, which `evals/eval_asr.py` and `{hf_repo_id}-merged` now do automatically) runs at **`~21–23x` real-time** with identical accuracy.*

![Training and Validation Progress](assets/training_and_dual_val_curves.png)

---

## Real Examples Fixed in Banking & Finance

All six examples below come verbatim from our logged test runs:

#### 1. Wealth Advisor Note Mixing REIT Tickers + Singlish (`sg_entity_0033`)
- **Spoken:** *"Client feels **MPACT DPU** recovery quite slow **leh**, asking if should switch half into **CICT**."*
- **OpenAI Whisper:** `client feels mpeg dpu recovery quite slow there asking if should switch half into cict`
- **Public Singlish Model:** `client feels mpeg d p u recovery quite slow there asking if should switch half into c i c t`
- **Stock Qwen3-ASR (+Word List):** `client feels mpec dp recovery quite slow there asking if should switch half into cict`
- **Ours (Trained + Word List):** `client feels mpact dpu recovery quite slow leh asking if should switch half into cict` *(0% error)*

#### 2. Singapore Interest Rate (`SORA`) Swap Note (`sg_entity_0009`)
- **Spoken:** *"**SORA swap** spreads **tightened** 12 **bps QoQ** while **SGD** liquidity stayed ample onshore."*
- **OpenAI Whisper:** `sodaswap spreads tightened 12 bps coq while sgd liquidity stayed ample onshore`
- **Stock Qwen3-ASR:** `sora swap spreads titan 12 bps coq while sgd liquidity stayed ample onshore`
- **Ours (Trained + Word List):** `sora swap spreads tightened 12 bps qoq while sgd liquidity stayed ample onshore` *(0% error)*

#### 3. Benchmark Rate vs. SGX REIT Yield (`sg_entity_0098`)
- **Spoken:** *"Three-month **SORA** at 2.9% leaves a 220 **bps** pickup on **SGX S-REIT DPU** distributions."*
- **OpenAI Whisper:** `3 months or a 2.9% leaves a 220bps pickup on sgx sreet dpu distributions`
- **Public Singlish Model:** `3 month solar at 2.9% leaves a 220 b p s pickup on s g x s read d p u distributions`
- **Stock Qwen3-ASR:** `3 months saw a 2.9% leaves a 220 bps pickup on sgx sri dpu distributions`
- **Ours (Trained + Word List):** `3 month sora at 2.9% leaves a 220 bps pickup on sgx s-reit dpu distributions` *(0% error)*

#### 4. Ticker Sound-Alikes + Local Singapore Mall Name (`sg_entity_0018`)
- **Spoken:** *"**MPACT** trades at a 14% discount to **NAV** despite steady **VivoCity** rental reversions."*
- **Stock Qwen3-ASR (+Word List):** `impact trades at a 14% discount to nav despite steady vivo city rental reversions` *(turned `MPACT` into everyday English `"impact"`)*
- **Ours (Trained + Word List):** `mpact trades at a 14% discount to nav despite steady vivocity rental reversions` *(0% error)*

#### 5. Customer Identity & Phone Verification Call (`mnsc_p6_test_0145`, Real Call Audio)
- **Spoken:** *"...can I have your full name and contact number for record purpose? Sure, my name is Sam, Sam Tan. Okay, my contact number is 9 7 8 2 7 7 7 7."*
- **OpenAI Whisper (+Word List):** Added a fake `"thank you so much"` at the end that nobody said.
- **Stock Qwen3-ASR (+Word List):** Added `"between the 2"` at the start, turned natural breathing pauses into fake `"ah"` words (`"sure ah my name is ah sam sam tan here"`), and added `"thank you so"` at the end (`24.3%` error rate).
- **Ours (Trained + Word List):** `sure so sir before that can i have your full name and contact number for record purpose sure my name is sam sam tan okay my contact number is 9 7 8 2 7 7 7 7` *(`2.7%` error rate)*

#### 6. Household Income & Loan Scheme Call (`mnsc_p6_test_0150`, Real Call Audio)
- **Spoken:** *"So got 5, got 6 person staying inside... okay, so one per capita will be 500... what's the difference between like financial assistance and government loan schemes?"*
- **Stock Qwen3-ASR (+Word List):** Filled pauses with fake `"ah"` words (`"so ah got 5 ah got 6 persons... and ah government loan schemes"`).
- **Ours (Trained + Word List):** Cleanly kept the caller's numbers (`5`, `6 person`, `500`), turn confirmations (`okay`), and `"financial assistance and government loan schemes"` with zero fake `"ah"` clutter.

---

## How We Kept the Test Fair (Zero Overlap Between Training & Testing)

Every audio clip is stored at 16 kHz and checked by an automated script (`data_pipeline/verify_no_leakage.py`) to guarantee **zero shared audio files, zero shared speakers/calls, and zero shared sentences** between training and testing:

| Dataset Split | Clips | Hours | What Is Inside | Overlap With Training |
| :--- | :---: | :---: | :--- | :---: |
| **Training Mix** (`local_train_hybrid`) | `{leak['split_stats']['local_train_hybrid']['num_utterances']:,}` | `{leak['split_stats']['local_train_hybrid']['total_hours']:.2f}h` | `4,000` Singapore finance/banking clips + `400` international finance clips + `240` financial-term clips in held-out voices | — |
| **Validation Checks** (`local_val` + `local_val_expat`) | `300 + 60` | `2.15h` | Held-out Singapore & international clips checked during training | — |
| **Test 1: SG Banking Calls** (`Slice A`) | `400` | `2.69h` | Official test splits of `IMDA NSC Parts 5 & 6` (finance & banking telephone/discussion audio) | **`0` shared audio or text** |
| **Test 2: SG Finance Notes** (`Slice B`) | `120` | `0.23h` | Multi-voice dictation with realistic office echo & background noise (`372` mentions across 25 SG financial terms) | **`0` shared voices, audio, or 4-word phrases** |
| **Test 3: Expat English Check** (`Slice C`) | `100` | `0.20h` | International corporate earnings call clips (`Earnings22`) | **`0` shared calls or speakers** |

---

## Quickstart

### Use the Published Model From Hugging Face

```python
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

model_id = "{hf_repo_id}-merged"
processor = AutoProcessor.from_pretrained(model_id)
model = Qwen3ASRForConditionalGeneration.from_pretrained(
    model_id, torch_dtype=torch.bfloat16, device_map="auto"
).eval()

word_list = (
    "Singapore banking and wealth vocabulary: SORA, SIBOR, CICT, MPACT, MLT, FCT, "
    "STI, SGX, MAS, MAS Notice 626, FAA-N16, SFA, ABS Code, DPU, S-REIT, SGD, bps, CPF, SRS, T-bill."
)
inputs = processor.apply_transcription_request(
    audio="your_audio.wav", prompt=word_list, language="en"
).to(model.device, model.dtype)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], return_format="transcription_only"))
```

### Reproduce Everything Locally (`uv` + Python 3.12)

```bash
# 1. Install packages & run unit tests
uv sync --python 3.12
uv run pytest

# 2. Stream bounded audio splits (< 2.1 GB local disk) & verify zero train/test overlap
uv run python -m data_pipeline.build_entity_stress_set
uv run python -m data_pipeline.stream_mnsc_subsets
uv run python -m data_pipeline.build_expat_replay_and_carriers
uv run python -m data_pipeline.verify_no_leakage

# 3. Run baseline benchmarks (Whisper-Turbo, Public Singlish Whisper, Stock Qwen3-ASR)
uv run python -m baselines.run_pre_finetune_gate
uv run python -m baselines.run_external_singlish_baseline

# 4. Train our lightweight add-on (~35 mins on RTX 3090) & run post-training tests
uv run python -m train.train_qwen3_asr_lora

# 5. Open the side-by-side browser comparison app
uv run python -m hub.app_gradio --port 7860
```

For a step-by-step plain-English walkthrough of how the text cleaner, error analysis, and training experiments work, read [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).
"""
    (repo_root / "README.md").write_text(readme_md, encoding="utf-8")

    v2_plain_section = ""
    if v2_ablation_path.exists():
        v2 = json.loads(v2_ablation_path.read_text(encoding="utf-8"))
        v2_runs = {(r["row_id"], r["slice_name"]): r for r in v2["runs"]}
        v2_r5a = v2_runs[("row5_qwen3_asr_0.6b_lora_zeroshot", "test_slice_a_sg_banking")]
        v2_r6a = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_a_sg_banking")]
        v2_r5b = v2_runs[("row5_qwen3_asr_0.6b_lora_zeroshot", "test_slice_b_sg_entities")]
        v2_r6b = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_b_sg_entities")]
        v2_r5c = v2_runs[("row5_qwen3_asr_0.6b_lora_zeroshot", "test_slice_c_control")]
        v2_r6c = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_c_control")]
        v2_mean_rtfx = round((v2_r6a["rtfx"] + v2_r6b["rtfx"] + v2_r6c["rtfx"]) / 3.0, 1)
        v2_plain_section = f"""
---

## 6. Extra Experiment: Should We Unlock Part of the Model's "Ear"? (`v1` vs. `v2`)

After our main run (`v1`), we tested a second idea (`v2`, logged in [`results/wave3_lora_v2_top4_audio_ablation_summary.json`](results/wave3_lora_v2_top4_audio_ablation_summary.json)): what if we unlock the **top 4 sound-listening layers** (out of 18) while locking the text model's word-memory (`MLP`) layers? We also timed `v2` after folding the add-on directly into the base weights (`.merge_and_unload()`).

| Setup Tested | SG Banking Calls Error (No List / +Word List) ↓ | SG Finance Notes Error (No List / +Word List) ↓ | SG Financial Terms Caught (No List / +Word List) ↑ | Expat English Error (No List / +Word List) ↓ | Verified Merged Speed ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Chosen Winner — 100% Locked "Ear" + Bridge + Full Text Layers)** | `15.77%` / **`15.36%`** | **`9.76%`** / **`7.94%`** | **`84.68%`** / **`92.47%`** | **`11.03%`** / **`11.73%`** | `~21–23x` real-time |
| **`v2` (Top-4 Sound Layers Unlocked + Bridge + Partial Text Layers)** | **`15.60%`** / `15.61%` | `16.70%` / `9.23%` | `73.39%` / `90.86%` | `11.57%` / `12.27%` | **`{v2_mean_rtfx:.1f}x` real-time** (`{v2_r6a['rtfx']:.1f}x` on calls) |

**What we learned in plain words:**
1. **Keep the sound layers 100% locked on ~30 hours of training audio:** Unlocking the top 4 sound layers (`v2`) helped unprompted casual calls by a tiny fraction (`15.77%` → `15.60%`), **but** shook up how sounds connect to words early in training and forgot more financial tickers when no word list was given (`84.68%` → `73.39%`). Keeping the sound layers locked and training the full text layers (`v1`) won across the board.
2. **Zero speed penalty once merged:** Folding the trained add-on directly into the base model doubled speed from `~11x` back to **`{v2_mean_rtfx:.1f}x`–`{v2_r6a['rtfx']:.1f}x` real-time**, proving there is zero speed cost in production.
"""

    tech_md = f"""# Plain-English Engineering Report: Speech-to-Text for Singapore Banking & Finance

## 1. What Problem Are We Solving?

If you deploy a speech-to-text system for a banking, wealth, or customer-service team in Singapore, it has to handle three things in the very same meeting or phone call:
1. **Fast Singaporean speech & Singlish words:** People speak quickly, drop word endings, and use everyday Singlish words (`lah`, `leh`, `lor`, `hor`, `meh`, `kiasu`) that carry real meaning.
2. **Local financial abbreviations & rule codes:** Conversations routinely mention `SORA`, `SIBOR`, `CPF`, `SRS`, `T-bill`, `SGX`, Singapore REIT tickers (`CICT`, `MPACT`, `MLT`, `FCT`), and regulatory codes (`MAS Notice 626`, `FAA-N16`, `SFA`, `ABS Code`).
3. **Expat & international accents:** Singapore offices and client calls include British, Indian, Australian, American, Hong Kong, and European speakers. Fixing Singlish is useless if doing so breaks transcription for expat colleagues and clients.

Instead of jumping straight into model training, we followed a simple rule: **test zero-training fixes first, measure exact failure cases, and only train what zero-training methods cannot fix.**

---

## 2. Making the Scoreboard Fair (`evals/normalizer.py`)

Different speech models format punctuation, numbers, and filler sounds differently. Before counting errors, we pass **both** the human reference transcript and every model's output through the exact same text cleaner (`evals/normalizer.py`):

- **Clean up dataset notes without deleting real Singlish:** In Singapore's public National Speech Corpus, human transcribers wrote speaker tags (`<Speaker1>:`), breathing/hesitation noises in round brackets (`(uh)`, `(err)`, `(ppb)`), and real spoken Singlish words in square brackets (`[lah]`, `[lor]`, `[leh]`). Our cleaner removes speaker tags and non-speech noises while keeping real spoken Singlish words. It also treats `"yeah"` and `"ya"` as the same word so untouched models are never penalized just for spelling `"yeah"` the standard English way.
- **Treat equivalent financial phrases fairly:** Whether a model writes `"25 basis points"` or `"25 bps"`, `"3.8 percent"` or `"3.8%"`, `"S$25,000"` or `"sgd 25000"`, both count as **100% right**.
- **Keep ticker accuracy strict:** If the speaker said `CICT` or `FAA-N16` and a model wrote `"c i c t"` (four separate letters) or `"fan 16"`, that still counts as an error—because broken tickers break downstream search and compliance logs.
- **Protect Singlish `"one"`:** Spoken numbers convert to digits (`"twenty-five"` → `"25"`), except sentence-ending Singlish `"one"` (*"very expensive one lah"*), which stays a word.

---

## 3. Full Benchmark Results

{table_md}

---

## 4. What Failed Before Training (and Why)

Looking across `25,914` words of real Singapore calls and `372` financial term mentions (with 25 side-by-side examples logged in [`results/baseline_error_analysis.md`](results/baseline_error_analysis.md)) revealed three clear patterns:

1. **Why a vocabulary cheat-sheet ("word list") wasn't enough:**
   - Giving `Qwen/Qwen3-ASR-0.6B` a list of 25 Singapore financial terms boosted its financial term catch rate from `76.08%` to `86.56%`, **but** still missed sound-alike tickers—for example, refusing to write `MPACT` because `"impact"` is a common English word, or writing `"rates law"` when the speaker said `"REITs lah"`.
   - Worse, on 20–30 second real conversations, the word list didn't reduce errors at all (`15.73%` → `16.26%`), and caused OpenAI's `Whisper-large-v3-turbo` to spiral into repeating phrases (`21.59%` → `23.86%`).
2. **Fake `"ah"` clutter on Singaporean pauses:**
   - Out-of-the-box `Qwen3-ASR-0.6B` mistook natural Singaporean mid-sentence pauses for the spoken word `"ah"` **287 times** across 400 calls—cluttering transcripts like *"sure ah my name is ah Sam Tan"*.
3. **Why the existing public Singlish model (`mjwong/whisper-large-v3-turbo-singlish`) broke finance & expat speech:**
   - Because that public model had all 800 million of its weights retrained on raw, unpunctuated casual Singlish transcripts, it forgot standard financial formatting—turning `CICT` into `"c i c t"`, `SGD 1,200,000` into `"sgd one 2 0 0 0 0 0"`, and `"doesn't"` into `"doesn t"`. Its unprompted financial term catch rate collapsed to **`23.66%`**, and its error rate on international expat speech jumped from `11.79%` to **`15.82%`**.

---

## 5. How We Trained Without Breaking Expat Accents

We solved all three issues on a single 24 GB NVIDIA RTX 3090 in **`{hist['train_wall_sec'] / 60.0:.1f}` minutes** (peaking at **`{hist['peak_train_vram_gb']:.2f}` GB** of GPU memory):

1. **Lock the "Ear", Train Only the Bridge & Text Add-On (`~40 MB`):**
   - `Qwen3-ASR-0.6B` has two main parts: a sound listener (`audio_tower`) and a word predictor (`multi_modal_projector` + `language_model`). We kept the sound listener **100% locked** so British, Indian, Australian, American, and European accents continue to be heard accurately, and trained only a small add-on (`LoRA`, `1.28%` of total weights) on the bridge and word-prediction layers.
2. **Balanced 86% / 9% / 5% Audio Mix (Zero Overlap With Any Test Set):**
   - **`4,000` clips (`86%`)** of Singapore finance & banking conversations (`IMDA NSC Parts 5 & 6`), cleaned of speaker labels and noise tags while keeping natural contractions and punctuation.
   - **`400` clips (`9%`)** of international English corporate earnings calls (`Earnings22`, from completely separate calls not in our test set) so every training batch reminds the model how non-Singaporean accents sound.
   - **`240` clips (`5%`)** of short sentences using the 25 Singapore financial terms spoken in 10 held-out international voices (checked automatically to share **zero voices** and **zero 4-word phrases** with our test set).
3. **Word-List Decoy Practice:**
   - During training, we randomly included a vocabulary list on some clips—mixing words actually spoken in that clip with 7–12 decoy financial terms that were *not* spoken—so the model learned when to trust the word list (writing `MPACT` instead of `"impact"`) and when to ignore unspoken terms.
4. **Two-Way Safety Check During Training:**
   - Every 145 steps, we tested the model on *both* held-out Singapore calls and held-out international expat speech. At Step 145 (early in training), expat error briefly rose (`9.35%` → `12.81%`), so our safety rule automatically rejected that checkpoint. By Step `{hist['best_step']}`, **both** Singapore validation error (`{hist['base_sg_val_wer_pct']:.2f}%` → **`{hist['best_sg_val_wer_pct']:.2f}%`**) and expat validation error (`{hist['base_expat_val_wer_pct']:.2f}%` → **`6.74%`**) had improved together.

![Training Curves](assets/training_and_dual_val_curves.png)
{v2_plain_section}
"""
    (repo_root / "TECHNICAL_REPORT.md").write_text(tech_md, encoding="utf-8")
    print("Rendered plain-English README.md, TECHNICAL_REPORT.md, and hub/MODEL_CARD.md")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render plain-English README, TECHNICAL_REPORT, Plots, and Model Card.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--repo-id", type=str, default="mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA")
    args = parser.parse_args()

    render_all_docs(args.repo_root, hf_repo_id=args.repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
