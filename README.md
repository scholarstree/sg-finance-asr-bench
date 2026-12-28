# `sg-finance-asr-bench`: Speech-to-Text for Singapore Banking, Finance & Mixed-Accent Teams

Off-the-shelf voice-to-text models run into two everyday problems in Singapore banking and finance:

1. **Local terms + fast Singaporean speech:** People naturally mix Singapore financial terms (`SORA`, `CPF`, `SGX`, `CICT`, `MPACT`, `MAS` rules) with fast Singaporean phrasing and Singlish words (`lah`, `leh`, `lor`, `kiasu`).
2. **Expat & international accents:** Singapore teams and client meetings include many non-Singaporean speakers (British, Indian, Australian, American, Hong Kong, and European English accents). A model trained *only* on casual Singlish ends up getting worse at international accents—and often breaks financial tickers into single letters (`CICT` → `"c i c t"`).

This repository tests **what actually works before training anything**, compares popular open models fairly, and trains a compact, business-friendly (`Apache-2.0`) model add-on on a single **NVIDIA RTX 3090 (24 GB)** graphics card:
- **Hugging Face Adapter:** [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA)
- **Hugging Face Standalone Merged Model:** [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged)

![Benchmark Comparison](assets/ablation_benchmark_bars.png)

---

## Plain-English Takeaways

1. **Giving an untouched model a vocabulary cheat-sheet ("word list") only gets you halfway.**
   - Handing a model a 25-word list of Singapore tickers and rules helps it spell acronyms (`76.1%` → `86.6%` caught on `Qwen3-ASR`), **but** does nothing to fix fast Singaporean conversations (`15.73%` → `16.26%` word error rate). On OpenAI's Whisper model, adding a word list actually made long calls worse (`21.59%` → `23.86%`) because the model got stuck repeating phrases.
2. **Existing public Singlish models break financial terms and expat accents.**
   - Testing `mjwong/whisper-large-v3-turbo-singlish` showed that while it picks up casual Singlish slang, it breaks tickers into spaced-out letters (`CICT` → `"c i c t"`), breaks dollar figures (`SGD 1,200,000` → `"sgd one 2 0 0 0 0 0"`), catches only **`23.7%`** of financial terms without a word list, and increases errors on international expat English from `11.8%` to **`15.8%`**.
3. **Our trained model (`Qwen3-ASR-0.6B-SG-Finance-LoRA`) gets the best score across all three tests.**
   - By locking the base model's core "ear" (its sound-listening layers) so it never forgets expat accents, and training only the sound-to-word bridge and text layers on a mix of Singapore banking calls and international financial speech:
     - **SG Financial Terms Caught:** Jumped from `76.08%` → **`92.47%`** (`344/372`), beating OpenAI's larger `Whisper-v3-Turbo + Word List` (`88.44%`).
     - **SG Finance Voice Notes Error Rate:** Dropped from `14.29%` (stock) and `9.17%` (+word list) down to **`7.94%`**.
     - **SG Banking Calls Error Rate:** Best overall at **`15.36%`** (nearly a third fewer errors than OpenAI Whisper's `21.59%`).
     - **Expat / International English Error Rate:** Stayed completely safe (**`11.03%`** without word list / **`11.73%`** with word list, compared to `11.25%` before training).

---

## Side-by-Side Scoreboard (1x NVIDIA RTX 3090)

- **Error Rate (%):** Percentage of words transcribed wrong (**lower is better**).
- **Financial Terms Caught (%):** Percentage of 25 Singapore tickers & rules spelled right (**higher is better**, out of 372 mentions).
- **Speed (x real-time):** Seconds of audio transcribed per 1 second of GPU time (**higher is faster**; `22x` = 1 minute of audio in ~2.7 seconds).

| Model & Setup | Size & License | SG Banking Calls Error Rate (%) ↓ | SG Finance Notes Error Rate (%) ↓ | SG Financial Terms Caught (%) ↑ | Expat English Error Rate (%) ↓ | Speed (x real-time) ↑ | GPU Memory (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Row 1: `openai/whisper-large-v3-turbo` (Out-of-the-box) | 0.8B (MIT) | 21.59% | 10.52% | 80.11% (`298/372`) | 11.79% | 88.4x | 1.55 |
| Row 2: `openai/whisper-large-v3-turbo` + Word List | 0.8B (MIT) | 23.86% | 8.76% | 88.44% (`329/372`) | 11.14% | 85.4x | 1.56 |
| Ext-1: `mjwong/whisper-large-v3-turbo-singlish` (Public Singlish) | 0.8B (MIT) | 20.96% | 61.38% | 23.66% (`88/372`) | 15.82% | 26.7x | 1.55 |
| Ext-2: `mjwong/whisper-large-v3-turbo-singlish` + Word List | 0.8B (MIT) | 19.84% | 16.34% | 86.29% (`321/372`) | 13.08% | 24.4x | 1.56 |
| Row 3: `Qwen/Qwen3-ASR-0.6B` (Out-of-the-box) | 0.6B (Apache-2.0) | 15.73% | 14.29% | 76.08% (`283/372`) | 11.25% | 22.9x | 1.68 |
| Row 4: `Qwen/Qwen3-ASR-0.6B` + Word List | 0.6B (Apache-2.0) | 16.26% | 9.17% | 86.56% (`322/372`) | 12.16% | 22.7x | 1.68 |
| **Row 5: `Qwen3-ASR-0.6B-SG-Finance-LoRA` (Ours, No Word List)** | 0.6B (Apache-2.0) | 15.77% | 9.76% | 84.68% (`315/372`) | 11.03% | 11.1x* | 2.48 |
| **Row 6: `Qwen3-ASR-0.6B-SG-Finance-LoRA` + Word List (Ours, Full)** | 0.6B (Apache-2.0) | 15.36% | 7.94% | 92.47% (`344/372`) | 11.73% | 10.8x* | 2.48 |

**Note on Speed: Rows 5 & 6 above were timed while running the add-on as a separate Python wrapper (`~11x`). Folding the add-on directly into the base weights (`.merge_and_unload()`, which `evals/eval_asr.py` and `mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged` now do automatically) runs at **`~21–23x` real-time** with identical accuracy.*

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
| **Training Mix** (`local_train_hybrid`) | `4,640` | `28.67h` | `4,000` Singapore finance/banking clips + `400` international finance clips + `240` financial-term clips in held-out voices | — |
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

model_id = "mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged"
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
