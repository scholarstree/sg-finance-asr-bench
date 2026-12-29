<div align="center">

# 🎙️ SGFinanceASRBench

**An open Singapore financial speech benchmark (`620` test clips across `3` accent & domain slices) and a multi-accent `0.6B` speech model (`Apache-2.0`) running at `21x` real-time locally with zero cloud audio uploads.**

<p align="center" style="line-height: 1.85;">
  <a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20(BF16)-Qwen3--ASR--0.6B--SG--Finance-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(39%20MB)-6366F1?style=flat-square"></a>
  <a href="https://huggingface.co/collections/mundasuto/singapore-financial-speech-asr-6b31d91afcb7fc2addec7e7c"><img alt="HF Collection" src="https://img.shields.io/badge/%F0%9F%97%82%EF%B8%8F%20Collection-SG%20Financial%20Speech-00A896?style=flat-square"></a>
  <a href="https://iampt.xyz/blog/sg-finance-asr-bench"><img alt="Blog Post" src="https://img.shields.io/badge/%E2%9C%8D%EF%B8%8F%20Blog-iampt.xyz-0F172A?style=flat-square"></a>
  <a href="https://github.com/scholarstree/sg-wealth-bench"><img alt="Sister Project" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Sister%20Project-SGWealthBench-059669?style=flat-square"></a>
  <a href="TECHNICAL_REPORT.md"><img alt="Technical Walkthrough" src="https://img.shields.io/badge/%F0%9F%93%96%20Walkthrough-How%20We%20Built%20It-334155?style=flat-square"></a>
</p>

<p align="center" style="line-height: 1.85;">
  <img alt="3 Accent Slices" src="https://img.shields.io/badge/%F0%9F%8F%86%203%20Accent%20Slices-620%20Clips%20(%231%20Overall)-00A896?style=flat-square&labelColor=1E293B">
  <img alt="SG Finance Terms" src="https://img.shields.io/badge/%F0%9F%8E%AF%20SG%20Finance%20Terms-92.5%25%20Caught%20(344%2F372)-1A73E8?style=flat-square&labelColor=1E293B">
  <img alt="Merged Speed" src="https://img.shields.io/badge/%E2%9A%A1%20Merged%20Speed-21.1x%20Real--Time%20(2.4%20GB%20VRAM)-059669?style=flat-square&labelColor=1E293B">
  <a href="LICENSE"><img alt="Code License" src="https://img.shields.io/badge/%F0%9F%93%9C%20Code%20%26%20Models-Apache--2.0-64748B?style=flat-square"></a>
</p>

<p align="center">
  <a href="#-key-highlights">🔥 Highlights</a> ·
  <a href="#-download-models-hugging-face">📦 Models</a> ·
  <a href="#-listen--compare-real-audio-samples-across-models">🎧 Audio Samples</a> ·
  <a href="#️-method--findings">🏗️ Method</a> ·
  <a href="#-benchmark-leaderboard">🏆 Leaderboard</a> ·
  <a href="#-quickstart">🚀 Quickstart</a> ·
  <a href="#-current-limitations-v10--whats-planned-for-v20">🚧 Limitations &amp; v2.0</a> ·
  <a href="https://iampt.xyz/blog/sg-finance-asr-bench">✍️ Blog Post</a> ·
  <a href="TECHNICAL_REPORT.md">📖 Technical Report</a>
</p>

<img src="assets/ablation_benchmark_bars.png?v=3" alt="SGFinanceASRBench Benchmark Overview" width="100%">

</div>

---

## 🔥 Key Highlights

- 🥇 **#1 Across All 3 Test Slices (`620` Clips · `4` Model Families):** [`Qwen3-ASR-0.6B-SG-Finance`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged) outperforms `OpenAI Whisper-Large-v3-Turbo` (`0.8B`), `mjwong/whisper-large-v3-turbo-singlish`, and stock `Qwen3-ASR-0.6B` on Singapore banking calls (**`15.36%`** error vs. `21.59%` on Whisper), Singapore financial voice notes (**`7.94%`** error), and international expat English (**`11.03%`**).
- 🎯 **`92.47%` Singapore Financial Terms Caught (`344/372`):** Accurately transcribes `SORA`, `CICT`, `MPACT`, `SGX`, `S-REIT`, `DPU`, `MAS Notice 626`, `FAA-N16`, `CPF`, `SRS`, and `T-bill`, up from `76.08%` out-of-the-box and ahead of `Whisper-Turbo + Word List` (`88.44%`).
- 🌍 **Expat Accent Retention:** Freezing the base audio encoder (`model.audio_tower`) while training on an `86% / 9% / 5%` multi-accent mix keeps British, Indian, Australian, American, and European English error steady (**`11.03%`–`11.73%`** vs. `11.25%` untuned), avoiding the `+4.0%` regression seen on Singlish-only models.
- ⚡ **Compact & Local (`Apache-2.0` · `21.1x` Real-Time):** Available as a **`39 MB` LoRA adapter** or a **standalone `1.5 GB` BF16 merged model** that transcribes 1 minute of audio in under 3 seconds using `< 2.4 GB` VRAM.

---

## 💡 Why We Built This

Off-the-shelf speech models run into two recurring issues in Singapore banking, wealth management, and customer-service calls:

1. **🏦 Local financial terms + fast Singaporean speech:**  
   Advisors and clients mix Singapore financial terms (`SORA`, `CPF`, `SGX`, `CICT`, `MPACT`, `MAS` rules) with fast Singaporean phrasing and Singlish words (`lah`, `leh`, `lor`, `kiasu`). Stock models mishear tickers (`MPACT` → `"impact"` or `"mpeg"`) and drop Singlish particles.
2. **🌍 Expat & international accents in the same call:**  
   Singapore teams and client meetings include British, Indian, Australian, American, Hong Kong, and European English speakers. Models trained *only* on casual Singlish degrade on international accents (`11.8%` → **`15.8%`** error) and split tickers into single letters (`CICT` → `"c i c t"`).

Because of banking secrecy and data residency rules, **private client audio cannot be sent to a cloud API**. **`SGFinanceASRBench`** provides a **zero-leakage 3-slice benchmark** and a **compact single-GPU local model (`Apache-2.0`)** that pairs with [**`SGWealthBench`**](https://github.com/scholarstree/sg-wealth-bench).

---

## 📦 Download Models (Hugging Face)

Both Hugging Face repositories are live, cross-linked in the [**Singapore Financial Speech (ASR) Collection**](https://huggingface.co/collections/mundasuto/singapore-financial-speech-asr-6b31d91afcb7fc2addec7e7c), and verified on all `620` test clips:

| Asset / Format | Hugging Face Link | Size | 📞 SG Calls Error ↓ | 📈 SG Notes Error ↓ | 🎯 Terms Caught ↑ | 🌍 Expat Error ↓ | Speed ↑ | Best For |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 🤗 **Standalone `BF16` Merged** | [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged) | `1.5 GB` | **`15.36%`** | **`7.94%`** | **`92.47%`** | **`11.03%` / `11.73%`** | **`~21–23x`** | Production `Transformers` (zero `peft` needed) |
| 🧩 **`LoRA` Adapter Add-On** | [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA) | **`39 MB`** | **`15.36%`** | **`7.94%`** | **`92.47%`** | **`11.03%` / `11.73%`** | **`~21–23x`*** | Multi-adapter serving & lightweight storage |

*\*Merging the `39 MB` add-on into `Qwen/Qwen3-ASR-0.6B-hf` via `.merge_and_unload()` restores full `~21–23x` real-time speed with zero accuracy change.*

---

## 🎧 Listen & Compare: Real Audio Samples Across Models

Listen to 6 held-out test clips across all three benchmark slices alongside the human ground truth and four models *(press **▶ Play** directly inline on the [**Hugging Face Model Card**](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA) or open the local `.mp3` files in [`assets/samples/`](assets/samples/))*:

### 🏦 Category 1: Singapore Financial Terms & Mixed Accents (`Slice B` — Synthetic Multi-Voice Office Notes)

| 🎧 Sample & Source | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Wealth REITs + Singlish** *(en-SG)*<br>[🔊 Audio (0:05)](assets/samples/sample_01_wealth_reit_singlish.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"Client feels **MPACT DPU** recovery quite slow **leh**, asking if should switch half into **CICT**."* | `...feels` **`mpeg`** `dpu recovery quite slow` **`there`** `...into cict` | `...feels` **`mpeg d p u`** `recovery quite slow` **`there`** `...into` **`c i c t`** | `...feels` **`mpec dp`** `recovery quite slow` **`there`** `...into cict` | **`client feels mpact dpu recovery quite slow leh asking if should switch half into cict`** |
| **2. SORA Swap Desk** *(en-IN)*<br>[🔊 Audio (0:06)](assets/samples/sample_02_sora_swap_desk.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"**SORA swap** spreads **tightened** 12 **bps QoQ** while **SGD** liquidity stayed ample onshore."* | **`sodaswap`** `spreads tightened 12 bps` **`coq`** `...` | **`soda swap`** `spreads tighten 12` **`b p s co q`** `while` **`s g d`** `...` | `sora swap spreads` **`titan`** `12 bps` **`coq`** `...` *(no list)* | **`sora swap spreads tightened 12 bps qoq while sgd liquidity stayed ample onshore`** |
| **3. SORA vs. SGX S-REIT Yield** *(en-GB)*<br>[🔊 Audio (0:07)](assets/samples/sample_03_sora_sgx_sreit.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"Three-month **SORA** at 2.9% leaves a 220 **bps** pickup on **SGX S-REIT DPU** distributions."* | `3` **`months or a`** `2.9%... on sgx` **`sreet`** `dpu distributions` | `3 month` **`solar`** `at 2.9% leaves a 220` **`b p s`** `pickup on` **`s g x s read d p u`** `...` | `3` **`months saw a`** `2.9%... on sgx` **`sri`** `dpu...` *(no list)* | **`3 month sora at 2.9% leaves a 220 bps pickup on sgx s-reit dpu distributions`** |
| **4. Ticker Sound-Alike + Mall** *(en-GB)*<br>[🔊 Audio (0:05)](assets/samples/sample_04_mpact_vivocity_nav.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"**MPACT** trades at a 14% discount to **NAV** despite steady **VivoCity** rental reversions."* | **`mpac`** `trades at a 14% discount to nav despite steady vivocity...` | **`impact`** `trades at a 14% discount to` **`n a v`** `despite steady vivocity...` | **`impact`** `trades at a 14% discount to nav despite steady` **`vivo city`** `...` | **`mpact trades at a 14% discount to nav despite steady vivocity rental reversions`** |

### 📞 Category 2: Real Human Singapore Banking Calls (`Slice A` — `IMDA NSC`)

| 🎧 Sample & Source | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **5. Real SG Customer Call** *(Real Human)*<br>[🔊 Audio (0:16)](assets/samples/sample_05_sg_customer_call.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"...can I have your full name and contact number for record purpose? Sure, my name is Sam, Sam Tan. Okay, my contact number is 9 7 8 2 7 7 7 7."* | `...9782 7777` **`thank you so much`** *(invented ending (+list))* | `...my name is sam sam tan` **`here`** `my contact number is 9782 7777` | **`between the 2`** `...sure` **`ah`** `my name is` **`ah`** `sam sam tan` **`here`** `...` **`thank you so`** | **`...sure my name is sam sam tan okay my contact number is 9 7 8 2 7 7 7 7`** |

### 🌍 Category 3: Real Human Expat / International Finance Calls (`Slice C` — `Earnings22`)

| 🎧 Sample & Source | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6. European Earnings Call (EBITDA)** *(Real Human)*<br>[🔊 Audio (0:08)](assets/samples/sample_06_expat_earnings_ebitda.mp3) · [🤗 Play on HF](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA#-listen--compare-real-audio-samples-across-models) | *"We came out at the high end of our pre-release numbers with 257 million Euro adjusted **EBITDA** or a 47% margin."* | `...257 million euro adjusted` **`ebda`** `or a 47% margin` | `...257 million euro adjusted` **`e b d a`** `or a 47% margin` | `...257 million euro adjusted` **`ebda`** `or a 47% margin` | **`we came out at the high end of our pre release numbers with 257 million euro adjusted ebitda or a 47% margin`** |

---

## 🏗️ Method & Findings

<img src="assets/architecture_overview.png?v=3" alt="SGFinanceASRBench Architecture Overview" width="100%">

- **⚠️ A word list alone only gets you halfway:**  
  Passing a 25-term Singapore vocabulary prompt improves acronym recall (`76.1%` → `86.6%` on `Qwen3-ASR`), **but** does not improve spontaneous Singaporean calls (`15.73%` → `16.26%` error). On `Whisper-v3-Turbo`, adding a word list degraded long calls (`21.59%` → `23.86%`) due to phrase repetition loops.
- **❌ Singlish-only models hurt financial terms and expat accents:**  
  `mjwong/whisper-large-v3-turbo-singlish` handles casual Singlish well, but splits tickers into spaced letters (`CICT` → `"c i c t"`), breaks dollar amounts (`SGD 1,200,000` → `"sgd one 2 0 0 0 0 0"`), catches only **`23.7%`** of financial terms without a word list, and raises expat English error from `11.8%` to **`15.8%`**.
- **✅ Frozen audio encoder + `86 / 9 / 5` multi-accent LoRA wins all three slices:**  
  Keeping `Qwen3-ASR-0.6B`'s audio encoder (`model.audio_tower`) **100% frozen** preserves international accents, while training a `1.28%` LoRA adapter (`r=16`) on the projector and language model with decoy word-list practice lifts financial terms caught to **`92.47%`** and lowers Singapore banking call error to **`15.36%`**.

---

## 🏆 Benchmark Leaderboard

- **📉 Error Rate (%):** Percentage of words transcribed wrong (**lower is better**).
- **🎯 Financial Terms Caught (%):** Percentage of 25 Singapore tickers & rules spelled right (**higher is better**, out of `372` mentions).
- **⚡ Speed (x real-time):** Seconds of audio transcribed per 1 second of GPU time (**higher is faster**; `22x` = 1 minute of audio in ~2.7 seconds).

| Model & Setup | Size & License | SG Banking Calls Error Rate (%) ↓ | SG Finance Notes Error Rate (%) ↓ | SG Financial Terms Caught (%) ↑ | Expat English Error Rate (%) ↓ | Speed (x real-time) ↑ | GPU Memory (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ⚪ `openai/whisper-large-v3-turbo` (Out-of-the-box) | 0.8B · MIT | 21.59% | 10.52% | 80.11% (`298/372`) | 11.79% | 88.4x | 1.55 |
| ⚪ `openai/whisper-large-v3-turbo` + Word List | 0.8B · MIT | 23.86% | 8.76% | 88.44% (`329/372`) | 11.14% | 85.4x | 1.56 |
| 🟠 `mjwong/whisper-large-v3-turbo-singlish` (Public Singlish) | 0.8B · MIT | 20.96% | 61.38% | 23.66% (`88/372`) | 15.82% | 26.7x | 1.55 |
| 🟠 `mjwong/whisper-large-v3-turbo-singlish` + Word List | 0.8B · MIT | 19.84% | 16.34% | 86.29% (`321/372`) | 13.08% | 24.4x | 1.56 |
| 🔵 `Qwen/Qwen3-ASR-0.6B` (Out-of-the-box) | 0.6B · Apache-2.0 | 15.73% | 14.29% | 76.08% (`283/372`) | 11.25% | 22.9x | 1.68 |
| 🔵 `Qwen/Qwen3-ASR-0.6B` + Word List | 0.6B · Apache-2.0 | 16.26% | 9.17% | 86.56% (`322/372`) | 12.16% | 22.7x | 1.68 |
| 🟣 **`Qwen3-ASR-0.6B-SG-Finance-LoRA` (Ours, No Word List)** | 0.6B · Apache-2.0 | 15.77% | 9.76% | 84.68% (`315/372`) | 11.03% | 11.1x* | 2.48 |
| 🟢 **`Qwen3-ASR-0.6B-SG-Finance-LoRA` + Word List (Ours, Full)** | 0.6B · Apache-2.0 | 15.36% | 7.94% | 92.47% (`344/372`) | 11.73% | 10.8x* | 2.48 |

*⚡ Note on Speed: Our trained rows above were timed while running the add-on as an unmerged Python wrapper (`~11x`). Folding the add-on directly into the base weights (`.merge_and_unload()`, used by `evals/eval_asr.py` and [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged)) runs at **`~21–23x` real-time** with identical accuracy. For training loss & dual-accent validation curves, see [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).*

---

## 🛡️ Fair Test Splits (Zero Overlap Between Training & Testing)

Every audio clip is stored at `16 kHz` and checked by an automated script ([`data_pipeline/verify_no_leakage.py`](data_pipeline/verify_no_leakage.py)) to guarantee **zero shared audio files, zero shared speakers/calls, and zero shared sentences** between training and testing:

| 📁 Dataset Split | 🎞️ Clips | ⏱️ Hours | 📦 What Is Inside | 🔒 Overlap With Training |
| :--- | :---: | :---: | :--- | :---: |
| **Training Mix** (`local_train_hybrid`) | `4,640` | `28.67h` | `4,000` Singapore finance/banking clips + `400` international finance clips + `240` financial-term clips in held-out voices | — |
| **Validation Checks** (`local_val` + `local_val_expat`) | `300 + 60` | `2.15h` | Held-out Singapore & international clips checked during training | — |
| **📞 Test 1: SG Banking Calls** (`Slice A`) | `400` | `2.69h` | Official test splits of `IMDA NSC Parts 5 & 6` (finance & banking telephone/discussion audio) | **`0` shared audio or text** ✅ |
| **📈 Test 2: SG Finance Notes** (`Slice B`) | `120` | `0.23h` | Multi-voice dictation with realistic office echo & background noise (`372` mentions across 25 SG financial terms) | **`0` shared voices, audio, or 4-word phrases** ✅ |
| **🌍 Test 3: Expat English Check** (`Slice C`) | `100` | `0.20h` | International corporate earnings call clips (`Earnings22`) | **`0` shared calls or speakers** ✅ |

---

## 🚀 Quickstart

### 1️⃣ Use the Published Model in Python (`Transformers`)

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
    audio="assets/samples/sample_01_wealth_reit_singlish.mp3",
    prompt=word_list,
    language="en",
).to(model.device, model.dtype)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], return_format="transcription_only"))
```

### 2️⃣ Reproduce Everything Locally (`uv` + Python 3.12)

```bash
# Clone & install packages + run unit tests
git clone https://github.com/scholarstree/sg-finance-asr-bench.git
cd sg-finance-asr-bench
uv sync --python 3.12
uv run pytest

# 1. Stream bounded audio splits (< 2.1 GB local disk) & verify zero train/test overlap
uv run python -m data_pipeline.build_entity_stress_set
uv run python -m data_pipeline.stream_mnsc_subsets
uv run python -m data_pipeline.build_expat_replay_and_carriers
uv run python -m data_pipeline.verify_no_leakage

# 2. Run baseline benchmarks (Whisper-Turbo, Public Singlish Whisper, Stock Qwen3-ASR)
uv run python -m baselines.run_pre_finetune_gate
uv run python -m baselines.run_external_singlish_baseline

# 3. Train our lightweight add-on (~35 mins on RTX 3090) & run post-training tests
uv run python -m train.train_qwen3_asr_lora

# 4. Open the side-by-side browser comparison app
uv run python -m hub.app_gradio --port 7860
```

---

## 🚧 Current Limitations (`v1.0`) & What's Planned for `v2.0`

| What `v1.0` Covers Today | What We Plan for `v2.0` |
| :--- | :--- |
| **1. English & Singlish financial speech (`16 kHz`)** (English + Singlish particles like `lah`/`leh`/`lor` + SG tickers & MAS rules). | **Code-switched Mandarin / Malay / Tamil:** Add mixed-language Singapore client calls (English + Mandarin wealth terms) without losing expat English accuracy. |
| **2. Single-turn clips (`≤ 30s`) without speaker labels** (transcribes audio accurately, without separating "Advisor" vs. "Client"). | **Speaker diarization + long-call streaming:** Pair with local diarization to output timestamped `[Advisor]` / `[Client]` transcripts ready for [`SGWealthBench`](https://github.com/scholarstree/sg-wealth-bench) CRM compliance checks. |
| **3. `25`-term core SG banking & REIT glossary** (`SORA`, `CICT`, `MPACT`, `MAS Notice 626`, `FAA-N16`, `CPF`, `SRS`, `T-bill`). | **Expanded SGX & private-wealth vocabulary:** Cover full STI constituents, SGX bond issuers, structured notes, and dynamic per-client portfolio word lists. |
| **4. Synthetic multi-voice office clips for `Slice B`** (`120` clips with simulated room echo & background noise). | **Real human multi-accent financial readings:** Record or source Apache-2.0 human voice-note benchmarks across Singaporean and expat speakers. |

---

## 🗂️ Project Map & Licensing

- [`data_pipeline/`](data_pipeline/) — Bounded 16 kHz audio streamers (`stream_mnsc_subsets.py`), multi-voice SG entity stress builder (`build_entity_stress_set.py`), expat replay builder (`build_expat_replay_and_carriers.py`), and zero-leakage auditor (`verify_no_leakage.py`).
- [`evals/`](evals/) — Deterministic Singlish & SG financial text normalizer (`normalizer.py`), 25-term entity scorer (`entity_metrics.py`), and unified GPU evaluator (`eval_asr.py`).
- [`baselines/`](baselines/) — Pre-fine-tuning runners for `Whisper-Large-v3-Turbo`, `mjwong/whisper-large-v3-turbo-singlish`, and stock `Qwen3-ASR-0.6B`.
- [`train/`](train/) — Frozen-ear LoRA trainer (`train_qwen3_asr_lora.py`), Gemini-style `@2x` Retina chart renderer (`plot_results.py`), and doc generator (`render_docs.py`).
- [`hub/`](hub/) — Hugging Face publisher (`push_to_hf.py`), Model Card (`MODEL_CARD.md`), and side-by-side Gradio comparison app (`app_gradio.py`).
- **Licenses:** Source code and trained [`Qwen3-ASR-0.6B-SG-Finance`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged) weights are licensed under [**Apache-2.0**](LICENSE). Singapore speech training/test audio derives from the IMDA National Speech Corpus (`MERaLiON/Multitask-National-Speech-Corpus-v1`, [Singapore Open Data Licence](https://data.gov.sg/open-data-licence)); international earnings clips derive from `distil-whisper/earnings22` (`CC-BY-SA-4.0`). Independent open research release; not affiliated with MAS, ABS, SGX, IMDA, or any bank.

---

## 📖 Citation

```bibtex
@misc{sgfinanceasrbench2026,
  title  = {SGFinanceASRBench: Multi-Accent Speech Recognition for Singapore Banking and Finance},
  author = {SGFinanceASRBench Contributors},
  year   = {2026},
  url    = {https://github.com/scholarstree/sg-finance-asr-bench}
}
```
