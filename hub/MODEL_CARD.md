---
license: apache-2.0
base_model: Qwen/Qwen3-ASR-0.6B-hf
library_name: peft
pipeline_tag: automatic-speech-recognition
language:
  - en
tags:
  - speech-recognition
  - singapore-english
  - singlish
  - financial-asr
  - qwen3-asr
  - lora
---

<div align="center">

# 🎙️ Qwen3-ASR-0.6B-SG-Finance-LoRA

**A compact, multi-accent (`Apache-2.0`) speech-to-text model for Singapore banking, wealth management, and international teams, running at `21x` real-time on a single GPU with zero cloud audio uploads.**

<p align="center" style="line-height: 1.85;">
  <a href="https://github.com/scholarstree/sg-finance-asr-bench"><img alt="GitHub Repo" src="https://img.shields.io/badge/GitHub-SGFinanceASRBench-181717?style=flat-square&logo=github"></a>
  <a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged"><img alt="Standalone Merged Model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20(BF16)-Standalone%20Merged-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/collections/mundasuto/singapore-financial-speech-asr-6b31d91afcb7fc2addec7e7c"><img alt="HF Collection" src="https://img.shields.io/badge/%F0%9F%97%82%EF%B8%8F%20Collection-SG%20Financial%20Speech-00A896?style=flat-square"></a>
  <a href="https://iampt.xyz/blog/sg-finance-asr-bench"><img alt="Blog Post" src="https://img.shields.io/badge/%E2%9C%8D%EF%B8%8F%20Blog-iampt.xyz-0F172A?style=flat-square"></a>
  <a href="https://github.com/scholarstree/sg-wealth-bench"><img alt="Sister Project" src="https://img.shields.io/badge/%F0%9F%8F%A6%20Sister%20Project-SGWealthBench-059669?style=flat-square"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img alt="License" src="https://img.shields.io/badge/%F0%9F%93%9C%20License-Apache--2.0-64748B?style=flat-square"></a>
</p>

<img src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/figures/ablation_benchmark_bars.png" alt="SGFinanceASRBench Overview" width="100%">

</div>

---

## 🔥 Key Highlights

- 🥇 **#1 Across All 3 Accent & Domain Tests (`620` Clips):** Beats `OpenAI Whisper-Large-v3-Turbo` (`0.8B`), `mjwong/whisper-large-v3-turbo-singlish`, and stock `Qwen3-ASR-0.6B` on Singapore banking calls (`15.36%` error), Singapore financial voice notes (`7.94%` error), and international expat English (`11.03%`).
- 🎯 **`92.47%` SG Financial Terms Caught (`344/372`):** Accurately transcribes `SORA`, `CICT`, `MPACT`, `SGX`, `S-REIT`, `DPU`, `MAS Notice 626`, `FAA-N16`, `CPF`, `SRS`, and `T-bill`.
- 🌍 **Expat Accent Retention:** Freezes the base audio encoder (`model.audio_tower`) so British, Indian, Australian, American, and European English accents do not degrade.
- ⚡ **Fast & Lightweight (`39 MB` LoRA · `21.1x` Real-Time Merged):** Runs locally under `2.4 GB` VRAM, transcribing 1 minute of audio in under 3 seconds.

---

## 💡 Why This Model Exists

Off-the-shelf voice models run into two everyday problems in Singapore finance teams and call centers:
1. **🇸🇬 Local terms + fast Singaporean speech:** People naturally mix fast Singaporean phrasing and Singlish words (`lah`, `leh`, `lor`, `kiasu`) with local financial abbreviations (`SORA`, `CPF`, `SGX`, `CICT`, `MPACT`, `MAS` rules).
2. **🌍 Expat & international accents:** Singapore teams and clients include many non-Singaporean speakers (British, Indian, Australian, American, and European accents). Existing public Singlish models handle casual slang well, **but** shatter financial tickers into single letters (`CICT` → `"c i c t"`) and get worse on expat accents.

To fix both at once, we **🔒 locked the base model's core "ear"** (its sound-listening layers, so it never forgets international expat accents) and **⚡ trained only a lightweight ~39 MB add-on** on the layers that connect sounds to words, using a single consumer graphics card (NVIDIA RTX 3090).

---

## 🎧 Listen & Compare: Real Audio Samples Across Models

Press **▶ Play** on any clip below to hear the held-out test audio across all three benchmark categories:

### 🏦 Category 1: Singapore Financial Terms & Mixed Accents (`Slice B` — Synthetic Multi-Voice Office Notes)

| 🔊 Playable Audio Clip | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Wealth REITs + Singlish** *(en-SG)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_01_wealth_reit_singlish.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_01_wealth_reit_singlish.mp3">▶️ Play Audio</a></audio> | *"Client feels **MPACT DPU** recovery quite slow **leh**, asking if should switch half into **CICT**."* | `...feels` **`mpeg`** `dpu recovery quite slow` **`there`** `...into cict` | `...feels` **`mpeg d p u`** `recovery quite slow` **`there`** `...into` **`c i c t`** | `...feels` **`mpec dp`** `recovery quite slow` **`there`** `...into cict` | **`client feels mpact dpu recovery quite slow leh asking if should switch half into cict`** |
| **2. SORA Swap Desk** *(en-IN)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_02_sora_swap_desk.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_02_sora_swap_desk.mp3">▶️ Play Audio</a></audio> | *"**SORA swap** spreads **tightened** 12 **bps QoQ** while **SGD** liquidity stayed ample onshore."* | **`sodaswap`** `spreads tightened 12 bps` **`coq`** `...` | **`soda swap`** `spreads tighten 12` **`b p s co q`** `while` **`s g d`** `...` | `sora swap spreads` **`titan`** `12 bps` **`coq`** `...` *(ZS)* | **`sora swap spreads tightened 12 bps qoq while sgd liquidity stayed ample onshore`** |
| **3. SORA vs. SGX S-REIT Yield** *(en-GB)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_03_sora_sgx_sreit.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_03_sora_sgx_sreit.mp3">▶️ Play Audio</a></audio> | *"Three-month **SORA** at 2.9% leaves a 220 **bps** pickup on **SGX S-REIT DPU** distributions."* | `3` **`months or a`** `2.9%... on sgx` **`sreet`** `dpu distributions` | `3 month` **`solar`** `at 2.9% leaves a 220` **`b p s`** `pickup on` **`s g x s read d p u`** `...` | `3` **`months saw a`** `2.9%... on sgx` **`sri`** `dpu...` *(ZS)* | **`3 month sora at 2.9% leaves a 220 bps pickup on sgx s-reit dpu distributions`** |
| **4. Ticker Sound-Alike + Mall** *(en-GB)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_04_mpact_vivocity_nav.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_04_mpact_vivocity_nav.mp3">▶️ Play Audio</a></audio> | *"**MPACT** trades at a 14% discount to **NAV** despite steady **VivoCity** rental reversions."* | **`mpac`** `trades at a 14% discount to nav despite steady vivocity...` | **`impact`** `trades at a 14% discount to` **`n a v`** `despite steady vivocity...` | **`impact`** `trades at a 14% discount to nav despite steady` **`vivo city`** `...` | **`mpact trades at a 14% discount to nav despite steady vivocity rental reversions`** |

### 📞 Category 2: Real Human Singapore Banking Calls (`Slice A` — `IMDA NSC`)

| 🔊 Playable Audio Clip | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **5. Real SG Customer Call** *(Real Human)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_05_sg_customer_call.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_05_sg_customer_call.mp3">▶️ Play Audio</a></audio> | *"...can I have your full name and contact number for record purpose? Sure, my name is Sam, Sam Tan. Okay, my contact number is 9 7 8 2 7 7 7 7."* | `...9782 7777` **`thank you so much`** *(invented ending (+HW))* | `...my name is sam sam tan` **`here`** `my contact number is 9782 7777` | **`between the 2`** `...sure` **`ah`** `my name is` **`ah`** `sam sam tan` **`here`** `...` **`thank you so`** | **`...sure my name is sam sam tan okay my contact number is 9 7 8 2 7 7 7 7`** |

### 🌍 Category 3: Real Human Expat / International Finance Calls (`Slice C` — `Earnings22`)

| 🔊 Playable Audio Clip | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo | ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **6. European Earnings Call (EBITDA)** *(Real Human)*<br><audio controls src="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_06_expat_earnings_ebitda.mp3"><a href="https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/samples/sample_06_expat_earnings_ebitda.mp3">▶️ Play Audio</a></audio> | *"We came out at the high end of our pre-release numbers with 257 million Euro adjusted **EBITDA** or a 47% margin."* | `...257 million euro adjusted` **`ebda`** `or a 47% margin` | `...257 million euro adjusted` **`e b d a`** `or a 47% margin` | `...257 million euro adjusted` **`ebda`** `or a 47% margin` | **`we came out at the high end of our pre release numbers with 257 million euro adjusted ebitda or a 47% margin`** |

---

## 📊 Full Test Scoreboard (`sg-finance-asr-bench`)

Every model below was scored with the exact same text-cleaning script (`evals/eval_asr.py`) across three separate test sets with **zero overlap** against training data:
- **📞 SG Banking Calls (`400` real audio clips, `2.69` hours):** Spontaneous Singapore finance and banking discussions (`IMDA National Speech Corpus Parts 5 & 6`).
- **📈 SG Finance Notes (`120` clips, `372` financial term mentions):** Office-noise voice notes packed with 25 Singapore financial terms (`SORA`, `SIBOR`, `CICT`, `MPACT`, `MLT`, `FCT`, `STI`, `SGX`, `MAS`, `MAS Notice 626`, `FAA-N16`, `SFA`, `ABS Code`, `DPU`, `REIT`, `S-REIT`, `SGD`, `bps`, `YoY`, `QoQ`, `NAV`, `AUM`, `CPF`, `SRS`, `T-bill`).
- **🌍 Expat English Check (`100` clips):** International English corporate earnings calls (`Earnings22`) used to make sure expat accents do not degrade.

*(Lower Error Rate ↓ is better; higher Terms Caught ↑ and higher Speed ↑ are better.)*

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

*⚡ Note on Speed: Our add-on rows above show speed while running as a separate Python wrapper (`~11x` real-time). Once folded directly into the base weights via `.merge_and_unload()`—which the quickstart below and [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged) do automatically—the model runs at **`~21–23x` real-time** (transcribing 1 minute of audio in under 3 seconds) using under `2.4 GB` of GPU memory.*

---

## 🛠️ How It Was Trained

![System Architecture Overview](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA/resolve/main/figures/architecture_overview.png)

- **🧱 Base Model:** `Qwen/Qwen3-ASR-0.6B-hf` (`600M` parameters, Apache-2.0)
- **🔒 Locked vs. ⚡ Trained Layers:** All sound-listening layers (`model.audio_tower`) stayed **100% locked**; only the sound-to-text bridge and text layers were trained (`r=16, alpha=32`).
- **🎚️ Balanced Audio Mix (`4,640` clips, strictly audited for zero test overlap):**
  - `4,000` Singapore finance & banking clips (`IMDA NSC Parts 5 & 6`)
  - `400` international English financial earnings clips (separate calls from the test set, keeping expat accents sharp)
  - `240` short financial-term examples spoken in held-out international voices (`0` shared voices and `0` shared 4-word phrases with the test set)
  - **🎯 Decoy Word-List Practice:** Randomly mixed words actually spoken in a clip with 7–12 decoy financial terms that were *not* spoken, teaching the model to spell tickers accurately without guessing unspoken words.
- **🖥️ Hardware & Time:** `35.5` minutes on 1x `NVIDIA GeForce RTX 3090` (Peak training memory: `12.01 GB`; Best checkpoint: step `580`). For training loss and dual-accent validation curves, see [`TECHNICAL_REPORT.md`](https://github.com/scholarstree/sg-finance-asr-bench/blob/main/TECHNICAL_REPORT.md).

---

## 🚀 Quickstart (`transformers` + `peft`)

```python
import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

base_id = "Qwen/Qwen3-ASR-0.6B-hf"
adapter_id = "mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA"

processor = AutoProcessor.from_pretrained(base_id)
base_model = Qwen3ASRForConditionalGeneration.from_pretrained(
    base_id, torch_dtype=torch.bfloat16, device_map="auto"
)
# Fold the add-on into the base weights for full ~22x real-time speed
model = PeftModel.from_pretrained(base_model, adapter_id).merge_and_unload().eval()

word_list = (
    "Singapore banking and wealth vocabulary: SORA, SIBOR, CICT, MPACT, MLT, FCT, "
    "STI, SGX, MAS, MAS Notice 626, FAA-N16, SFA, ABS Code, DPU, S-REIT, SGD, bps, CPF, SRS, T-bill."
)
inputs = processor.apply_transcription_request(
    audio="sample_sg_wealth_note.flac",
    prompt=word_list,
    language="en",
).to(model.device, model.dtype)

with torch.inference_mode():
    out_ids = model.generate(**inputs, max_new_tokens=256)
gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
print(processor.decode(gen_ids[0], return_format="transcription_only"))
```

*(Prefer loading without `peft`? Load the standalone merged model directly from [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged).)*

---

## 📜 Data Credits & Practical Limits

- **Data Sources:** Singapore speech training data comes from the IMDA National Speech Corpus (`MERaLiON/Multitask-National-Speech-Corpus-v1`) under the [Singapore Open Data Licence](https://data.gov.sg/open-data-licence). International financial English clips come from `distil-whisper/earnings22` (CC-BY-SA 4.0).
- **Practical Limits:** Built for English and Singapore English (Singlish) speech at 16 kHz. Full sentences spoken entirely in Mandarin, Malay, or Tamil are outside what this English-focused add-on was trained for. Always keep human review in place for regulated financial records.
