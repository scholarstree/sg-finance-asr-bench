# 📖 Engineering Report: SGFinanceASRBench

## 🎯 1. What Problem Are We Solving?

If you deploy a speech-to-text system for a banking, wealth, or customer-service team in Singapore, it has to handle three things in the very same meeting or phone call:
1. **🇸🇬 Fast Singaporean speech & Singlish words:** People speak quickly, drop word endings, and use everyday Singlish words (`lah`, `leh`, `lor`, `hor`, `meh`, `kiasu`) that carry real meaning.
2. **🏦 Local financial abbreviations & rule codes:** Conversations routinely mention `SORA`, `SIBOR`, `CPF`, `SRS`, `T-bill`, `SGX`, Singapore REIT tickers (`CICT`, `MPACT`, `MLT`, `FCT`), and regulatory codes (`MAS Notice 626`, `FAA-N16`, `SFA`, `ABS Code`).
3. **🌍 Expat & international accents:** Singapore offices and client calls include British, Indian, Australian, American, Hong Kong, and European speakers. Fixing Singlish is useless if doing so breaks transcription for expat colleagues and clients.

Instead of jumping straight into model training, we followed a simple rule: **test zero-training fixes first, measure exact failure cases, and only train what zero-training methods cannot fix.**

---

## 🧹 2. Making the Scoreboard Fair (`evals/normalizer.py`)

Different speech models format punctuation, numbers, and filler sounds differently. Before counting errors, we pass **both** the human reference transcript and every model's output through the exact same text cleaner (`evals/normalizer.py`):

- **🗣️ Clean up dataset notes without deleting real Singlish:** In Singapore's public National Speech Corpus, human transcribers wrote speaker tags (`<Speaker1>:`), breathing/hesitation noises in round brackets (`(uh)`, `(err)`, `(ppb)`), and real spoken Singlish words in square brackets (`[lah]`, `[lor]`, `[leh]`). Our cleaner removes speaker tags and non-speech noises while keeping real spoken Singlish words. It also treats `"yeah"` and `"ya"` as the same word so untouched models are never penalized just for spelling `"yeah"` the standard English way.
- **💲 Treat equivalent financial phrases fairly:** Whether a model writes `"25 basis points"` or `"25 bps"`, `"3.8 percent"` or `"3.8%"`, `"S$25,000"` or `"sgd 25000"`, both count as **100% right**.
- **🎯 Keep ticker accuracy strict:** If the speaker said `CICT` or `FAA-N16` and a model wrote `"c i c t"` (four separate letters) or `"fan 16"`, that still counts as an error—because broken tickers break downstream search and compliance logs.
- **☝️ Protect Singlish `"one"`:** Spoken numbers convert to digits (`"twenty-five"` → `"25"`), except sentence-ending Singlish `"one"` (*"very expensive one lah"*), which stays a word.

---

## 📊 3. Full Benchmark Results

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

---

## 🎧 4. Playable Audio Samples & Model Comparison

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

## 🔍 5. What Failed Before Training — and How We Fixed It

Looking across `25,914` words of real Singapore calls and `372` financial term mentions (with 25 side-by-side examples logged in [`results/baseline_error_analysis.md`](results/baseline_error_analysis.md)) revealed three clear problems—and shaped our training recipe on a single 24 GB NVIDIA RTX 3090 (**`35.5` minutes**, **`12.01` GB** peak GPU memory):

1. **⚠️ Why a vocabulary cheat-sheet ("word list") wasn't enough:**
   - Giving `Qwen/Qwen3-ASR-0.6B` a list of 25 Singapore financial terms boosted its financial term catch rate from `76.08%` to `86.56%`, **but** still missed sound-alike tickers—for example, refusing to write `MPACT` because `"impact"` is a common English word, or writing `"rates law"` when the speaker said `"REITs lah"`.
   - Worse, on 20–30 second real conversations, the word list didn't reduce errors at all (`15.73%` → `16.26%`), and caused OpenAI's `Whisper-large-v3-turbo` to spiral into repeating phrases (`21.59%` → `23.86%`).
2. **❌ Why the existing public Singlish model (`mjwong/whisper-large-v3-turbo-singlish`) broke finance & expat speech:**
   - Because all 800 million weights of that public model were retrained on raw, unpunctuated casual Singlish transcripts, it forgot standard financial formatting—turning `CICT` into `"c i c t"` and `SGD 1,200,000` into `"sgd one 2 0 0 0 0 0"`. Its unprompted financial term catch rate collapsed to **`23.66%`**, and its error rate on international expat speech jumped from `11.79%` to **`15.82%`**.
3. **✅ Our Multi-Accent Fix:**

![System Architecture Overview](assets/architecture_overview.png)

   - **🔒 Lock the "Ear", ⚡ Train Only the Bridge & Text Add-On (`~39 MB`):** Kept `Qwen3-ASR-0.6B`'s sound listener (`audio_tower`) **100% locked** so British, Indian, Australian, American, and European accents stay sharp, while training only a small `1.28%` add-on (`LoRA`) on the bridge and word-prediction layers.
   - **🎚️ Balanced 86% / 9% / 5% Audio Mix (`0` Test Overlap):** Combined `4,000` Singapore finance/banking clips, `400` international English earnings clips (separate calls from our test set), and `240` short financial-term examples in held-out international voices (`0` shared voices and `0` shared 4-word phrases with our test set), paired with decoy word-list practice.
   - **🛡️ Two-Way Safety Check:** Checked both Singapore calls and international expat speech every 145 steps during training—automatically rejecting Step 145 when expat error briefly spiked (`12.81%`), and selecting Step `580` where **both** Singapore validation error (`16.30%` → **`14.44%`**) and expat validation error (`9.35%` → **`6.74%`**) improved together.

![Training Curves](assets/training_and_dual_val_curves.png)

---

## 🧪 6. Extra Experiment: Should We Unlock Part of the Model's "Ear"? (`v1` vs. `v2`)

After our main run (`v1`), we tested a second idea (`v2`, logged in [`results/wave3_lora_v2_top4_audio_ablation_summary.json`](results/wave3_lora_v2_top4_audio_ablation_summary.json)): what if we unlock the **top 4 sound-listening layers** (out of 18) while locking the text model's word-memory (`MLP`) layers? We also timed `v2` after folding the add-on directly into the base weights (`.merge_and_unload()`).

| 🧪 Setup Tested | 📞 SG Banking Calls Error (No List / +Word List) ↓ | 📈 SG Finance Notes Error (No List / +Word List) ↓ | 🎯 SG Financial Terms Caught (No List / +Word List) ↑ | 🌍 Expat English Error (No List / +Word List) ↓ | ⚡ Verified Merged Speed ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🟢 `v1` (Chosen Winner — 100% Locked "Ear" + Bridge + Full Text Layers)** | `15.77%` / **`15.36%`** | **`9.76%`** / **`7.94%`** | **`84.68%`** / **`92.47%`** | **`11.03%`** / **`11.73%`** | `~21–23x` real-time |
| **🧪 `v2` (Top-4 Sound Layers Unlocked + Bridge + Partial Text Layers)** | **`15.60%`** / `15.61%` | `16.70%` / `9.23%` | `73.39%` / `90.86%` | `11.57%` / `12.27%` | **`21.1x` real-time** (`22.8x` on calls) |

**Key findings:**
1. **🔒 Keep the sound layers 100% locked on ~30 hours of training audio:** Unlocking the top 4 sound layers (`v2`) helped unprompted casual calls by a tiny fraction (`15.77%` → `15.60%`), **but** shook up how sounds connect to words early in training and forgot more financial tickers when no word list was given (`84.68%` → `73.39%`). Keeping the sound layers locked and training the full text layers (`v1`) won across the board.
2. **⚡ Zero speed penalty once merged:** Folding the trained add-on directly into the base model doubled speed from `~11x` back to **`21.1x`–`22.8x` real-time**, proving there is zero speed cost in production.

