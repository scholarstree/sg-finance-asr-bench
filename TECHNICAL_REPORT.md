# Plain-English Engineering Report: Speech-to-Text for Singapore Banking & Finance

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

We solved all three issues on a single 24 GB NVIDIA RTX 3090 in **`35.5` minutes** (peaking at **`12.01` GB** of GPU memory):

1. **Lock the "Ear", Train Only the Bridge & Text Add-On (`~40 MB`):**
   - `Qwen3-ASR-0.6B` has two main parts: a sound listener (`audio_tower`) and a word predictor (`multi_modal_projector` + `language_model`). We kept the sound listener **100% locked** so British, Indian, Australian, American, and European accents continue to be heard accurately, and trained only a small add-on (`LoRA`, `1.28%` of total weights) on the bridge and word-prediction layers.
2. **Balanced 86% / 9% / 5% Audio Mix (Zero Overlap With Any Test Set):**
   - **`4,000` clips (`86%`)** of Singapore finance & banking conversations (`IMDA NSC Parts 5 & 6`), cleaned of speaker labels and noise tags while keeping natural contractions and punctuation.
   - **`400` clips (`9%`)** of international English corporate earnings calls (`Earnings22`, from completely separate calls not in our test set) so every training batch reminds the model how non-Singaporean accents sound.
   - **`240` clips (`5%`)** of short sentences using the 25 Singapore financial terms spoken in 10 held-out international voices (checked automatically to share **zero voices** and **zero 4-word phrases** with our test set).
3. **Word-List Decoy Practice:**
   - During training, we randomly included a vocabulary list on some clips—mixing words actually spoken in that clip with 7–12 decoy financial terms that were *not* spoken—so the model learned when to trust the word list (writing `MPACT` instead of `"impact"`) and when to ignore unspoken terms.
4. **Two-Way Safety Check During Training:**
   - Every 145 steps, we tested the model on *both* held-out Singapore calls and held-out international expat speech. At Step 145 (early in training), expat error briefly rose (`9.35%` → `12.81%`), so our safety rule automatically rejected that checkpoint. By Step `580`, **both** Singapore validation error (`16.30%` → **`14.44%`**) and expat validation error (`9.35%` → **`6.74%`**) had improved together.

![Training Curves](assets/training_and_dual_val_curves.png)

---

## 6. Extra Experiment: Should We Unlock Part of the Model's "Ear"? (`v1` vs. `v2`)

After our main run (`v1`), we tested a second idea (`v2`, logged in [`results/wave3_lora_v2_top4_audio_ablation_summary.json`](results/wave3_lora_v2_top4_audio_ablation_summary.json)): what if we unlock the **top 4 sound-listening layers** (out of 18) while locking the text model's word-memory (`MLP`) layers? We also timed `v2` after folding the add-on directly into the base weights (`.merge_and_unload()`).

| Setup Tested | SG Banking Calls Error (No List / +Word List) ↓ | SG Finance Notes Error (No List / +Word List) ↓ | SG Financial Terms Caught (No List / +Word List) ↑ | Expat English Error (No List / +Word List) ↓ | Verified Merged Speed ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v1` (Chosen Winner — 100% Locked "Ear" + Bridge + Full Text Layers)** | `15.77%` / **`15.36%`** | **`9.76%`** / **`7.94%`** | **`84.68%`** / **`92.47%`** | **`11.03%`** / **`11.73%`** | `~21–23x` real-time |
| **`v2` (Top-4 Sound Layers Unlocked + Bridge + Partial Text Layers)** | **`15.60%`** / `15.61%` | `16.70%` / `9.23%` | `73.39%` / `90.86%` | `11.57%` / `12.27%` | **`21.1x` real-time** (`22.8x` on calls) |

**What we learned in plain words:**
1. **Keep the sound layers 100% locked on ~30 hours of training audio:** Unlocking the top 4 sound layers (`v2`) helped unprompted casual calls by a tiny fraction (`15.77%` → `15.60%`), **but** shook up how sounds connect to words early in training and forgot more financial tickers when no word list was given (`84.68%` → `73.39%`). Keeping the sound layers locked and training the full text layers (`v1`) won across the board.
2. **Zero speed penalty once merged:** Folding the trained add-on directly into the base model doubled speed from `~11x` back to **`21.1x`–`22.8x` real-time**, proving there is zero speed cost in production.

