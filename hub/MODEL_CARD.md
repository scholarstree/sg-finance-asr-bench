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

# Qwen3-ASR-0.6B-SG-Finance-LoRA

**`Qwen3-ASR-0.6B-SG-Finance-LoRA`** is a compact, open-license (`Apache-2.0`) speech-to-text add-on for [`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf), built for **Singapore banking, wealth management, and mixed-accent office conversations**.

### Why This Model Exists

Off-the-shelf voice models run into two problems in Singapore finance teams and call centers:
1. People mix fast Singaporean speech and everyday Singlish words (`lah`, `leh`, `lor`, `kiasu`) with local financial abbreviations (`SORA`, `CPF`, `SGX`, `CICT`, `MPACT`, `MAS` rules).
2. Teams and clients in Singapore also include many non-Singaporean expats (British, Indian, Australian, American, and European English accents). Existing public Singlish models improve on casual slang, **but** break financial tickers into single letters (`CICT` → `"c i c t"`) and get worse on expat accents.

To get both right at the same time, we **locked the base model's core "ear"** (its sound-listening layers, so it never forgets international expat accents) and **trained only a lightweight ~40 MB add-on** on the layers that connect sounds to words, using a single consumer graphics card (NVIDIA RTX 3090).

---

## Test Results (`sg-finance-asr-bench`)

Every model below was scored with the exact same text-cleaning script (`evals/eval_asr.py`) across three separate test sets with **zero overlap** against training data:
- **SG Banking Calls (`400` real audio clips, `2.69` hours):** Spontaneous Singapore finance and banking discussions (`IMDA National Speech Corpus Parts 5 & 6`).
- **SG Finance Notes (`120` clips, `372` financial term mentions):** Office-noise voice notes packed with 25 Singapore financial terms (`SORA`, `SIBOR`, `CICT`, `MPACT`, `MLT`, `FCT`, `STI`, `SGX`, `MAS`, `MAS Notice 626`, `FAA-N16`, `SFA`, `ABS Code`, `DPU`, `REIT`, `S-REIT`, `SGD`, `bps`, `YoY`, `QoQ`, `NAV`, `AUM`, `CPF`, `SRS`, `T-bill`).
- **Expat English Check (`100` clips):** International English corporate earnings calls (`Earnings22`) used to make sure expat accents do not degrade.

*(Lower Error Rate is better; higher Terms Caught and higher Speed are better.)*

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

*Note on Speed: Rows 5 & 6 above show speed before folding the add-on weights into the base model (`~11x` real-time). Once folded in via `.merge_and_unload()`—which our code does automatically—the model runs at **`~21–23x` real-time** (transcribing 1 minute of audio in under 3 seconds) using under `2.4 GB` of GPU memory.*

---

## How It Was Trained

- **Base Model:** `Qwen/Qwen3-ASR-0.6B-hf` (`600M` parameters, Apache-2.0)
- **What Stayed Locked vs. Trained:** All sound-listening layers (`model.audio_tower`) stayed 100% locked; only the sound-to-text bridge and text layers were trained (`r=16, alpha=32`).
- **Training Audio Mix (`4,640` clips, strictly checked for zero overlap with test clips):**
  - `4,000` Singapore finance & banking clips (`IMDA NSC Parts 5 & 6`)
  - `400` international English financial earnings clips (from separate calls not in the test set, to keep expat accents sharp)
  - `240` short financial-term examples spoken in held-out international voices (verified zero voice overlap and zero 4-word phrase overlap with the test set)
  - **Smart Word-List Practice:** During training, we randomly gave the model a word list mixing words actually spoken in the clip with decoy terms that were *not* spoken, teaching it to spell tickers accurately without guessing words nobody said.
- **Hardware & Time:** `35.5` minutes on 1x `NVIDIA GeForce RTX 3090` (Peak training memory: `12.01 GB`; Best checkpoint: step `580`).

---

## Quickstart (`transformers` + `peft`)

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

*(A pre-merged standalone model is also available at [`mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged`](https://huggingface.co/mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA-merged) if you prefer loading without `peft`.)*

---

## Data Credits & Practical Limits

- **Data Sources:** Singapore speech training data comes from the IMDA National Speech Corpus (`MERaLiON/Multitask-National-Speech-Corpus-v1`) under the [Singapore Open Data Licence](https://data.gov.sg/open-data-licence). International financial English clips come from `distil-whisper/earnings22` (CC-BY-SA 4.0).
- **Practical Limits:** Built for English and Singapore English (Singlish) speech at 16 kHz. Full sentences spoken entirely in Mandarin, Malay, or Tamil are outside what this English-focused add-on was trained for. Always keep human review in place for regulated financial records.
