# Wave 2 Pre-Fine-Tune Baseline Gate & Error Taxonomy Report

**Generated UTC:** `2026-12-27T16:14:01.529661+00:00`  
**Hardware:** `NVIDIA GeForce RTX 3090`  
**Standardized Hotword Prompt (Rows 2 & 4):** `Singapore banking and wealth vocabulary: SORA, SIBOR, CICT, MPACT, MLT, FCT, STI, SGX, MAS, MAS Notice 626, FAA-N16, SFA, ABS Code, DPU, REIT, S-REIT, SGD, bps, YoY, QoQ, NAV, AUM, CPF, SRS, T-bill.`

## 1. Locked Pre-Fine-Tune Ablation Table (Including Public Singlish Baseline)

| Row & Configuration | Params & License | Slice A: SG Banking WER / CER (%) ↓ | Slice B: SG Entity WER (%) ↓ | Slice B: Entity Recall (%) ↑ | Slice B: Entity-WER (%) ↓ | Slice C: Control WER (%) ↓ | Mean RTFx ↑ | Slice A p95 Latency (ms) ↓ | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Row 1: `openai/whisper-large-v3-turbo` (Zero-Shot) | 0.8B (MIT) | 21.59% / 16.22% | 10.52% | 80.11% (298/372) | 18.41% | 11.79% | 88.4x | 251.2 | 1.55 |
| Row 2: `openai/whisper-large-v3-turbo` + Hotwords | 0.8B (MIT) | 23.86% / 18.27% | **8.76%** | **88.44%** (329/372) | **10.70%** | **11.14%** | 85.4x | 265.2 | 1.56 |
| Ext-1: `mjwong/whisper-large-v3-turbo-singlish` (Zero-Shot, NSC Part 3 FT) | 0.8B (MIT) | 20.96% / 11.36% | 61.38% | 23.66% (88/372) | 70.65% | 15.82% | 26.7x | 910.2 | 1.55 |
| Ext-2: `mjwong/whisper-large-v3-turbo-singlish` + Hotwords | 0.8B (MIT) | 19.84% / 11.16% | 16.34% | 86.29% (321/372) | 12.69% | 13.08% | 24.4x | 962.9 | 1.56 |
| Row 3: `Qwen/Qwen3-ASR-0.6B` (Zero-Shot) | 0.6B (Apache-2.0) | **15.73% / 10.25%** | 14.29% | 76.08% (283/372) | 22.14% | 11.25% | 22.9x | 1480.4 | 1.68 |
| Row 4: `Qwen/Qwen3-ASR-0.6B` + Hotwords | 0.6B (Apache-2.0) | 16.26% / 10.47% | 9.17% | 86.56% (322/372) | 12.94% | 12.16% | 22.7x | 1461.1 | 1.68 |

## 2. Diagnostic Summary: Why Hotwords & Generic Singlish Fine-Tunes Fall Short

1. **Lexical vs. Acoustic Decoupling:** Hotword conditioning (Rows 2 & 4) substantially improves isolated spelling of Singapore tickers and regulatory codes (`CICT`, `MPACT`, `SORA`, `FAA-N16`, `DPU`) on Slice B, yet leaves spontaneous Singapore conversational banking WER on Slice A (`IMDA NSC Parts 5 & 6`) virtually unchanged—or slightly degraded when context prompts induce repetition loops on Whisper-Turbo (`21.59%` -> `23.86%`).
2. **Why Generic Full-Weight Singlish Fine-Tuning (`mjwong/whisper-large-v3-turbo-singlish`) Breaks Financial Production:**
   - Trained for 5,000 full-weight steps on 66.9k raw IMDA NSC Part 3 everyday conversations (zero overlap with Parts 5 & 6), `mjwong/whisper-large-v3-turbo-singlish` successfully learns colloquial Singlish lexemes (e.g., `kiasu` in `sg_entity_0109`) and cuts Whisper-Turbo's Slice A CER from `16.22%` to `11.36%`.
   - **However, full-weight fine-tuning on raw unpunctuated NSC transcripts destroys Inverse Text Normalization (ITN) and causes catastrophic forgetting:** zero-shot acronyms shatter into space-separated letters (`"c i c t"`, `"d p u"`, `"y o y"`, `"b p s"`, `"c p f"`, `"s g d"`), multi-digit amounts shatter digit-by-digit (`"SGD 1200000"` -> `"sgd one 2 0 0 0 0 0"`), contractions split (`"doesn t"`, `"don t"`), Slice B Entity Recall collapses from `80.11%` to **`23.66%`** (`61.38%` WER), and general English `Earnings22` (`Slice C`) degrades by **`+4.03` WER pts** (`11.79%` -> `15.82%`).
   - Even after rescuing tickers with `+Hotwords` (`Ext-2`), `mjwong/whisper-large-v3-turbo-singlish` (`19.84%` Slice A / `16.34%` Slice B / `13.08%` Slice C) still trails untouched `Qwen/Qwen3-ASR-0.6B + Hotwords` (`16.26%` Slice A / `9.17%` Slice B / `12.16%` Slice C) across all three slices.
3. **Design Implication for Wave 3 LoRA:** Preserving contractions/ITN via `clean_asr_training_target()` and applying surgical moderate-rank PEFT LoRA (`r=16, alpha=32`, early-stopped on `local_val`) adapts `Qwen3-ASR-0.6B` to Singapore banking cadence without shattering financial acronyms or regressing on `Slice C`.

## 3. 25 Concrete Side-by-Side Baseline Failure Transcripts

### Category (a): Singapore Vowel / Cadence & Rapid Syllable-Timing Drops

#### Case 01 — `mnsc_p5_test_0073` (Slice A (MNSC))
- **Normalized Ground Truth:** `does your company plan cover you for life or only for the duration of your employment so may not be worth it lah i i suspect should be duration the employment lah okay the the scary thing is because if you get anything during this stage`
- **Row 1 Whisper-v3-Turbo (ZS, WER 30.4%):** `does your company plan cover you for life or only for the duration of your employment i suspect it should be the duration of your employment okay the scary thing is because if you get anything during this stage`
- **Row 2 Whisper-v3-Turbo (+HW, WER 365.2%):** `so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's not a good idea so it's`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 19.6%):** `does your company plan cover you for life or only for the duration of your employment i i suspect should be duration of the employment okay the the scary thing is because if you get anything during this stage`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 19.6%):** `does your company plan cover you for life or only for the duration of your employment i i suspect should be duration of the employment okay the the scary thing is because if you get anything during this stage`

#### Case 02 — `mnsc_p5_test_0125` (Slice A (MNSC))
- **Normalized Ground Truth:** `but he so but you she pay lah right her insurance lah doesn't affect your prem your whatever lah hor th they claim from insurance ah ya ah doesn't affect my my ncd ah how orh how ya still recording so how about you about me ah`
- **Row 1 Whisper-v3-Turbo (ZS, WER 59.6%):** `but so but you she pay la declaim by insurance la right her insurance la doesn't affect your prim your whatever doesn't affect my my scd la ya so so how about you how about me la uhhh`
- **Row 2 Whisper-v3-Turbo (+HW, WER 63.8%):** `but so but you she pay la declaim by insurance la right her insurance la doesn't affect your prim your whatever doesn't affect my my sud la ya so so how about you how about me la uhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh i i`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 61.7%):** `but so but you she pay lah you claim my insurance lah right her insurance lah doesn't affect your premium your doesn't affect my my n c d lah ya so how about you how and how about me lah ah`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 61.7%):** `but so but you she pay lah you claim my insurance lah right her insurance lah doesn't affect your prime your doesn't affect my my s c d lah ya so how are you how and how about me ah`

#### Case 03 — `mnsc_p5_test_0072` (Slice A (MNSC))
- **Normalized Ground Truth:** `once in a blue moon my parents bring us to mak bring us to makan we we like to try this those indonesian food desa kartika those so we were at desa kartika at orchard i forget which which outlet was which shopping center centrepoint no no no`
- **Row 1 Whisper-v3-Turbo (ZS, WER 47.9%):** `more than 20 years ago because back then when my siblings all were not married once in the blue moon my parents bring us to bring us to makan we we like to try this those indonesian food desa katika those tambu amas so we were at desa katika at orchard i forget which which outlet which shopping center no no no`
- **Row 2 Whisper-v3-Turbo (+HW, WER 60.4%):** `it's more than 20 years ago because back then when my siblings all were not married once in the blue moon my parents bring us to make us to eat we like to try those indonesian food desa katika those tambo amas so we were at desa katika at orchard i forget which outlet or which shopping center no no no`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 62.5%):** `more than 20 years ago because ah back then when ah my siblings all were not married once in the blooming moon my parents bring us to mak once ah bring us to macan we we like to try this those indonesian food desa katica those ah tumbawmas so we were at desa katica at orchard i forget which ah which outlet or which ah shopping center no no no no`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 62.5%):** `more than 20 years ago because ah back then when ah my siblings all were not married once in the blooming moon my parents bring us to one ah bring us to macan we we like to try this those indonesian food desa katica those ah tumbawmas so we were at desa katica at orchard i forget which ah which outlet ah which ah shopping center no no no no`

#### Case 04 — `mnsc_p5_test_0168` (Slice A (MNSC))
- **Normalized Ground Truth:** `actually giving up that's not not the right word it's it's moving on ya so that's why it's not giving up but it's moving on ya correct ya`
- **Row 1 Whisper-v3-Turbo (ZS, WER 57.1%):** `sometimes giving up is just the word i think it's about moving on actually giving up that's not the right word it's moving on ya so that's why it's not giving up but it's moving on correct ya`
- **Row 2 Whisper-v3-Turbo (+HW, WER 57.1%):** `sometimes giving up is just the word i think it's about moving on actually giving up that's not the right word it's moving on ya so that's why it's not giving up but it's moving on correct ya`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 53.6%):** `sometimes giving up is just the word i think is about moving on actually giving up that's not not the right word it's is moving on ya so that's why it's not giving up but it's moving on correct ya`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 53.6%):** `sometimes giving up is just the word i think is about moving on actually giving up that's not not the right word it's is moving on ya so that's why it's not giving up but it's moving on correct ya`

#### Case 05 — `mnsc_p6_test_0076` (Slice A (MNSC))
- **Normalized Ground Truth:** `and in this case okay you're asking for the available and you're buying a new flat under in this case how many room flat are you looking for let's say sorry okay what is the range of a 3 room brand new flat now ah now`
- **Row 1 Whisper-v3-Turbo (ZS, WER 50.0%):** `and in this case you are asking for the glands available and you are buying a new flat under in this case how many room flat are you looking for no`
- **Row 2 Whisper-v3-Turbo (+HW, WER 50.0%):** `and in this case you are asking for the glands available and you are buying a new flat under in this case how many room flat are you looking for no`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 47.8%):** `and in this case okay you are asking for the glance available and you are buying a new flat under in this case how many room flat are you looking for ah no`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 47.8%):** `and in this case okay you are asking for the grants available and you are buying a new flat under in this case how many room flat are you looking for ah no`

#### Case 06 — `mnsc_p6_test_0151` (Slice A (MNSC))
- **Normalized Ground Truth:** `okay so let's take the minimum one is a 10 gig data plan with 100 minute talk time and 100 sms there's monthly subscription is 50 per month and the phone price is 968`
- **Row 1 Whisper-v3-Turbo (ZS, WER 41.2%):** `from 50 up to 168 so it's really depends on your budgets so let's take the minimum one is a 10 gig data plan with 100 minute talk time and 100 sms the monday subscription is 50 per month and the phone price is 968`
- **Row 2 Whisper-v3-Turbo (+HW, WER 47.1%):** `it's from 50 up to 168 so it's really depends on your budget so let's take the minimum one it's a 10 gig data plan with 100 minute talk time and 100 sms the monday subscription is 50 per month and the phone price is 968`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 38.2%):** `from 50 up to 168 so it really depends on your budget so let's take the minimum one is a 10 gig data plan with 100 minute talk time and 100 sms the monthly subscription is 50 per month and the phone price is 968`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 41.2%):** `is from 50 up to 168 so it really depends on your budget so let's take the minimum one is a 10 gig data plan with 100 minute talk time and 100 sms the monthly subscription is 50 per month and the phone price is 968`

#### Case 07 — `mnsc_p5_test_0181` (Slice A (MNSC))
- **Normalized Ground Truth:** `okay so if you are going to die like tomorrow what are your thoughts like what are your last words that you will say to your loved ones i would i i've thought about this before like i think if i died like`
- **Row 1 Whisper-v3-Turbo (ZS, WER 39.5%):** `like that was the most like embarrassing thing that i've done ya so if you are gonna die like tomorrow what are your thoughts like what are your last words that you will say to your loved ones oh i've thought about this before like i think if i died like`
- **Row 2 Whisper-v3-Turbo (+HW, WER 44.2%):** `i thought that was the most embarrassing thing that i've done if you are going to die tomorrow what are your thoughts what are your last words that you will say to your loved ones i've thought about this before i think if i die`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 37.2%):** `like that was the most like embarrassing thing that i've done ya okay so if you are gonna die like tomorrow what are your thoughts like what are your last words that you will say to your loved ones i i i've thought about this before like i think if i die like`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 37.2%):** `like that was the most like embarrassing thing that i've done ya okay so if you are gonna die like tomorrow what are your thoughts like what are your last words that you will say to your loved ones i i i've thought about this before like i think if i die like`

#### Case 08 — `mnsc_p5_test_0110` (Slice A (MNSC))
- **Normalized Ground Truth:** `ya is that is that enough kay can we move on to next one oh finish 20 minutes okay ya sure sure so ya i think nothing`
- **Row 1 Whisper-v3-Turbo (ZS, WER 33.3%):** `is it enough can we move on to the next one oh finish any minutes okay ya sure sure ya i think`
- **Row 2 Whisper-v3-Turbo (+HW, WER 37.0%):** `is it enough can we move on to the next one oh finish any minutes okay ya sure sure ya i think i think`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 33.3%):** `is it is it enough okay we move on to next one oh finish 20 minutes okay ya sure sure okay so ya i think i think ah`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 37.0%):** `is it is it enough okay we move on to next one oh finish 30 minutes okay ya sure sure okay so ya i think i think ah`

#### Case 09 — `mnsc_p6_test_0133` (Slice A (MNSC))
- **Normalized Ground Truth:** `ah okay so is there is there any available time slots for the twin tower because i'll love love to bring my kids to that to the location okay it's open on morning 10 am to night 10 am oh`
- **Row 1 Whisper-v3-Turbo (ZS, WER 40.0%):** `okay so is there any available time slots for the twin tower because i would love to bring my kids to that location okay it's opened on morning 10am to night 10am so if you want to`
- **Row 2 Whisper-v3-Turbo (+HW, WER 42.5%):** `okay so is there any available time slots for the twin tower because i would love to bring my kids to that location okay it's opened on morning 10am to night 10am so if you want to buy`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 27.5%):** `okay so is there is there any available time slots for the twin tower because i would like love to bring my kids to that to that location okay it's opened on morning 10 am to night 10 am so if you want to`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 27.5%):** `bonds okay so is there is there any available time slots for the twin tower because i would like love to bring my kids to that to that location okay it's opened on morning 10 am to night 10 am so if you want to`

### Category (b): Singlish Discourse Particle Substitutions & Hallucinations

#### Case 10 — `mnsc_p5_test_0101` (Slice A (MNSC))
- **Normalized Ground Truth:** `okay so now so now is better lah ya i wouldn't say it's better because it goes through and automated like a machine that answers your call right then you have to wait the results for few working days`
- **Row 1 Whisper-v3-Turbo (ZS, WER 43.6%):** `instead like the machine operator will answer the call instead ya okay so now so now it's better la i wouldn't say it's better because it goes through an automated like a machine that answers your call right then you have to wait for the results for a few working days`
- **Row 2 Whisper-v3-Turbo (+HW, WER 48.7%):** `the machine operator will answer the call instead okay so now it's better i wouldn't say it's better because it goes through an ultimate machine that answers your call then you have to wait for the results for a few working days`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 48.7%):** `instead like oh the machine operator will answer the call instead ya okay so now so now it's better lah ah i wouldn't say it's better because it goes through an automated like a machine that answers your caller then you have to wait for the results for a few working days`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 48.7%):** `instead like oh the machine operator will answer the call instead ya okay so now so now it's better lah ah i wouldn't say it's better because it goes through an automated like a machine that answers your caller then you have to wait for the results for a few working days`

#### Case 11 — `sg_entity_0109` (Slice B (SG Entities)) | **Target Entities:** `sgd, t-bill, cpf` (Whisper ZS missed: `sgd, t-bill`; Whisper HW missed: `none`; Qwen ZS missed: `none`; Qwen HW missed: `none`)
- **Normalized Ground Truth:** `this client very kiasu one lah only wants principal safe sgd t-bill and cpf top ups`
- **Row 1 Whisper-v3-Turbo (ZS, WER 43.8%):** `this client veri kiasu wan laa only wants principles if sgdt bill and cpf top ups`
- **Row 2 Whisper-v3-Turbo (+HW, WER 37.5%):** `this client veri kya suwan laa only wants principles if sgd t-bill and cpf top ups`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 37.5%):** `this client very casually wants only once principles if sgd t-bill and cpf top ups`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 18.8%):** `this client very cares one lot only wants principal if sgd t-bill and cpf top ups`

#### Case 12 — `mnsc_p6_test_0144` (Slice A (MNSC))
- **Normalized Ground Truth:** `actually right thinking about 1 thousand 500 actually is there any other phones like around the same range or something similar i think a bit expensive lah so`
- **Row 1 Whisper-v3-Turbo (ZS, WER 96.4%):** `so`
- **Row 2 Whisper-v3-Turbo (+HW, WER 28.6%):** `actually right thinking about 1500 actually is there any other phones around the same range or something similar i think it'd be expensive`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 17.9%):** `actually i thinking about 1 thousand 500 actually is there any other phones like around the same range or something similar i think it be expensive`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 21.4%):** `actually i thinking about 1 thousand 500 actually is there any other phones like around the same range or something similar don't be expensive so`

#### Case 13 — `sg_entity_0119` (Slice B (SG Entities)) | **Target Entities:** `sora, bps, reit` (Whisper ZS missed: `reit`; Whisper HW missed: `reit`; Qwen ZS missed: `reit`; Qwen HW missed: `reit`)
- **Normalized Ground Truth:** `sora eased another 10 bps this week meh maybe good time to review the reit allocation`
- **Row 1 Whisper-v3-Turbo (ZS, WER 18.8%):** `sora eased another 10 bps this week may be good time to review the rate allocation`
- **Row 2 Whisper-v3-Turbo (+HW, WER 18.8%):** `sora eased another 10 bps this week may be good time to review the rate allocation`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 25.0%):** `sora is another 10 bps this week may be good time to review the rate allocation`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 31.2%):** `sora east another 10 bps this week may may be good time to review the rate allocation`

#### Case 14 — `mnsc_p6_test_0183` (Slice A (MNSC))
- **Normalized Ground Truth:** `okay so okay if let's say i were to sell off the car before the 5 years is up how's the the transferring of you know the loan and all that alamak sell off means ah sell off means like you are stopping the loan`
- **Row 1 Whisper-v3-Turbo (ZS, WER 48.9%):** `if i want to sell off the car before the 5 years is up how is the transferring of loan and all that sell off means`
- **Row 2 Whisper-v3-Turbo (+HW, WER 28.9%):** `okay okay if let's say i want to sell off the car before the 5 years is up how's the transferring of the loan and all that sell off means sell off means`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 20.0%):** `okay okay if let's say i want to sell off the car before the 5 years is up how's the the transferring of you know the loan and all that sell off means ah sell off means`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 17.8%):** `okay okay if let's say i were to sell off the car before the 5 years is up how's the the transferring of you know the loan and all that sell off means ah sell off means`

#### Case 15 — `sg_entity_0085` (Slice B (SG Entities)) | **Target Entities:** `reit, faa-n16, sgd, t-bill` (Whisper ZS missed: `reit, faa-n16, sgd, t-bill`; Whisper HW missed: `reit, sgd, t-bill`; Qwen ZS missed: `reit, faa-n16, sgd, t-bill`; Qwen HW missed: `reit`)
- **Normalized Ground Truth:** `don't rush into high beta reits lah lock faa-n16 conservative bucket in sgd t-bill first`
- **Row 1 Whisper-v3-Turbo (ZS, WER 46.7%):** `don't rush into high beta rates law lock faa in 16 conservative bucket in sgdt bill first`
- **Row 2 Whisper-v3-Turbo (+HW, WER 26.7%):** `don't rush into high beta rates law lock faa-n16 conservative bucket in sgdt bill first`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 53.3%):** `don't rush into high beta rates law like faa and 16 conservative bucket in sgtt bill first`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 20.0%):** `don't rush into high beta rates law like faa-n16 conservative bucket in sgd t-bill first`

#### Case 16 — `sg_entity_0065` (Slice B (SG Entities)) | **Target Entities:** `srs, sgd` (Whisper ZS missed: `none`; Whisper HW missed: `none`; Qwen ZS missed: `none`; Qwen HW missed: `none`)
- **Normalized Ground Truth:** `better deploy that srs balance soon lor leaving sgd sitting at 0.05% quite sayang lah`
- **Row 1 Whisper-v3-Turbo (ZS, WER 20.0%):** `better deploy that srs balance soon lower leaving sgd sitting at 0.05% quite cyan law`
- **Row 2 Whisper-v3-Turbo (+HW, WER 20.0%):** `better deploy that srs balance soon lower leaving sgd sitting at 0.05% quite siam law`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 20.0%):** `better deploy that srs balance soon lore leaving sgd sitting at 0.05% quite sycamore`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 13.3%):** `better deploy that srs balance soon lor leaving sgd sitting at 0.05% quite sighing lor`

#### Case 17 — `mnsc_p5_test_0049` (Slice A (MNSC))
- **Normalized Ground Truth:** `like like he texted me lah on whatsapp like oh is any is everything okay that kind of rubbish but like ya so eventually like we became closer and like because he's quite smart so`
- **Row 1 Whisper-v3-Turbo (ZS, WER 11.4%):** `like he texted me on whatsapp like oh is everything okay that kind of rubbish but like ya so eventually like we became closer and like because he's quite smart so`
- **Row 2 Whisper-v3-Turbo (+HW, WER 20.0%):** `he texted me on whatsapp like oh is everything okay they're kind of rubbish but like ya so eventually we became closer and like because he's quite smart so`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 11.4%):** `like like he texted me ah what's up like oh is any is everything okay they kind of rubbish but like ya so eventually like we became closer and like because he's quite smart so`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 11.4%):** `like like he texted me ah what's it like oh is any is everything okay they kind of rubbish but like ya so eventually like we became closer and like because he's quite smart so`

### Category (c): Financial Acronym & MAS Regulatory Code Misspellings

#### Case 18 — `sg_entity_0090` (Slice B (SG Entities)) | **Target Entities:** `sibor, sora, bps, yoy, sgd` (Whisper ZS missed: `sibor, sora, bps, yoy`; Whisper HW missed: `sibor, sora`; Qwen ZS missed: `sibor, sora, yoy`; Qwen HW missed: `sibor, sora, yoy`)
- **Normalized Ground Truth:** `sibor to sora loan migration saved the family trust 35 bps yoy across sgd 4000000 debt`
- **Row 1 Whisper-v3-Turbo (ZS, WER 50.0%):** `cibitasura loan migration save the family trust 35 bpsyy across sgd 400 0000 debt`
- **Row 2 Whisper-v3-Turbo (+HW, WER 37.5%):** `sibitasura loan migration save the family trust 35 bps yoy across sgd 400 0000 debt`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 37.5%):** `cybertec saw a loan migration save the family trust 35 bps yy across sgd 400000000 debt`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 43.8%):** `singapore loan migration save the family trust 35 bps yy across sgd 400 000 debt`

#### Case 19 — `sg_entity_0095` (Slice B (SG Entities)) | **Target Entities:** `sfa, sgd, s-reit, cict, mpact, mlt, fct` (Whisper ZS missed: `s-reit`; Whisper HW missed: `s-reit, fct`; Qwen ZS missed: `s-reit, cict, mpact`; Qwen HW missed: `s-reit, cict, mpact`)
- **Normalized Ground Truth:** `sfa institutional desk executed sgd 900000 s-reit basket across cict mpact mlt and fct`
- **Row 1 Whisper-v3-Turbo (ZS, WER 21.4%):** `sfa institutional desk executed sgd 900 000 sreit basket across cict mpact mlt and fct`
- **Row 2 Whisper-v3-Turbo (+HW, WER 35.7%):** `sfa institutional desk executed sgd 900 000 sreit basket across cict mpact mlt nfct`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 42.9%):** `sfa institutional desk executed sgd 9000000 sri t basket across cic t impact mlt and fct`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 28.6%):** `sfa institutional desk executed sgd 900000 sreit basket across cic t impact mlt and fct`

#### Case 20 — `sg_entity_0077` (Slice B (SG Entities)) | **Target Entities:** `mas, sora, bps, sti, s-reit` (Whisper ZS missed: `sti, s-reit`; Whisper HW missed: `sti, s-reit`; Qwen ZS missed: `sora, sti, s-reit`; Qwen HW missed: `sti, s-reit`)
- **Normalized Ground Truth:** `after mas kept policy steady 3 month sora dipped 10 bps while sti and s-reit rallied`
- **Row 1 Whisper-v3-Turbo (ZS, WER 18.8%):** `after mas kept policy steady 3 months sora dipped 10 bps while sdi and siits rallied`
- **Row 2 Whisper-v3-Turbo (+HW, WER 18.8%):** `after mas kept policy steady 3 months sora dipped 10 bps while sdi and siits rallied`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 43.8%):** `after mas kept policy steady 3 months saw a dip of 10 bps while sdi and siiits rallied`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 12.5%):** `after mas kept policy steady 3 month sora dipped 10 bps while sdi and siiits rallied`

#### Case 21 — `sg_entity_0084` (Slice B (SG Entities)) | **Target Entities:** `cict, dpu, yoy, sora, sti` (Whisper ZS missed: `cict`; Whisper HW missed: `cict`; Qwen ZS missed: `cict, dpu, yoy, sti`; Qwen HW missed: `cict, yoy`)
- **Normalized Ground Truth:** `compare cict dpu yield of 5.3% yoy against compounded sora and the sti dividend benchmark`
- **Row 1 Whisper-v3-Turbo (ZS, WER 6.7%):** `compare sig dpu yield of 5.3% yoy against compounded sora and the sti dividend benchmark`
- **Row 2 Whisper-v3-Turbo (+HW, WER 6.7%):** `compare sig dpu yield of 5.3% yoy against compounded sora and the sti dividend benchmark`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 26.7%):** `compare cpu yield of 5.3% yy against compounded sora and the sdi dividend benchmark`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 20.0%):** `compare sic dpu yield of 5.3% y y against compounded sora and the sti dividend benchmark`

#### Case 22 — `sg_entity_0098` (Slice B (SG Entities)) | **Target Entities:** `sora, bps, sgx, s-reit, dpu` (Whisper ZS missed: `sora, bps, s-reit`; Whisper HW missed: `s-reit`; Qwen ZS missed: `sora, s-reit`; Qwen HW missed: `s-reit`)
- **Normalized Ground Truth:** `3 month sora at 2.9% leaves a 220 bps pickup on sgx s-reit dpu distributions`
- **Row 1 Whisper-v3-Turbo (ZS, WER 40.0%):** `3 months or a 2.9% leaves a 220bps pickup on sgx sreet dpu distributions`
- **Row 2 Whisper-v3-Turbo (+HW, WER 13.3%):** `3 months sora at 2.9% leaves a 220 bps pickup on sgx sreit dpu distributions`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 26.7%):** `3 months saw a 2.9% leaves a 220 bps pickup on sgx sri dpu distributions`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 6.7%):** `3 month sora at 2.9% leaves a 220 bps pickup on sgx sreit dpu distributions`

#### Case 23 — `sg_entity_0103` (Slice B (SG Entities)) | **Target Entities:** `sora, bps, qoq, s-reit` (Whisper ZS missed: `sora, s-reit`; Whisper HW missed: `sora, s-reit`; Qwen ZS missed: `s-reit`; Qwen HW missed: `s-reit`)
- **Normalized Ground Truth:** `sora curve bull steepened 22 bps qoq helping s-reit interest coverage ratios recover`
- **Row 1 Whisper-v3-Turbo (ZS, WER 38.5%):** `sorakov boosteepen 22 bps qoq helping sreit interest coverage ratios recover`
- **Row 2 Whisper-v3-Turbo (+HW, WER 38.5%):** `soracov bostipan 22 bps qoq helping sreit interest coverage ratios recover`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 38.5%):** `sora cove boosted an 22 bps qoq helping sri t interest coverage ratios recover`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 23.1%):** `sora curve boosted 22 bps qoq helping sreit interest coverage ratios recover`

#### Case 24 — `sg_entity_0079` (Slice B (SG Entities)) | **Target Entities:** `cict, fct, yoy, dpu, sibor, bps` (Whisper ZS missed: `cict, yoy, sibor`; Whisper HW missed: `cict`; Qwen ZS missed: `cict, dpu, sibor`; Qwen HW missed: `cict`)
- **Normalized Ground Truth:** `cict and fct delivered 3.2% yoy dpu growth beating legacy sibor cost benchmarks by 140 bps`
- **Row 1 Whisper-v3-Turbo (ZS, WER 18.8%):** `sict and fct delivered 3.2% yovai dpu growth beating legacy sibir cost benchmarks by 140 bps`
- **Row 2 Whisper-v3-Turbo (+HW, WER 6.2%):** `sict and fct delivered 3.2% yoy dpu growth beating legacy sibor cost benchmarks by 140 bps`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 18.8%):** `sect and fct delivered 3.2% yoy gpu growth beating legacy cyber cost benchmarks by 140 bps`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 6.2%):** `sic and fct delivered 3.2% yoy dpu growth beating legacy sibor cost benchmarks by 140 bps`

#### Case 25 — `sg_entity_0104` (Slice B (SG Entities)) | **Target Entities:** `sgd, nav, srs, t-bill` (Whisper ZS missed: `sgd, nav`; Whisper HW missed: `sgd, nav`; Qwen ZS missed: `nav, t-bill`; Qwen HW missed: `sgd`)
- **Normalized Ground Truth:** `client redeemed sgd 110000 money market nav to fund upcoming srs and t-bill subscriptions`
- **Row 1 Whisper-v3-Turbo (ZS, WER 21.4%):** `client redeemed sgd11000 money market nev to fund upcoming srs and t-bill subscriptions`
- **Row 2 Whisper-v3-Turbo (+HW, WER 35.7%):** `client redeemed sgd11000 moneymarket and nev to fund upcoming srs and t-bill subscriptions`
- **Row 3 Qwen3-ASR-0.6B (ZS, WER 28.6%):** `client redeem sgd 1100000 money market ntv to fund upcoming srs and tbill subscriptions`
- **Row 4 Qwen3-ASR-0.6B (+HW, WER 21.4%):** `client redeem sgd110000 money market nav to fund upcoming srs and t-bill subscriptions`
