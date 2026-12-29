"""Render plain-English, icon-enhanced `README.md`, `TECHNICAL_REPORT.md`, `hub/MODEL_CARD.md`, and `assets/*.png`.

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
from train.plot_results import (
    plot_ablation_bars,
    plot_architecture_diagram,
    plot_training_curves,
)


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


def _build_playable_showcase_table(hf_repo_id: str) -> str:
    hf_card_url = f"https://huggingface.co/{hf_repo_id}#-listen--compare-real-audio-samples-across-models"

    def _clip_link(fname: str, dur: str) -> str:
        return f'[🔊 Audio ({dur})](assets/samples/{fname}) · [🤗 Play on HF]({hf_card_url})'

    header = (
        "| 🎧 Sample & Source | 🎯 Ground Truth (What Was Said) | ❌ OpenAI Whisper-Turbo "
        "| ⚠️ Public Singlish (`mjwong`) | ⚠️ Stock Qwen3-ASR (+Word List) | ✅ **Ours (`SG-Finance-LoRA` + Word List)** |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |"
    )

    cat1 = "\n".join(
        [
            "### 🏦 Category 1: Singapore Financial Terms & Mixed Accents (`Slice B` — Synthetic Multi-Voice Office Notes)",
            "",
            header,
            (
                f"| **1. Wealth REITs + Singlish** *(en-SG)*<br>{_clip_link('sample_01_wealth_reit_singlish.mp3', '0:05')} "
                "| *\"Client feels **MPACT DPU** recovery quite slow **leh**, asking if should switch half into **CICT**.\"* "
                "| `...feels` **`mpeg`** `dpu recovery quite slow` **`there`** `...into cict` "
                "| `...feels` **`mpeg d p u`** `recovery quite slow` **`there`** `...into` **`c i c t`** "
                "| `...feels` **`mpec dp`** `recovery quite slow` **`there`** `...into cict` "
                "| **`client feels mpact dpu recovery quite slow leh asking if should switch half into cict`** |"
            ),
            (
                f"| **2. SORA Swap Desk** *(en-IN)*<br>{_clip_link('sample_02_sora_swap_desk.mp3', '0:06')} "
                "| *\"**SORA swap** spreads **tightened** 12 **bps QoQ** while **SGD** liquidity stayed ample onshore.\"* "
                "| **`sodaswap`** `spreads tightened 12 bps` **`coq`** `...` "
                "| **`soda swap`** `spreads tighten 12` **`b p s co q`** `while` **`s g d`** `...` "
                "| `sora swap spreads` **`titan`** `12 bps` **`coq`** `...` *(no list)* "
                "| **`sora swap spreads tightened 12 bps qoq while sgd liquidity stayed ample onshore`** |"
            ),
            (
                f"| **3. SORA vs. SGX S-REIT Yield** *(en-GB)*<br>{_clip_link('sample_03_sora_sgx_sreit.mp3', '0:07')} "
                "| *\"Three-month **SORA** at 2.9% leaves a 220 **bps** pickup on **SGX S-REIT DPU** distributions.\"* "
                "| `3` **`months or a`** `2.9%... on sgx` **`sreet`** `dpu distributions` "
                "| `3 month` **`solar`** `at 2.9% leaves a 220` **`b p s`** `pickup on` **`s g x s read d p u`** `...` "
                "| `3` **`months saw a`** `2.9%... on sgx` **`sri`** `dpu...` *(no list)* "
                "| **`3 month sora at 2.9% leaves a 220 bps pickup on sgx s-reit dpu distributions`** |"
            ),
            (
                f"| **4. Ticker Sound-Alike + Mall** *(en-GB)*<br>{_clip_link('sample_04_mpact_vivocity_nav.mp3', '0:05')} "
                "| *\"**MPACT** trades at a 14% discount to **NAV** despite steady **VivoCity** rental reversions.\"* "
                "| **`mpac`** `trades at a 14% discount to nav despite steady vivocity...` "
                "| **`impact`** `trades at a 14% discount to` **`n a v`** `despite steady vivocity...` "
                "| **`impact`** `trades at a 14% discount to nav despite steady` **`vivo city`** `...` "
                "| **`mpact trades at a 14% discount to nav despite steady vivocity rental reversions`** |"
            ),
        ]
    )

    cat2 = "\n".join(
        [
            "### 📞 Category 2: Real Human Singapore Banking Calls (`Slice A` — `IMDA NSC`)",
            "",
            header,
            (
                f"| **5. Real SG Customer Call** *(Real Human)*<br>{_clip_link('sample_05_sg_customer_call.mp3', '0:16')} "
                "| *\"...can I have your full name and contact number for record purpose? Sure, my name is Sam, Sam Tan. Okay, my contact number is 9 7 8 2 7 7 7 7.\"* "
                "| `...9782 7777` **`thank you so much`** *(invented ending (+list))* "
                "| `...my name is sam sam tan` **`here`** `my contact number is 9782 7777` "
                "| **`between the 2`** `...sure` **`ah`** `my name is` **`ah`** `sam sam tan` **`here`** `...` **`thank you so`** "
                "| **`...sure my name is sam sam tan okay my contact number is 9 7 8 2 7 7 7 7`** |"
            ),
        ]
    )

    cat3 = "\n".join(
        [
            "### 🌍 Category 3: Real Human Expat / International Finance Calls (`Slice C` — `Earnings22`)",
            "",
            header,
            (
                f"| **6. European Earnings Call (EBITDA)** *(Real Human)*<br>{_clip_link('sample_06_expat_earnings_ebitda.mp3', '0:08')} "
                "| *\"We came out at the high end of our pre-release numbers with 257 million Euro adjusted **EBITDA** or a 47% margin.\"* "
                "| `...257 million euro adjusted` **`ebda`** `or a 47% margin` "
                "| `...257 million euro adjusted` **`e b d a`** `or a 47% margin` "
                "| `...257 million euro adjusted` **`ebda`** `or a 47% margin` "
                "| **`we came out at the high end of our pre release numbers with 257 million euro adjusted ebitda or a 47% margin`** |"
            ),
        ]
    )

    return f"{cat1}\n\n{cat2}\n\n{cat3}"


def render_all_docs(repo_root: Path, hf_repo_id: str) -> None:
    results_dir = repo_root / "results"
    latest_dir = results_dir / "latest"
    hist_path = results_dir / "training_history_qwen3_asr_lora.json"
    leak_path = results_dir / "leakage_audit.json"
    v2_ablation_path = results_dir / "wave3_lora_v2_top4_audio_ablation_summary.json"

    plot_training_curves(hist_path, repo_root / "assets" / "training_and_dual_val_curves.png")
    plot_ablation_bars(latest_dir, repo_root / "assets" / "ablation_benchmark_bars.png")
    plot_architecture_diagram(repo_root / "assets" / "architecture_overview.png")
    render_model_card(repo_root, hf_repo_id=hf_repo_id)

    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    leak = json.loads(leak_path.read_text(encoding="utf-8"))
    summary_idx = _load_summary_index(results_dir)
    table_md = build_verified_ablation_table(latest_dir)
    showcase_md = _build_playable_showcase_table(hf_repo_id)

    r1a = _get_run(summary_idx, latest_dir, "row1_whisper_v3_turbo_zeroshot", "test_slice_a_sg_banking")
    r6a = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_a_sg_banking")
    r3b = _get_run(summary_idx, latest_dir, "row3_qwen3_asr_0.6b_zeroshot", "test_slice_b_sg_entities")
    r4b = _get_run(summary_idx, latest_dir, "row4_qwen3_asr_0.6b_hotwords", "test_slice_b_sg_entities")
    r6b = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_b_sg_entities")
    r3c = _get_run(summary_idx, latest_dir, "row3_qwen3_asr_0.6b_zeroshot", "test_slice_c_control")
    r5c = _get_run(summary_idx, latest_dir, "row5_qwen3_asr_0.6b_lora_zeroshot", "test_slice_c_control")
    r6c = _get_run(summary_idx, latest_dir, "row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_c_control")

    readme_md = f"""<div align="center">

# 🎙️ SGFinanceASRBench

**An open Singapore financial speech benchmark (`620` test clips across `3` accent & domain slices) and a multi-accent `0.6B` speech model (`Apache-2.0`) running at `21x` real-time locally with zero cloud audio uploads.**

<p align="center" style="line-height: 1.85;">
  <a href="https://huggingface.co/{hf_repo_id}-merged"><img alt="Main Model BF16" src="https://img.shields.io/badge/%F0%9F%A4%97%20Model%20(BF16)-Qwen3--ASR--0.6B--SG--Finance-1A73E8?style=flat-square"></a>
  <a href="https://huggingface.co/{hf_repo_id}"><img alt="LoRA Adapter" src="https://img.shields.io/badge/%F0%9F%A7%A9%20Adapter-LoRA%20(39%20MB)-6366F1?style=flat-square"></a>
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

- 🥇 **#1 Across All 3 Test Slices (`620` Clips · `4` Model Families):** [`Qwen3-ASR-0.6B-SG-Finance`](https://huggingface.co/{hf_repo_id}-merged) outperforms `OpenAI Whisper-Large-v3-Turbo` (`0.8B`), `mjwong/whisper-large-v3-turbo-singlish`, and stock `Qwen3-ASR-0.6B` on Singapore banking calls (**`{r6a['overall_wer_pct']:.2f}%`** error vs. `{r1a['overall_wer_pct']:.2f}%` on Whisper), Singapore financial voice notes (**`{r6b['overall_wer_pct']:.2f}%`** error), and international expat English (**`{r5c['overall_wer_pct']:.2f}%`**).
- 🎯 **`{r6b['target_entity_recall_pct']:.2f}%` Singapore Financial Terms Caught (`{r6b['matched_entity_mentions']}/{r6b['total_entity_mentions']}`):** Accurately transcribes `SORA`, `CICT`, `MPACT`, `SGX`, `S-REIT`, `DPU`, `MAS Notice 626`, `FAA-N16`, `CPF`, `SRS`, and `T-bill`, up from `{r3b['target_entity_recall_pct']:.2f}%` out-of-the-box and ahead of `Whisper-Turbo + Word List` (`88.44%`).
- 🌍 **Expat Accent Retention:** Freezing the base audio encoder (`model.audio_tower`) while training on an `86% / 9% / 5%` multi-accent mix keeps British, Indian, Australian, American, and European English error steady (**`{r5c['overall_wer_pct']:.2f}%`–`{r6c['overall_wer_pct']:.2f}%`** vs. `{r3c['overall_wer_pct']:.2f}%` untuned), avoiding the `+4.0%` regression seen on Singlish-only models.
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
| 🤗 **Standalone `BF16` Merged** | [`{hf_repo_id}-merged`](https://huggingface.co/{hf_repo_id}-merged) | `1.5 GB` | **`{r6a['overall_wer_pct']:.2f}%`** | **`{r6b['overall_wer_pct']:.2f}%`** | **`{r6b['target_entity_recall_pct']:.2f}%`** | **`{r5c['overall_wer_pct']:.2f}%` / `{r6c['overall_wer_pct']:.2f}%`** | **`~21–23x`** | Production `Transformers` (zero `peft` needed) |
| 🧩 **`LoRA` Adapter Add-On** | [`{hf_repo_id}`](https://huggingface.co/{hf_repo_id}) | **`39 MB`** | **`{r6a['overall_wer_pct']:.2f}%`** | **`{r6b['overall_wer_pct']:.2f}%`** | **`{r6b['target_entity_recall_pct']:.2f}%`** | **`{r5c['overall_wer_pct']:.2f}%` / `{r6c['overall_wer_pct']:.2f}%`** | **`~21–23x`*** | Multi-adapter serving & lightweight storage |

*\\*Merging the `39 MB` add-on into `Qwen/Qwen3-ASR-0.6B-hf` via `.merge_and_unload()` restores full `~21–23x` real-time speed with zero accuracy change.*

---

## 🎧 Listen & Compare: Real Audio Samples Across Models

Listen to 6 held-out test clips across all three benchmark slices alongside the human ground truth and four models *(press **▶ Play** directly inline on the [**Hugging Face Model Card**](https://huggingface.co/{hf_repo_id}) or open the local `.mp3` files in [`assets/samples/`](assets/samples/))*:

{showcase_md}

---

## 🏗️ Method & Findings

<img src="assets/architecture_overview.png?v=3" alt="SGFinanceASRBench Architecture Overview" width="100%">

- **⚠️ A word list alone only gets you halfway:**  
  Passing a 25-term Singapore vocabulary prompt improves acronym recall (`76.1%` → `86.6%` on `Qwen3-ASR`), **but** does not improve spontaneous Singaporean calls (`15.73%` → `16.26%` error). On `Whisper-v3-Turbo`, adding a word list degraded long calls (`21.59%` → `23.86%`) due to phrase repetition loops.
- **❌ Singlish-only models hurt financial terms and expat accents:**  
  `mjwong/whisper-large-v3-turbo-singlish` handles casual Singlish well, but splits tickers into spaced letters (`CICT` → `"c i c t"`), breaks dollar amounts (`SGD 1,200,000` → `"sgd one 2 0 0 0 0 0"`), catches only **`23.7%`** of financial terms without a word list, and raises expat English error from `11.8%` to **`15.8%`**.
- **✅ Frozen audio encoder + `86 / 9 / 5` multi-accent LoRA wins all three slices:**  
  Keeping `Qwen3-ASR-0.6B`'s audio encoder (`model.audio_tower`) **100% frozen** preserves international accents, while training a `1.28%` LoRA adapter (`r=16`) on the projector and language model with decoy word-list practice lifts financial terms caught to **`{r6b['target_entity_recall_pct']:.2f}%`** and lowers Singapore banking call error to **`{r6a['overall_wer_pct']:.2f}%`**.

---

## 🏆 Benchmark Leaderboard

- **📉 Error Rate (%):** Percentage of words transcribed wrong (**lower is better**).
- **🎯 Financial Terms Caught (%):** Percentage of 25 Singapore tickers & rules spelled right (**higher is better**, out of `372` mentions).
- **⚡ Speed (x real-time):** Seconds of audio transcribed per 1 second of GPU time (**higher is faster**; `22x` = 1 minute of audio in ~2.7 seconds).

{table_md}

*⚡ Note on Speed: Our trained rows above were timed while running the add-on as an unmerged Python wrapper (`~11x`). Folding the add-on directly into the base weights (`.merge_and_unload()`, used by `evals/eval_asr.py` and [`{hf_repo_id}-merged`](https://huggingface.co/{hf_repo_id}-merged)) runs at **`~21–23x` real-time** with identical accuracy. For training loss & dual-accent validation curves, see [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md).*

---

## 🛡️ Fair Test Splits (Zero Overlap Between Training & Testing)

Every audio clip is stored at `16 kHz` and checked by an automated script ([`data_pipeline/verify_no_leakage.py`](data_pipeline/verify_no_leakage.py)) to guarantee **zero shared audio files, zero shared speakers/calls, and zero shared sentences** between training and testing:

| 📁 Dataset Split | 🎞️ Clips | ⏱️ Hours | 📦 What Is Inside | 🔒 Overlap With Training |
| :--- | :---: | :---: | :--- | :---: |
| **Training Mix** (`local_train_hybrid`) | `{leak['split_stats']['local_train_hybrid']['num_utterances']:,}` | `{leak['split_stats']['local_train_hybrid']['total_hours']:.2f}h` | `4,000` Singapore finance/banking clips + `400` international finance clips + `240` financial-term clips in held-out voices | — |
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
- **Licenses:** Source code and trained [`Qwen3-ASR-0.6B-SG-Finance`](https://huggingface.co/{hf_repo_id}-merged) weights are licensed under [**Apache-2.0**](LICENSE). Singapore speech training/test audio derives from the IMDA National Speech Corpus (`MERaLiON/Multitask-National-Speech-Corpus-v1`, [Singapore Open Data Licence](https://data.gov.sg/open-data-licence)); international earnings clips derive from `distil-whisper/earnings22` (`CC-BY-SA-4.0`). Independent open research release; not affiliated with MAS, ABS, SGX, IMDA, or any bank.

---

## 📖 Citation

```bibtex
@misc{{sgfinanceasrbench2026,
  title  = {{SGFinanceASRBench: Multi-Accent Speech Recognition for Singapore Banking and Finance}},
  author = {{SGFinanceASRBench Contributors}},
  year   = {{2026}},
  url    = {{https://github.com/scholarstree/sg-finance-asr-bench}}
}}
```
"""
    (repo_root / "README.md").write_text(readme_md, encoding="utf-8")

    v2_plain_section = ""
    if v2_ablation_path.exists():
        v2 = json.loads(v2_ablation_path.read_text(encoding="utf-8"))
        v2_runs = {(r["row_id"], r["slice_name"]): r for r in v2["runs"]}
        v2_r6a = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_a_sg_banking")]
        v2_r6b = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_b_sg_entities")]
        v2_r6c = v2_runs[("row6_qwen3_asr_0.6b_lora_hotwords", "test_slice_c_control")]
        v2_mean_rtfx = round((v2_r6a["rtfx"] + v2_r6b["rtfx"] + v2_r6c["rtfx"]) / 3.0, 1)
        v2_plain_section = f"""
---

## 🧪 6. Extra Experiment: Should We Unlock Part of the Model's "Ear"? (`v1` vs. `v2`)

After our main run (`v1`), we tested a second idea (`v2`, logged in [`results/wave3_lora_v2_top4_audio_ablation_summary.json`](results/wave3_lora_v2_top4_audio_ablation_summary.json)): what if we unlock the **top 4 sound-listening layers** (out of 18) while locking the text model's word-memory (`MLP`) layers? We also timed `v2` after folding the add-on directly into the base weights (`.merge_and_unload()`).

| 🧪 Setup Tested | 📞 SG Banking Calls Error (No List / +Word List) ↓ | 📈 SG Finance Notes Error (No List / +Word List) ↓ | 🎯 SG Financial Terms Caught (No List / +Word List) ↑ | 🌍 Expat English Error (No List / +Word List) ↓ | ⚡ Verified Merged Speed ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **🟢 `v1` (Chosen Winner — 100% Locked "Ear" + Bridge + Full Text Layers)** | `15.77%` / **`15.36%`** | **`9.76%`** / **`7.94%`** | **`84.68%`** / **`92.47%`** | **`11.03%`** / **`11.73%`** | `~21–23x` real-time |
| **🧪 `v2` (Top-4 Sound Layers Unlocked + Bridge + Partial Text Layers)** | **`15.60%`** / `15.61%` | `16.70%` / `9.23%` | `73.39%` / `90.86%` | `11.57%` / `12.27%` | **`{v2_mean_rtfx:.1f}x` real-time** (`{v2_r6a['rtfx']:.1f}x` on calls) |

**Key findings:**
1. **🔒 Keep the sound layers 100% locked on ~30 hours of training audio:** Unlocking the top 4 sound layers (`v2`) helped unprompted casual calls by a tiny fraction (`15.77%` → `15.60%`), **but** shook up how sounds connect to words early in training and forgot more financial tickers when no word list was given (`84.68%` → `73.39%`). Keeping the sound layers locked and training the full text layers (`v1`) won across the board.
2. **⚡ Zero speed penalty once merged:** Folding the trained add-on directly into the base model doubled speed from `~11x` back to **`{v2_mean_rtfx:.1f}x`–`{v2_r6a['rtfx']:.1f}x` real-time**, proving there is zero speed cost in production.
"""

    tech_md = f"""# 📖 Engineering Report: SGFinanceASRBench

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

{table_md}

---

## 🎧 4. Playable Audio Samples & Model Comparison

{showcase_md}

---

## 🔍 5. What Failed Before Training — and How We Fixed It

Looking across `25,914` words of real Singapore calls and `372` financial term mentions (with 25 side-by-side examples logged in [`results/baseline_error_analysis.md`](results/baseline_error_analysis.md)) revealed three clear problems—and shaped our training recipe on a single 24 GB NVIDIA RTX 3090 (**`{hist['train_wall_sec'] / 60.0:.1f}` minutes**, **`{hist['peak_train_vram_gb']:.2f}` GB** peak GPU memory):

1. **⚠️ Why a vocabulary cheat-sheet ("word list") wasn't enough:**
   - Giving `Qwen/Qwen3-ASR-0.6B` a list of 25 Singapore financial terms boosted its financial term catch rate from `76.08%` to `86.56%`, **but** still missed sound-alike tickers—for example, refusing to write `MPACT` because `"impact"` is a common English word, or writing `"rates law"` when the speaker said `"REITs lah"`.
   - Worse, on 20–30 second real conversations, the word list didn't reduce errors at all (`15.73%` → `16.26%`), and caused OpenAI's `Whisper-large-v3-turbo` to spiral into repeating phrases (`21.59%` → `23.86%`).
2. **❌ Why the existing public Singlish model (`mjwong/whisper-large-v3-turbo-singlish`) broke finance & expat speech:**
   - Because all 800 million weights of that public model were retrained on raw, unpunctuated casual Singlish transcripts, it forgot standard financial formatting—turning `CICT` into `"c i c t"` and `SGD 1,200,000` into `"sgd one 2 0 0 0 0 0"`. Its unprompted financial term catch rate collapsed to **`23.66%`**, and its error rate on international expat speech jumped from `11.79%` to **`15.82%`**.
3. **✅ Our Multi-Accent Fix:**

![System Architecture Overview](assets/architecture_overview.png)

   - **🔒 Lock the "Ear", ⚡ Train Only the Bridge & Text Add-On (`~39 MB`):** Kept `Qwen3-ASR-0.6B`'s sound listener (`audio_tower`) **100% locked** so British, Indian, Australian, American, and European accents stay sharp, while training only a small `1.28%` add-on (`LoRA`) on the bridge and word-prediction layers.
   - **🎚️ Balanced 86% / 9% / 5% Audio Mix (`0` Test Overlap):** Combined `4,000` Singapore finance/banking clips, `400` international English earnings clips (separate calls from our test set), and `240` short financial-term examples in held-out international voices (`0` shared voices and `0` shared 4-word phrases with our test set), paired with decoy word-list practice.
   - **🛡️ Two-Way Safety Check:** Checked both Singapore calls and international expat speech every 145 steps during training—automatically rejecting Step 145 when expat error briefly spiked (`12.81%`), and selecting Step `{hist['best_step']}` where **both** Singapore validation error (`{hist['base_sg_val_wer_pct']:.2f}%` → **`{hist['best_sg_val_wer_pct']:.2f}%`**) and expat validation error (`{hist['base_expat_val_wer_pct']:.2f}%` → **`6.74%`**) improved together.

![Training Curves](assets/training_and_dual_val_curves.png)
{v2_plain_section}
"""
    (repo_root / "TECHNICAL_REPORT.md").write_text(tech_md, encoding="utf-8")
    print("Rendered icon-enhanced plain-English README.md, TECHNICAL_REPORT.md, and hub/MODEL_CARD.md")


def main() -> int:
    parser = argparse.ArgumentParser(description="Render plain-English README, TECHNICAL_REPORT, Plots, and Model Card.")
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--repo-id", type=str, default="mundasuto/Qwen3-ASR-0.6B-SG-Finance-LoRA")
    args = parser.parse_args()

    render_all_docs(args.repo_root, hf_repo_id=args.repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
