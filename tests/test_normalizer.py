"""Unit tests locking transcript normalization and Singapore financial entity scoring."""

from __future__ import annotations

from evals.entity_metrics import (
    SG_FINANCE_GLOSSARY_25,
    extract_entities,
    score_utterance_entities,
)
from evals.normalizer import clean_asr_training_target, normalize_transcript


def test_glossary_has_25_unique_canonical_terms() -> None:
    assert len(SG_FINANCE_GLOSSARY_25) == 25
    assert len(set(SG_FINANCE_GLOSSARY_25)) == 25
    for term in SG_FINANCE_GLOSSARY_25:
        assert normalize_transcript(term) == term


def test_imda_nsc_singlish_particles_vs_nonspeech_tags() -> None:
    raw = "<unk> (uh) [noise] [lah] CICT DPU up 25 bps [laughter] ** [leh]"
    assert normalize_transcript(raw) == "lah cict dpu up 25 bps leh"


def test_meralion_mnsc_speaker_tags_and_paralinguistic_codes() -> None:
    mnsc_raw = (
        "<Speaker1>: ya never try (err) [ah] very interesting [lah]\n"
        "<Speaker2>: (mm) (ppb) OK [lor] (mmhmm)"
    )
    assert normalize_transcript(mnsc_raw) == "ya never try ah very interesting lah okay lor"
    cleaned = clean_asr_training_target(mnsc_raw)
    assert "<Speaker" not in cleaned
    assert "(err)" not in cleaned
    assert "(ppb)" not in cleaned
    assert "lah" in cleaned and "lor" in cleaned


def test_singlish_sentence_final_one_preserved() -> None:
    raw = "This fixed deposit rate always very low one [lah]!"
    assert normalize_transcript(raw) == "this fixed deposit rate always very low one lah"


def test_financial_units_and_spoken_equivalents_match() -> None:
    spoken = "SORA rose twenty-five basis points to three point eight per cent on S$25,000"
    written = "sora rose 25 bps to 3.8% on SGD 25000."
    assert normalize_transcript(spoken) == "sora rose 25 bps to 3.8% on sgd 25000"
    assert normalize_transcript(written) == "sora rose 25 bps to 3.8% on sgd 25000"


def test_singapore_currency_and_horizon_variants() -> None:
    a = "D.P.U. grew 4.2 percent year-on-year to 150 Singapore dollars"
    b = "DPU grew 4.2% YoY to 150 s dollars"
    assert normalize_transcript(a) == "dpu grew 4.2% yoy to 150 sgd"
    assert normalize_transcript(b) == "dpu grew 4.2% yoy to 150 sgd"


def test_regulatory_codes_strict_vs_spaced_variants() -> None:
    assert normalize_transcript("Review MAS Notice 626 and FAA-N16 under the ABS Code.") == (
        "review mas notice 626 and faa-n16 under the abs code"
    )
    assert normalize_transcript("review mas notice six two six and faa dash n sixteen") == (
        "review mas notice 626 and faa-n16"
    )
    # Misspelled ticker or spaced single-letter fallback stays distinct from exact ticker
    assert normalize_transcript("C I C T") == "c i c t"
    assert normalize_transcript("C.I.C.T.") == "cict"


def test_entity_extraction_longest_match_no_double_counting() -> None:
    norm = normalize_transcript("MAS updated MAS Notice 626 and FAA-N16 for S-REITs and T-bills.")
    entities = extract_entities(norm, already_normalized=True)
    assert entities == ["mas", "mas notice 626", "faa-n16", "s-reit", "t-bill"]


def test_entity_alignment_recall_and_spurious_insertions() -> None:
    ref = normalize_transcript("Client rolled SGD 500000 into 6 month T-bill as SORA eased 25 bps.")
    hyp_good = normalize_transcript("client rolled s$500,000 into 6 month treasury bill as sora eased twenty five basis points")
    score_good = score_utterance_entities(ref, hyp_good)
    assert score_good.ref_entities == ["sgd", "t-bill", "sora", "bps"]
    assert score_good.matched_entities == ["sgd", "t-bill", "sora", "bps"]
    assert score_good.missed_entities == []
    assert score_good.entity_token_errors == 0

    hyp_missed = normalize_transcript("client rolled sgd 500000 into 6 month table as sarah eased 25 bps cict")
    score_missed = score_utterance_entities(ref, hyp_missed)
    assert score_missed.matched_entities == ["sgd", "bps"]
    assert score_missed.missed_entities == ["t-bill", "sora"]
    assert score_missed.spurious_entity_insertions == 1  # hallucinated "cict"
    assert score_missed.entity_token_errors == 3  # 2 missed + 1 spurious
