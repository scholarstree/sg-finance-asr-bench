"""Curated 25-term Singapore financial glossary, Entity Recall, and Entity-WER."""

from __future__ import annotations

from dataclasses import dataclass

import jiwer

from evals.normalizer import normalize_transcript

# Locked 25-term vendor-neutral Singapore financial, REIT, and MAS regulatory glossary.
# All entries are stored in their canonical post-normalizer form.
SG_FINANCE_GLOSSARY_25: tuple[str, ...] = (
    "sora",
    "sibor",
    "cict",
    "mpact",
    "mlt",
    "fct",
    "sti",
    "sgx",
    "mas",
    "mas notice 626",
    "faa-n16",
    "sfa",
    "abs code",
    "dpu",
    "reit",
    "s-reit",
    "sgd",
    "bps",
    "yoy",
    "qoq",
    "nav",
    "aum",
    "cpf",
    "srs",
    "t-bill",
)

# Plural surface aliases mapped to canonical glossary key during span detection
_SURFACE_TO_CANONICAL: dict[tuple[str, ...], str] = {
    tuple(term.split()): term for term in SG_FINANCE_GLOSSARY_25
}
_SURFACE_TO_CANONICAL[("reits",)] = "reit"
_SURFACE_TO_CANONICAL[("s-reits",)] = "s-reit"
_SURFACE_TO_CANONICAL[("t-bills",)] = "t-bill"

# Sort longest multi-word spans first so "mas notice 626" matches as one entity
# rather than greedily matching standalone "mas".
_SORTED_PATTERNS: list[tuple[tuple[str, ...], str]] = sorted(
    _SURFACE_TO_CANONICAL.items(),
    key=lambda kv: (-len(kv[0]), kv[1]),
)


@dataclass(frozen=True)
class EntitySpan:
    """Token span [start, end) of a detected financial glossary term."""

    canonical: str
    start: int
    end: int


@dataclass
class UtteranceEntityScore:
    """Per-utterance entity alignment outcome."""

    ref_entities: list[str]
    matched_entities: list[str]
    missed_entities: list[str]
    ref_entity_tokens: int
    entity_token_errors: int
    spurious_entity_insertions: int


def extract_entity_spans(normalized_text: str) -> list[EntitySpan]:
    """Greedy longest-match token-boundary extraction of glossary spans."""
    if not normalized_text:
        return []
    tokens = normalized_text.split()
    n = len(tokens)
    spans: list[EntitySpan] = []
    i = 0
    while i < n:
        matched = False
        for pattern_tokens, canonical in _SORTED_PATTERNS:
            plen = len(pattern_tokens)
            if i + plen <= n and tuple(tokens[i : i + plen]) == pattern_tokens:
                spans.append(EntitySpan(canonical=canonical, start=i, end=i + plen))
                i += plen
                matched = True
                break
        if not matched:
            i += 1
    return spans


def extract_entities(text: str, *, already_normalized: bool = False) -> list[str]:
    """Return ordered list of canonical glossary terms present in text."""
    norm = text if already_normalized else normalize_transcript(text)
    return [span.canonical for span in extract_entity_spans(norm)]


def score_utterance_entities(
    normalized_ref: str,
    normalized_hyp: str,
) -> UtteranceEntityScore:
    """Score glossary entity recall and token-level Entity-WER via word alignment.

    Uses `jiwer.process_words` alignment chunks so a reference entity span is
    counted as matched only if its entire token span aligns as `equal` in the
    hypothesis (preventing false positives from out-of-place hallucinations).
    Also counts spurious glossary insertions in the hypothesis.
    """
    ref_spans = extract_entity_spans(normalized_ref)
    hyp_spans = extract_entity_spans(normalized_hyp)

    if not normalized_ref and not normalized_hyp:
        return UtteranceEntityScore([], [], [], 0, 0, 0)

    if not normalized_ref:
        spurious_tokens = sum(s.end - s.start for s in hyp_spans)
        return UtteranceEntityScore([], [], [], 0, spurious_tokens, len(hyp_spans))

    if not normalized_hyp:
        ref_ents = [s.canonical for s in ref_spans]
        ref_toks = sum(s.end - s.start for s in ref_spans)
        return UtteranceEntityScore(ref_ents, [], ref_ents, ref_toks, ref_toks, 0)

    out = jiwer.process_words(normalized_ref, normalized_hyp)
    alignments = out.alignments[0]

    # Track which reference token indices and hypothesis token indices aligned as EQUAL
    equal_ref_to_hyp: dict[int, int] = {}
    equal_hyp_indices: set[int] = set()
    for chunk in alignments:
        if chunk.type == "equal":
            for offset in range(chunk.ref_end_idx - chunk.ref_start_idx):
                r_idx = chunk.ref_start_idx + offset
                h_idx = chunk.hyp_start_idx + offset
                equal_ref_to_hyp[r_idx] = h_idx
                equal_hyp_indices.add(h_idx)

    matched_entities: list[str] = []
    missed_entities: list[str] = []
    ref_entity_tokens = 0
    entity_token_errors = 0

    for span in ref_spans:
        span_len = span.end - span.start
        ref_entity_tokens += span_len
        # Check whether every token in the entity span aligned as equal & contiguous
        aligned_hyps = [equal_ref_to_hyp.get(r_i) for r_i in range(span.start, span.end)]
        is_exact_contiguous = (
            all(h_i is not None for h_i in aligned_hyps)
            and aligned_hyps == list(range(aligned_hyps[0], aligned_hyps[0] + span_len))  # type: ignore[arg-type,operator]
        )
        if is_exact_contiguous:
            matched_entities.append(span.canonical)
        else:
            missed_entities.append(span.canonical)
            # Count how many tokens inside this entity span were NOT equal
            missing_toks = sum(1 for h_i in aligned_hyps if h_i is None)
            entity_token_errors += max(1, missing_toks)

    # Spurious glossary entity insertions in hypothesis (none of their tokens matched a ref entity)
    spurious_insertions = 0
    for h_span in hyp_spans:
        if not any(h_i in equal_hyp_indices for h_i in range(h_span.start, h_span.end)):
            spurious_insertions += 1
            entity_token_errors += h_span.end - h_span.start

    return UtteranceEntityScore(
        ref_entities=[s.canonical for s in ref_spans],
        matched_entities=matched_entities,
        missed_entities=missed_entities,
        ref_entity_tokens=ref_entity_tokens,
        entity_token_errors=entity_token_errors,
        spurious_entity_insertions=spurious_insertions,
    )


def build_default_hotword_prompt() -> str:
    """Standardized hotword context prompt used symmetrically in Rows 2, 4, and 6."""
    display_terms = [
        "SORA",
        "SIBOR",
        "CICT",
        "MPACT",
        "MLT",
        "FCT",
        "STI",
        "SGX",
        "MAS",
        "MAS Notice 626",
        "FAA-N16",
        "SFA",
        "ABS Code",
        "DPU",
        "REIT",
        "S-REIT",
        "SGD",
        "bps",
        "YoY",
        "QoQ",
        "NAV",
        "AUM",
        "CPF",
        "SRS",
        "T-bill",
    ]
    return "Singapore banking and wealth vocabulary: " + ", ".join(display_terms) + "."
