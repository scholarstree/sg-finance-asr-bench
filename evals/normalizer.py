"""Deterministic Singlish + Singapore Financial English transcript normalizer.

Applied identically to ground-truth references and all ASR predictions before
computing WER, CER, and Financial Entity Recall so dataset annotation brackets,
hesitation tags, punctuation, or equivalent financial unit spellings never
distort model comparisons.
"""

from __future__ import annotations

import re
import unicodedata

# Spoken Singlish pragmatic particles frequently wrapped in brackets in IMDA NSC
SINGLISH_LEXICAL_PARTICLES: frozenset[str] = frozenset(
    {
        "lah",
        "la",
        "leh",
        "lor",
        "lo",
        "loh",
        "meh",
        "mah",
        "hor",
        "sia",
        "siah",
        "liao",
        "wah",
        "walao",
        "alamak",
        "aiyah",
        "aiya",
        "aiyo",
        "aiyoh",
        "shiok",
        "paiseh",
        "kiasu",
        "can",
        "one",
        "ah",
        "oh",
        "eh",
        "orh",
        "what",
        "ha",
        "hah",
        "ya",
        "yah",
        "nah",
        "aah",
    }
)

# Non-lexical hesitation fillers stripped symmetrically across models and corpora
HESITATION_FILLERS: frozenset[str] = frozenset(
    {
        "uh",
        "uhh",
        "uhm",
        "um",
        "umm",
        "erm",
        "er",
        "err",
        "hmm",
        "hm",
        "mhm",
        "mmhmm",
        "mm",
        "mmm",
        "uh-huh",
        "uhhuh",
        "ppb",
        "ppc",
        "ppl",
        "ppo",
        "pps",
        "ppx",
    }
)

# Non-speech paralinguistic / acoustic annotations in square or round brackets
NON_SPEECH_BRACKET_WORDS: frozenset[str] = frozenset(
    {
        "noise",
        "laughter",
        "laugh",
        "cough",
        "breath",
        "breathing",
        "sigh",
        "inaudible",
        "unintelligible",
        "unk",
        "unknown",
        "silence",
        "pause",
        "music",
        "applause",
        "hesitation",
        "hes",
        "overlap",
        "babble",
        "static",
        "click",
        "smack",
        "sniff",
        "throat",
        "clearing",
        "gasp",
        "yawn",
        "groan",
        "chuckle",
        "giggle",
        "uh",
        "uhh",
        "uhm",
        "um",
        "umm",
        "er",
        "err",
        "erm",
        "mm",
        "mmm",
        "hmm",
        "hm",
        "mhm",
        "mmhmm",
        "ppb",
        "ppc",
        "ppl",
        "ppo",
        "pps",
        "ppx",
        "fil",
        "spk",
    }
)

# Preserved hyphenated Singapore financial & regulatory tokens
PRESERVED_HYPHEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # MAS FAA-N16 regulatory notice variations ("faa-n16", "faa n16", "faa dash n16", "faa n 16")
    (re.compile(r"\bfaa(?:\s*-\s*|\s+dash\s+|\s+)n\s*-?\s*16\b"), "faa__HYPHEN__n16"),
    # S-REIT / S-REITs
    (re.compile(r"\bs\s*-\s*reits?\b"), "s__HYPHEN__reit"),
    # T-bill / T-bills / treasury bill(s) when hyphenated
    (re.compile(r"\bt\s*-\s*bills?\b"), "t__HYPHEN__bill"),
)

# Spoken number lexicon for deterministic cardinal/decimal conversion
_ONES: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
# Note: standalone "one" is intentionally handled conservatively (only converted
# when part of a compound number, decimal, or followed by a numeric scale/unit)
# so Singlish sentence-final pragmatic "one" ("expensive one lah") is untouched.
_ONES_WITH_ONE: dict[str, int] = {**_ONES, "one": 1}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_NUMERIC_FOLLOWERS: frozenset[str] = frozenset(
    {
        "percent",
        "bps",
        "basis",
        "sgd",
        "usd",
        "dollar",
        "dollars",
        "cent",
        "cents",
        "hundred",
        "thousand",
        "million",
        "billion",
        "trillion",
        "point",
        "year",
        "years",
        "month",
        "months",
    }
)

_ANGLE_TAG_RE = re.compile(r"<[^>]*>")
_SQUARE_OR_PAREN_RE = re.compile(r"(\[[^\]]*\]|\([^\)]*\))")
_INITIALISM_DOTS_RE = re.compile(r"\b(?:[a-z]\.){2,}[a-z]?\b")
_COMMA_IN_NUMBER_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _replace_bracketed(match: re.Match[str]) -> str:
    raw = match.group(0)
    inner = raw[1:-1].strip().lower()
    inner_clean = re.sub(r"[^a-z0-9\s-]", "", inner).strip()
    if not inner_clean:
        return " "
    if inner_clean in SINGLISH_LEXICAL_PARTICLES:
        return f" {inner_clean} "
    words = inner_clean.split()
    if all(w in NON_SPEECH_BRACKET_WORDS or re.fullmatch(r"pp[a-z]", w) for w in words):
        return " "
    # IMDA NSC sometimes wraps unclear/code-switched tags like [mandarin] or [malay] or [singlish]
    if inner_clean in {"mandarin", "chinese", "malay", "tamil", "hokkien", "cantonese", "redacted", "pii"}:
        return " "
    # Default for round parentheses in transcripts: keep spoken words unless non-speech;
    # for square brackets in NSC, non-particle tags are annotation metadata.
    if raw.startswith("["):
        return " "
    return f" {inner_clean} "


def _convert_spoken_numbers(tokens: list[str]) -> list[str]:
    """Convert unambiguous spoken English numbers and decimals into digits.

    Examples:
      ['twenty', 'five', 'bps'] -> ['25', 'bps']
      ['three', 'point', 'eight', 'percent'] -> ['3.8', 'percent']
      ['notice', 'six', 'two', 'six'] -> ['notice', '626']
      ['notice', 'six', 'twenty', 'six'] -> ['notice', '626']
      ['expensive', 'one', 'lah'] -> ['expensive', 'one', 'lah']
    """
    out: list[str] = []
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]

        # Decimal pattern: <int_word_or_digit> "point" <digit_words...>
        if i + 2 < n and tokens[i + 1] == "point":
            left_val: str | None = None
            if tok.isdigit():
                left_val = tok
            elif tok in _ONES_WITH_ONE:
                left_val = str(_ONES_WITH_ONE[tok])
            elif tok in _TENS:
                left_val = str(_TENS[tok])

            if left_val is not None and (tokens[i + 2] in _ONES_WITH_ONE or tokens[i + 2].isdigit()):
                frac_digits: list[str] = []
                j = i + 2
                while j < n:
                    if tokens[j] in _ONES_WITH_ONE and _ONES_WITH_ONE[tokens[j]] < 10:
                        frac_digits.append(str(_ONES_WITH_ONE[tokens[j]]))
                        j += 1
                    elif tokens[j].isdigit():
                        frac_digits.append(tokens[j])
                        j += 1
                    else:
                        break
                if frac_digits:
                    out.append(f"{left_val}.{''.join(frac_digits)}")
                    i = j
                    continue

        # 3-digit code reading after "notice" (e.g., "notice six two six" or "notice six twenty six" -> "626")
        if tok == "notice" and i + 2 < n:
            out.append(tok)
            if (
                i + 3 < n
                and tokens[i + 1] in _ONES_WITH_ONE
                and _ONES_WITH_ONE[tokens[i + 1]] < 10
                and tokens[i + 2] in _ONES_WITH_ONE
                and _ONES_WITH_ONE[tokens[i + 2]] < 10
                and tokens[i + 3] in _ONES_WITH_ONE
                and _ONES_WITH_ONE[tokens[i + 3]] < 10
            ):
                d1 = _ONES_WITH_ONE[tokens[i + 1]]
                d2 = _ONES_WITH_ONE[tokens[i + 2]]
                d3 = _ONES_WITH_ONE[tokens[i + 3]]
                out.append(f"{d1}{d2}{d3}")
                i += 4
                continue
            if (
                i + 3 < n
                and tokens[i + 1] in _ONES_WITH_ONE
                and 0 < _ONES_WITH_ONE[tokens[i + 1]] < 10
                and tokens[i + 2] in _TENS
                and tokens[i + 3] in _ONES_WITH_ONE
                and _ONES_WITH_ONE[tokens[i + 3]] < 10
            ):
                d1 = _ONES_WITH_ONE[tokens[i + 1]]
                d23 = _TENS[tokens[i + 2]] + _ONES_WITH_ONE[tokens[i + 3]]
                out.append(f"{d1}{d23}")
                i += 4
                continue
            i += 1
            continue

        # Compound tens + ones: "twenty five" -> "25" (and optional "point X")
        if tok in _TENS:
            val = _TENS[tok]
            j = i + 1
            if j < n and tokens[j] in _ONES_WITH_ONE and _ONES_WITH_ONE[tokens[j]] < 10:
                val += _ONES_WITH_ONE[tokens[j]]
                j += 1
            if j + 1 < n and tokens[j] == "point" and (tokens[j + 1] in _ONES_WITH_ONE or tokens[j + 1].isdigit()):
                frac_digits = []
                k = j + 1
                while k < n and (
                    (tokens[k] in _ONES_WITH_ONE and _ONES_WITH_ONE[tokens[k]] < 10) or tokens[k].isdigit()
                ):
                    frac_digits.append(tokens[k] if tokens[k].isdigit() else str(_ONES_WITH_ONE[tokens[k]]))
                    k += 1
                out.append(f"{val}.{''.join(frac_digits)}")
                i = k
                continue
            out.append(str(val))
            i = j
            continue

        # Standalone "one" only when followed by a numeric scale or financial unit
        if tok == "one":
            if i + 1 < n and tokens[i + 1] in _NUMERIC_FOLLOWERS:
                if tokens[i + 1] == "hundred":
                    val = 100
                    j = i + 2
                    if j < n and tokens[j] == "and":
                        j += 1
                    if j < n and tokens[j] in _TENS:
                        val += _TENS[tokens[j]]
                        j += 1
                        if j < n and tokens[j] in _ONES_WITH_ONE and _ONES_WITH_ONE[tokens[j]] < 10:
                            val += _ONES_WITH_ONE[tokens[j]]
                            j += 1
                    elif j < n and tokens[j] in _ONES_WITH_ONE:
                        val += _ONES_WITH_ONE[tokens[j]]
                        j += 1
                    out.append(str(val))
                    i = j
                    continue
                out.append("1")
                i += 1
                continue
            out.append(tok)
            i += 1
            continue

        # Cardinals 2..19 (and "zero" when followed by numeric unit; leave "oh" as discourse exclamation!)
        if tok in _ONES and tok != "oh":
            val = _ONES[tok]
            j = i + 1
            if j < n and tokens[j] == "hundred":
                val *= 100
                j += 1
                if j < n and tokens[j] == "and":
                    j += 1
                if j < n and tokens[j] in _TENS:
                    val += _TENS[tokens[j]]
                    j += 1
                    if j < n and tokens[j] in _ONES_WITH_ONE and _ONES_WITH_ONE[tokens[j]] < 10:
                        val += _ONES_WITH_ONE[tokens[j]]
                        j += 1
                elif j < n and tokens[j] in _ONES_WITH_ONE:
                    val += _ONES_WITH_ONE[tokens[j]]
                    j += 1
            out.append(str(val))
            i = j
            continue

        out.append(tok)
        i += 1

    return out


def normalize_transcript(text: str) -> str:
    """Deterministically normalize an ASR ground-truth or predicted transcript.

    Key stages:
    1. Unicode NFKC + lowercase + quote/dash canonicalization.
    2. Strip IMDA NSC angle tags (`<unk>`) and non-speech brackets (`[noise]`, `(uh)`),
       while unwrapping spoken Singlish particles (`[lah]` -> `lah`).
    3. Strip emphasis markers (`**`), collapse dotted initialisms (`D.P.U.` -> `dpu`),
       and protect canonical hyphenated financial codes (`FAA-N16`, `S-REIT`, `T-bill`).
    4. Standardize currencies (`S$` / `s dollars` / `singapore dollars` -> `sgd`),
       spoken numbers/decimals (`twenty-five` -> `25`, `three point eight` -> `3.8`),
       financial units (`basis points` -> `bps`, `3.8 percent` -> `3.8%`), and
       time-horizon phrases (`year-on-year` -> `yoy`, `quarter-on-quarter` -> `qoq`).
    5. Strip remaining punctuation (except `%`, `.` inside decimals, `-` inside
       protected codes, and `'` inside English contractions) and hesitation fillers.
    """
    if not text:
        return ""

    # 1. Unicode NFKC + lowercase + normalize apostrophes/dashes
    s = unicodedata.normalize("NFKC", text).lower()
    s = s.replace("’", "'").replace("‘", "'").replace("`", "'")
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")

    # 2. Strip angle-bracket tags and resolve square/round bracket annotations
    s = _ANGLE_TAG_RE.sub(" ", s)
    s = _SQUARE_OR_PAREN_RE.sub(_replace_bracketed, s)

    # Remove asterisk emphasis markers (** or *word*)
    s = s.replace("*", " ")

    # 3. Collapse dotted acronyms ("d.p.u." -> "dpu", "u.s." -> "us", "f.a.a." -> "faa")
    s = _INITIALISM_DOTS_RE.sub(lambda m: m.group(0).replace(".", ""), s)

    # Strip thousand-separator commas inside digits ("25,000" -> "25000")
    s = _COMMA_IN_NUMBER_RE.sub("", s)

    # Currency symbol prefixes before stripping punctuation ("s$500" -> "sgd 500", "us$10" -> "usd 10")
    s = re.sub(r"\bsgd\s*\$\s*(\d)", r"sgd \1", s)
    s = re.sub(r"\busd\s*\$\s*(\d)", r"usd \1", s)
    s = re.sub(r"\bs\$\s*(\d)", r"sgd \1", s)
    s = re.sub(r"\bus\$\s*(\d)", r"usd \1", s)
    s = re.sub(r"\bs\$\b", "sgd", s)
    s = re.sub(r"\bus\$\b", "usd", s)

    # Normalize common hyphenated phrases before general hyphen splitting
    s = re.sub(r"\byear-on-year\b", "yoy", s)
    s = re.sub(r"\bquarter-on-quarter\b", "qoq", s)
    s = re.sub(r"\bmonth-on-month\b", "mom", s)

    # Protect canonical hyphenated Singapore financial codes (FAA-N16, S-REIT, T-bill)
    for pattern, placeholder in PRESERVED_HYPHEN_PATTERNS:
        s = pattern.sub(placeholder, s)

    # Protect decimal points and percentage symbols before stripping punctuation
    s = re.sub(r"(\d)\.(\d)", r"\1__DOT__\2", s)
    s = re.sub(r"(\d)\s*%", r"\1__PCT__ ", s)

    # Replace remaining hyphens and slashes with spaces ("twenty-five" -> "twenty five")
    s = s.replace("-", " ").replace("/", " ")

    # Keep only ASCII/Unicode letters, digits, underscores (for placeholders), spaces, and internal apostrophes
    s = re.sub(r"[^\w\s']", " ", s)
    # Strip leading/trailing apostrophes around words while keeping contractions ("don't", "it's")
    s = re.sub(r"(?<!\w)'|'(?!\w)", " ", s)

    # Restore protected placeholders (except __PCT__ which joins after number conversion)
    s = s.replace("__DOT__", ".")
    s = s.replace("__HYPHEN__", "-")

    # Tokenize and convert spoken numbers + filter non-lexical hesitation fillers
    raw_tokens = [t for t in s.split() if t not in HESITATION_FILLERS]
    num_tokens = _convert_spoken_numbers(raw_tokens)
    s = " ".join(num_tokens)
    s = s.replace("__PCT__", "%")

    #Re-check FAA-N16 in case "faa n sixteen" became "faa n 16" after spoken-number conversion
    s = re.sub(r"\bfaa\s+(?:dash\s+)?n\s*16\b", "faa-n16", s)

    # 4. Canonical financial unit & phrase standardization
    s = re.sub(r"\byear\s+on\s+year\b", "yoy", s)
    s = re.sub(r"\bquarter\s+on\s+quarter\b", "qoq", s)
    s = re.sub(r"\bmonth\s+on\s+month\b", "mom", s)
    s = re.sub(r"\bbasis\s+points?\b", "bps", s)
    s = re.sub(r"\bsingapore\s+dollars?\b", "sgd", s)
    s = re.sub(r"\bsing\s+dollars?\b", "sgd", s)
    s = re.sub(r"\bs\s+dollars?\b", "sgd", s)
    s = re.sub(r"\bus\s+dollars?\b", "usd", s)
    s = re.sub(r"\btreasury\s+bills?\b", "t-bill", s)
    s = re.sub(r"\bt\s+bills?\b", "t-bill", s)

    # Standardize numeric percentages: "3.8 percent" / "3.8 per cent" / "3.8 %" -> "3.8%"
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:percent|per\s+cent|%)(?=\s|$)", r"\1%", s)
    s = re.sub(r"\bper\s+cent\b", "percent", s)
    s = re.sub(r"\bok\b", "okay", s)
    # IMDA NSC annotators spell conversational "yeah"/"yah" as "ya"; canonicalize fairly
    s = re.sub(r"\b(?:yeah|yah)\b", "ya", s)

    # Collapse whitespace
    return re.sub(r"\s+", " ", s).strip()


def clean_asr_training_target(raw_text: str) -> str:
    """Strip diarization speaker tags (`<Speaker1>:`), `(err)`/`(ppb)` noise markers,
    and unwrap Singlish `[lah]` particles while keeping clean natural English/Singlish
    text suitable for supervised ASR fine-tuning."""
    if not raw_text:
        return ""
    s = unicodedata.normalize("NFKC", raw_text)
    # Remove <Speaker1>:, <Speaker2>:, <unk>, etc.
    s = re.sub(r"<[^>]*>\s*:?", " ", s)
    # Unwrap Singlish particles in square brackets, strip non-speech parens/brackets
    s = _SQUARE_OR_PAREN_RE.sub(_replace_bracketed, s)
    s = s.replace("*", " ")
    return re.sub(r"\s+", " ", s).strip()
