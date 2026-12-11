"""Shared deterministic text transformations for E4 formatting-robustness experiments.

The seven core transformations replicate Anna's `tfidf_ablation.py` verbatim so all
team arms share identical perturbation definitions. `Normalize typography` is added
as an eighth, softer intervention that maps curly quotes/apostrophes and dashes to
ASCII equivalents without deleting standard punctuation.
"""

import re
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"\b\w+\b")


def identity(text):
    return text


def no_markdown(text):
    """Exact replica of Anna's `no_markdown` transformation."""
    # Keep visible link text, remove link destinations
    text = re.sub(r"!?\[([^\]\n]*)\]\([^)\n]*\)", r"\1", text)
    # Remove fenced code markers, keep the code
    text = re.sub(r"(?m)^[ \t]*(`{3,}|~{3,})[^\n]*$", "", text)
    # Remove headings, quotes, list markers and horizontal rules
    text = re.sub(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|(?:>[ \t]*)+|[-+*][ \t]+|\d+[.)][ \t]+)", "", text)
    text = re.sub(r"(?m)^[ \t]*(?:[-*_][ \t]*){3,}$", "", text)
    # Remove paired emphasis and inline code markers, preserve contents
    for marker in ("**", "__", "~~", "*", "_", "`"):
        m = re.escape(marker)
        text = re.sub(m + r"([^\n]+?)" + m, r"\1", text)
    return text


def no_punctuation(text):
    """Exact replica of Anna's `no_punctuation` transformation."""
    return "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)


def no_em_dash(text):
    """Exact replica of Anna's `no_em_dash` transformation."""
    return text.replace("—", " ")


def normalize_apostrophes(text):
    """Exact replica of Anna's `normalize_apostrophes` transformation."""
    return text.translate(str.maketrans({"’": "'", "‘": "'", "ʼ": "'"}))


def normalize_typography(text):
    """Normalize non-ASCII typographic punctuation to ASCII while keeping ASCII punctuation."""
    text = text.translate(str.maketrans({
        "’": "'",
        "‘": "'",
        "ʼ": "'",
        "“": '"',
        "”": '"',
        "—": "-",
        "–": "-",
        "\u00a0": " ",
    }))
    return text.replace("…", "...")


def lowercase(text):
    return text.lower()


def no_stopwords(text):
    """Exact replica of Anna's `no_stopwords` transformation."""
    return re.sub(
        r"\b\w+\b",
        lambda m: "" if m.group().lower() in ENGLISH_STOP_WORDS else m.group(),
        text,
    )


def combined_normalization(text):
    """Exact replica of Anna's `combined_normalization` transformation."""
    return no_punctuation(no_markdown(text)).lower()


TRANSFORMATIONS = {
    "Original": identity,
    "No Markdown": no_markdown,
    "Normalize typography": normalize_typography,
    "No em dash": no_em_dash,
    "Normalized apostrophes": normalize_apostrophes,
    "Lowercase": lowercase,
    "No punctuation": no_punctuation,
    "No stopwords": no_stopwords,
    "Combined normalization": combined_normalization,
}

PERTURBATION_NAMES = tuple(name for name in TRANSFORMATIONS if name != "Original")

TRANSFORMATION_SLUGS = {
    "Original": "original",
    "No Markdown": "no_markdown",
    "Normalize typography": "normalize_typography",
    "No em dash": "no_em_dash",
    "Normalized apostrophes": "normalized_apostrophes",
    "Lowercase": "lowercase",
    "No punctuation": "no_punctuation",
    "No stopwords": "no_stopwords",
    "Combined normalization": "combined_normalization",
}


def apply_transformation(texts, name):
    if name not in TRANSFORMATIONS:
        raise ValueError(f"Unknown transformation: {name}")
    fn = TRANSFORMATIONS[name]
    if isinstance(texts, pd.Series):
        return texts.map(fn)
    return [fn(t) for t in texts]


def transformation_coverage(texts, names=None):
    """Summarize coverage and length deltas for each transformation on a Series of texts."""
    series = pd.Series(texts, dtype=str)
    orig_chars = series.str.len()
    orig_words = series.map(lambda t: len(_WORD_RE.findall(t)))
    selected = list(TRANSFORMATIONS) if names is None else list(names)
    rows = []
    for name in selected:
        out = apply_transformation(series, name)
        out_chars = out.str.len()
        out_words = out.map(lambda t: len(_WORD_RE.findall(t)))
        rows.append({
            "transformation": name,
            "changed_count": int((out != series).sum()),
            "changed_fraction": float((out != series).mean()),
            "mean_char_delta": float((out_chars - orig_chars).mean()),
            "mean_word_delta": float((out_words - orig_words).mean()),
            "min_chars_after": int(out_chars.min()),
            "min_words_after": int(out_words.min()),
            "empty_after": int((out.str.strip() == "").sum()),
        })
    return pd.DataFrame(rows)
