"""Structured, grouped, NaN-safe stylometric feature extractor for LLM attribution.

Feature groups are defined a priori from stylometry and prose linguistics
(no corpus fitting or test-peer statistics):
  1. length: character, word, and sentence counts and extremes
  2. punctuation_typography: punctuation rates, spaced/unspaced em-dashes,
     straight vs. curly quotes/apostrophes, clause punctuation, casing, digits
  3. lexical_richness: TTR, Guiraud's R, hapax/dis-legomena, word-length
     distribution, and morphological suffix rates
  4. syntactic_voice: sentence-length distribution/burstiness, punctuation
     density per sentence, contractions, personal pronouns, mid-sentence caps
  5. function_discourse: closed-class English function words and discourse
     markers (plus aggregate stopword/discourse/modal rates)
"""

from collections import Counter
import math
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STYLOMETRY_VERSION = 1

_WORD_RE = re.compile(r"\b\w+\b")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_CONTRACTION_RE = re.compile(r"\b\w+['’](?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
_ALL_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")
_EM_DASH_UNSPACED_RE = re.compile(r"\S—\S")
_COMMA_AND_RE = re.compile(r",\s+and\b", re.IGNORECASE)
_COMMA_BUT_RE = re.compile(r",\s+but\b", re.IGNORECASE)
_COMMA_WHICH_RE = re.compile(r",\s+which\b", re.IGNORECASE)
_MID_SENT_CAP_RE = re.compile(r"(?<=[a-z,;:])\s+[A-Z][a-z]+")

_FIRST_PERSON = frozenset({"i", "we", "my", "our", "us", "me", "myself", "ourselves", "mine", "ours"})
_SECOND_PERSON = frozenset({"you", "your", "yours", "yourself", "yourselves"})
_THIRD_PERSON = frozenset({
    "he", "she", "they", "him", "her", "them", "his", "hers", "their", "theirs",
    "it", "its", "itself", "himself", "herself", "themselves",
})
_MODAL_VERBS = frozenset({"can", "could", "may", "might", "must", "shall", "should", "will", "would"})

# Fixed a priori English function words & discourse markers
# (includes all 30 words from Anna's classical_features.py plus standard closed-class words).
DISCOURSE_MARKERS = (
    "however", "ultimately", "furthermore", "moreover", "therefore", "additionally",
    "also", "while", "because", "rather", "particularly", "especially", "indeed",
    "finally", "thus", "yet", "instead", "meanwhile", "nonetheless", "nevertheless",
    "consequently", "overall", "essentially", "simply", "merely", "largely",
    "typically", "generally", "specifically", "notably", "crucially", "importantly",
    "similarly", "likewise", "conversely", "despite", "although", "though", "whereas",
)

CORE_FUNCTION_WORDS = (
    "not", "but", "and", "or", "nor", "so", "if", "when", "where", "whether",
    "since", "until", "unless", "which", "that", "who", "what",
    "the", "a", "an", "this", "these", "those", "such",
    "of", "to", "in", "by", "with", "through", "for", "on", "at", "from",
    "as", "into", "about", "over", "between", "within", "without", "against",
    "under", "during", "before", "after", "beyond",
    "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "may", "might", "must", "should",
    "each", "every", "both", "all", "some", "many", "most", "more", "less",
    "only", "even", "still", "just", "often", "very",
)

FUNCTION_DISCOURSE_WORDS = tuple(dict.fromkeys(DISCOURSE_MARKERS + CORE_FUNCTION_WORDS))
_DISCOURSE_SET = frozenset(DISCOURSE_MARKERS)

PUNCTUATION_SYMBOLS = (
    ("comma", ","),
    ("period", "."),
    ("colon", ":"),
    ("semicolon", ";"),
    ("excl", "!"),
    ("quest", "?"),
    ("em_dash", "—"),
    ("en_dash", "–"),
    ("hyphen", "-"),
    ("straight_apos", "'"),
    ("curly_apos", "’"),
    ("straight_dquote", '"'),
    ("curly_dquote_l", "“"),
    ("curly_dquote_r", "”"),
    ("paren_l", "("),
    ("paren_r", ")"),
    ("asterisk", "*"),
    ("slash", "/"),
)

FEATURE_GROUPS = {
    "length": (
        "n_chars", "n_words", "n_sentences",
        "log_chars", "log_words", "log_sentences",
        "min_sentence_words", "max_sentence_words",
    ),
    "punctuation_typography": (
        *(f"punct_{name}" for name, _ in PUNCTUATION_SYMBOLS),
        "em_dash_spaced_rate", "em_dash_unspaced_rate",
        "curly_apos_share", "curly_dquote_share",
        "comma_and_rate", "comma_but_rate", "comma_which_rate",
        "uppercase_ratio", "digit_ratio", "all_caps_word_ratio", "non_ascii_ratio",
    ),
    "lexical_richness": (
        "type_token_ratio", "guiraud_r", "hapax_ratio", "dis_legomena_ratio",
        "mean_word_length", "std_word_length",
        "short_word_ratio", "medium_word_ratio", "long_word_ratio", "very_long_word_ratio",
        "suffix_ly_ratio", "suffix_ing_ratio", "suffix_tion_ratio", "suffix_ed_ratio",
    ),
    "syntactic_voice": (
        "mean_sentence_words", "std_sentence_words", "cv_sentence_words",
        "mean_sentence_chars", "commas_per_sentence",
        "punct_per_word", "punct_per_sentence",
        "contraction_ratio",
        "first_person_ratio", "second_person_ratio", "third_person_ratio",
        "mid_sentence_cap_ratio",
    ),
    "function_discourse": (
        "stopword_ratio", "discourse_marker_ratio", "modal_verb_ratio",
        *(f"word_{word}" for word in FUNCTION_DISCOURSE_WORDS),
    ),
}

GROUP_NAMES = tuple(FEATURE_GROUPS.keys())
FEATURE_NAMES = tuple(name for group in GROUP_NAMES for name in FEATURE_GROUPS[group])
FEATURE_TO_GROUP = {name: group for group in GROUP_NAMES for name in FEATURE_GROUPS[group]}


def extract_stylometry(text):
    """Extract a finite dict of stylometric features for one text string."""
    text = "" if text is None else str(text)
    n_chars_raw = len(text)
    char_den = max(n_chars_raw, 1)

    words_raw = _WORD_RE.findall(text)
    words = [w.lower() for w in words_raw]
    n_words_raw = len(words)
    word_den = max(n_words_raw, 1)

    sentences = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    n_sents_raw = len(sentences)
    sent_den = max(n_sents_raw, 1)

    if n_words_raw:
        word_lengths = np.fromiter((len(w) for w in words), dtype=float, count=n_words_raw)
        mean_word_len = float(word_lengths.mean())
        std_word_len = float(word_lengths.std())
        short_word_ratio = float(np.mean(word_lengths <= 3))
        medium_word_ratio = float(np.mean((word_lengths >= 4) & (word_lengths <= 7)))
        long_word_ratio = float(np.mean(word_lengths >= 8))
        very_long_word_ratio = float(np.mean(word_lengths >= 10))
    else:
        mean_word_len = std_word_len = 0.0
        short_word_ratio = medium_word_ratio = long_word_ratio = very_long_word_ratio = 0.0

    if n_sents_raw:
        sent_word_lens = np.fromiter((len(_WORD_RE.findall(s)) for s in sentences), dtype=float, count=n_sents_raw)
        mean_sent_words = float(sent_word_lens.mean())
        std_sent_words = float(sent_word_lens.std())
        cv_sent_words = float(std_sent_words / mean_sent_words) if mean_sent_words > 0 else 0.0
        min_sent_words = float(sent_word_lens.min())
        max_sent_words = float(sent_word_lens.max())
        mean_sent_chars = float(np.mean([len(s) for s in sentences]))
    else:
        mean_sent_words = std_sent_words = cv_sent_words = 0.0
        min_sent_words = max_sent_words = mean_sent_chars = 0.0

    counts = Counter(words)
    n_unique = len(counts)
    alphabetic = sum(c.isalpha() for c in text)
    total_punct = sum(text.count(ch) for _, ch in PUNCTUATION_SYMBOLS)

    straight_apos = text.count("'")
    curly_apos = text.count("’") + text.count("‘") + text.count("ʼ")
    total_apos = straight_apos + curly_apos

    straight_dquote = text.count('"')
    curly_dquote = text.count("“") + text.count("”")
    total_dquote = straight_dquote + curly_dquote

    features = {
        # 1. length
        "n_chars": float(n_chars_raw),
        "n_words": float(n_words_raw),
        "n_sentences": float(n_sents_raw),
        "log_chars": math.log1p(n_chars_raw),
        "log_words": math.log1p(n_words_raw),
        "log_sentences": math.log1p(n_sents_raw),
        "min_sentence_words": min_sent_words,
        "max_sentence_words": max_sent_words,
    }

    # 2. punctuation_typography
    for name, ch in PUNCTUATION_SYMBOLS:
        features[f"punct_{name}"] = text.count(ch) / char_den
    features["em_dash_spaced_rate"] = text.count(" — ") / char_den
    features["em_dash_unspaced_rate"] = len(_EM_DASH_UNSPACED_RE.findall(text)) / char_den
    features["curly_apos_share"] = (curly_apos / total_apos) if total_apos > 0 else 0.0
    features["curly_dquote_share"] = (curly_dquote / total_dquote) if total_dquote > 0 else 0.0
    features["comma_and_rate"] = len(_COMMA_AND_RE.findall(text)) / word_den
    features["comma_but_rate"] = len(_COMMA_BUT_RE.findall(text)) / word_den
    features["comma_which_rate"] = len(_COMMA_WHICH_RE.findall(text)) / word_den
    features["uppercase_ratio"] = sum(c.isupper() for c in text) / max(alphabetic, 1)
    features["digit_ratio"] = sum(c.isdigit() for c in text) / char_den
    features["all_caps_word_ratio"] = len(_ALL_CAPS_RE.findall(text)) / word_den
    features["non_ascii_ratio"] = sum(ord(c) > 127 for c in text) / char_den

    # 3. lexical_richness
    features["type_token_ratio"] = n_unique / word_den
    features["guiraud_r"] = n_unique / math.sqrt(word_den)
    features["hapax_ratio"] = sum(v == 1 for v in counts.values()) / word_den
    features["dis_legomena_ratio"] = sum(v == 2 for v in counts.values()) / word_den
    features["mean_word_length"] = mean_word_len
    features["std_word_length"] = std_word_len
    features["short_word_ratio"] = short_word_ratio
    features["medium_word_ratio"] = medium_word_ratio
    features["long_word_ratio"] = long_word_ratio
    features["very_long_word_ratio"] = very_long_word_ratio
    features["suffix_ly_ratio"] = sum(len(w) >= 5 and w.endswith("ly") for w in words) / word_den
    features["suffix_ing_ratio"] = sum(len(w) >= 5 and w.endswith("ing") for w in words) / word_den
    features["suffix_tion_ratio"] = sum(
        len(w) >= 6 and (w.endswith("tion") or w.endswith("sion")) for w in words
    ) / word_den
    features["suffix_ed_ratio"] = sum(len(w) >= 4 and w.endswith("ed") for w in words) / word_den

    # 4. syntactic_voice
    features["mean_sentence_words"] = mean_sent_words
    features["std_sentence_words"] = std_sent_words
    features["cv_sentence_words"] = cv_sent_words
    features["mean_sentence_chars"] = mean_sent_chars
    features["commas_per_sentence"] = text.count(",") / sent_den
    features["punct_per_word"] = total_punct / word_den
    features["punct_per_sentence"] = total_punct / sent_den
    features["contraction_ratio"] = len(_CONTRACTION_RE.findall(text)) / word_den
    features["first_person_ratio"] = sum(w in _FIRST_PERSON for w in words) / word_den
    features["second_person_ratio"] = sum(w in _SECOND_PERSON for w in words) / word_den
    features["third_person_ratio"] = sum(w in _THIRD_PERSON for w in words) / word_den
    features["mid_sentence_cap_ratio"] = len(_MID_SENT_CAP_RE.findall(text)) / word_den

    # 5. function_discourse
    features["stopword_ratio"] = sum(w in ENGLISH_STOP_WORDS for w in words) / word_den
    features["discourse_marker_ratio"] = sum(w in _DISCOURSE_SET for w in words) / word_den
    features["modal_verb_ratio"] = sum(w in _MODAL_VERBS for w in words) / word_den
    for word in FUNCTION_DISCOURSE_WORDS:
        features[f"word_{word}"] = counts[word] / word_den

    return features


def transform_stylometry(texts, groups=None):
    """Build a finite float64 DataFrame with fixed column order for selected groups."""
    if groups is None:
        columns = list(FEATURE_NAMES)
    else:
        unknown = [g for g in groups if g not in FEATURE_GROUPS]
        if unknown:
            raise ValueError(f"Unknown stylometry group(s): {unknown}")
        columns = [name for g in groups for name in FEATURE_GROUPS[g]]
    frame = pd.DataFrame([extract_stylometry(t) for t in texts])[columns].astype(np.float64)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Non-finite stylometry values encountered")
    return frame
