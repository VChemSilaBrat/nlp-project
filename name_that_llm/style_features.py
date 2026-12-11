"""Versioned per-text numeric features; no corpus fitting or peer-text statistics."""

import math
import re

import numpy as np

STYLE_VERSION = 1
STYLE_NAMES = (
    "log_chars", "log_words", "log_sentences", "mean_word_length", "std_word_length",
    "type_token_ratio", "long_word_ratio", "uppercase_ratio", "digit_ratio", "sentence_length",
    "commas", "periods", "semicolons", "colons", "em_dashes", "en_dashes", "hyphens",
    "apostrophes", "curly_apostrophes", "double_quotes", "curly_quotes", "parentheses",
    "brackets", "exclamations", "questions", "newlines", "bullet_lines", "markdown",
    "contractions", "first_person", "second_person",
)
_WORDS = re.compile(r"\b\w+(?:['’]\w+)?\b")
_SENTENCES = re.compile(r"[.!?]+(?:\s|$)")
_BULLETS = re.compile(r"(?:^|\n)\s*(?:[-*]\s|\d+[.)]\s)")
_CONTRACTIONS = re.compile(r"\b\w+['’](?:t|s|re|ve|ll|d|m)\b", re.I)


def style_features(text):
    words = _WORDS.findall(text)
    lower = [word.lower() for word in words]
    lengths = np.asarray([len(word) for word in words], dtype=float)
    n_words, n_chars = len(words), len(text)
    sentences = len(_SENTENCES.findall(text)) or int(bool(text.strip()))
    word_den, char_den = max(1, n_words), max(1, n_chars)
    alphabetic = sum(char.isalpha() for char in text)
    values = [
        math.log1p(n_chars) / 8, math.log1p(n_words) / 6, math.log1p(sentences) / 4,
        float(lengths.mean()) / 10 if n_words else 0,
        float(lengths.std()) / 10 if n_words else 0,
        len(set(lower)) / word_den, sum(length >= 8 for length in lengths) / word_den,
        sum(char.isupper() for char in text) / max(1, alphabetic),
        sum(char.isdigit() for char in text) / char_den,
        n_words / max(1, sentences) / 50,
    ]
    punctuation = (",", ".", ";", ":", "—", "–", "-", "'", "’", '"', "“”", "()", "[]", "!", "?", "\n")
    values.extend(100 * sum(text.count(char) for char in symbols) / char_den for symbols in punctuation)
    values.extend([
        len(_BULLETS.findall(text)) / max(1, text.count("\n") + 1),
        100 * (text.count("**") + text.count("`")) / char_den,
        len(_CONTRACTIONS.findall(text)) / word_den,
        sum(word in {"i", "we", "my", "our", "us", "me"} for word in lower) / word_den,
        sum(word in {"you", "your", "yours"} for word in lower) / word_den,
    ])
    result = np.asarray(values, dtype=np.float32)
    if result.shape != (len(STYLE_NAMES),) or not np.isfinite(result).all():
        raise ValueError("Invalid style feature vector")
    return result
