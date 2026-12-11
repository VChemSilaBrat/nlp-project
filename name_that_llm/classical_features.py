"""Handcrafted features from Baseline 1.0."""
import numpy as np
import re
from collections import Counter

def extract_features(text):

    words = re.findall(r"\b\w+\b", text.lower())
    sentences = [
        s for s in re.split(r'[.!?]+', text)
        if s.strip()
    ]

    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)

    word_lengths = [len(w) for w in words]
    sentence_lengths = [len(s.split()) for s in sentences]

    counts = Counter(words)

    features = {
        # Length
        'n_chars': len(text),
        'n_words': len(words),
        'n_sentences': len(sentences),

        # Word structure
        'mean_word_length': np.mean(word_lengths),
        'std_word_length': np.std(word_lengths),
        'long_word_ratio': sum(len(w) >= 8 for w in words) / n_words,

        # Sentence structure
        'mean_sentence_length': np.mean(sentence_lengths),
        'std_sentence_length': np.std(sentence_lengths),

        # Vocabulary
        'unique_word_ratio': len(counts) / n_words,
        'hapax_ratio': sum(v == 1 for v in counts.values()) / n_words,

        # Formatting
        'newline_ratio': text.count('\n') / n_chars,
        'uppercase_ratio': sum(c.isupper() for c in text) / n_chars,
        'digit_ratio': sum(c.isdigit() for c in text) / n_chars,
    }

    # Punctuation
    for char in [',', '.', ':', ';', '!', '?', '—', '–',
                 '-', "'", '"', '’', '“', '”', '(', ')',
                 '*', '#', '/']:

        features[f'punct_{char}'] = text.count(char) / n_chars

    # Discourse markers and function words
    for word in [
        'however', 'ultimately', 'furthermore',
        'moreover', 'therefore', 'additionally',
        'also', 'while', 'because', 'rather',
        'particularly', 'especially', 'indeed',
        'finally', 'thus', 'yet', 'not',
        'but', 'and', 'which', 'that',
        'the', 'a', 'an', 'of', 'to',
        'in', 'by', 'with', 'through'
    ]:

        features[f'word_{word}'] = counts[word] / n_words

    return features


def transform(texts):
    import pandas as pd
    return pd.DataFrame([extract_features(t) for t in texts])
