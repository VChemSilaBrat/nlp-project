"""Unit tests for shared text transformations."""

import unittest

from name_that_llm.transforms import (
    PERTURBATION_NAMES,
    TRANSFORMATIONS,
    apply_transformation,
    combined_normalization,
    lowercase,
    no_em_dash,
    no_markdown,
    no_punctuation,
    no_stopwords,
    normalize_apostrophes,
    normalize_typography,
    transformation_coverage,
)


class TransformsTests(unittest.TestCase):
    def test_individual_transformations(self):
        self.assertEqual(no_markdown("# Title\n- **bold** and *italic* [link](https://x)"), "Title\nbold and italic link")
        self.assertEqual(no_em_dash("alpha—beta"), "alpha beta")
        self.assertEqual(normalize_apostrophes("it’s ‘fine’"), "it's 'fine'")
        self.assertEqual(normalize_typography("“It’s” great—really…"), '"It\'s" great-really...')
        self.assertEqual(lowercase("Hello World"), "hello world")
        self.assertEqual(no_punctuation("Hello, world!"), "Hello  world ")
        self.assertEqual(no_stopwords("The cat is on the mat.").strip(), "cat    mat.")
        self.assertEqual(combined_normalization("**Hello**, World!"), "hello  world ")

    def test_normalize_typography_preserves_ascii_punctuation(self):
        text = "Alpha, beta: “it’s” simple—yet clear; right?"
        out = normalize_typography(text)
        for ch in (",", ":", ";", "?", '"', "'", "-"):
            self.assertIn(ch, out)
        for ch in ("“", "”", "’", "—"):
            self.assertNotIn(ch, out)

    def test_coverage_table_and_unknown_name(self):
        texts = ["It’s clear — very clear.", "Plain text without fancy marks."]
        cov = transformation_coverage(texts)
        self.assertEqual(len(cov), len(TRANSFORMATIONS))
        self.assertEqual(int(cov.loc[cov["transformation"] == "Original", "changed_count"].iloc[0]), 0)
        self.assertEqual(int(cov.loc[cov["transformation"] == "Normalize typography", "changed_count"].iloc[0]), 1)
        self.assertEqual(int(cov["empty_after"].sum()), 0)
        self.assertEqual(len(PERTURBATION_NAMES), len(TRANSFORMATIONS) - 1)
        with self.assertRaises(ValueError):
            apply_transformation(texts, "Does not exist")


if __name__ == "__main__":
    unittest.main()
