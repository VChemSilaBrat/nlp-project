"""Unit tests for the grouped stylometry feature extractor."""

import unittest

import numpy as np

from name_that_llm.stylometry import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    FEATURE_TO_GROUP,
    GROUP_NAMES,
    extract_stylometry,
    transform_stylometry,
)


class StylometryTests(unittest.TestCase):
    def test_feature_groups_partition_feature_names_uniquely(self):
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))
        self.assertEqual(set(FEATURE_TO_GROUP), set(FEATURE_NAMES))
        self.assertEqual(
            sum(len(cols) for cols in FEATURE_GROUPS.values()),
            len(FEATURE_NAMES),
        )

    def test_edge_case_texts_produce_finite_values(self):
        texts = [
            "",
            "   ",
            "!!! ??? ...",
            "Singleword",
            "Don't stop—however, it’s clear: we use “quotes”, and they work!",
        ]
        df = transform_stylometry(texts)
        self.assertEqual(df.shape, (len(texts), len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(df.to_numpy()).all())

    def test_typography_and_discourse_signals_detected_accurately(self):
        text_curly = "It’s clear — however, “this” isn’t simple, and we know it."
        text_straight = "It's clear—however, \"this\" isn't simple, but you know it."
        f_curly = extract_stylometry(text_curly)
        f_straight = extract_stylometry(text_straight)

        self.assertGreater(f_curly["curly_apos_share"], 0.99)
        self.assertEqual(f_straight["curly_apos_share"], 0.0)
        self.assertGreater(f_curly["curly_dquote_share"], 0.99)
        self.assertEqual(f_straight["curly_dquote_share"], 0.0)
        self.assertGreater(f_curly["em_dash_spaced_rate"], 0.0)
        self.assertEqual(f_curly["em_dash_unspaced_rate"], 0.0)
        self.assertGreater(f_straight["em_dash_unspaced_rate"], 0.0)
        self.assertEqual(f_straight["em_dash_spaced_rate"], 0.0)
        self.assertGreater(f_curly["comma_and_rate"], 0.0)
        self.assertGreater(f_straight["comma_but_rate"], 0.0)
        self.assertGreater(f_curly["first_person_ratio"], 0.0)
        self.assertGreater(f_straight["second_person_ratio"], 0.0)
        self.assertGreater(f_curly["word_however"], 0.0)

    def test_group_subset_selection_and_invalid_group(self):
        for group in GROUP_NAMES:
            df = transform_stylometry(["Hello, world!"], groups=[group])
            self.assertEqual(list(df.columns), list(FEATURE_GROUPS[group]))
        with self.assertRaises(ValueError):
            transform_stylometry(["Hello"], groups=["nonexistent_group"])


if __name__ == "__main__":
    unittest.main()
