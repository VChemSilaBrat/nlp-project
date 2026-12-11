"""Unit tests for provider mapping and error-analysis metrics."""

import unittest

import numpy as np

from name_that_llm.error_analysis import (
    MODEL_TO_PROVIDER,
    PROVIDER_BLOCKED_LABELS,
    PROVIDER_COUNTS,
    PROVIDER_ORDER,
    compute_provider_error_stats,
    provider_of,
)


class ErrorAnalysisTests(unittest.TestCase):
    def test_provider_mapping_covers_all_18_models(self):
        self.assertEqual(len(MODEL_TO_PROVIDER), 18)
        self.assertEqual(len(PROVIDER_BLOCKED_LABELS), 18)
        self.assertEqual(set(MODEL_TO_PROVIDER.values()), set(PROVIDER_ORDER))
        self.assertEqual(sum(PROVIDER_COUNTS.values()), 18)
        self.assertEqual(PROVIDER_COUNTS["Anthropic"], 5)
        self.assertEqual(PROVIDER_COUNTS["OpenAI"], 5)
        self.assertEqual(PROVIDER_COUNTS["Google"], 4)
        self.assertEqual(PROVIDER_COUNTS["GLM"], 2)
        self.assertEqual(PROVIDER_COUNTS["Kimi"], 1)
        self.assertEqual(PROVIDER_COUNTS["Qwen"], 1)
        with self.assertRaises(ValueError):
            provider_of("unknown-llm")

    def test_marginalized_provider_prediction_beats_argmax_split(self):
        labels = sorted(MODEL_TO_PROVIDER.keys())
        n = len(labels)
        # 18 rows (one per class): 17 exact predictions, 1 Anthropic row where gpt-6-astra has 0.30
        # while the 5 Claude models split 0.70 (0.14 each).
        y_true = list(labels)
        y_pred = list(labels)
        probs = np.eye(n, dtype=float)
        target_row = labels.index("claude-opus-5")
        y_pred[target_row] = "gpt-6-astra"
        probs[target_row] = 0.0
        for i, lbl in enumerate(labels):
            if lbl == "gpt-6-astra":
                probs[target_row, i] = 0.30
            elif provider_of(lbl) == "Anthropic":
                probs[target_row, i] = 0.14
        res = compute_provider_error_stats(y_true, y_pred, probs, labels)
        # Anthropic has 5 rows: induced gets 4/5 = 0.80, marginalized gets 5/5 = 1.00
        self.assertAlmostEqual(res["per_provider"]["Anthropic"]["provider_recall_induced"], 0.8)
        self.assertAlmostEqual(res["per_provider"]["Anthropic"]["provider_recall_marginalized"], 1.0)
        self.assertEqual(res["overall_within_provider_errors"], 0)
        self.assertEqual(res["overall_n_errors"], 1)

    def test_within_provider_enrichment_exact_values(self):
        labels = sorted(MODEL_TO_PROVIDER.keys())
        n = len(labels)
        # 18 rows: 16 exact, 2 Anthropic models swapped with sibling Anthropic models -> 100% within-provider
        y_true = list(labels)
        y_pred = list(labels)
        probs = np.eye(n, dtype=float)
        for src, dst in (("claude-opus-5", "claude-opus-4-8"), ("claude-sonnet-5", "claude-opus-4-6")):
            r = labels.index(src)
            y_pred[r] = dst
            probs[r] = 0.0
            probs[r, labels.index(dst)] = 1.0
        res = compute_provider_error_stats(y_true, y_pred, probs, labels)
        self.assertAlmostEqual(res["per_provider"]["Anthropic"]["within_provider_error_rate"], 1.0)
        self.assertAlmostEqual(res["per_provider"]["Anthropic"]["chance_within_rate"], 4 / 17)
        self.assertAlmostEqual(res["per_provider"]["Anthropic"]["enrichment_ratio"], 17 / 4)


if __name__ == "__main__":
    unittest.main()
