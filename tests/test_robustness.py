"""Unit tests for E4 Holm adjustment and prompt-level permutation testing."""

import hashlib
import unittest

import numpy as np
import pandas as pd

from name_that_llm.evaluation import prediction_frame
from name_that_llm.protocol import build_protocol
from name_that_llm.robustness import holm_adjust, prompt_permutation_test_ba


class RobustnessStatsTests(unittest.TestCase):
    def test_holm_adjust_monotonic_and_exact(self):
        # Sorted p: [0.005, 0.01, 0.04, 0.20] -> m=4
        # Expected adjusted: [4*0.005=0.02, max(0.02, 3*0.01)=0.03, max(0.03, 2*0.04)=0.08, 0.20]
        raw = [0.04, 0.005, 0.20, 0.01]
        adj = holm_adjust(raw)
        np.testing.assert_allclose(adj, [0.08, 0.02, 0.20, 0.03])

    def test_prompt_permutation_identical_and_extreme(self):
        data = pd.DataFrame([
            {"id": f"p{p:02d}-{lbl}", "prompt_id": f"p{p:02d}", "text": f"Text {p} {lbl}", "model": lbl}
            for p in range(18) for lbl in ("a", "b")
        ])
        checksum = hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()
        protocol = build_protocol(data, checksum, seed=42, n_splits=3)

        perfect_parts, wrong_parts = [], []
        for fold in range(protocol.n_splits):
            te = protocol.split(data, fold).test
            p_perf = np.zeros((len(te), 2))
            p_wrong = np.zeros((len(te), 2))
            for i, lbl in enumerate(te["model"]):
                idx = protocol.labels.index(lbl)
                p_perf[i, idx] = 1.0
                p_wrong[i, 1 - idx] = 1.0
            perfect_parts.append(prediction_frame(te, p_perf, protocol.labels, fold=fold, protocol=protocol))
            wrong_parts.append(prediction_frame(te, p_wrong, protocol.labels, fold=fold, protocol=protocol))
        oof_perf = pd.concat(perfect_parts, ignore_index=True)
        oof_wrong = pd.concat(wrong_parts, ignore_index=True)

        delta0, p0 = prompt_permutation_test_ba(data, oof_perf, oof_perf, protocol, n_perms=1000, seed=42)
        self.assertEqual(delta0, 0.0)
        self.assertEqual(p0, 1.0)

        delta1, p1 = prompt_permutation_test_ba(data, oof_perf, oof_wrong, protocol, n_perms=1000, seed=42)
        self.assertAlmostEqual(delta1, -1.0)
        self.assertLess(p1, 0.005)

    def test_vectorized_prompt_contrib_matches_bruteforce_sklearn(self):
        from sklearn.metrics import balanced_accuracy_score
        rng = np.random.default_rng(7)
        labels = ("a", "b", "c")
        rows = [
            {"id": f"p{p:02d}-{lbl}", "prompt_id": f"p{p:02d}", "model": lbl}
            for p in range(12) for lbl in labels
        ]
        # Drop one example to test unequal class support (mirrors 149 vs 150 in train.csv)
        d = pd.DataFrame(rows[:-1]).sort_values("id").reset_index(drop=True)
        y_true = d["model"].to_numpy()
        p_base = rng.choice(labels, size=len(d))
        p_cand = rng.choice(labels, size=len(d))

        group_codes, unique_groups = pd.factorize(d["prompt_id"], sort=True)
        lmap = {lbl: i for i, lbl in enumerate(labels)}
        y_idx = np.asarray([lmap[lbl] for lbl in y_true])
        total_support = np.bincount(y_idx, minlength=len(labels)).astype(float)
        diff = np.zeros((len(unique_groups), len(labels)))
        np.add.at(diff, (group_codes, y_idx), (p_cand == y_true).astype(float) - (p_base == y_true).astype(float))
        prompt_contrib = (diff / total_support[None, :]).mean(axis=1)

        for _ in range(30):
            signs = rng.choice((-1.0, 1.0), size=len(unique_groups))
            fast = float(signs @ prompt_contrib)
            row_s = signs[group_codes]
            b_sw = np.where(row_s > 0, p_base, p_cand)
            c_sw = np.where(row_s > 0, p_cand, p_base)
            brute = balanced_accuracy_score(y_true, c_sw) - balanced_accuracy_score(y_true, b_sw)
            self.assertAlmostEqual(fast, brute, places=12)


if __name__ == "__main__":
    unittest.main()
