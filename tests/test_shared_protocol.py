"""Regression checks for group leakage, class alignment and metric integrity."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

from name_that_llm.evaluation import _group_intervals, evaluate_predictions, prediction_frame
from name_that_llm.protocol import build_protocol, load_protocol, save_protocol


def sample_data():
    return pd.DataFrame([
        {"id": f"{prompt}-{label}", "prompt_id": f"p{prompt:02d}",
         "text": f"Response {prompt} from {label}", "model": label}
        for prompt in range(15) for label in ("a", "b")
    ])


def make_protocol(data, seed=42):
    checksum = hashlib.sha256(data.to_csv(index=False).encode()).hexdigest()
    return build_protocol(data, checksum, seed=seed, n_splits=3)


def make_predictions(data, protocol, constant=False, reverse_classes=False):
    parts = []
    classes = list(reversed(protocol.labels)) if reverse_classes else list(protocol.labels)
    for fold in range(protocol.n_splits):
        test = protocol.split(data, fold).test
        probabilities = np.zeros((len(test), len(classes)))
        for i, label in enumerate(test["model"]):
            probabilities[i, classes.index("a" if constant else label)] = 1
        parts.append(prediction_frame(test, probabilities, classes, fold=fold, protocol=protocol))
    return pd.concat(parts, ignore_index=True)


class SharedProtocolTests(unittest.TestCase):
    def setUp(self):
        self.data = sample_data()
        self.protocol = make_protocol(self.data)

    def temporary_directory(self):
        root = Path.home() / "ai" / "nlp-project" / "evaluation" / "data" / "test-work"
        root.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(prefix="protocol-", dir=root)
        self.addCleanup(directory.cleanup)
        return Path(directory.name)

    def test_group_partitions_and_complete_outer_coverage(self):
        test_ids = []
        for fold in range(self.protocol.n_splits):
            split = self.protocol.split(self.data, fold)
            groups = [set(part["prompt_id"]) for part in (split.train, split.valid, split.test)]
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            self.assertEqual(set.union(*groups), set(self.data["prompt_id"]))
            self.assertEqual(set(split.train_full["id"]), set(self.data["id"]) - set(split.test["id"]))
            test_ids.extend(split.test["id"])
        self.assertEqual(len(test_ids), len(set(test_ids)))
        self.assertEqual(set(test_ids), set(self.data["id"]))

    def test_assignment_independent_of_row_order(self):
        reordered = self.data.sample(frac=1, random_state=7)
        other = build_protocol(reordered, self.protocol.metadata["source_sha256"], n_splits=3)
        self.assertEqual(self.protocol.metadata, other.metadata)
        self.assertEqual(self.protocol.fold_by_prompt, other.fold_by_prompt)
        self.assertNotEqual(self.protocol.fold_by_prompt, make_protocol(self.data, seed=101).fold_by_prompt)

    def test_incomplete_prompt_is_retained(self):
        data = self.data.iloc[1:].copy()
        protocol = make_protocol(data)
        self.assertEqual(sum(len(protocol.split(data, fold).test) for fold in range(3)), len(data))

    def test_unshuffled_protocol_matches_notebook_groupkfold(self):
        from sklearn.model_selection import GroupKFold
        protocol = build_protocol(self.data, "0" * 64, n_splits=3, shuffle=False)
        expected = {}
        for fold, (_, indices) in enumerate(GroupKFold(n_splits=3).split(self.data, groups=self.data["prompt_id"])):
            expected.update({prompt: fold for prompt in self.data.iloc[indices]["prompt_id"]})
        self.assertEqual(protocol.fold_by_prompt, expected)
        reordered = build_protocol(self.data.sample(frac=1, random_state=13), "0" * 64,
                                   n_splits=3, shuffle=False)
        self.assertEqual(reordered.protocol_id, protocol.protocol_id)

    def test_paired_comparison_aligns_ids_and_has_zero_difference_for_same_predictions(self):
        from name_that_llm.comparison import compare_predictions
        predictions = make_predictions(self.data, self.protocol, constant=True)
        shuffled = predictions.sample(frac=1, random_state=7)
        result = compare_predictions(self.data, predictions, shuffled, self.protocol, resamples=100)
        self.assertEqual(result["pooled_ba_difference"], 0)
        self.assertEqual(result["mean_fold_ba_difference"], 0)
        self.assertEqual(result["paired_prompt_bootstrap"]["pooled_ba_difference_95ci"], [0, 0])

    def test_paired_comparison_perfect_vs_always_wrong_and_rejects_missing_rows(self):
        from name_that_llm.comparison import compare_predictions
        perfect = make_predictions(self.data, self.protocol)
        wrong = perfect.copy()
        wrong[["p__a", "p__b"]] = wrong[["p__b", "p__a"]].to_numpy()
        wrong["y_pred"] = wrong["y_true"].map({"a": "b", "b": "a"})
        result = compare_predictions(self.data, wrong, perfect, self.protocol, resamples=100)
        self.assertEqual(result["pooled_ba_difference"], 1)
        self.assertEqual(result["paired_prompt_bootstrap"]["pooled_ba_difference_95ci"], [1, 1])
        with self.assertRaisesRegex(ValueError, "coverage"):
            compare_predictions(self.data, perfect.iloc[1:], perfect, self.protocol, resamples=100)

    def test_oof_blend_aligns_rows_and_columns(self):
        from name_that_llm.ensemble import blend_predictions
        perfect = make_predictions(self.data, self.protocol)
        constant = make_predictions(self.data, self.protocol, constant=True)
        shuffled = constant.sample(frac=1, random_state=7).loc[:, list(reversed(constant.columns))]
        blended = blend_predictions(self.data, [perfect, shuffled], self.protocol, weights=[3, 1])
        scores = evaluate_predictions(self.data, blended, self.protocol)
        self.assertEqual(scores["balanced_accuracy"], 1)
        class_b = blended[blended["y_true"].eq("b")]
        np.testing.assert_allclose(class_b["p__b"], 0.75)
        np.testing.assert_allclose(class_b["p__a"], 0.25)

    def test_oof_blend_rejects_partial_inputs_and_bad_weights(self):
        from name_that_llm.ensemble import blend_predictions
        predictions = make_predictions(self.data, self.protocol)
        with self.assertRaisesRegex(ValueError, "coverage"):
            blend_predictions(self.data, [predictions, predictions.iloc[1:]], self.protocol)
        for weights in ([0, 0], [-1, 2], [float("nan"), 1], [1]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                blend_predictions(self.data, [predictions, predictions], self.protocol, weights=weights)

    def test_changed_data_is_rejected(self):
        changed = self.data.copy()
        changed.loc[0, "text"] = "Changed text"
        with self.assertRaisesRegex(ValueError, "differs"):
            self.protocol.split(changed, 0)

    def test_bad_training_rows_are_rejected(self):
        duplicate = pd.concat([self.data, self.data.iloc[:1]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "unique"):
            make_protocol(duplicate)
        empty = self.data.copy()
        empty.loc[0, "text"] = ""
        with self.assertRaisesRegex(ValueError, "nonempty"):
            make_protocol(empty)

    def test_save_load_and_no_silent_replacement(self):
        directory = self.temporary_directory()
        save_protocol(self.protocol, directory)
        loaded = load_protocol(directory)
        self.assertEqual(loaded.metadata, self.protocol.metadata)
        self.assertEqual(loaded.fold_by_prompt, self.protocol.fold_by_prompt)
        save_protocol(self.protocol, directory)
        with self.assertRaisesRegex(ValueError, "different protocol"):
            save_protocol(make_protocol(self.data, seed=101), directory)
        self.assertEqual(load_protocol(directory).protocol_id, self.protocol.protocol_id)

    def test_tampered_manifest_is_rejected(self):
        directory = self.temporary_directory()
        save_protocol(self.protocol, directory)
        path = directory / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["seed"] += 1
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "Protocol ID mismatch"):
            load_protocol(directory)

    def test_outer_test_group_cannot_be_inner_validation(self):
        broken = copy.deepcopy(self.protocol)
        test_group = next(prompt for prompt, fold in broken.fold_by_prompt.items() if fold == 0)
        broken.metadata["inner_validation_prompts"]["0"] = [test_group]
        payload = {key: value for key, value in broken.metadata.items() if key != "protocol_id"}
        serialized = json.dumps({"metadata": payload, "folds": broken.fold_by_prompt},
                                sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        broken.metadata["protocol_id"] = hashlib.sha256(serialized.encode()).hexdigest()[:16]
        with self.assertRaisesRegex(ValueError, "inner-validation"):
            broken.validate()

    def test_perfect_predictions_and_reversed_class_order(self):
        predictions = make_predictions(self.data, self.protocol, reverse_classes=True).sample(frac=1, random_state=9)
        result = evaluate_predictions(self.data, predictions, self.protocol, bootstrap_resamples=100)
        self.assertEqual(result["balanced_accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertEqual(result["confusion_matrix"]["counts"], [[15, 0], [0, 15]])
        self.assertEqual(result["group_bootstrap_95ci"]["balanced_accuracy"], [1.0, 1.0])

    def test_known_constant_classifier_metrics(self):
        predictions = make_predictions(self.data, self.protocol, constant=True)
        result = evaluate_predictions(self.data, predictions, self.protocol, bootstrap_resamples=100)
        self.assertEqual(result["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        self.assertEqual(result["confusion_matrix"]["counts"], [[15, 0], [15, 0]])

    def test_missing_extra_and_duplicate_ids_fail(self):
        predictions = make_predictions(self.data, self.protocol)
        extra = predictions.copy()
        extra.loc[0, "id"] = "unknown"
        for wrong in (predictions.iloc[:-1], extra, pd.concat([predictions, predictions.iloc[:1]])):
            with self.subTest(rows=len(wrong)), self.assertRaises(ValueError):
                evaluate_predictions(self.data, wrong, self.protocol)

    def test_fold_protocol_truth_and_argmax_mismatches_fail(self):
        predictions = make_predictions(self.data, self.protocol)
        replacements = {"fold": 99, "protocol_id": "wrong", "y_true": "wrong", "y_pred": "wrong"}
        for column, value in replacements.items():
            wrong = predictions.copy()
            wrong.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                evaluate_predictions(self.data, wrong, self.protocol)

    def test_invalid_probability_values_fail(self):
        predictions = make_predictions(self.data, self.protocol)
        for value in (float("nan"), float("inf"), -0.1, 1.1, 0.25):
            wrong = predictions.copy()
            wrong.loc[0, "p__a"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate_predictions(self.data, wrong, self.protocol)

    def test_wrong_probability_columns_fail(self):
        predictions = make_predictions(self.data, self.protocol).rename(columns={"p__a": "p__unknown"})
        with self.assertRaisesRegex(ValueError, "columns"):
            evaluate_predictions(self.data, predictions, self.protocol)

    def test_prediction_batches_require_the_test_fold_and_all_classes(self):
        split = self.protocol.split(self.data, 0)
        with self.assertRaisesRegex(ValueError, "outer test fold"):
            prediction_frame(split.train, np.full((len(split.train), 2), 0.5),
                             self.protocol.labels, fold=0, protocol=self.protocol)
        with self.assertRaisesRegex(ValueError, "classes"):
            prediction_frame(split.test, np.ones((len(split.test), 1)),
                             ["a"], fold=0, protocol=self.protocol)

    def test_single_fold_is_explicit_and_not_reported_as_oof(self):
        predictions = make_predictions(self.data, self.protocol)
        one_fold = predictions.loc[predictions["fold"] == 0]
        with self.assertRaisesRegex(ValueError, "coverage"):
            evaluate_predictions(self.data, one_fold, self.protocol)
        result = evaluate_predictions(self.data, one_fold, self.protocol, fold=0, bootstrap_resamples=100)
        self.assertEqual(result["scope"], "outer_fold_0")
        self.assertEqual(result["n_rows"], len(one_fold))

    def test_bootstrap_resamples_whole_prompts(self):
        truth = np.tile(["a", "b"], 100)
        predicted = truth.copy()
        predicted[100:] = np.tile(["b", "a"], 50)
        groups = np.repeat(["correct_prompt", "wrong_prompt"], 100)
        result = _group_intervals(truth, predicted, groups, ("a", "b"), resamples=1000, seed=42)
        self.assertEqual(result["balanced_accuracy"], [0.0, 1.0])
        self.assertEqual(result["macro_f1"], [0.0, 1.0])

    def test_cli_roundtrip(self):
        directory = self.temporary_directory()
        self.data.to_csv(directory / "train.csv", index=False)
        save_protocol(self.protocol, directory / "protocol")
        make_predictions(self.data, self.protocol).to_csv(directory / "predictions.csv", index=False)
        command = [sys.executable, "-B", "-m", "name_that_llm.evaluation", "--data", str(directory / "train.csv"),
                   "--protocol", str(directory / "protocol"), "--predictions", str(directory / "predictions.csv"),
                   "--output", str(directory / "metrics.json"), "--bootstrap-resamples", "100"]
        subprocess.run(command, cwd=Path(__file__).resolve().parents[1], capture_output=True,
                       text=True, check=True, timeout=30)
        result = json.loads((directory / "metrics.json").read_text())
        self.assertEqual(result["protocol_id"], self.protocol.protocol_id)
        self.assertEqual(result["balanced_accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
