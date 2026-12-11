"""Calibration math and fold-matched checkpoint routing checks."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import log_loss

from name_that_llm.calibration import (apply_calibration, calibrate_probabilities, fit_calibration,
                                      predict_calibrated, validate_manifest)
from name_that_llm.protocol import build_protocol


class CalibrationTests(unittest.TestCase):
    def test_identity_and_logit_shift_invariance(self):
        logits = np.array([[2., -1., 0.], [0., 1., -2.]])
        identity = {"temperature": 1., "bias": [0., 0., 0.]}
        np.testing.assert_allclose(apply_calibration(logits, identity), softmax(logits, axis=1))
        params = {"temperature": 1.7, "bias": [-.3, .2, .1]}
        expected = apply_calibration(logits, params)
        np.testing.assert_allclose(apply_calibration(logits + np.array([[100.], [-20.]]), params), expected)
        np.testing.assert_allclose(calibrate_probabilities(softmax(logits, axis=1), params), expected)

    def test_fit_corrects_controlled_class_bias(self):
        labels = np.tile(np.arange(3), 60)
        logits = (2 * np.eye(3)[labels] + np.array([3., -1., 0.])) * 2
        logits += np.random.default_rng(7).normal(scale=.1, size=logits.shape)
        parameters = fit_calibration(logits, labels, .01)
        before = log_loss(labels, softmax(logits, axis=1))
        after = log_loss(labels, apply_calibration(logits, parameters))
        self.assertLess(after, before / 2)
        self.assertAlmostEqual(sum(parameters["bias"]), 0, places=10)
        self.assertGreaterEqual(parameters["temperature"], .5)
        self.assertLessEqual(parameters["temperature"], 8)

    def test_invalid_inputs_fail(self):
        for parameters in ({"temperature": 0, "bias": [0, 0]},
                           {"temperature": float("nan"), "bias": [0, 0]},
                           {"temperature": 1, "bias": [0]}):
            with self.subTest(parameters=parameters), self.assertRaises(ValueError):
                apply_calibration(np.zeros((2, 2)), parameters)
        with self.assertRaises(ValueError):
            fit_calibration(np.zeros((2, 2)), np.array([0, 2]))
        with self.assertRaises(ValueError):
            calibrate_probabilities([[.1, .1]], {"temperature": 1, "bias": [0, 0]})

    def test_fold_matched_checkpoint_routing_and_scope_guards(self):
        data = pd.DataFrame([{"id": f"{p}-{label}", "prompt_id": f"p{p}", "text": f"text {p}", "model": label}
                             for p in range(10) for label in ("a", "b")])
        protocol = build_protocol(data, "0" * 64, n_splits=2)
        manifest = {"version": 1, "protocol_id": protocol.protocol_id,
                    "data_fingerprint": protocol.metadata["data_fingerprint"], "labels": list(protocol.labels),
                    "components": [{"source_run_id": name, "weight": .5} for name in ("first", "second")],
                    "folds": {}}
        for fold in range(2):
            manifest["folds"][str(fold)] = {
                name: {"fit_prompt_ids": protocol.metadata["inner_validation_prompts"][str(fold)],
                       "parameters": {"temperature": 1, "bias": [float(np.log(3)) if name == "second" else 0, 0]}}
                for name in ("first", "second")}
        validate_manifest(manifest, protocol)
        root = Path.home() / "ai/nlp-project/encoder/data/calibration-test-work"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            paths = {}
            for fold in range(2):
                for source in ("first", "second"):
                    path = Path(temporary) / f"{source}-{fold}"
                    path.mkdir()
                    (path / "encoder.json").write_text(json.dumps({"run_id": source, "fold": fold}))
                    paths[(source, fold)] = path
            rows = data.head(2)[["id", "text"]]
            def predict(rows, protocol, path, **kwargs):
                return np.tile([.8, .2] if path.name.startswith("first") else [.5, .5], (len(rows), 1))
            with patch("name_that_llm.calibration.predict_checkpoint", side_effect=predict):
                result = predict_calibrated(rows, protocol, manifest,
                                            [paths[("second", 0)], paths[("first", 0)]], fold=0, device="cpu")
                np.testing.assert_allclose(result, np.tile([.775, .225], (2, 1)))
                all_models = predict_calibrated(rows, protocol, manifest, list(reversed(list(paths.values()))), device="cpu")
                np.testing.assert_allclose(all_models, result)
                for wrong in ([paths[("first", 0)], paths[("second", 1)]],
                              [paths[("first", 0)], paths[("first", 0)]], [paths[("first", 0)]]):
                    with self.assertRaises(ValueError):
                        predict_calibrated(rows, protocol, manifest, wrong, fold=0, device="cpu")
        corrupted = copy.deepcopy(manifest)
        corrupted["folds"]["0"]["first"]["fit_prompt_ids"] = list(protocol.fold_by_prompt)
        with self.assertRaisesRegex(ValueError, "fit groups"):
            validate_manifest(corrupted, protocol)
