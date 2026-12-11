"""Deployment math and notebook contract checks."""
from pathlib import Path
import tempfile
import unittest

import nbformat
import numpy as np

from kaggle_submission.inference import calibrated_logits, softmax
from kaggle_submission.notebook import make_notebook
from name_that_llm.calibration import calibrate_probabilities


class KaggleSubmissionTests(unittest.TestCase):
    def test_standalone_calibration_matches_reference_including_clipping(self):
        logits = np.array([[1000., -1000., 0.], [0., .1, -.2], [1., 1., 1.]])
        parameters = {"temperature": 1.7, "bias": [.3, -.4, .1]}
        expected = calibrate_probabilities(softmax(logits), parameters)
        np.testing.assert_allclose(calibrated_logits(logits, parameters), expected, atol=1e-15, rtol=0)
        with self.assertRaises(ValueError):
            calibrated_logits(logits, {"temperature": 0, "bias": [0, 0, 0]})

    def test_private_offline_notebook_has_executable_kernel_metadata(self):
        root = Path.home() / "ai/nlp-project/kaggle-submit-20261208/data/test-work"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temporary:
            folder = Path(temporary) / "notebook"
            meta = make_notebook("example-user", "example-user/private-assets", folder)
            notebook = nbformat.read(folder / meta["code_file"], as_version=4)
            nbformat.validate(notebook)
            self.assertEqual(notebook.metadata.kernelspec.name, "python3")
            self.assertTrue(meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual(meta["competition_sources"], ["name-that-llm"])
            source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
            self.assertIn("/kaggle/working/submission.parquet", source)
            self.assertIn("/kaggle/input/competitions/name-that-llm/test.csv", source)
            self.assertIn("--no-index", source)
            self.assertNotIn("KAGGLE_API_TOKEN", source)
            self.assertNotIn("train.csv", source)
            self.assertNotIn("/tmp/", source)
