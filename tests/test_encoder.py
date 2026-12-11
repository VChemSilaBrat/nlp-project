"""Encoder contract checks; tiny local forward/backward checks never optimize weights."""

from dataclasses import asdict, replace
from importlib.util import find_spec
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from name_that_llm import encoder
from name_that_llm.evaluation import prediction_frame
from name_that_llm.protocol import build_protocol, save_protocol

HAS_RUNTIME = all(find_spec(name) is not None for name in ("torch", "transformers", "accelerate"))


class EncoderFixture(unittest.TestCase):
    def setUp(self):
        root = Path.home() / "ai/nlp-project/encoder/data/test-work"
        root.mkdir(parents=True, exist_ok=True)
        temporary = tempfile.TemporaryDirectory(prefix="encoder-", dir=root)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.labels = [f"model-{i:02d}" for i in range(18)]
        self.data = pd.DataFrame([
            {"id": f"id-{p}-{label}", "prompt_id": f"p{p}",
             "text": f"hello response {p} {label}", "model": label}
            for p in range(6) for label in self.labels
        ])
        self.protocol = build_protocol(self.data, "0" * 64, n_splits=3)
        self.config = encoder.EncoderConfig(device="cpu", precision="fp32", max_length=8,
                                            epochs=1, train_batch_size=2, eval_batch_size=4,
                                            gradient_accumulation_steps=1)

    def make_dummy_fold_files(self, run_directory, folds=range(3)):
        for fold in folds:
            directory = run_directory / f"fold_{fold}"
            directory.mkdir(parents=True)
            test = self.protocol.split(self.data, fold).test
            probabilities = np.eye(18)[test["model"].map({x: i for i, x in enumerate(self.labels)})]
            frame = prediction_frame(test, probabilities, self.labels, fold=fold, protocol=self.protocol)
            frame.to_csv(directory / "oof.csv", index=False)
            info = {"run_id": "synthetic-format-test", "fold": fold, "status": "complete",
                    "protocol_id": self.protocol.protocol_id, "labels": self.labels,
                    "data_fingerprint": self.protocol.metadata["data_fingerprint"]}
            (directory / "run.json").write_text(json.dumps(info))


class EncoderTests(EncoderFixture):
    def test_plan_does_not_load_runtime_or_models(self):
        with patch.object(encoder, "_libraries", side_effect=AssertionError("runtime loaded")):
            plan = encoder.training_plan(self.data, self.protocol, self.config, [0, 1])
        self.assertEqual(plan["checkpoint_selection"], "inner validation balanced accuracy")
        self.assertEqual(plan["folds"][0]["train_rows"], 54)
        self.assertEqual(plan["folds"][0]["valid_rows"], 18)
        self.assertEqual(plan["folds"][0]["test_rows"], 36)

    def test_invalid_config_and_fold_selection_fail(self):
        for field, value in [("revision", "main"), ("epochs", 0), ("max_length", 0),
                             ("precision", "bf16"), ("learning_rate", float("nan")),
                             ("seed", -1), ("warmup_ratio", 2), ("head_learning_rate", 0),
                             ("head_learning_rate", float("nan")), ("layerwise_lr_decay", 0),
                             ("layerwise_lr_decay", 1.1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(self.config, **{field: value}).validate()
        for folds in ([], [0, 0], [-1], [3]):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                encoder.training_plan(self.data, self.protocol, self.config, folds)

    def test_softmax_is_stable_and_preserves_class_order(self):
        probabilities = encoder.probabilities_from_logits(np.array([[10000, 10001], [-10000, -10001]]), 2)
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        self.assertEqual(probabilities.argmax(axis=1).tolist(), [1, 0])
        np.testing.assert_allclose(encoder.probabilities_from_logits((np.array([[0, 0]]),), 2), [[0.5, 0.5]])
        for logits in ([[float("nan"), 0]], [[0, 1, 2]], [1, 2]):
            with self.assertRaises(ValueError):
                encoder.probabilities_from_logits(logits, 2)

    def test_dry_run_cli_writes_no_run_artifacts(self):
        self.data.to_csv(self.directory / "train.csv", index=False)
        save_protocol(self.protocol, self.directory / "protocol")
        (self.directory / "config.json").write_text(json.dumps(asdict(self.config)))
        output = self.directory / "not-created"
        arguments = ["encoder", "train", "--data", str(self.directory / "train.csv"),
                     "--protocol", str(self.directory / "protocol"), "--config", str(self.directory / "config.json"),
                     "--output", str(output), "--dry-run"]
        with (patch("sys.argv", arguments), patch("sys.stdout", new_callable=io.StringIO) as printed,
              patch.object(encoder, "_libraries", side_effect=AssertionError("runtime loaded"))):
            encoder.main()
        self.assertEqual(json.loads(printed.getvalue())["protocol_id"], self.protocol.protocol_id)
        self.assertFalse(output.exists())

    def test_collect_complete_oof(self):
        run_directory = self.directory / "run"
        self.make_dummy_fold_files(run_directory)
        scores = encoder.collect_oof(self.data, self.protocol, run_directory)
        self.assertEqual(scores["n_rows"], 108)
        self.assertEqual(scores["balanced_accuracy"], 1.0)
        self.assertTrue((run_directory / "oof.csv").is_file())

    def test_collect_rejects_partial_and_mixed_runs(self):
        incomplete = self.directory / "incomplete"
        self.make_dummy_fold_files(incomplete, folds=[0, 1])
        with self.assertRaises(FileNotFoundError):
            encoder.collect_oof(self.data, self.protocol, incomplete)
        complete = self.directory / "complete"
        self.make_dummy_fold_files(complete)
        path = complete / "fold_2/run.json"
        info = json.loads(path.read_text())
        for field, wrong in [("run_id", "another-run"), ("status", "failed"), ("data_fingerprint", "wrong")]:
            path.write_text(json.dumps({**info, field: wrong}))
            with self.subTest(field=field), self.assertRaises(ValueError):
                encoder.collect_oof(self.data, self.protocol, complete)
        self.assertFalse((complete / "oof.csv").exists())

    def test_collect_rejects_misfiled_fold(self):
        run_directory = self.directory / "run"
        self.make_dummy_fold_files(run_directory)
        path = run_directory / "fold_0/oof.csv"
        frame = pd.read_csv(path)
        frame["fold"] = 1
        frame.to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "wrong fold"):
            encoder.collect_oof(self.data, self.protocol, run_directory)


@unittest.skipUnless(HAS_RUNTIME, "optional encoder runtime is not installed")
class EncoderRuntimeTests(EncoderFixture):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers.utils import logging
        torch.set_num_threads(1)
        logging.disable_progress_bar()

    def setUp(self):
        super().setUp()
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import DebertaV2Config, DebertaV2ForSequenceClassification, PreTrainedTokenizerFast
        self.base = self.directory / "tiny-base"
        self.base.mkdir()
        vocabulary = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "hello": 4, "response": 5}
        raw = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        raw.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]",
                                            cls_token="[CLS]", sep_token="[SEP]",
                                            model_input_names=["input_ids", "attention_mask"])
        tokenizer.save_pretrained(self.base)
        config = DebertaV2Config(vocab_size=6, hidden_size=12, num_hidden_layers=1,
                                num_attention_heads=3, intermediate_size=24, max_position_embeddings=32,
                                relative_attention=False, hidden_dropout_prob=0, attention_probs_dropout_prob=0,
                                pooler_dropout=0, num_labels=18, id2label=dict(enumerate(self.labels)),
                                label2id={label: i for i, label in enumerate(self.labels)},
                                problem_type="single_label_classification")
        torch.manual_seed(42)
        model = DebertaV2ForSequenceClassification(config)
        model.config.save_pretrained(self.base)
        torch.save(model.state_dict(), self.base / "pytorch_model.bin")
        self.config = replace(self.config, model_name=str(self.base), revision=None)

    def test_half_precision_pretrained_weights_load_as_float32_for_training(self):
        import torch
        path = self.base / "pytorch_model.bin"
        weights = {key: value.half() for key, value in torch.load(path, weights_only=True).items()}
        torch.save(weights, path)
        config_path = self.base / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("dtype", None)
        config.pop("torch_dtype", None)
        config_path.write_text(json.dumps(config))
        model, _ = encoder._load_base(self.config, self.labels, 42)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in model.parameters()))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, weights[key].float()))

    def test_discriminative_optimizer_covers_each_parameter_once(self):
        model, tokenizer = encoder._load_base(self.config, self.labels, 42)
        model.config.num_hidden_layers = 2
        model = type(model)(model.config)
        config = replace(self.config, learning_rate=2e-5, head_learning_rate=1e-3, layerwise_lr_decay=0.8)
        groups = encoder._optimizer_groups(model, config)
        assigned = [id(parameter) for group in groups for parameter in group["params"]]
        self.assertEqual(len(assigned), len(set(assigned)))
        self.assertEqual(set(assigned), {id(parameter) for parameter in model.parameters() if parameter.requires_grad})
        by_parameter = {id(parameter): group for group in groups for parameter in group["params"]}
        for name, parameter in model.named_parameters():
            group = by_parameter[id(parameter)]
            if name.startswith(("classifier.", "pooler.")):
                self.assertEqual(group["lr"], 1e-3)
            elif ".embeddings." in name:
                self.assertAlmostEqual(group["lr"], 1.28e-5)
            elif ".encoder.layer.0." in name:
                self.assertAlmostEqual(group["lr"], 1.6e-5)
            elif ".encoder.layer.1." in name:
                self.assertEqual(group["lr"], 2e-5)
            if name.endswith("bias") or "LayerNorm" in name:
                self.assertEqual(group["weight_decay"], 0)
        split = self.protocol.split(self.data, 0)
        train = encoder.TokenizedTexts(split.train, tokenizer, 8, self.labels)
        trainer = encoder.make_trainer(model, tokenizer, train, None, self.labels, config,
                                       self.directory / "custom-optimizer", 42)
        self.assertEqual({id(p) for group in trainer.optimizer.param_groups for p in group["params"]},
                         {id(p) for p in trainer.model.parameters() if p.requires_grad})

    def test_accumulated_loss_and_gradients_match_a_full_batch(self):
        import torch
        split = self.protocol.split(self.data, 0)
        model, tokenizer = encoder._load_base(self.config, self.labels, 42)
        train = encoder.TokenizedTexts(split.train, tokenizer, 8, self.labels)
        valid = encoder.TokenizedTexts(split.valid, tokenizer, 8, self.labels)
        config = replace(self.config, gradient_accumulation_steps=2)
        trainer = encoder.make_trainer(model, tokenizer, train, valid, self.labels, config,
                                       self.directory / "gradient-check", 42)
        for sizes in ((2, 2), (2, 1), (1,)):
            with self.subTest(microbatch_sizes=sizes):
                count = sum(sizes)
                batch = trainer.data_collator([train[i] for i in range(count)])
                model.train()
                model.zero_grad(set_to_none=True)
                full_loss = model(**batch).loss
                full_loss.backward()
                expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters()
                            if parameter.grad is not None}
                model.zero_grad(set_to_none=True)
                trainer.current_gradient_accumulation_steps = len(sizes)
                accumulated_loss = 0.0
                start = 0
                for size in sizes:
                    microbatch = {key: value[start:start + size] for key, value in batch.items()}
                    accumulated_loss += trainer.training_step(model, microbatch,
                                                               num_items_in_batch=torch.tensor(count)).item()
                    start += size
                self.assertAlmostEqual(accumulated_loss, full_loss.item(), places=6)
                for name, parameter in model.named_parameters():
                    if name in expected:
                        torch.testing.assert_close(parameter.grad, expected[name], atol=1e-7, rtol=1e-5)

    def test_dataset_and_trainer_only_use_inner_validation(self):
        import torch
        split = self.protocol.split(self.data, 0)
        model, tokenizer = encoder._load_base(self.config, self.labels, 42)
        train = encoder.TokenizedTexts(split.train, tokenizer, 8, self.labels)
        valid = encoder.TokenizedTexts(split.valid, tokenizer, 8, self.labels)
        test = encoder.TokenizedTexts(split.test, tokenizer, 8)
        self.assertEqual(set(train.ids), set(split.train["id"]))
        self.assertEqual(set(valid.ids), set(split.valid["id"]))
        self.assertNotIn("labels", test[0])
        self.assertIn("labels", train[0])
        self.assertLessEqual(len(train[0]["input_ids"]), 8)
        trainer = encoder.make_trainer(model, tokenizer, train, valid, self.labels, self.config,
                                       self.directory / "trainer", 42)
        self.assertIs(trainer.eval_dataset, valid)
        self.assertEqual(trainer.args.metric_for_best_model, "balanced_accuracy")
        self.assertTrue(trainer.args.load_best_model_at_end)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        output = trainer.predict(test)
        self.assertEqual(output.predictions.shape, (36, 18))
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(before[name], value))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

    def test_fold_orchestration_with_training_mocked_and_offline_reload(self):
        import torch
        from transformers import Trainer
        expected = self.protocol.split(self.data, 0)
        observed = {}
        def no_training(trainer):
            observed["train"] = set(trainer.train_dataset.ids)
            observed["valid"] = set(trainer.eval_dataset.ids)
            checkpoint = Path(trainer.args.output_dir) / "checkpoint-fixture"
            checkpoint.mkdir(parents=True)
            trainer.state.best_model_checkpoint = str(checkpoint)
            trainer.state.best_metric = 0.0
            return SimpleNamespace()
        run = self.directory / "run"
        with patch.object(Trainer, "train", autospec=True, side_effect=no_training):
            scores = encoder.train_fold(self.data, self.protocol, self.config, 0, run)
        self.assertEqual(observed["train"], set(expected.train["id"]))
        self.assertEqual(observed["valid"], set(expected.valid["id"]))
        self.assertFalse((observed["train"] | observed["valid"]) & set(expected.test["id"]))
        self.assertEqual(scores["scope"], "outer_fold_0")
        model_dir = run / "fold_0/model"
        before = pd.read_csv(run / "fold_0/oof.csv")
        after = encoder.predict_checkpoint(expected.test, self.protocol, model_dir, device="cpu", batch_size=3)
        columns = [f"p__{label}" for label in self.labels]
        np.testing.assert_allclose(before[columns].to_numpy(), after, atol=1e-6)
        input_path = self.directory / "input.csv"
        expected.test[["id", "text"]].to_csv(input_path, index=False)
        submission = encoder.infer(input_path, self.protocol, [model_dir], self.directory / "submission.parquet")
        self.assertEqual(submission.columns.tolist(), ["id", "model"])
        self.assertEqual(submission["id"].tolist(), expected.test["id"].tolist())
        self.assertTrue(set(submission["model"]) <= set(self.labels))
        info = json.loads((model_dir / "encoder.json").read_text())
        self.assertEqual(info["checkpoint_selection"], "inner_validation")
        self.assertEqual(info["fit_partition"], "inner_train")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            encoder.train_fold(self.data, self.protocol, self.config, 0, run)
        info["protocol_id"] = "wrong"
        (model_dir / "encoder.json").write_text(json.dumps(info))
        with self.assertRaisesRegex(ValueError, "protocol"):
            encoder.predict_checkpoint(expected.test, self.protocol, model_dir)

    def test_failure_leaves_no_completed_model(self):
        from transformers import Trainer
        run = self.directory / "failed"
        with patch.object(Trainer, "train", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                encoder.train_fold(self.data, self.protocol, self.config, 0, run)
        info = json.loads((run / "fold_0/run.json").read_text())
        self.assertEqual(info["status"], "failed")
        self.assertFalse((run / "fold_0/model/encoder.json").exists())

    def test_inner_selection_never_scores_outer_and_refit_uses_full_training(self):
        from transformers import Trainer
        from name_that_llm import encoder_selection
        expected = self.protocol.split(self.data, 0)
        observed = []
        def no_training(trainer):
            observed.append(set(trainer.train_dataset.ids))
            if trainer.eval_dataset is not None:
                self.assertEqual(set(trainer.eval_dataset.ids), set(expected.valid["id"]))
                checkpoint = Path(trainer.args.output_dir) / "checkpoint-fixture"
                checkpoint.mkdir(parents=True)
                (checkpoint / "trainer_state.json").write_text(json.dumps({"epoch": 1.0}))
                trainer.state.best_model_checkpoint = str(checkpoint)
                trainer.state.best_metric = 0.25
            else:
                self.assertEqual(trainer.args.num_train_epochs, 1)
                self.assertEqual(trainer.args.eval_strategy.value, "no")
                self.assertFalse(trainer.args.load_best_model_at_end)
            return SimpleNamespace(metrics={"fixture": True})
        run = self.directory / "selection-refit"
        with (patch.object(Trainer, "train", autospec=True, side_effect=no_training),
              patch.object(encoder_selection, "_load_base", wraps=encoder._load_base) as load_base):
            with (patch.object(Trainer, "predict", side_effect=AssertionError("selection predicted")),
                  patch.object(encoder_selection, "TokenizedTexts", wraps=encoder.TokenizedTexts) as tokenize):
                result = encoder_selection.select_epochs(self.data, self.protocol, self.config, 0, run)
                self.assertFalse(result["outer_test_evaluated"])
                self.assertEqual(tokenize.call_count, 2)
                for call in tokenize.call_args_list:
                    self.assertFalse(set(call.args[0]["id"]) & set(expected.test["id"]))
            self.assertFalse((run / "fold_0/oof.csv").exists())
            encoder_selection.refit_and_predict(self.data, self.protocol, self.config, 0, run)
            self.assertEqual(load_base.call_count, 2)
        self.assertEqual(observed, [set(expected.train["id"]), set(expected.train_full["id"])])
        info = json.loads((run / "fold_0/model/encoder.json").read_text())
        self.assertEqual(info["fit_partition"], "outer_train")
        self.assertEqual(info["selected_epochs"], 1)
        self.assertEqual(info["status"], "complete")
        with self.assertRaisesRegex(ValueError, "overwrite"):
            encoder_selection.refit_and_predict(self.data, self.protocol, self.config, 0, run)


if __name__ == "__main__":
    unittest.main()
