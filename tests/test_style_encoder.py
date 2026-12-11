"""Numeric feature and style-encoder integration checks without optimizer steps."""

from dataclasses import replace
import json
import unittest

import numpy as np

from name_that_llm import encoder
from name_that_llm.style_features import STYLE_NAMES, style_features
from test_encoder import EncoderFixture, HAS_RUNTIME


class StyleFeatureTests(unittest.TestCase):
    def test_unicode_counts_and_empty_input(self):
        text = "I can't—WE won't!\n- You said: “Hi”; 42."
        values = dict(zip(STYLE_NAMES, style_features(text)))
        self.assertAlmostEqual(float(values["em_dashes"]), 100 / len(text), places=5)
        self.assertAlmostEqual(float(values["curly_quotes"]), 200 / len(text), places=5)
        self.assertAlmostEqual(float(values["apostrophes"]), 200 / len(text), places=5)
        self.assertEqual(values["bullet_lines"], 0.5)
        self.assertGreater(values["contractions"], 0)
        self.assertGreater(values["first_person"], 0)
        self.assertGreater(values["second_person"], 0)
        np.testing.assert_array_equal(style_features(""), np.zeros(len(STYLE_NAMES)))
        np.testing.assert_array_equal(style_features("one two three."), style_features("three two one."))


@unittest.skipUnless(HAS_RUNTIME, "optional encoder runtime is not installed")
class StyleEncoderTests(EncoderFixture):
    def setUp(self):
        super().setUp()
        import torch
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast, RobertaConfig, RobertaForSequenceClassification
        torch.set_num_threads(1)
        self.base = self.directory / "tiny-roberta"
        raw = Tokenizer(models.WordLevel({"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3,
                                          "hello": 4, "response": 5}, unk_token="[UNK]"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        raw.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                             special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="[PAD]", unk_token="[UNK]",
                                            cls_token="[CLS]", sep_token="[SEP]",
                                            model_input_names=["input_ids", "attention_mask"])
        tokenizer.save_pretrained(self.base)
        config = RobertaConfig(vocab_size=6, hidden_size=12, num_hidden_layers=1, num_attention_heads=3,
                               intermediate_size=24, max_position_embeddings=32, pad_token_id=0,
                               bos_token_id=2, eos_token_id=3, hidden_dropout_prob=0,
                               attention_probs_dropout_prob=0, classifier_dropout=0, num_labels=18,
                               id2label=dict(enumerate(self.labels)), label2id={x: i for i, x in enumerate(self.labels)},
                               problem_type="single_label_classification")
        torch.manual_seed(42)
        RobertaForSequenceClassification(config).save_pretrained(self.base)
        self.config = replace(self.config, model_name=str(self.base), revision=None, use_safetensors=True,
                              model_head="style", style_learning_rate=1e-3, style_loss_weight=0.2)

    def test_collation_optimizer_and_accumulated_gradients(self):
        import torch
        model, tokenizer = encoder._load_base(self.config, self.labels, 42)
        dataset = encoder.TokenizedTexts(self.data.head(3), tokenizer, 8, self.labels, model_head="style")
        trainer = encoder.make_trainer(model, tokenizer, dataset, dataset, self.labels, self.config,
                                       self.directory / "trainer", 42)
        batch = trainer.data_collator([dataset[i] for i in range(3)])
        self.assertEqual(batch["style_features"].shape, (3, len(STYLE_NAMES)))
        self.assertEqual(batch["style_features"].dtype, torch.float32)
        by_parameter = {id(p): group for group in trainer.optimizer.param_groups for p in group["params"]}
        for name, parameter in model.named_parameters():
            if name.startswith("style_head."):
                self.assertEqual(by_parameter[id(parameter)]["lr"], 1e-3)
        model.eval()
        full = model(**batch)
        full.loss.backward()
        expected = {name: parameter.grad.clone() for name, parameter in model.named_parameters() if parameter.grad is not None}
        self.assertGreater(expected["style_head.3.weight"].abs().sum().item(), 0)
        model.zero_grad(set_to_none=True)
        for start, stop in ((0, 2), (2, 3)):
            micro = {key: value[start:stop] for key, value in batch.items()}
            labels = micro.pop("labels")
            loss = encoder._classification_loss(model(**micro), labels, num_items_in_batch=3, style_weight=0.2)
            loss.backward()
        for name, parameter in model.named_parameters():
            if name in expected:
                torch.testing.assert_close(parameter.grad, expected[name], atol=1e-6, rtol=1e-4)
        prediction = trainer.predict(dataset)
        self.assertEqual(prediction.predictions.shape, (3, 18))

    def test_style_model_save_reload_and_schema_guard(self):
        from name_that_llm.style_model import RobertaStyleForSequenceClassification
        model, tokenizer = encoder._load_base(self.config, self.labels, 42)
        directory = self.directory / "model"
        model.save_pretrained(directory)
        tokenizer.save_pretrained(directory)
        info = encoder._run_metadata(self.protocol, self.config)
        info.update({"status": "complete", "max_length": 8})
        encoder._write_json(directory / "encoder.json", info)
        rows = self.protocol.split(self.data, 0).test[["id", "text"]]
        first = encoder.predict_checkpoint(rows, self.protocol, directory, batch_size=4)
        second = encoder.predict_checkpoint(rows, self.protocol, directory, batch_size=4)
        np.testing.assert_array_equal(first, second)
        config = json.loads((directory / "config.json").read_text())
        self.assertEqual(config["style_feature_names"], list(STYLE_NAMES))
        config["style_feature_names"].reverse()
        (directory / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "ordering"):
            RobertaStyleForSequenceClassification.from_pretrained(directory, local_files_only=True)
