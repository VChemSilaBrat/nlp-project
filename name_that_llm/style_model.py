"""RoBERTa with an additive numeric style branch, loaded explicitly by our encoder API."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn.functional import cross_entropy
from transformers.models.roberta.modeling_roberta import (
    RobertaClassificationHead, RobertaModel, RobertaPreTrainedModel,
)
from transformers.utils import ModelOutput

from .style_features import STYLE_NAMES, STYLE_VERSION


@dataclass
class StyleClassifierOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    style_logits: torch.Tensor | None = None


class RobertaStyleForSequenceClassification(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        if config.model_type != "roberta":
            raise ValueError("The style branch currently supports RoBERTa")
        if getattr(config, "style_feature_names", list(STYLE_NAMES)) != list(STYLE_NAMES):
            raise ValueError("Style feature ordering does not match the checkpoint")
        if getattr(config, "style_feature_version", STYLE_VERSION) != STYLE_VERSION:
            raise ValueError("Unsupported style feature version")
        config.style_feature_names = list(STYLE_NAMES)
        config.style_feature_version = STYLE_VERSION
        config.style_loss_weight = getattr(config, "style_loss_weight", 0.2)
        config.keys_to_ignore_at_inference = sorted(set(
            getattr(config, "keys_to_ignore_at_inference", []) + ["style_logits"]))
        self.num_labels = config.num_labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.classifier = RobertaClassificationHead(config)
        self.style_head = nn.Sequential(nn.Linear(len(STYLE_NAMES), 64), nn.GELU(),
                                        nn.Dropout(config.hidden_dropout_prob), nn.Linear(64, config.num_labels))
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, position_ids=None,
                inputs_embeds=None, labels=None, style_features=None, **kwargs):
        if style_features is None or style_features.ndim != 2 or style_features.shape[1] != len(STYLE_NAMES):
            raise ValueError("A style feature vector is required for every text")
        kwargs.pop("num_items_in_batch", None)
        kwargs.pop("return_dict", None)
        encoded = self.roberta(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids,
                               position_ids=position_ids, inputs_embeds=inputs_embeds, return_dict=True, **kwargs)
        style_logits = self.style_head(style_features.to(dtype=self.style_head[0].weight.dtype))
        logits = self.classifier(encoded.last_hidden_state) + style_logits
        loss = None
        if labels is not None:
            loss = cross_entropy(logits.float(), labels)
            loss = loss + self.config.style_loss_weight * cross_entropy(style_logits.float(), labels)
        return StyleClassifierOutput(loss=loss, logits=logits, style_logits=style_logits)
