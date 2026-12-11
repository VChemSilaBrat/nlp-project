# Encoder results

The current encoder pipeline reaches **36.8544% mean five-fold balanced accuracy** and **36.8583% pooled OOF BA**. Temperature and class-bias calibration improved the previous two-recipe RoBERTa ensemble from 34.7433% mean BA, a gain of **2.1111 percentage points**. The underlying encoder weights are unchanged.

The comparison uses Anna's unshuffled GroupKFold, frozen as [protocol/anna-groupkfold](../protocol/anna-groupkfold/), ID `27814285d5038e03`: 2,699 texts, 150 prompt groups and 18 classes. The C=50 TF-IDF baseline reproduces the notebook score exactly. [Notebook provenance](../results/tfidf-c50/notebook-provenance.json).

## Complete five-fold results

| Method | Mean fold balanced accuracy | Pooled OOF balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Word + character TF-IDF, LogReg C=50 | 32.93% | 32.93% | 32.34% |
| RoBERTa-base, uniform learning rate, refit | 33.15% | 33.15% | 31.98% |
| RoBERTa-base, discriminative learning rates, refit | 34.30% | 34.30% | 32.61% |
| Fixed 50/50 mean of the two RoBERTa recipes | 34.74% | 34.75% | 33.36% |
| **Calibrated 50/50 RoBERTa ensemble** | **36.85%** | **36.86%** | **35.47%** |

Both ensemble components are encoders; no TF-IDF or CatBoost predictions enter this result. Each OOF row combines only the two models fitted for its own outer fold. Their training data exclude that row's entire prompt group.

Against the previous encoder ensemble, the paired prompt-bootstrap 95% interval for the pooled BA gain is **[+0.93, +3.26] percentage points**, with 10,000 resamples and seed 42. [Exact comparison](../results/calibrated-encoder/comparison-previous.json). These are continued exploratory CV experiments; the interval is conditional on the chosen predictions.

Anna's notebook reports **35.86% pooled OOF BA** for its TF-IDF/CatBoost ensemble. Our new 36.86% pooled result exceeds that reported point estimate by about 1.00 percentage point. Its ensemble probabilities were not reproduced, so there is no paired interval against that reference. The original C=50 TF-IDF baseline is reproduced, and its [paired comparison](../results/calibrated-encoder/comparison-tfidf.json) is available separately.

| Outer fold | Previous encoder ensemble BA | Calibrated BA | Change, pp |
|---|---:|---:|---:|
| 0 | 33.89% | 37.96% | +4.07 |
| 1 | 29.63% | 34.44% | +4.81 |
| 2 | 36.85% | 37.41% | +0.56 |
| 3 | 35.00% | 37.04% | +2.04 |
| 4 | 38.35% | 37.42% | −0.93 |

Correct OOF classifications increased from **938 to 995**. Log loss improved from 1.8825 to 1.7791, and multiclass Brier score (mean squared L2 probability error) from 0.7862 to 0.7504. [Probability-quality measurements](../results/calibrated-encoder/probability-quality.json).

## Calibration

For each component and outer fold, the selected checkpoint predicts its 24 inner-validation prompts. A scalar temperature and zero-mean class biases are fitted by NLL with bias penalty 0.01, then transferred to that component's fresh full-training refit. The two transformed distributions are averaged with fixed 50/50 weights. No outer labels or test-peer statistics are used in fitting.

The regularization was selected using four-way GroupKFold inside fold 0 inner validation: raw BA 31.73%, temperature-only 31.96%, bias penalty 0.01→35.21%,0.1→34.97%,1.0→31.96%. The choice was fixed before the new outer result. [Inner comparison](../results/calibrated-encoder/inner-calibration-selection.json), [saved calibrators and fit IDs/groups](../results/calibrated-encoder/calibration.json), [algorithm and commands](calibration.md).

## Recipes and evaluation

Both recipes use `FacebookAI/roberta-base` revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`, maximum length 512, batch 8 / accumulation 2, fp32 weights and bf16 computation. Fold seed is 42+fold.

- [Uniform recipe](../configs/roberta-base-20ep.json): LR 2e-5, selection budget 20 epochs, selected epochs [8,15,12,11,16].
- [Discriminative recipe](../configs/roberta-base-discriminative.json): top encoder LR 1e-5, classifier LR 1e-4, layerwise decay 0.9, selection budget 16 epochs. Lower layers and embeddings move more slowly; biases and normalization vectors have no weight decay.

Each fold selects an epoch on 96 training / 24 validation prompts, then starts again from the original pretrained model and fits all 120 outer-training prompts. The refit linear schedule is recalculated for the selected duration. Only the remaining 30 prompts are scored. Epoch-selection history and partition identities are preserved in each result directory.

Architecture and optimizer candidates were compared on fold 0 inner validation. The final equal-weight recipe blend was declared before inspecting the second full-CV aggregate, with no weight sweep. For deployment on new texts, average all ten checkpoints: five outer folds from each recipe. Do not use that ten-checkpoint average as OOF predictions on the training data.

Two earlier diagnostics scored 31.67% (selected inner checkpoints without refit) and 32.93% (their fixed 50/50 average with the uniform refits). Their [predictions](../results/roberta-base-selected/oof.csv) and [blend results](../results/roberta-base-equal-blend/metrics.json) are retained.

## Verification

All **44 tests pass**, covering prompt separation, dtype loading, accumulation gradients, optimizer groups, refit partitions, OOF integrity, calibrated fold routing, row/class alignment and style-model serialization.

All ten refit checkpoints reproduce their held-out probability vectors **exactly offline**: maximum absolute difference 0. Shared metrics, class order, partition IDs and model hashes pass. [Uniform checks](../results/roberta-base-refit/offline-verification.json), [discriminative checks](../results/roberta-base-discriminative/offline-verification.json).

The calibrated pipeline reproduces all 2,699 OOF class predictions and all metrics offline; maximum probability difference is 2.22e-16 (floating-point roundoff). Library and CLI inference agree on a valid `id,model` Parquet for the three supplied public examples. [Calibrated verification](../results/calibrated-encoder/offline-verification.json). No competition submission was uploaded and no hidden-test score is reported. Weights remain in the original local run directories; the new readout parameters, code, OOF and provenance are committed.

## Inner-validation probes

These scores use 431 rows from 24 prompts in fold 0 inner validation. [Candidate ledger](../results/candidate-ledger.json).

| Candidate | Best inner balanced accuracy |
|---|---:|
| DeBERTa-v3-base, up to 20 epochs | 28.28% |
| RoBERTa-base, uniform LR, up to 20 epochs | 32.90% |
| Frozen [CISR style embeddings](https://huggingface.co/AnnaWegmann/Style-Embedding) + linear head | 29.47% |
| CISR + training-prompt topic projection + classifier search | 29.93% |
| Frozen [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), raw/style-instruction views + linear heads | 18.99% |
| RoBERTa-base, discriminative LRs, up to 16 epochs | 34.56% |
| RoBERTa-large, discriminative LRs, up to 16 epochs | 33.10% |
| RoBERTa-base with additive numeric style head, up to 16 epochs | 33.85% |

Frozen embeddings were computed independently per text. Scalers, projections and classifier heads used only inner-training rows; topic directions came from training-prompt centroids. No test-peer centering was used. These probes do not establish a general ranking of embedding models.

The numeric style experiment adds 31 fixed per-text features and a 64-unit branch to RoBERTa, with a 0.2 auxiliary style loss and style-head LR 1e-3. Its best inner epoch was 12. It did not pass the predeclared 36% promotion gate, so no outer style folds were scored and it is not part of the winning pipeline. [Probe summary](../results/encoder-style-probe/summary.json).

## Reproduction

See [calibration.md](calibration.md) for the current readout and offline inference, and [encoder-comparison.md](encoder-comparison.md) for the underlying encoder training. Complete OOF files are under [results/](../results/). The original shuffled protocol in `protocol/` is preserved.

```bash
python -m name_that_llm.comparison \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --baseline results/roberta-recipe-ensemble/oof.csv \
  --candidate results/calibrated-encoder/oof.csv \
  --output ~/ai/nlp-project/encoder/comparison.json
```
