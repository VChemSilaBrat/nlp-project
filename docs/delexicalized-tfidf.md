# Delexicalized TF-IDF: controlled team integration

The representation preserves lowercased function words (PRON, DET, AUX, ADP, CCONJ, SCONJ, PART) and punctuation and replaces other tokens with their POS tags. The lexical word (1–2) and character (2–5) TF-IDF features are concatenated with token (1–5) TF-IDF on the masked text, weighted by 0.5. Vocabularies and IDF are fitted on the outer training partition only. The existing per-fold lexical regularization and fusion coefficients are reused without retuning. The pretrained parser is fixed (en_core_web_sm 3.8.0).

## Reproduction

From the repository root, with the original competition train.csv obtained separately and the existing team OOF artifacts present:

```bash
python -m pip install -r requirements-delex.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m name_that_llm.delexicalized --train /path/to/train.csv --output /tmp/delex-results
```

The download command selects parser version 3.8.0 explicitly (the script checks it). The script regenerates representations locally and uses the existing `protocol/anna-groupkfold` and saved team OOF files in `results/`. It validates the dataset fingerprint, fold assignments, class order and ensemble formula. Keep generated per-example predictions outside the repository. The additional dependency file includes the team's base requirements and uses the same SciPy version as `requirements-encoder.txt`. Exact versions of additional Python libraries in the original Kaggle run were not recorded. This module reproduces the controlled out-of-fold ensemble comparison; it does not replace the team's production inference pipeline.

## Results

Protocol `27814285d5038e03`, 2699 texts. Metrics are computed from fixed out-of-fold predictions.

| Model | Baseline BA | Delexicalized BA | Delta (percentage points) | 95% paired prompt bootstrap CI (pp) |
|---|---:|---:|---:|---:|
| Lexical LR | 32.93% | 35.00% | +2.07 | [1.15, 3.04] |
| LR + team CatBoost | 37.41% | 37.52% | +0.11 | [-0.52, 0.70] |
| Full 50/50 encoder/classical ensemble | 40.12% | 40.45% | +0.33 | [-0.07, 0.78] |

Intervals use 10,000 resampled prompts, without multiplicity adjustment or model refitting. The full ensemble improvement is not conclusive. These are exploratory evaluations on previously studied data, not an untouched independent validation set.

The separate classical Kaggle submission (56% lexical/delexicalized LR, 24% original CatBoost, 20% extended CatBoost) achieved Public Score 0.372 versus 0.366 for the preceding submission, as reported by the participant. It is not the full team ensemble. See the accompanying aggregate CSVs for the controlled team experiment.

## Contribution

Anna Rodionova: delexicalized representation, controlled lexical comparison, fixed-weight integration with existing team predictions, statistical comparison and classical Kaggle submission. Existing stylometry and calibrated encoder predictions are reused from the other team members.
