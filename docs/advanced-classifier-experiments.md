# Extended stylometry, advanced classifiers and metric learning

These scripts port the original experiment notebooks to local command-line modules. All use the frozen protocol `80f87eb441971756`. Saved results already reside in `results/extended-stylometry/`, `results/advanced-classifiers/` and `results/metric-learning/`.

## Reproduction

Run from the repository root. Obtain `train.csv` from the official Kaggle competition after accepting its rules. Keep downloaded data, extracted features, and per-example outputs local. Use the same environment for extraction and model training. The original cached feature schema has 149 columns (62 historical stylometric, 19 rhetorical, 18 structural/rhythm, 44 syntactic, 6 semantic). The three subsequently removed classical constants are restored only in this historical schema; no shared extractor is changed. Missing semantic values are retained as NaN.

```bash
python -m pip install -r requirements-advanced.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m name_that_llm.linguistic.syntax --train data/train.csv --out outputs/syntax
python -m name_that_llm.linguistic.semantic --train data/train.csv --out outputs/semantic
python -m name_that_llm.advanced.build_cache --train data/train.csv --syntax outputs/syntax/features.csv --semantic outputs/semantic/features.csv --out outputs/advanced-cache
python -m name_that_llm.advanced.extended_stylometry --cache outputs/advanced-cache --out outputs/extended-stylometry
python -m name_that_llm.advanced.classifiers --train data/train.csv --cache outputs/advanced-cache --out outputs/advanced-classifiers
python -m name_that_llm.advanced.metric_learning --train data/train.csv --cache outputs/advanced-cache --out outputs/metric-learning
```

The syntax and semantic extraction commands require the spaCy English model and MiniLM sentence encoder. If the original private `extended_stylometry_inputs.zip` is available locally, extracting it to `outputs/advanced-cache` is an alternative to regenerating the cache. The builder reads the three classical OOF files already in `results/classical`; if those are not distributed, generate them first using `name_that_llm.classical_baselines` and pass its output directory with `--classical`. No raw data, feature rows or new OOF files are included in this commit. Exact feature extraction can depend on parser/encoder versions; the original experiment environment has not been completely pinned.

## Recorded results

| Method | Balanced accuracy |
|---|---:|
| Original stylometry CatBoost | 0.3008 |
| Extended stylometry CatBoost | 0.3145 |
| Extended without semantic features | 0.3186 |
| Original ensemble + extended CatBoost (80/20) | 0.3727 |
| Fixed Baseline 2 recipe | 0.3697 |
| Inner-selected advanced ensemble | 0.3734 |
| Shrinkage LDA (advanced classifiers) | 0.3160 |
| Cross-entropy neural head | 0.2708 |
| Cross-entropy + triplet neural head | 0.2708 |

Extended stylometry uses fixed CatBoost settings and drops constant columns within the training partition. Advanced classifiers fit vocabulary, scaling and imputation only on training rows, and select blend weights on the frozen inner validation prompts before refitting on outer training rows. The metric-learning comparison uses identical neural architectures and seeds, with same-model/different-prompt positives and different-model/same-prompt negatives. It does not show an improvement from triplet loss. The bootstrap comparisons resample prompts and describe fixed OOF predictions, not full refitting variability; these are exploratory comparisons, not independent confirmatory evidence. The archived results are from the original experiments, not a new training run of these ports.
