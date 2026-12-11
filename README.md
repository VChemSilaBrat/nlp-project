# Name That LLM

**HSE DSBA (BPAD 232, 4th Year) — NLP Course Project**  
**Team:** Pavel Sardak, Anna Rodionova, Vladimir Blinov  
**Final Course Report:** [docs/report.md](docs/report.md)

Authorship attribution of LLM-generated passages across **18 frontier models from 6 labs** using the Kaggle [*Name That LLM*](https://www.kaggle.com/competitions/name-that-llm) dataset (2,699 passages across 150 prompts). We compare sparse lexical/delexicalized TF-IDF, interpretable 188-feature grouped stylometry, fine-tuned and calibrated `RoBERTa-base` encoders, and their ensembles, alongside TreeSHAP interpretability, lab-vs-within-family error analysis, and controlled formatting/perturbation robustness (E4).

---

## Headline Results (`protocol/anna-groupkfold`, 5-Fold Prompt-Grouped CV)

All main comparisons enforce strict prompt separation (zero prompt overlap, independent per-passage prediction, chance = `1/18 = 5.56%`).

| Model / Ensemble | Pooled BA | 95% Prompt CI | Macro-F1 | Notes |
|---|---:|---|---:|---|
| Length-only CatBoost (control) | 7.22% | [6.19%, 8.26%] | 6.63% | 2 features |
| Baseline Stylometry CatBoost (62 feat.) | 30.30% | [28.68%, 31.93%] | 29.33% | `style_anna62` |
| Word + Char TF-IDF LogReg (`T`) | 32.93% | [31.26%, 34.53%] | 32.36% | Inner-val tuned $C$ |
| Extended Stylometry CatBoost (`S`, 188 feat.) | 33.67% | [31.93%, 35.30%] | 32.71% | +3.37 pp vs. baseline |
| Delexicalized + Lexical TF-IDF (`D`) | 35.00% | [33.30%, 36.71%] | 34.26% | POS-masked + lexical |
| Calibrated `RoBERTa-base` Ensemble (`R`) | 36.86% | [35.12%, 38.53%] | 35.47% | 10 refits; **0.352** Kaggle LB |
| Late Fusion (`T + S`, inner-val weights) | 37.41% | [35.53%, 39.24%] | 36.23% | CPU-only classical fusion |
| Fixed 50/50 Blend (`R` + late `T + S`) | 40.12% | [38.23%, 41.96%] | 38.65% | Evaluated under E4 |
| **Equal-Weight `T + S + R` (1/3 each)** | **41.78%** | **[39.93%, 43.67%]** | **40.24%** | All 3 branches significant |
| **Equal-Weight `D + S + R` (1/3 each)** | **41.89%** | **[40.00%, 43.78%]** | **40.31%** | Best fixed-weight synthesis |

*Additional Kaggle public leaderboard checks:* Classical `Baseline 1.0` **0.366**, delexicalized classical ensemble **0.372**, calibrated `RoBERTa-base` 10-checkpoint offline GPU notebook **0.352**.

---

## Environment Setup

Python **3.12** is recommended. Create and activate an isolated virtual environment (excluded from Git via `.gitignore`):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the dependency set matching the experiments you want to run:

| Dependency File | Scope |
|---|---|
| `requirements.txt` | Core dependencies (shared protocol, evaluation, TF-IDF, CatBoost baselines, synthesis, tests) |
| `requirements-stylometry.txt` | Core + pinned `catboost==1.2.10` and `scipy==1.18.1` (188-feature stylometry, TreeSHAP error analysis, E4 robustness) |
| `requirements-robustness-cpu.txt` | Separate pinned CPU environment matching the frozen robustness comparison audit |
| `requirements-encoder.txt` | Core + pinned PyTorch/Transformers stack (`RoBERTa-base` training, calibration, inference) |
| `requirements-delex.txt` | Core + `spaCy` (`en_core_web_sm 3.8.0`) for delexicalized TF-IDF |
| `requirements-linguistic.txt` | Delexicalized + `catboost`, `statsmodels`, `sentence-transformers` (linguistic & semantic studies) |
| `requirements-advanced.txt` | Linguistic + `torch` (extended 149-feature stylometry, LDA, metric-learning studies) |

Example setup for CPU classical, stylometry, error-analysis, E4 robustness, and synthesis scripts:

```bash
python -m pip install -r requirements-stylometry.txt
```

For encoder training/calibration/inference (install a CUDA build of `torch` separately on GPU machines):

```bash
python -m pip install -r requirements-encoder.txt
```

### Data Acquisition

Raw competition data is **not** committed to this repository. Download `train.csv` (and `test.csv` for inference) from the official Kaggle [*Name That LLM*](https://www.kaggle.com/competitions/name-that-llm) competition after accepting its rules, and place them in a local ignored directory such as `data/train.csv`. All scripts validate the dataset SHA-256 fingerprint before running.

---

## Leakage-Free Split & Evaluation Protocol

Data splitting and evaluation are centralized in [name_that_llm/protocol.py](name_that_llm/protocol.py), [name_that_llm/evaluation.py](name_that_llm/evaluation.py), and [name_that_llm/comparison.py](name_that_llm/comparison.py) (see [docs/evaluation.md](docs/evaluation.md)):

- **Strict prompt-grouped 5-fold CV:** 30 outer-test prompts, 96 inner-train prompts, and 24 inner-validation prompts per fold; zero prompt overlap between partitions.
- **Frozen protocol manifests committed to Git:**
  - `protocol/anna-groupkfold/` (ID `27814285d5038e03`, unshuffled — primary shared team comparison)
  - `protocol/` (ID `80f87eb441971756`, shuffled — classical, linguistic, and TF-IDF ablation studies)

To regenerate/verify the frozen splits or score any OOF prediction file:

```bash
# Verify / rebuild frozen unshuffled team protocol
python -m name_that_llm.protocol --data data/train.csv --output protocol/anna-groupkfold --no-shuffle

# Evaluate any OOF prediction CSV under the shared contract
python -m name_that_llm.evaluation \
  --data data/train.csv \
  --protocol protocol/anna-groupkfold \
  --predictions results/calibrated-encoder/oof.csv \
  --output outputs/eval-calibrated-encoder

# Run automated leakage, protocol, stylometry, and E4 unit tests
python -m unittest discover -s tests -p "test_*.py"
```

*(Note: encoder/calibration tests in `tests/test_encoder.py`, `tests/test_calibration.py`, and `tests/test_style_encoder.py` require `requirements-encoder.txt`.)*

---

## Reproducing Main Results

### 1. Classical Baselines (TF-IDF + 59-Feature Stylometry)
```bash
python -m name_that_llm.classical_baselines \
  --data data/train.csv --protocol protocol --output outputs/classical
```
See [docs/classical-baselines.md](docs/classical-baselines.md) and [docs/tfidf-ablation.md](docs/tfidf-ablation.md).

### 2. Grouped 188-Feature Stylometry, Ablations & Fusion
```bash
python -m name_that_llm.stylometry_experiments \
  --data data/train.csv \
  --protocol protocol/anna-groupkfold \
  --pasha-results results \
  --output outputs/stylometry-anna-groupkfold
```

### 3. Interpretability (5-Fold TreeSHAP), Lab-vs-Family & Error Analysis
```bash
python -m name_that_llm.error_analysis \
  --data data/train.csv \
  --protocol protocol/anna-groupkfold \
  --stage2-dir results/stylometry-anna-groupkfold \
  --pasha-results results \
  --output outputs/error-analysis
```

### 4. Controlled Formatting & Perturbation Robustness (E4: Frozen + Retrained)
```bash
python -m name_that_llm.robustness \
  --data data/train.csv \
  --protocol protocol/anna-groupkfold \
  --stage2-dir results/stylometry-anna-groupkfold \
  --output outputs/robustness-anna-groupkfold
```
See [docs/stylometry-and-analysis.md](docs/stylometry-and-analysis.md) and [docs/frozen-robustness-comparison.md](docs/frozen-robustness-comparison.md).

### 5. Fine-Tuned `RoBERTa-base` Encoder & Post-Hoc Calibration (GPU)
```bash
# Train 5-fold uniform-LR and discriminative-LR RoBERTa-base recipes (inner-val epoch selection + outer-train refit)
python -m name_that_llm.encoder_selection run \
  --data data/train.csv --protocol protocol/anna-groupkfold \
  --config configs/roberta-base-20ep.json \
  --output outputs/encoder/roberta-20ep --folds 0 1 2 3 4

python -m name_that_llm.encoder_selection run \
  --data data/train.csv --protocol protocol/anna-groupkfold \
  --config configs/roberta-base-discriminative.json \
  --output outputs/encoder/roberta-disc --folds 0 1 2 3 4

# Fit inner-validation temperature + class-bias calibration and apply to refits
python -m name_that_llm.calibration fit \
  --data data/train.csv --protocol protocol/anna-groupkfold \
  --runs outputs/encoder/roberta-20ep outputs/encoder/roberta-disc \
  --cache outputs/encoder/calibration-cache --bias-penalty 0.01 \
  --output outputs/encoder/calibrated
```
See [docs/encoder-comparison.md](docs/encoder-comparison.md), [docs/encoder-results.md](docs/encoder-results.md), and [docs/calibration.md](docs/calibration.md).

### 6. Delexicalized TF-IDF & Cross-Representation Synthesis
```bash
# Delexicalized TF-IDF (requires requirements-delex.txt + en_core_web_sm 3.8.0)
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m name_that_llm.delexicalized --train data/train.csv --output outputs/delex-results

# Equal-weight three-branch synthesis (T, S, R, D) from saved OOF predictions
python -m name_that_llm.research_synthesis --train data/train.csv --out outputs/research-synthesis
```
See [docs/delexicalized-tfidf.md](docs/delexicalized-tfidf.md), [docs/delexicalized-submission.md](docs/delexicalized-submission.md), and [docs/research-synthesis.md](docs/research-synthesis.md).

---

## Running Inference on New Texts

Given trained fold checkpoints and the fitted calibration manifest (`calibration.json`), generate competition-format predictions (`id,model` Parquet) on any `id,text` CSV:

```bash
python -m name_that_llm.calibration infer \
  --input data/test.csv \
  --protocol protocol/anna-groupkfold \
  --manifest outputs/encoder/calibrated/calibration.json \
  --checkpoints outputs/encoder/roberta-20ep/fold_{0..4}/model outputs/encoder/roberta-disc/fold_{0..4}/model \
  --output outputs/submission.parquet
```

Pass `--device cpu` if running without a GPU. Offline Kaggle GPU packaging and bundle verification are documented in [docs/kaggle-submission.md](docs/kaggle-submission.md).

---

## Notebooks and Reproducibility Artifacts

All modeling, evaluation, and analysis pipelines in this repository are implemented as standalone, testable Python CLI modules (`name_that_llm/`) rather than Jupyter notebooks. The single notebook file committed at [results/kaggle-calibrated-encoder/submission.ipynb](results/kaggle-calibrated-encoder/submission.ipynb) is a generated offline-GPU Kaggle submission template targeting Kaggle's mounted `/kaggle/input/competitions/name-that-llm/test.csv` runtime; its executed submission provenance (`public LB 0.352`, submission ID `59540736`), synthetic numerical verification audits, and link to the executed Kaggle kernel version are preserved alongside it in [results/kaggle-calibrated-encoder/](results/kaggle-calibrated-encoder/).

---

## Documentation Index

- **[docs/report.md](docs/report.md)** — Final 3–5 page English course report (problem, methods, results, limitations, contributions, references)
- **[docs/evaluation.md](docs/evaluation.md)** — Shared prompt-grouped split and OOF contract
- **[docs/stylometry-and-analysis.md](docs/stylometry-and-analysis.md)** — Detailed stylometry, TreeSHAP interpretability, error analysis, and E4 robustness report
- **[docs/research-synthesis.md](docs/research-synthesis.md)** — Three-representation complementarity & delexicalization synthesis
- **[docs/frozen-robustness-comparison.md](docs/frozen-robustness-comparison.md)** — Cross-architecture Holm-adjusted E4 drop contrasts
- **[docs/encoder-results.md](docs/encoder-results.md)** & **[docs/calibration.md](docs/calibration.md)** — `RoBERTa-base` training, inner-val probes, and calibration
- **[docs/classical-baselines.md](docs/classical-baselines.md)**, **[docs/tfidf-ablation.md](docs/tfidf-ablation.md)**, **[docs/delexicalized-tfidf.md](docs/delexicalized-tfidf.md)**, **[docs/delexicalized-submission.md](docs/delexicalized-submission.md)** — Sparse, delexicalized, and classical Kaggle `0.372` submission studies
- **[docs/rhetorical-syntactic-fingerprints.md](docs/rhetorical-syntactic-fingerprints.md)**, **[docs/linguistic-experiments.md](docs/linguistic-experiments.md)**, **[docs/advanced-classifier-experiments.md](docs/advanced-classifier-experiments.md)** — Exploratory linguistic and advanced classifier studies
- **[docs/kaggle-submission.md](docs/kaggle-submission.md)** — Offline Kaggle GPU deployment and verification
- **[docs/literature-review.md](docs/literature-review.md)** & **[docs/project-plan-proposal.md](docs/project-plan-proposal.md)** — Literature review and project plan
