# Classical baselines

Exploratory results from the initial prompt-grouped five-fold split (not the committed team protocol):

| Method | Balanced accuracy |
|---|---:|
| Word TF-IDF + logistic regression | 0.2700 |
| Character TF-IDF + logistic regression | 0.3019 |
| Combined TF-IDF + logistic regression | 0.3145 |
| Combined TF-IDF, C=5 | 0.3289 |
| Combined TF-IDF, C=50 | 0.3293 |
| Stylometry + CatBoost | 0.3030 |
| Probability ensemble | 0.358568 |

Kaggle Baseline 1.0: public score **0.366**, with combined TF-IDF (C=5) and a stylometric CatBoost, weights 0.7/0.3, both fitted on the full competition training set. The earlier exploratory split and parameter search used the full labelled dataset; team-protocol scores must be reported separately and are not wholly independent of the exploratory work.

## Team evaluation

From the repository root, with the shared environment active:

```bash
python -m pip install -r requirements.txt
python -m name_that_llm.classical_baselines --data data/train.csv --output outputs/classical_smoke --fold 0
python -m name_that_llm.classical_baselines --data data/train.csv --output outputs/classical
```

Use `--sparse-only` to run only the sparse models. The frozen protocol is not regenerated. For each outer fold, the fixed baselines use the outer-training portion (`train_full`). The combined tuned model selects C on the inner validation set, then refits on outer training. Ensemble weights are selected using inner validation predictions and applied to refitted outer models; they are not fixed at 0.7/0.3. The length-only control uses CatBoost on character and word counts. The style model uses 59 handcrafted features. The team-protocol out-of-fold predictions are unchanged with this feature set. Scores, predictions and per-fold choices are saved under the requested output directory. The team's evaluator computes pooled balanced accuracy, macro-F1 and group-bootstrap intervals. New output folders are intentionally excluded from Git; keep generated predictions local and commit aggregate results/documentation only after execution.

## Team results

Protocol ID: `80f87eb441971756`. Pooled outer-fold predictions cover all 2,699 rows.

| Method | Balanced accuracy | Macro-F1 | 95% BA interval |
|---|---:|---:|---:|
| word | 0.2730 | 0.2535 | [0.2563, 0.2882] |
| char | 0.3004 | 0.2854 | [0.2827, 0.3178] |
| combined | 0.3137 | 0.3011 | [0.2978, 0.3301] |
| combined_tuned | 0.3241 | 0.3167 | [0.3086, 0.3408] |
| length | 0.0730 | 0.0661 | [0.0637, 0.0826] |
| style | 0.3008 | 0.2910 | [0.2852, 0.3171] |
| ensemble | 0.3597 | 0.3474 | [0.3430, 0.3761] |

Length-only is near chance (1/18). Character features outperform word features; the blend improves on the tuned sparse classifier by 3.56 percentage points. Bootstrap intervals describe fixed OOF predictions, not training-seed variability. Earlier exploratory work used all labeled examples, so this is not a completely untouched evaluation.

See `classical-results/` for the summary, per-fold selections, and metric reports. Recorded OOF artifacts are present under `results/classical/`; generate replacements locally under `outputs/classical/`. Access and redistribution must comply with the competition rules.

