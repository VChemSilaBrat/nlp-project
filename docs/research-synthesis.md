# Complementarity of text representations

## Research question

Do lexical, explicit stylometric and contextual classifiers provide complementary attribution signals on held-out prompts? Does delexicalization add information beyond these representations?

## Method

Use the existing prompt-grouped OOF predictions from protocol `27814285d5038e03` (2,699 texts, 150 prompts, 18 labels). T is the tuned word/character TF-IDF classifier, S the 188-feature CatBoost stylometric classifier, R the calibrated RoBERTa classifier, and D the lexical classifier augmented with delexicalized features. For each new ensemble, take the arithmetic mean of the constituent probability vectors and select its argmax. No weight search is performed. The `_existing` suffix identifies previously evaluated weighted ensembles, not equal-weight combinations. `T_refit` is the lexical refit used in the original delexicalization comparison; its probabilities agree with T to within 3.9e-12.

The script validates the frozen dataset fingerprint, IDs, labels, outer folds, probability columns, normalization and stored predictions before comparison. It computes pooled balanced accuracy and macro-F1. Balanced-accuracy confidence intervals use 10,000 paired prompt-cluster bootstrap replicates, recomputing class denominators. Two-sided permutation tests swap the model identities jointly within each prompt, using 100,000 random sign patterns and the plus-one Monte Carlo correction. Holm adjustment is applied separately to the nine component-addition comparisons and six delexicalization replacement comparisons. Seed: 42. Confidence intervals are marginal, not simultaneous.

## Results

| Configuration | BA (%) | Macro-F1 (%) |
|---|---:|---:|
| T | 32.93 | 32.36 |
| S | 33.67 | 32.71 |
| R | 36.86 | 35.47 |
| D | 35.00 | 34.26 |
| T+S | 38.08 | 36.92 |
| T+R | 40.27 | 38.70 |
| S+R | 39.38 | 37.93 |
| T+S+R | 41.78 | 40.24 |
| D+S+R | 41.89 | 40.31 |

Adding each component to the equal-weight ensemble of the other two improves BA: T +2.41 percentage points (95% CI [1.30, 3.56], Holm p=0.00009), S +1.52 ([0.26, 2.74], p=0.02048), R +3.70 ([2.07, 5.37], p=0.00009). Adding a component also redistributes the weights of the remaining components; these are ensemble contrasts, not isolated causal effects.

Delexicalization improves the standalone lexical classifier by 2.07 points (95% CI [1.15, 3.04], Holm p=0.00030). Replacing T with D in the equal-weight triple yields only +0.11 points ([-0.30, 0.52], Holm p=1.0); in the existing weighted triple the change is +0.33 points ([-0.07, 0.78], Holm p=0.767). These results do not establish an additional benefit in the full ensemble, nor do they establish equivalence. Signal overlap is a possible explanation, not a demonstrated mechanism.

The existing error-overlap and oracle analysis is documented in [stylometry-and-analysis.md](stylometry-and-analysis.md), section 3.4; it is not repeated here. This extension tests the contribution of each branch through fixed equal-weight combinations. Previously reported standalone and weighted ensemble scores appear only as comparison references.

## Interpretation and limitations

The results support complementary predictive information in the three representations on this dataset. They are retrospective analyses of fixed OOF predictions on previously studied data; they are not an independent confirmation of model selection, nor do they quantify the variability of repeated model training. Prompt-block permutation inference assumes exchangeability under the paired null and does not remove dependence induced by shared cross-validation training sets. No new Kaggle submission or robustness experiment is claimed here. The exact numerical advantage of the equal-weight configuration should not be generalized to unseen datasets without further evaluation.

## Reproduction

From the repository root, with the original competition training CSV obtained through Kaggle and the existing OOF files present:

```bash
python -m name_that_llm.research_synthesis --train /path/to/train.csv
```

The script uses NumPy, pandas, scikit-learn and the existing protocol module. Output: `results/research-synthesis/` (aggregate tables and protocol metadata only). No training data, new per-object predictions or model weights are included in this addition. Follow competition rules for access to all existing input artifacts.
