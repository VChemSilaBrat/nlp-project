# Frozen robustness across text representations

Two completed Kaggle experiments compare TF-IDF, the team's stylometric CatBoost, calibrated RoBERTa, and their equal-probability ensemble on original and eight transformed versions of the same 2,699 texts (150 prompts, 18 classes, five held-out folds; protocol `27814285d5038e03`). Models are fitted on original training texts only. The encoder uses the corresponding two saved models per fold, with existing calibration. No hyperparameters are tuned on transformed test texts.

## Reproduction

The team's existing E4 analysis and transformation definitions are documented in [stylometry-and-analysis.md](stylometry-and-analysis.md), section 4, and implemented in `name_that_llm/robustness.py` and `name_that_llm/transforms.py`. This extension uses the independently executed CPU and T4 frozen runs; the original executed notebooks (`classical_frozen_robustness.ipynb`, `roberta_frozen_robustness.ipynb`) and generated ZIP files are retained locally rather than duplicating the team's experiment code in the repository. Obtain these exact local artifacts from the experiment author through authorized channels. The two ZIP files must each contain `oof.csv`; row-level inputs are not included here. The classical experiment uses the competition dataset; the encoder experiment additionally requires authorized fold-specific checkpoints and calibration. The aggregate audit JSON files document the run configuration.

From the repository root, with the two generated ZIP files available locally (NumPy, pandas, scikit-learn):

```bash
python -m name_that_llm.compare_frozen_robustness --classical classical_robustness_results.zip --roberta roberta_robustness_results.zip --out results/robustness-comparison
```

The analysis verifies matching identifiers, folds, labels and protocol, valid probabilities, and prompt IDs where present (classical rows inherit the prompt grouping through matched IDs); calculates balanced accuracy and macro-F1; and averages aligned probabilities with fixed equal weights. The paired prompt-cluster bootstrap uses 10,000 resamples, recomputing class denominators. A two-sided cluster sign-flip test uses 100,000 draws on fixed class-weighted correctness contrasts, assuming exchangeable signs under the null. Holm correction covers all 48 pairwise differences in accuracy drops (four models, eight transformations). Positive `drop_a_minus_b_pp` means model A loses more accuracy than model B. The percentile intervals are individual, not multiplicity-adjusted.

## Findings

Original balanced accuracy is 32.93% (TF-IDF), 33.67% (stylometry), 36.71% (RoBERTa) and 41.75% (ensemble). The current RoBERTa baseline differs from the earlier recorded 36.86% by -0.15 percentage points; the cause is not established, so use the baseline from the same run. The classical results reproduce the existing E4 analysis. Existing individual-model metrics are retained in the joint summary solely as references for the equal-weight ensemble and paired contrasts; no duplicate standalone reports are added.

Removing punctuation reduces BA by 2.59, 23.12, 14.52 and 16.41 percentage points respectively. Removing stopwords reduces BA by 10.41, 13.45, 19.08 and 20.38 points. The ensemble loses significantly more than TF-IDF under both transformations (Holm-adjusted p < 0.001), despite higher accuracy on original texts. Stylometry loses significantly more than both individual alternatives under punctuation removal; RoBERTa loses significantly more than both individual alternatives under stopword removal (Holm-adjusted p < 0.001). See `results/robustness-comparison/paired_drop_comparisons.csv` for all comparisons.

## Limitations

This retrospective fixed-OOF analysis does not fully capture training variability or establish robustness on other datasets, natural paraphrases, or unseen model classes. Transformations may change meaning, syntax and tokenization simultaneously; effects are not proof of a unique causal mechanism. Markdown is rare in this dataset. No row-level predictions, raw texts or checkpoints are included in this commit. The original local notebooks require access to original competition data and, for RoBERTa, authorized model assets. Public sharing of competition code must also comply with Kaggle competition rules.
