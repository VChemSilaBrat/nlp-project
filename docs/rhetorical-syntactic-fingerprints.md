# Rhetorical and syntactic fingerprints

## Research question

Can rhetorical patterns and grammatical structure help identify the source LLM independently of the original lexical content? This exploratory study uses the Name That LLM training set: 2,699 texts, 18 model labels, 150 prompts, and 149 complete prompt blocks. One prompt lacks a response from one model.

## Reproduction

Run from the repository root, using the original competition training CSV (not committed):

```bash
python -m pip install -r requirements-linguistic.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m name_that_llm.linguistic.rhetoric --train data/train.csv --out outputs/rhetorical_eda
python -m name_that_llm.linguistic.syntax --train data/train.csv --out outputs/syntactic_fingerprints
python -m name_that_llm.linguistic.followup outputs/syntactic_fingerprints outputs/fingerprint_followup
```

The recorded syntax run used spaCy 3.8.16 and en_core_web_sm 3.8.0. These command-line modules preserve the experiment definitions from the original Kaggle notebooks. The input fingerprint is checked. Aggregate tables and plots are tracked here; recorded syntactic OOF artifacts are in `results/syntax/`. Keep newly generated per-text features, text excerpts, audit candidates and OOF predictions in ignored output directories and follow competition rules for access and redistribution. See [additional linguistic experiments](linguistic-experiments.md) for positional, diversity and semantic analyses.

## Methods

- Surface analysis: explicit regular expressions for contrast, hedging, concession, cleft candidates, discourse markers and comma-delimited three-part candidates, plus approximate sentence segmentation and structural measures. Occurrence rates are normalized per 100 regex words.
- Syntactic analysis: spaCy POS/dependency rates per 100 non-space, non-punctuation tokens, tree depths/distances, coordination groups, sentence templates and rhythm. Coordination groups are obtained by recursively following `conj` dependents; group size counts conjuncts, not rhetorical units. The syntactic notebook combines 81 numeric features (including surface features).
- Matched-prompt comparisons: Friedman omnibus tests on complete blocks, with Kendall's W and Holm-adjusted p-values within each notebook's test family. The rhetoric analysis reports 28 tests including constant features; the syntax analysis reports 74 finite tests after excluding globally constant features. These analyses overlap and do not provide independent confirmation.
- Preliminary prediction: five `GroupKFold` splits by prompt (not the frozen team protocol). Standardization and TF-IDF vocabulary/IDF are fit on each training fold only. Logistic regression uses C=1 for numeric and tag features and C=5 for lexical features. Tag TF-IDF uses token n-grams of orders 1–5; lexical TF-IDF uses word 1–2 and character 2–5 grams. Numeric CatBoost uses 500 iterations, depth 5 and learning rate 0.05. Fixed ensemble weights are 0.8 lexical, 0.1 joint POS/dependency, 0.1 numeric CatBoost. Metrics are pooled out-of-fold balanced accuracy and macro-F1.

## Results

### Matched-prompt feature differences

15 of 28 surface tests and 62 of 74 syntax-stage tests have Holm-adjusted p < 0.05. Selected Kendall's W values: adjectival modifier dependency (amod) 0.5031; adjective POS rate 0.4499; conjunction dependency (conj) 0.2986; regex three-part candidate 0.2524; coordination rate 0.2089; hedging 0.1089; mean sentence length 0.1085; not-but candidate 0.0418. Omnibus significance does not establish a difference for each individual pair of models.

![Rhetorical feature heatmap](rhetorical-syntactic-results/rhetorical/fingerprints.png)

### Coordination and descriptive style

Across 11,548 parser-detected coordination groups, exactly three conjuncts account for 28.28% in Qwen 3.8 Max and 8.24% in Gemini 3.1 Pro Preview. Two-conjunct groups are the most common in every model. The share denominator is all detected groups for a model, not all texts; size category 5 means five or more. No formal multiline list runs were detected by the surface heuristic. These measurements do not establish rhetorical tricolon preference. The 331 sampled parser candidates have unfilled manual audit labels, so detector precision and recall are unknown.

![Coordination distribution](rhetorical-syntactic-results/syntactic/coordination_distribution.png)

All four Gemini labels have the highest mean adjective rates in this dataset. Post-hoc paired comparisons across 149 complete prompts give a mean adjective-rate difference of 6.52 percentage points between Gemini and the other 14 labels (95% prompt bootstrap CI 6.15–6.89); Gemini's within-prompt group mean is higher on all 149 prompts. The comparison weights models equally within each group. This is exploratory, selected after observing the data, and does not generalize automatically to other Gemini releases.

### Predictive value (exploratory GroupKFold)

| Configuration | Balanced accuracy | Macro-F1 |
|---|---:|---:|
| Length only | 0.0581 | 0.0250 |
| Rhetoric | 0.1048 | 0.0848 |
| Structure | 0.1163 | 0.0901 |
| Rhythm | 0.1193 | 0.0996 |
| POS only | 0.2093 | 0.1950 |
| Dependency only | 0.1937 | 0.1786 |
| Joint POS/dependency | 0.1993 | 0.1804 |
| Numeric syntax | 0.2141 | 0.2050 |
| All numeric, LR | 0.2275 | 0.2199 |
| All numeric, CatBoost | 0.2367 | 0.2277 |
| Lexical TF-IDF | 0.3289 | 0.3228 |
| Lexical + syntax ensemble | 0.3475 | 0.3399 |

![Classification comparison](rhetorical-syntactic-results/syntactic/classification.png)

The tag-only classifier exceeds the uniform random balanced-accuracy reference of 1/18 = 0.0556. Tag sequences omit original words and punctuation, but retain length and parser-derived information. The fixed ensemble improves on lexical TF-IDF by 1.85 percentage points (paired prompt bootstrap CI 0.85–2.85 pp; two-sided sign-flip p = 0.00043, 100,000 draws, seed 42). This supplemental contrast uses fixed class-balanced weights and saved OOF predictions, not repeated model fitting; it is a post-hoc comparison, not a held-out confirmation. Monte Carlo values can vary with seed and implementation. The result is not directly comparable to the frozen team-fold baseline or Kaggle leaderboard.

## Limitations

Regex hits and parser coordination groups are proxies, not validated rhetorical annotations. Rates and prompt matching reduce but do not eliminate length, genre or content effects. The dataset has only 18 labels and all experiments share the same training corpus. Prompt-level inference assumes prompt blocks are suitable resampling units and does not include uncertainty from refitting overlapping folds. No causal inference or claim of robust authorship attribution beyond this dataset is justified. Later experiments use the frozen team protocol separately.

## Saved evidence

See `rhetorical-syntactic-results/rhetorical/` for the surface-feature means, omnibus tests, formal-list summaries and heatmap; `rhetorical-syntactic-results/syntactic/` for feature means, omnibus tests, coordination counts/shares, model and fold metrics, plots, and the supplemental matched Gemini and ensemble contrasts.
