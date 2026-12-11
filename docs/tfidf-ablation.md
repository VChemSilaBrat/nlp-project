# TF-IDF ablation study

## Research question
Which textual cues support LLM authorship classification, and how robust is the classifier to their removal?

## Method
We use the frozen team protocol `80f87eb441971756` (2,699 texts, 150 prompts, 18 classes, five prompt-disjoint outer folds). Word (1–2) and character (2–5) TF-IDF features are combined with logistic regression. The original inner-validation C values (50, 5, 50, 1, 5) are held fixed. Frozen models train on original texts and test on transformed texts; retrained models train and test on transformed texts. The original pooled OOF balanced accuracy is 0.3241, matching the team baseline.

## Results

| Transformation | Frozen BA | Retrained BA | Frozen macro-F1 | Retrained macro-F1 |
|---|---:|---:|---:|---:|
| Original | 0.3241 | 0.3241 | 0.3167 | 0.3167 |
| No Markdown | 0.3241 | 0.3238 | 0.3167 | 0.3160 |
| No punctuation | 0.3004 | 0.3060 | 0.2863 | 0.2971 |
| No em dash | 0.3197 | 0.3189 | 0.3115 | 0.3110 |
| Normalized apostrophes | 0.3182 | 0.3167 | 0.3101 | 0.3090 |
| Lowercase | 0.3097 | 0.3160 | 0.3048 | 0.3084 |
| No stopwords | 0.2108 | 0.2708 | 0.1959 | 0.2650 |
| Combined normalization | 0.2886 | 0.3038 | 0.2728 | 0.2945 |

![Balanced accuracy comparison](tfidf-ablation-results/comparison.png)

## Statistical analysis
Paired prompt-level bootstrap (10,000 resamples) gives pointwise 95% confidence intervals. Two-sided paired prompt-level permutation tests (100,000 random permutations) use Holm adjustment across all 14 comparisons. Effects are in percentage points relative to the original baseline.

| Transformation | Mode | Delta BA (pp) | 95% CI | Holm p |
|---|---|---:|---|---:|
| No Markdown | Frozen | 0.00 | [0.00, 0.00] | 1.00000 |
| No Markdown | Retrained | -0.04 | [-0.33, 0.26] | 1.00000 |
| No punctuation | Frozen | -2.37 | [-3.26, -1.52] | 0.00014 |
| No punctuation | Retrained | -1.82 | [-2.63, -1.00] | 0.00040 |
| No em dash | Frozen | -0.44 | [-0.78, -0.11] | 0.06805 |
| No em dash | Retrained | -0.52 | [-0.96, -0.07] | 0.11744 |
| Normalized apostrophes | Frozen | -0.59 | [-1.00, -0.22] | 0.02191 |
| Normalized apostrophes | Retrained | -0.74 | [-1.19, -0.30] | 0.01280 |
| Lowercase | Frozen | -1.44 | [-2.41, -0.48] | 0.02304 |
| Lowercase | Retrained | -0.82 | [-1.74, 0.07] | 0.24348 |
| No stopwords | Frozen | -11.34 | [-12.94, -9.75] | 0.00014 |
| No stopwords | Retrained | -5.34 | [-6.78, -3.93] | 0.00014 |
| Combined normalization | Frozen | -3.56 | [-4.70, -2.44] | 0.00014 |
| Combined normalization | Retrained | -2.04 | [-3.11, -0.96] | 0.00432 |

![Paired intervals](tfidf-ablation-results/significance.png)

## Findings
- Stopword removal produces the largest observed degradation (−11.34 pp frozen; −5.34 pp retrained), consistent with informative function-word and related n-gram patterns.
- Punctuation removal and apostrophe normalization reduce performance significantly in both settings after Holm correction.
- Lowercasing is significant only in the frozen setting; retraining partly compensates for this shift.
- Em dash removal is not significant after Holm correction; this does not establish absence of an effect.
- Combined normalization (Markdown, punctuation and lowercase; not stopword removal) significantly reduces quality in both settings.
- Markdown removal affects only 18 texts, limiting interpretation.

## Limitations
The tests condition on fixed OOF predictions and do not capture training variability. The permutation test assumes exchangeability of paired predictions within prompt-level swaps under the null. The bootstrap intervals are not multiplicity-adjusted. Text interventions affect multiple correlated features, including character n-grams, so effects cannot be attributed uniquely to a single linguistic cue. Preliminary and team experiments reuse the same dataset; this is not independent confirmation. Markdown stripping is heuristic.

## Reproduction
Run `python -m name_that_llm.tfidf_ablation --data path/to/train.csv --output outputs/tfidf-ablation` from the repository root. The script verifies the dataset fingerprint and reproduces the model evaluation; statistical tables are supplied separately. The extracted CLI script was syntax-checked, not rerun end-to-end.

See the [results directory](tfidf-ablation-results/) for fold scores, significance, transformation coverage, and per-class recall.
