# Additional linguistic fingerprint experiments

These exploratory studies investigate where LLM-specific stylistic information occurs, how consistently models use grammatical patterns, and whether their sentence-level semantic organization differs. They use the competition training corpus (2,699 texts, 18 model labels, 150 prompts). See [rhetorical and syntactic fingerprints](rhetorical-syntactic-fingerprints.md) for the initial study and its reproduction instructions.

## Reproduction

Run from the repository root using the original `data/train.csv` obtained separately from the competition. Install `requirements-linguistic.txt` and the spaCy parser as described in the linked study. The input loader validates the training dataset fingerprint. The semantic experiment downloads `sentence-transformers/all-MiniLM-L6-v2` on first use; access to its weights is required. Do not commit generated output directories, text excerpts, model weights, or the training data.

```bash
python -m pip install -r requirements-linguistic.txt
python -m name_that_llm.linguistic.position --train data/train.csv --folds protocol/folds.csv --out outputs/position_study
python -m name_that_llm.linguistic.semantic --train data/train.csv --out outputs/semantic_study
# Generate syntax features and OOF predictions first, using the linked study.
python -m name_that_llm.linguistic.diversity outputs/syntactic_fingerprints outputs/style_diversity
```

The tracked CSVs and plots are aggregates from the completed experiments. The command-line implementations are derived from the research notebooks; exact numerical reproduction can depend on the package versions and the pretrained models. Positional classification uses the original frozen team protocol `80f87eb441971756`; the earlier syntax classifiers use exploratory prompt-grouped GroupKFold, not the frozen protocol. The descriptive analyses do not constitute held-out classification experiments.

## Positional fingerprints

For each text, extract either 12 or 30 whitespace-separated words from its beginning, middle, end, or a seeded random contiguous position (seed 42). Keep the fragment length fixed within each comparison. Train the same word/character TF-IDF and logistic regression (C=5) for each condition, fitting the TF-IDF only on training prompts. Evaluate on five frozen prompt-grouped folds. The following are pooled out-of-fold balanced accuracies:

| Fragment | 12 words | 30 words |
|---|---:|---:|
| Beginning | 12.33% | 18.00% |
| Middle | 10.30% | 15.82% |
| End | 11.41% | 18.56% |
| Random | 10.41% | 17.41% |

The 30-word ending exceeds the 30-word middle by 2.74 percentage points; its paired prompt-bootstrap 95% interval is [0.85, 4.59] percentage points (10,000 draws, seed 42). The intervals in the tracked table are unadjusted for multiple comparisons. Fragments can overlap in short texts, and the result depends on the selected classifier and corpus. It does not establish that position-aware classification necessarily improves full-text attribution.

## Stylistic diversity and recognizability

Use 149 complete prompt blocks and 37 POS/dependency and structural variables. Subtract the within-prompt mean of each feature across model labels and scale by the pooled residual standard deviation. Compute within-model root-mean-square distance to the model centroid and between-model centroid separation. Bootstrap complete prompts, holding the scaling fixed and recomputing centroids. A Friedman test uses leave-one-prompt-out distances. Model-level Spearman correlations use the per-class recall from the earlier syntax classifier experiments.

Dispersion differs among model labels (Friedman statistic 107.61, p = 3.39e-15, Kendall W = 0.0425). Dispersion does not show a significant association with POS-only recall (rho = -0.107, p = 0.674); centroid separation has a positive association (rho = 0.796, p = 0.000077). These correlations describe only 18 model labels, are exploratory, and are not adjusted for multiple comparisons. They do not establish causality. Prompt-centering is used only for the descriptive analysis, not for features requiring access to other held-out responses at inference time.

![Stylistic dispersion](linguistic-results/diversity/diversity.png)

![Dispersion and recall](linguistic-results/diversity/diversity_recall.png)

## Semantic cohesion and discourse progression

Segment each response into sentences using a spaCy English sentencizer. Encode sentences using `all-MiniLM-L6-v2` with normalized embeddings. Compute cosine similarities for adjacent sentences, all sentence pairs, first/last sentences, and maximum similarity of each of the second, third and fourth sentences to earlier sentences. Undefined statistics remain missing. Compare labels using Friedman tests over complete prompt blocks and Holm correction. Report descriptive means stratified by sentence count to help assess potential length effects.

Across model labels, average all-pairs cosine similarity ranges from 0.2907 (Claude Opus 5) to 0.3977 (Gemini 3.6 Flash). Five matched-prompt tests were available and all five had Holm-adjusted p < 0.05; the fourth-sentence statistic lacked enough complete prompt blocks for testing. All-pairs similarity had Kendall W = 0.1264 across 128 complete blocks. These metrics characterize semantic cohesion, not verified redundancy: closely related sentences may introduce new information. Differences in topic, sentence segmentation and sentence count can affect the measurements.

![Sentence similarity](linguistic-results/semantic/similarity.png)

## Saved evidence

- `linguistic-results/position/`: eight classification configurations and paired confidence intervals.
- `linguistic-results/diversity/`: model-level dispersion, confidence intervals, centroid separation, recall, correlations and figures.
- `linguistic-results/semantic/`: model-level similarity means, matched-prompt tests, sentence-count-stratified summaries and figure.

The commands generate per-text features and predictions locally. Recorded positional and syntactic OOF artifacts are present under `results/position/` and `results/syntax/`; keep new outputs local and follow the competition rules for access and redistribution. These studies motivate the separate delexicalized TF-IDF experiments; they are not claims of independent validation on a new corpus.
