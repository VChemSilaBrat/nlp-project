# Name That LLM: Authorship Attribution, Stylistic Fingerprints, and Robustness Across 18 Frontier Models

**Course Project Report — HSE DSBA (BPAD 232, 4th Year)**  
**Team:** Pavel Sardak, Anna Rodionova, Vladimir Blinov  
**Date:** December 11, 2026  
**Repository:** `VChemSilaBrat/nlp-project` (detailed supporting reports in `docs/`)

---

## 1. Problem Formulation and Dataset

Identifying which large language model (LLM) generated an unlabeled passage is a **closed-set multi-class authorship attribution** task, distinct from binary human-versus-AI detection or open-population authorship verification [1, 2]. Using the official Kaggle *Name That LLM* dataset [8], we study attribution across **18 frontier models from 6 labs**:

- **Anthropic (5):** `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`
- **OpenAI (5):** `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`
- **Google (4):** `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`
- **Zhipu / GLM (2):** `glm-5.3`, `glm-5.3-flash`
- **Moonshot (1):** `kimi-k3`
- **Alibaba (1):** `qwen3.8-max`

Our work addresses two core research questions from our project proposal:

1. **Attribution signals and granularity:** Which textual cues make attribution possible—surface formatting and typography, lexical choice, syntactic/rhetorical structure, or deeper contextual patterns—and do these cues differ between **lab-level (6-provider)** and **within-family (model-level)** distinctions?
2. **Robustness and recoverability:** How much attribution accuracy does each modeling family lose when surface formatting, punctuation, casing, or function words are altered, distinguishing **frozen-model robustness** from **matched-view recoverability** after retraining [3]?

### Corpus Audit and Evaluation Protocol

The labeled training set (`train.csv`) contains **2,699 passages** across **150 prompts** (149 complete 18-model prompt blocks plus one prompt missing `claude-fable-5`, giving 150 examples per class and 149 for `claude-fable-5`; zero exact duplicate texts). A label-free corpus audit revealed an important structural property: **every passage is a single-paragraph plain-prose excerpt** of 37–279 words (median 103 words, 1–14 sentences, median 5). Newlines (`\n`), headings (`#`), bold (`**`), bullet/numbered lists, blockquotes, links, and code blocks occur in **0 / 2,699 texts**; the only Markdown-like formatting is single-asterisk emphasis (`*...*`) in 15 texts (18 texts / **0.67%** modified by full Markdown stripping). Conversely, non-Markdown prose cues are pervasive: colons (`52.1%`), em-dashes `—` (`39.0%`, 1,835 occurrences—the #1 non-ASCII character, split into `35.8%` unspaced and `3.2%` spaced), semicolons (`38.7%`), hyphens (`35.4%`), straight (`30.9%`) vs. curly (`21.0%`) apostrophes, contractions (`50.1%`), and `-ly` adverbs (`74.3%`).

Because competition test passages come from unseen prompts without prompt IDs, all core comparisons enforce **strict prompt-grouped 5-fold cross-validation** (30 outer-test prompts, 96 inner-train prompts, and 24 inner-validation prompts per fold; zero prompt overlap; independent per-passage prediction with no external training data or test-batch/peer-centering heuristics). For the main comparisons, model fitting and fold-specific hyperparameter selection use training and inner-validation data only. Fixed-weight ensembles require no weight fitting. Follow-up model selection and OOF-based weight diagnostics are exploratory and do not provide independent validation. Our primary shared comparison uses the frozen unshuffled split `protocol/anna-groupkfold` (`protocol_id: 27814285d5038e03`); Anna's classical, linguistic, and TF-IDF ablation notebooks also use the frozen shuffled split `protocol/` (`80f87eb441971756`).

The primary metric is **pooled out-of-fold (OOF) Balanced Accuracy** (the official Kaggle metric; chance = `1/18 = 5.56%`), paired with **Macro-F1** to detect class-prediction imbalance. Uncertainty is quantified via **paired prompt-cluster bootstrap resamples** (1,000 resamples for individual OOF manifests; 10,000 for pairwise contrasts and synthesis tables, 95% percentile CIs), and pairwise significance uses two-sided paired prompt sign-flip permutation tests (**100,000 draws**) with **Holm–Bonferroni** multiplicity adjustment within the specified comparison families. The confidence intervals are marginal rather than simultaneous. Held-out Kaggle public leaderboard scores are reported separately as engineering checks.

---

## 2. Methods

We implemented and compared three distinct attribution paradigms plus their combinations under the shared OOF contract (`name_that_llm/protocol.py`, `evaluation.py`, `comparison.py`, `ensemble.py`):

1. **Sparse Lexical, Delexicalized, and Linguistic Models:**
   - *Word + Character TF-IDF (`T`):* Case-sensitive word (1–2) and character (2–5) TF-IDF (`min_df=2`, `sublinear_tf=True`) with L2-regularized Logistic Regression, tuning $C \in \{0.1, 1, 5, 10, 50\}$ on inner validation before outer-train refit (`classical_baselines.py`).
   - *Delexicalized TF-IDF (`D`):* Using `spaCy` (`en_core_web_sm 3.8.0`), content tokens are replaced by POS tags while lowercased function words (`PRON, DET, AUX, ADP, CCONJ, SCONJ, PART`) and punctuation are preserved; token 1–5-gram TF-IDF on this masked view is concatenated with lexical TF-IDF at weight 0.5 (`delexicalized.py`).
   - *Exploratory Linguistic & Advanced Studies:* Matched-prompt Friedman analyses of `spaCy` dependency/coordination/rhetorical patterns and `all-MiniLM-L6-v2` sentence cohesion (`name_that_llm/linguistic/`), plus extended 149-feature CatBoost, Shrinkage LDA, and cross-entropy vs. triplet metric-learning heads (`name_that_llm/advanced/`).

2. **Interpretable Grouped Stylometry (`S`) and Feature Fusion:**
   - Starting from a 62-feature baseline (`classical_features.py`; 59 after removing 3 constant zeros discovered by EDA), we engineered a NaN-safe, strictly per-text **188-feature extractor** (`stylometry.py`) partitioned *a priori* into five interpretable groups: **Length** (8), **Punctuation & Typography** (29, explicitly separating spaced vs. unspaced em-dashes, curly vs. straight apostrophes/quotes, clause punctuation `, and` / `, but` / `, which`, and casing), **Lexical Richness** (14, including length-invariant Guiraud's $R$, hapax/dis-legomena, and `-ly/-ing/-tion/-ed` suffixes), **Syntactic & Voice** (12, sentence-length burstiness, punctuation per sentence, contractions, 1st/2nd/3rd-person pronouns), and **Function & Discourse Words** (125 closed-class English words and discourse markers plus aggregate ratios).
   - We trained CatBoost (`iterations=500`, `depth=5`, `lr=0.05`) and linear `StandardScaler + LogisticRegression`, ran 10 feature-group ablations (only-group and leave-one-group-out), and compared **early fusion** (concatenating L2-normalized scaled stylometry with TF-IDF inside Logistic Regression) against **late fusion** (inner-val-weighted probability blending of TF-IDF and CatBoost).

3. **Fine-Tuned Pretrained Encoder and Post-Hoc Calibration (`R`):**
   - Fold-0 inner-validation screening (`results/candidate-ledger.json`) compared `DeBERTa-v3-base` (28.28%), frozen `CISR Style-Embedding` [4] (29.47%; 29.93% with training-prompt topic projection), frozen `Qwen3-Embedding-0.6B` (18.99%), `RoBERTa-large` (33.10%), `RoBERTa-base` with an additive 31-feature style branch (33.85%), and `FacebookAI/roberta-base` (32.90% uniform LR; 34.56% discriminative LR). Because `RoBERTa-base` outperformed `DeBERTa-v3-base` by >4.5 pp on inner validation, we promoted `RoBERTa-base` (max length 512, fp32 weights, bf16 compute, corrected gradient-accumulation loss).
   - Each outer fold selects its best epoch on 24 inner-validation prompts and refits from pretrained weights on all 120 outer-training prompts for two recipes: uniform LR (`2e-5`) and discriminative layerwise LR (`1e-5` top encoder, `1e-4` head, `0.9` decay), combined in a fixed 50/50 soft-voting ensemble (`encoder_selection.py`) [7].
   - *Inner-validation calibration transfer (`calibration.py`):* On each fold's 24 inner-validation prompts, scalar temperature $T$ and zero-mean class biases $b$ are fitted by minimizing NLL $+ 0.01 \cdot \text{mean}(b^2)$ (`softmax(log(p)/T + b)`) and transferred to the full-training refit, improving log-loss (`1.8825 -> 1.7791`), Brier score (`0.7862 -> 0.7504`), and BA (`+2.11 pp`) with zero outer-label access.

4. **Controlled Formatting & Perturbation Protocol (E4):**
   - Eight deterministic transformations (`transforms.py`)—`No Markdown`, `Lowercase`, `Normalized apostrophes`, `No em dash`, `No punctuation`, `No stopwords`, `Combined normalization` (Markdown + punctuation + lowercase), plus a softer `Normalize typography` mapping `’‘ʼ“”—–…` to ASCII while keeping standard punctuation (`56.7%` text coverage, zero length loss)—were applied strictly after `protocol.split()`. All four core model families were evaluated in **Frozen** mode (trained on raw texts, tested on transformed texts), and CPU models were additionally evaluated in **Retrained (matched-view)** mode (`robustness.py`, `compare_frozen_robustness.py`).

---

## 3. Results

### 3.1 Main Attribution Performance and Cross-Branch Synergy

Table 1 summarizes the unified comparison on `protocol/anna-groupkfold` (2,699 texts, 18 classes; chance = 5.56%).

| Model / Ensemble | Family | Pooled BA | 95% Prompt CI | Macro-F1 |
|---|---|---:|---|---:|
| Length-only CatBoost (2 features) | Control | 7.22% | [6.19%, 8.26%] | 6.63% |
| Baseline Stylometry CatBoost (62 feat.) | Stylometry | 30.30% | [28.68%, 31.93%] | 29.33% |
| Extended Stylometry LogReg (188 feat.) | Stylometry | 32.38% | [30.74%, 34.01%] | 31.40% |
| Word + Char TF-IDF (`T`, tuned $C$) | Sparse | 32.93% | [31.26%, 34.53%] | 32.36% |
| RoBERTa-base uniform refit | Encoder | 33.15% | [31.59%, 34.78%] | 31.98% |
| **Extended Stylometry CatBoost (`S`, 188 feat.)** | **Stylometry** | **33.67%** | **[31.93%, 35.30%]** | **32.71%** |
| RoBERTa-base 50/50 recipe ensemble | Encoder | 34.75% | [33.19%, 36.38%] | 33.36% |
| Delexicalized + Lexical TF-IDF (`D`) | Sparse + POS | 35.00% | [33.30%, 36.71%] | 34.26% |
| Early fusion (`TF-IDF + L2-scaled S`, LogReg) | Classical Fusion | 35.63% | [33.89%, 37.60%] | 34.68% |
| **Calibrated RoBERTa Ensemble (`R`)** | **Encoder** | **36.86%** | **[35.12%, 38.53%]** | **35.47%** |
| **Late fusion (`T + S`, inner-val weights)** | **Classical Fusion** | **37.41%** | **[35.53%, 39.24%]** | **36.23%** |
| Equal-weight `T + S` (50/50) | Synthesis | 38.08% | [36.15%, 39.97%] | 36.92% |
| Equal-weight `T + R` (50/50) | Synthesis | 40.27% | [38.56%, 41.98%] | 38.70% |
| Fixed 50/50 Blend (`R` + late `T+S`) | Team Blend | 40.12% | [38.23%, 41.96%] | 38.65% |
| **Equal-weight `T + S + R` (1/3 each)** | **Team Synthesis** | **41.78%** | **[39.93%, 43.67%]** | **40.24%** |
| **Equal-weight `D + S + R` (1/3 each)** | **Team Synthesis** | **41.89%** | **[40.00%, 43.78%]** | **40.31%** |

*Additional held-out checks:* On the Kaggle public leaderboard, `calibrated-encoder` achieved **0.352** (10-checkpoint offline GPU notebook), Anna's classical `Baseline 1.0` achieved **0.366**, and Anna's delexicalized classical ensemble achieved **0.372**. On the separate shuffled split (`protocol/`), Anna's exploratory `Shrinkage LDA` reached 31.60%, `Extended stylometry (149 feat.)` 31.45–31.86%, and CE vs. triplet neural heads 27.08% (no triplet gain), while our 188-feature `S` reached 32.52%.

![Unified Model Comparison on protocol/anna-groupkfold](stylometry-results/stage2_model_comparison.png)

Three main findings emerge from Table 1:
- **Baseline accuracy ladder (from chance to simple classical models):** Random guessing yields **5.56%** (`1/18`) and text length alone achieves a BA close to chance (**7.22%**; `7.30%` on `protocol/`). By contrast, even simple linear models reach ~5×–6× chance: on `protocol/` (`docs/classical-baselines.md`), word-only TF-IDF LogReg scores **27.30%**, character-only TF-IDF jumps to **30.04%** (+2.74 pp over words, consistent with useful character-level cues), untuned word+char TF-IDF reaches **31.37%** (`32.41%` tuned; **32.93%** on `protocol/anna-groupkfold`), and 62-feature baseline stylometry scores **30.30%** (`35.82%` when blended with TF-IDF; **0.366** Kaggle LB). Our structured 188-feature stylometry (`S`, **33.67%**) significantly beats the 62-feature baseline (**+3.37 pp**, 95% CI `[+1.73, +4.96]`) and has higher point estimates than both standalone `T` (32.93%) and uniform `RoBERTa-base` (33.15%).
- **Classical late fusion rivals 10 calibrated RoBERTa checkpoints on CPU:** Late fusion `T + S` (**37.41%**, +4.48 pp over `T`; +1.59 pp `[+0.22, +2.93]` over baseline `ensemble_anna`) has a higher BA than early linear fusion (35.63%). The difference between `R` and late fusion is not statistically significant (R minus late fusion: `−0.55 pp`, 95% CI `[-2.56, +1.52]`). This does not establish equivalence.
- **Strong three-way complementarity:** Adding *any* branch to the equal-weight ensemble of the other two significantly improves BA (`docs/research-synthesis.md`): `T` adds **+2.41 pp** (`p_holm = 0.00009`), `S` adds **+1.52 pp** (`[+0.26, +2.74]`, `p_holm = 0.020`), and `R` adds **+3.70 pp** (`p_holm = 0.00009`), lifting the zero-tuning equal-weight triple `T + S + R` to **41.78% BA / 40.24% Macro-F1**. The OOF-based weight diagnostic reaches **42.34%**, but it does not provide an independent performance estimate because the models generating the other folds’ OOF predictions were trained on data from the target fold. Delexicalization boosts standalone `T` by **+2.07 pp** (`32.93% -> 35.00%`, `p_holm = 0.0003`), but replacing `T` with `D` in the full equal-weight ensemble yields only `+0.11 pp` (95% CI `[-0.30, +0.52]`, `p_holm = 1.0`). The additional benefit is not statistically established. Partial overlap with stylometric and contextual signals is a possible explanation, not a demonstrated mechanism. Pairwise prediction agreement among `T`, `S`, and `R` is only **29.8–33.8%** (correctness correlation `0.22–0.29`), with 253–316 uniquely correct passages per branch and an **oracle ceiling of 61.98% BA**.

### 3.2 Which Signals Drive Attribution: Lab-Level vs. Within-Family Distinctions

Feature-group ablations and 5-fold outer-test TreeSHAP + group permutation importance on `S` show that **every feature group has a positive estimated contribution in the leave-one-group-out analysis**, led by **Punctuation & Typography** (`40.0%` TreeSHAP, `25.30%` standalone BA, `−6.86 pp` leave-one-group-out drop, `+18.05 pp` group permutation drop) and **Function & Discourse Words** (`29.7%` TreeSHAP, `18.74%` standalone, `−2.93 pp` drop), followed by **Lexical Richness** (`14.6%`, `−1.70 pp`), **Syntactic & Voice** (`12.9%`, `−0.48 pp`), and **Length** (`2.7%`, `−0.78 pp`). The top individual TreeSHAP drivers are `punct_em_dash` (`+3.12 pp` single-feature permutation drop), `punct_straight_apos` (`+1.79 pp`), `punct_colon` (`+1.80 pp`), `em_dash_unspaced_rate`, `curly_apos_share`, `suffix_ly_ratio`, `punct_semicolon`, and `punct_per_sentence`.

![Top 15 TreeSHAP features and 18-model stylometric fingerprint profiles](stylometry-results/stage3_feature_importance_and_profiles.png)

Crucially, training separate 5-fold `S` classifiers for **6-provider lab attribution** versus **within-family attribution** inside each multi-model lab reveals a sharp **signal shift** (Table 2, Figure 3):

| Classification Task (5-fold `S` CatBoost) | BA | Chance | `punct_typo` SHAP | `func_disc` SHAP | `lex + synt` SHAP |
|---|---:|---:|---:|---:|---:|
| **Lab-level (6 providers)** | **47.85%** | 16.7% | **47.8%** | 28.1% | 22.3% |
| Within Anthropic (5 Claude models) | 46.58% | 20.0% | 25.9% | **34.6%** | **35.0%** |
| Within OpenAI (5 GPT models) | 40.80% | 20.0% | 17.0% | **40.7%** | **37.7%** |
| Within Google (4 Gemini models) | 44.83% | 25.0% | 12.6% | **45.3%** | **35.9%** |
| Within GLM (2 GLM models) | 52.00% | 50.0% | 12.7% | **49.2%** | **33.4%** |

![Lab-level vs. Within-family TreeSHAP share by feature group](stylometry-results/stage3_lab_vs_within_family.png)

- **Typography accounts for 47.8% of lab-level TreeSHAP importance:** Google avoids em-dashes (`0.00/text`, z-score `−0.68`) and colons (`−0.62`) while having the highest `-ly` adverb rates (`+0.51` to `+0.64`) and adjective rates (`+6.52 pp` across all 149/149 prompts in `spaCy`); Anthropic and GLM exclusively use straight apostrophes (`’ = 0.00`, `curly_apos_share = −0.51`) with dense unspaced em-dashes (peaking in `glm-5.3` at `+1.00`, while Anthropic uniquely uses spaced ` — `); OpenAI strongly favors curly apostrophes (`+0.53` to `+0.79`), colons, semicolons, and Oxford commas (`, and`). For single-model labs, `kimi-k3` leads the entire corpus in colons (`+0.57`) and semicolons (`+0.67`) with the lowest `-ly` ratio (`−0.52`), whereas `qwen3.8-max` avoids em-dashes (`−0.63`) and leads all 18 models in 3-conjunct coordination groups (`28.3%` vs. `8.2%` in `gemini-3.1-pro-preview`, `docs/rhetorical-syntactic-fingerprints.md`).
- **Within-family separation shifts to function words, lexical richness, and syntax (69–83% SHAP combined):** The relative typography importance decreases by approximately 2 to 4 times within families, and the feature profiles suggest differences among sibling models (`results/error-analysis/lab_vs_within_family.json`, `model_profiles_zscore.csv`):
  - *Within Anthropic (46.58% BA):* led by `em_dash_spaced_rate`, `punct_colon`, `punct_semicolon`, `mean_word_length`, and `punct_per_word` (`claude-opus-5` elevates colons/semicolons `+0.35/+0.32` and `word_a +0.55`; `claude-sonnet-5` peaks in straight apostrophes `+0.95` and punctuation density `+0.34`; `claude-opus-4-6` relies on spaced em-dashes and avoids colons/semicolons `−0.33/−0.48`).
  - *Within Google (44.83% BA):* led by indefinite articles `word_a` and `word_an` (#1 and #2 SHAP drivers; `gemini-3.7/3.8-flash` show a sharp `word_an +0.88/+0.91` vs. `word_a −0.49/−0.56` split), plus `uppercase_ratio`, `mean_sentence_chars`, `dis_legomena_ratio`, and `punct_per_sentence` (separating `gemini-3.1-pro-preview` at `−0.63` from the flash siblings).
  - *Within OpenAI (40.80% BA):* led by `punct_per_sentence`, `commas_per_sentence`, `punct_semicolon`, `suffix_ly_ratio`, and `word_as` (`gpt-6-astra` breaks from the family with low punctuation per sentence `−0.36`; `gpt-5.5` peaks in semicolons `+0.58` and punctuation per sentence `+0.37`; the `gpt-5.6-luna/sol/terra` siblings remain tightly clustered).
  - *Within GLM (52.00% BA vs. 50.0% chance):* the stylometric classifier achieves BA close to chance for `glm-5.3` and `glm-5.3-flash`, with only weak `third_person_ratio` and `discourse_marker_ratio` differences.

**Additional linguistic fingerprints.** Matched-prompt tests found differences across model labels in 15 of 28 surface and rhetorical tests and 62 of 74 syntax-stage tests after Holm correction. Adjectival modifiers and adjective rates showed substantial differences (Kendall's W = 0.503 and 0.450). A POS-only classifier achieved 20.93% BA under exploratory prompt-grouped CV without original word identities. On the separate frozen protocol, the final 30 words outperformed the middle 30 words by 2.74 pp (95% CI [0.85, 4.59]). Sentence-level semantic cohesion differed across labels in all five available matched-prompt tests after Holm correction. Stylistic distinctiveness was positively associated with POS-only recall across 18 model labels (Spearman's rho = 0.796, unadjusted p = 0.000077), while within-model dispersion showed no significant association. These exploratory analyses support the predictive relevance of grammatical and structural signals, but the overlapping feature tests, parser-based proxies and semantic similarity measures do not establish independent causal mechanisms. See `docs/rhetorical-syntactic-fingerprints.md` and `docs/linguistic-experiments.md`.

### 3.3 Error Analysis: Provider Clustering and Cross-Family Confusions

Mapping 18-class predictions to 6 providers yields induced 6-provider BA of **55.11%** (`S`), **54.85%** (`T`), **59.75%** (`R`), and **63.17%** (`50/50 Blend`). Across every approach, **49.8% to 59.1% of all errors stay within the true provider**—**2.89× to 3.44×** above the exact error-weighted random baseline `(k_p - 1)/17`:

- **Google (`k=4`, chance 17.6%):** provider recall reaches **89.0–97.2%**, and **81.4% (`S`) to 94.7% (`50/50 Blend`)** of all errors stay inside Gemini (**4.61×–5.37×** chance), predominantly bouncing among `gemini-3.6/3.7/3.8-flash` and `gemini-3.1-pro-preview`.
- **OpenAI (`k=5`, chance 23.5%):** **60.8–75.2%** within-provider errors (**2.58×–3.20×**), concentrated in the `gpt-5.6-sol / terra / luna` triad.
- **Anthropic (`k=5`, chance 23.5%):** **49.2–62.4%** within-provider errors (**2.09×–2.65×**).
- **Cross-provider errors mirror shared typography:** The two dominant cross-lab confusions across *all* models are **`GLM ↔ Anthropic`** (shared straight `'` + dense unspaced `—`) and **`Kimi/Qwen ↔ OpenAI`** (shared curly `’` + colons/semicolons). Recognizable flagships (`gemini-3.1-pro-preview`, `claude-opus-5`, `gpt-6-astra`) reach 55–77% recall, whereas `claude-fable-5`, `glm-5.3*`, and `gpt-5.6-sol` remain at 13–21%. Per-class specialization is consistent with ensemble gains: `S` beats `R` by **+14.0 pp** on `gpt-5.5` and **+8.0 pp** on `claude-sonnet-5`, while `R` beats `S` by **+12–17 pp** on `gpt-6-astra`, `claude-opus-*`, and `gemini-3.1-pro-preview`.

![Provider-blocked 18x18 confusion matrices for Style Vova and Calibrated RoBERTa](stylometry-results/stage3_confusion_matrices.png)

### 3.4 Robustness to Surface Perturbations (E4: Frozen vs. Retrained)

Table 3 summarizes E4 pooled BA changes (`ΔBA` in pp vs. raw texts, `protocol/anna-groupkfold`; `*` denotes `p_holm < 0.05` across 100k prompt-level permutations).

| Perturbation (Coverage) | `R` Frozen (36.86%) | `S` Frozen (33.67%) | `S` Retrained | `T` Frozen (32.93%) | `T` Retrained | `50/50 Blend` Frozen (40.12%) |
|---|---:|---:|---:|---:|---:|---:|
| `No Markdown` (0.7%) | −0.04 | 0.00 | −1.00 | 0.00 | −0.33 | 0.00 |
| `Lowercase` (100%) | +0.44 | −0.11 | +0.07 | **−1.59*** | −0.30 | +0.74 |
| `Normalized apostrophes` (21.0%) | **−1.15*** | **−2.74*** | −1.37 | **−0.56*** | −0.56 | −0.70 |
| `No em dash` (39.0%) | **−3.86*** | **−6.75*** | **−3.74*** | **−0.59*** | −0.59 | **−4.41*** |
| **`Normalize typography` (56.7%)** | **−2.67*** | **−7.89*** | **−3.56*** | **−1.30*** | **−0.74*** | **−2.33*** |
| **`No stopwords` (100%)** | **−19.30*** | **−13.45*** | **−5.74*** | **−10.41*** | **−5.97*** | **−20.01*** |
| **`No punctuation` (100%)** | **−14.78*** | **−23.12*** | **−10.23*** | **−2.59*** | **−1.63*** | **−15.00*** |
| `Combined normalization` (100%) | **−15.75*** | **−23.41*** | **−12.01*** | **−4.34*** | **−2.89*** | **−16.86*** |

![E4 Frozen-model robustness and Matched-view recoverability across all four model families](stylometry-results/stage4_robustness_comparison.png)

Four robustness patterns emerge. Classical-model experiments on the alternative shuffled `protocol/` split show similar qualitative patterns (`docs/tfidf-ablation.md`, `docs/stylometry-and-analysis.md`).

1. **Divergent vulnerability profiles across architectures.** A separate frozen-inference run (`docs/frozen-robustness-comparison.md`) uses the same protocol and transformations, but its RoBERTa baseline is 36.71% rather than 36.86% in Table 3. In that run, 24 of 48 paired contrasts in BA drops are significant after Holm correction, including 22 with `p_holm < 0.001`. The main differences under punctuation and stopword removal are significant:
   - *Typography and punctuation* hit **Stylometry** hardest (`Normalize typography` −7.89 pp; `No punctuation` −23.12 pp, partly because removing `.!?` collapses sentence segmentation), hit **RoBERTa** substantially (`No em dash` −3.86 pp > `Normalize typography` −2.67 pp possibly because mapping `— -> -` preserves dash syntax; `No punctuation` −14.78 pp), and barely affect **TF-IDF** (−1.30 and −2.59 pp).
   - *Lowercasing* significantly hurts only frozen **TF-IDF** (−1.59 pp), while the changes for **Stylometry** (−0.11 pp) and **RoBERTa** (+0.44 pp) are not statistically significant.
   - *Stopword removal* (deleting 41.5% of words) devastates **RoBERTa** most severely (**−19.30 pp**, Macro-F1 plunging to **11.09%**, with `gemini-3.1-pro-preview` dropping −74.7 pp and `gpt-6-astra` −72.7 pp) possibly through disruption of contextual grammar, while Stylometry (−13.45 pp) and TF-IDF (−10.41 pp) degrade more gradually.
2. **TF-IDF retains the highest BA under combined normalization:** Under `Combined normalization` (no Markdown, no punctuation, lowercase), frozen `T` retains **28.60% BA** (and retrained `T` **30.04%**, 91% of baseline), outperforming frozen `R` (21.11%) and `S` (10.26%).
3. **Frozen collapse overstates signal erasure:** Retraining `S` on punctuation-free text recovers **+12.89 pp** (`10.56% -> 23.45%`, >4× chance), showing that substantial predictive information remains after punctuation removal. The experiment does not isolate its exact source.
4. **Typography normalization reduces team ensemble performance:** Under `Normalize typography`, the frozen 50/50 blend loses only **−2.33 pp** (retaining approximately **37.8% BA**, still above every single model on raw text), while `No Markdown` has no statistically significant effect in this corpus, where Markdown is rare. Illustrating the lab-vs-sibling split on passage `010b4f492abc` (`claude-opus-4-6`), stripping punctuation flips `S` *across labs* to `gemini-3.6-flash`, whereas stripping stopwords (keeping `—`) keeps the error *within Anthropic* (`claude-sonnet-5`).

**Ensemble performance and robustness.** In the separate frozen-inference run, the equal-weight ensemble achieved 41.75% BA on original texts but only 25.33% after punctuation removal, compared with 30.34% for standalone TF-IDF. The ensemble lost significantly more BA than TF-IDF under punctuation removal (+13.82 pp) and stopword removal (+9.96 pp), with Holm-adjusted p = 0.00048 in both comparisons. Complementary representations therefore improve clean-text attribution but do not necessarily improve robustness to text transformations.

---

## 4. Limitations, Scope Decisions, and AI-Assistance Statement

- **Scope adaptations from the initial proposal:** `RoBERTa-base` outperformed `DeBERTa-v3-base` on inner validation (34.56% vs. 28.28%) and was chosen as our supervised encoder. Stretch-goal LLM classifiers and non-candidate paraphrasing (E5) [5, 6] were deferred given GPU/time constraints in favor of comprehensive multi-architecture E4 robustness, delexicalized TF-IDF, and linguistic/error analyses; external data and test-batch heuristics were deliberately excluded.
- **Methodological caveats:** Follow-up experiments reuse the same 150-prompt dataset and are reported transparently as exploratory CV rather than untouched confirmatory validation. Provider groupings are coarse analytical labels and do not assume shared proprietary architectures. Bootstrap intervals reflect prompt-sampling variability of fixed OOF predictions rather than training-seed variance. The paired sign-flip tests assume exchangeability of prompt-level contrasts under the null and do not fully account for dependence from overlapping cross-validation training sets. In E4, `No punctuation` simultaneously removes punctuation tokens and collapses sentence segmentation in stylometry; `Normalize typography` provides a more targeted test of sensitivity to typography.
- **AI-assistance statement:** Coding assistants were used for boilerplate CLI scaffolding, unit-test authoring, plotting code, literature organization, and drafting/editing documentation. All experimental designs, leakage controls, statistical tests, and reported metrics were verified directly against executed code, saved OOF artifacts, and automated tests (`36/36` core + stylometry/E4 unit tests and `44/44` encoder/calibration tests passing).

---

## 5. Team Contributions

| Team Member | Primary Ownership & Code Artifacts | Key Deliverables & Verified Outcomes |
|---|---|---|
| **Pavel Sardak** | Shared split & evaluation contract (`protocol.py`, `evaluation.py`, `comparison.py`, `ensemble.py`); literature review & plan revision (`docs/literature-review.md`, `docs/project-plan-proposal.md`); encoder training, epoch selection, style-branch probe & calibration (`encoder.py`, `encoder_selection.py`, `style_model.py`, `calibration.py`); offline Kaggle GPU packaging (`kaggle_submission/`). | Frozen team protocols; 5-fold uniform + discriminative `RoBERTa-base` refits; inner-val temperature/class-bias calibration (`36.86%` CV, `+2.11 pp`); verified offline Kaggle GPU submission (`0.352` public LB); frozen E4 `calibrated-encoder` L40 OOF run (`d42ac7b`). |
| **Anna Rodionova** | Classical sparse & 62-feature stylometry baselines (`classical_baselines.py`, `classical_features.py`); TF-IDF ablation study (`tfidf_ablation.py`); rhetorical, syntactic, positional, diversity & semantic studies (`name_that_llm/linguistic/`); delexicalized POS-TF-IDF (`delexicalized.py`); extended stylometry, LDA & metric learning (`name_that_llm/advanced/`); cross-representation synthesis & paired drop tests (`research_synthesis.py`, `compare_frozen_robustness.py`). | Reproducible TF-IDF + baseline CatBoost (`35.97%` CV / `0.366` Kaggle LB); controlled TF-IDF ablations; `spaCy`/MiniLM linguistic fingerprints; delexicalized integration (`35.00%` lexical; `0.372` Kaggle LB); equal-weight synthesis showing statistically significant gains when adding each branch (`41.78–41.89%` CV) and 48 Holm-adjusted E4 drop contrasts (24 significant at 5%). |
| **Vladimir Blinov** | Label-free corpus EDA (`results/eda-summary.json`); 188-feature grouped stylometry (`stylometry.py`); protocol alignment, group ablations & early/late fusion (`stylometry_experiments.py`); 5-fold TreeSHAP, permutation importance, lab-vs-within-family & provider error/complementarity analysis (`error_analysis.py`); unified E4 transformation & robustness suite across both protocols + encoder E4 integration (`transforms.py`, `robustness.py`, `export_transformed.py`); unit tests (`test_stylometry.py`, `test_error_analysis.py`, `test_transforms.py`, `test_robustness.py`). | Corpus structure finding (0 newlines, 0.67% Markdown); `style_vova_catboost` (`33.67%` CV, `+3.37 pp` over baseline) & `late_fusion` (`37.41%` CPU); 3-branch blends (`40.12%` fixed 50/50; `42.34%` nested diagnostic); quantitative evidence of a lab-level (typography) vs. within-family (function/lexical) signal shift & 2.9–5.4× within-provider error enrichment; full E4 evaluation including frozen RoBERTa; 8 figures & final report assembly (`docs/stylometry-and-analysis.md`, `docs/report.md`). |

---

## 6. References

1. Uchendu, A., Ma, Z., Le, T., Zhang, R., & Lee, D. (2021). *TURINGBENCH: A Benchmark Environment for Turing Test in the Age of Neural Text Generation*. Findings of EMNLP 2021.
2. Bevendorff, J., Wiegmann, M., Richter, E., Potthast, M., & Stein, B. (2025). *The Two Paradigms of LLM Detection: Authorship Attribution vs. Authorship Verification*. Findings of ACL 2025.
3. Modarres, M. R., Tourajmehr, A., Tavasoli, A., Yaghoobzadeh, Y., & Pilehvar, M. T. (2026). *Every Model Leaves a Trace: Multi-Resolution LLM Fingerprinting*. arXiv:2610.28434.
4. Wegmann, A., Schraagen, M., & Nguyen, D. (2022). *Same Author or Just Same Topic? Towards Content-Independent Style Representations*. RepL4NLP 2022 (`AnnaWegmann/Style-Embedding`).
5. Krishna, K., Song, Y., Karpinska, M., Wieting, J., & Iyyer, M. (2023). *Paraphrasing evades detectors of AI-generated text, but retrieval is an effective defense*. arXiv:2303.13408.
6. Yuan, H., Chen, S., Niu, X., Guo, H., Xu, D., & Zhang, H. (2026). *Forging LLM Authorship Fingerprints with Targeted Rewriting*. arXiv:2609.38831.
7. Gu, R., & Meng, X. (2024). *AISPACE at SemEval-2024 Task 8: A Class-balanced Soft-voting System for Detecting Multi-generator Machine-generated Text*. SemEval 2024.
8. Kaggle Competition *Name That LLM* (2026): official overview, data description, and code requirements (`https://www.kaggle.com/competitions/name-that-llm`).
