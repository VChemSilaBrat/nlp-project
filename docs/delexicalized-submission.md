# Classical delexicalized Kaggle submission

Anna Rodionova. This is the separate classical submission (participant-reported public score 0.372, previous 0.366), not the full team encoder ensemble. The original notebook recipe is preserved as a Python CLI. The conversion has not been rerun on Kaggle's hidden test set.

## Reproduction

Install `requirements-advanced.txt` in the project environment. On a machine with Internet access:

```bash
python -m pip install -r requirements-advanced.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
python -m name_that_llm.advanced.prepare_submission_models --output /path/to/nlp_weights
```

Keep the weights and competition data outside Git. Once the files are available locally, inference requires no network:

```bash
python -m name_that_llm.advanced.kaggle_delex_submission --train /path/to/train.csv --test /path/to/test.csv --weights /path/to/nlp_weights --output /path/to/submission.parquet
```

For Kaggle, attach the competition data and the directory (or locally extracted archive) containing the two pretrained models, and set output to `/kaggle/working/submission.parquet`. Train on all labelled rows and predict the supplied test file; the script does not use OOF predictions or labels from the test set. Exact original Kaggle package versions and the MiniLM revision were not recorded. The spaCy model version is checked.

## Recipe

- Word (1–2) and character (2–5) TF-IDF plus masked function-word/POS token (1–5) TF-IDF, scaled by 0.5; logistic regression C=5.
- Original and extended CatBoost branches (500 iterations, depth 5, learning rate 0.05, seed 42). Preserve historical 62/149 feature schemas; remove constant columns on the training data before fitting each model. The separate 59-feature classical baseline is unchanged.
- Blend 56% LR, 24% original CatBoost and 20% extended CatBoost, aligning class probabilities before combining.

The controlled OOF integration with team CatBoost and encoder is already implemented in `name_that_llm/delexicalized.py`; see `docs/delexicalized-tfidf.md`. The two experiments must not be conflated.
