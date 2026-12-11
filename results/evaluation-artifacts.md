# Saved evaluation artifacts

These files are selected historical out-of-fold (OOF) predictions, class probabilities, and aggregate summaries from the classical and linguistic experiments. They preserve the original experiment outputs; they are not model weights or inference inputs. No source text or prompt text is included. CSVs do contain training-example identifiers and reference labels (and some contain prompt identifiers).

## Experiment directories and protocols

| Directory | Evaluation protocol |
| --- | --- |
| `classical/` | Shared protocol `80f87eb441971756` |
| `advanced-classifiers/` | Shared protocol `80f87eb441971756` |
| `delexicalized/` | Shared protocol `80f87eb441971756` |
| `extended-stylometry/` | Shared protocol `80f87eb441971756` |
| `metric-learning/` | Shared protocol `80f87eb441971756` |
| `position/` | Shared protocol `80f87eb441971756` |
| `team-delex-integration/` | Alternative team protocol `27814285d5038e03` |
| `syntax/` | Preliminary prompt-grouped GroupKFold; not the frozen shared protocol |

The team integration folder contains refitted lexical and new delexicalized predictions, including the resulting blends, without duplicating the original teammates' OOF files. See the protocol metadata in the relevant directory. Compare metrics only within the same evaluation protocol.

## Reading the artifacts

Classical and team integration OOF CSVs contain `y_true`, `y_pred`, and `p__` columns for class probabilities. In wide OOF tables, `model` is the reference class and the configuration-named columns contain predicted classes; the position table instead has one row per example, fragment length and position. The probability arrays (`*_probabilities.npy`) are aligned to the adjacent `oof.csv` row order and `labels.json` class order. Load them using `numpy.load(path, allow_pickle=False)`. All saved probability arrays have shape (2699, 18). The summaries and paired bootstrap intervals are historical outputs, not fresh evaluations. Bootstrap intervals use fixed OOF predictions and do not capture training variability.

Methodology and reproduction instructions are documented in [classical baselines](../docs/classical-baselines.md), [delexicalized TF-IDF](../docs/delexicalized-tfidf.md), and the [rhetorical and syntactic study](../docs/rhetorical-syntactic-fingerprints.md). Generated working outputs should remain separate from these selected archived evaluation artifacts. The experiments reuse the same dataset and are exploratory.
