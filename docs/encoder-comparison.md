# Encoder comparison with the classical notebook

Anna's `01_classical_baselines.ipynb` reports mean five-fold balanced accuracy of 0.3293103448275862 for combined word/character TF-IDF with logistic regression, C=50. It uses unshuffled GroupKFold and fits on all 120 outer-training prompts. Its 0.358568 TF-IDF/CatBoost ensemble score is pooled OOF balanced accuracy, a slightly different aggregation; C and ensemble weights were selected on the reported CV scores.

The original shared protocol remains in `protocol/`. For this comparison, [protocol/anna-groupkfold](../protocol/anna-groupkfold/) freezes the notebook's unshuffled outer folds and adds prompt-disjoint inner validation. Its identity is `27814285d5038e03`. Reproduce it with:

```bash
python -m name_that_llm.protocol --data ~/ai/nlp-project/data/train.csv \
  --output protocol/anna-groupkfold --no-shuffle
```

Reproduce the fixed C=50 baseline, including probabilities in the shared OOF format:

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 python -m name_that_llm.classical_baseline \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --output ~/ai/nlp-project/encoder/beat-baseline/anna-c50
```

## Epoch selection and refit

[encoder_selection.py](../name_that_llm/encoder_selection.py) first trains on 96 inner-training prompts and selects an epoch using 24 inner-validation prompts. The `select` stage never tokenizes or predicts the outer-test texts. It then starts again from the pinned pretrained model and fits all 120 outer-training prompts for the selected number of epochs. The linear schedule and warmup are recalculated for that refit duration. Refit performs no validation or checkpoint selection; it predicts the 30 outer-test prompts once at the end.

Completed measurements are in [encoder-results.md](encoder-results.md). The measured uniform-LR RoBERTa recipe is [roberta-base-20ep.json](../configs/roberta-base-20ep.json), with 20 maximum selection epochs and learning rate 2e-5. Every fold independently selects its epoch; the held-out fold never participates in that decision.

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false \
  python -m name_that_llm.encoder_selection select \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --config configs/roberta-base-20ep.json \
  --output ~/ai/nlp-project/encoder/roberta-reproduction --folds 0
```

Use `refit` to refit a completed selection, or `run` to select and refit sequentially for the requested `--folds 0 1 2 3 4`. A completed compatible selection is reused; a started refit is never overwritten. Use `collect` with the same arguments after all folds complete. It writes complete OOF metrics; the command prints both pooled BA and mean fold BA for comparison with the notebook.

Each fold records inner partition IDs, the full validation history, selected epoch, refit configuration, outer-training/test IDs, source and data identities, final model/tokenizer, probabilities and metrics. The new workflow identifies runs by source hashes, recipe, environment and data; Git revision remains provenance, so a documentation-only commit does not invalidate the run. Inference uses the existing local-checkpoint command described in [encoder.md](encoder.md).

## Component recipes and encoder ensemble

The [discriminative recipe](../configs/roberta-base-discriminative.json) uses a 16-epoch selection budget, top encoder LR 1e-5, classifier LR 1e-4 and layerwise decay 0.9. Repeat the same `run --folds 0 1 2 3 4` and `collect` commands with this config and a separate output directory. Choose a fresh output directory for a reproduction; started refits are never overwritten.

The raw encoder ensemble averages this recipe and the uniform recipe with fixed 50/50 weights. OOF blending is performed on the two complete OOF files using `name_that_llm.ensemble`; each row then uses only models that excluded its prompt. The latest result adds a [saved calibration readout](calibration.md) to these same checkpoints. [Measured results and comparison command](encoder-results.md).

For inference on new input texts, supply all ten model directories to the existing inference command. The example uses the local completed runs:

```bash
encoder_uniform_run=~/ai/nlp-project/encoder/beat-baseline/roberta-20ep
encoder_disc_run=~/ai/nlp-project/encoder/beat-baseline/roberta-base-disc
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m name_that_llm.encoder infer \
  --input ~/ai/nlp-project/data/test.csv --protocol protocol/anna-groupkfold \
  --checkpoints "$encoder_uniform_run"/fold_{0..4}/model "$encoder_disc_run"/fold_{0..4}/model \
  --output ~/ai/nlp-project/encoder/submission.parquet
```

The public example test file has three rows. Inference accepts any CSV with `id,text`, writes predictions and does not upload a submission. The saved GPU recipes use bf16; CPU inference is available with `--device cpu`. The end-to-end check was run on the local L40; execution inside Kaggle has not been tested.
