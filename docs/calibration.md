# Temperature and class-bias calibration

This readout applies `softmax(log(p) / T + b)` independently to every text and model. `T` is a scalar temperature; `b` contains one offset per class. Component weights remain equal. No test labels, test prompt groups or test-peer statistics are used to fit the readout.

For each outer fold, the selected encoder checkpoint predicts its 24 inner-validation prompts. Temperature and bias are fitted there by minimizing NLL plus `0.01 * mean(b**2)`, with zero-mean bias, temperature bounds 0.5–8 and optimizer-coordinate bias bounds −4–4. The fitted parameters are transferred to the fresh full-training refit for that fold. This transfer is part of the method and is assessed by its outer predictions.

The penalty 0.01 was chosen using four-way GroupKFold **inside fold 0 inner validation**, comparing raw probabilities, temperature only and bias penalties 0.01/0.1/1.0. The overall model search remains exploratory CV because it follows earlier model comparisons. Keep the distinction between the selected checkpoint used for calibration fitting and the final refit used for prediction.

The CLI records source run IDs, fit IDs/groups, cache hashes, parameters and package/code identity. It rejects missing, duplicated or mismatched checkpoint/fold combinations. Standard and experimental style-head RoBERTa checkpoints use their corresponding local loaders.

## Reproduce

Run from the repository root with the encoder environment active. The two existing run directories contain both selected inner checkpoints and final refits.

```bash
encoder_uniform_run=~/ai/nlp-project/encoder/beat-baseline/roberta-20ep
encoder_disc_run=~/ai/nlp-project/encoder/beat-baseline/roberta-base-disc
encoder_calibration_work=~/ai/nlp-project/encoder/calibration-reproduction

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m name_that_llm.calibration probe \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --runs "$encoder_uniform_run" "$encoder_disc_run" \
  --cache "$encoder_calibration_work/data/cache" --fold 0 \
  --output "$encoder_calibration_work/probe.json"

CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m name_that_llm.calibration fit \
  --data ~/ai/nlp-project/data/train.csv --protocol protocol/anna-groupkfold \
  --runs "$encoder_uniform_run" "$encoder_disc_run" \
  --cache "$encoder_calibration_work/data/cache" --bias-penalty 0.01 \
  --output "$encoder_calibration_work/fitted"
```

`fit` validates the source partitions, reproduces recorded inner-validation scores, fits on those inner rows and applies the transferred readouts to complete source OOF files. It writes `calibration.json`, `oof.csv` and `metrics.json`. Choose a new output directory for a repeat.

For new input texts, load all ten refit checkpoints and their saved calibrators:

The [published calibration manifest](../results/calibrated-encoder/calibration.json) matches the original completed run IDs. Retrained runs get new identities and should fit their own calibrators with the command above.

```bash
CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m name_that_llm.calibration infer \
  --input ~/ai/nlp-project/data/test.csv --protocol protocol/anna-groupkfold \
  --manifest "$encoder_calibration_work/fitted/calibration.json" \
  --checkpoints "$encoder_uniform_run"/fold_{0..4}/model "$encoder_disc_run"/fold_{0..4}/model \
  --output "$encoder_calibration_work/submission.parquet"
```

Offline OOF verification uses only the two checkpoints belonging to each held-out fold. Averaging all ten on training rows would include models trained on those rows. GPU precision follows the saved recipe; CPU inference is available separately. No command uploads a competition submission.
