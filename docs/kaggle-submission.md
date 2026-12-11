# Kaggle submission

Submitted on 2026-12-08: **public balanced accuracy 0.352 (35.20%)**, submission `59540736`, status `COMPLETE`. [Exact notebook version](https://www.kaggle.com/code/bebra3222/name-that-llm-calibrated-gpu-20261208?scriptVersionId=379803180) · [Recorded result](../results/kaggle-calibrated-encoder/submission.json).

The submission averages ten existing RoBERTa refits after per-model temperature/class-bias calibration. The weights and calibrators are the ones in [the calibration report](calibration.md). Each text is predicted independently. The notebook reads the mounted `test.csv` and writes `/kaggle/working/submission.parquet` with `id,model`; it does not assume the public example's row count.

The private assets are [on Kaggle](https://www.kaggle.com/datasets/bebra3222/nlp-calibrated-roberta-assets-20261208), version 1, bundle `5bdfa0908cea3228`. They contain ten weight files, shared tokenizer/config, calibration, inference code, synthetic numerical checks and pinned offline wheels. Raw competition data and credentials are excluded. Kaggle access requires the owning account or an explicitly granted permission.

`kaggle_submission/inference.py` runs without the training package. It checks asset hashes and class ordering, tokenizes once, then loads models sequentially. CUDA uses BF16 on compute capability 8+, FP16 on T4; CPU uses FP32. The notebook checks probabilities against a saved CPU reference on eight synthetic texts before processing the competition input. Wheels are installed under `/kaggle/temp`, so the output directory contains only the submission and audit reports.

## Rebuild

Run from the repository root with the encoder environment active. Keep artifacts outside Git. The two run directories must contain the original completed refits; newly trained models need their own calibration.

```bash
submission_work=~/ai/nlp-project/submission-reproduction
uniform_run=~/ai/nlp-project/encoder/beat-baseline/roberta-20ep
disc_run=~/ai/nlp-project/encoder/beat-baseline/roberta-base-disc
mkdir -p "$submission_work/data/wheels"

env -u PIP_EXTRA_INDEX_URL PIP_CONFIG_FILE=/dev/null python -m pip download \
  --index-url https://pypi.org/simple --only-binary=:all: --no-deps \
  --python-version 3.13 --implementation cp --abi cp313 --abi abi3 --abi none \
  --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 \
  -r kaggle_submission/runtime-requirements.txt --dest "$submission_work/data/wheels"

python -m kaggle_submission.build_bundle \
  --runs "$uniform_run" "$disc_run" \
  --calibration results/calibrated-encoder/calibration.json \
  --output "$submission_work/data/assets" --wheels "$submission_work/data/wheels" \
  --runtime-versions kaggle_submission/runtime-versions.json \
  --license-file kaggle_submission/LICENSE-roberta.txt --owner bebra3222

HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m kaggle_submission.validate_bundle \
  --assets "$submission_work/data/assets" --runs "$uniform_run" "$disc_run" \
  --protocol protocol/anna-groupkfold --output "$submission_work/validation"
```

The validation command compares the packaged predictor with the original implementation and adds the synthetic reference to the bundle. Run it **before** uploading. The dated dataset title/slug belongs to the recorded submission; choose a new identity in `dataset-metadata.json` for a different package.

## Run and submit

Use the sibling `nvidia-kaggle/skills/nvidia-kaggle-skill` for private dataset upload, submission quota/history and competition submission. Authentication stays in the host environment. Upload the flat asset directory with `--dir-mode skip`, and verify that the dataset is private and ready.

```bash
python -m kaggle_submission.notebook --owner bebra3222 \
  --dataset bebra3222/nlp-calibrated-roberta-assets-20261208 \
  --output "$submission_work/notebook" --machine NvidiaL4X1
python -m kaggle_submission.push_notebook "$submission_work/notebook" \
  --timeout 3600 --record "$submission_work/push.json"
```

The push command explicitly saves and runs a private, offline notebook. The scheduler can return hardware different from the requested shape; the predictor checks the actual GPU. The successful 2026-12-08 notebook requested `NvidiaL4X1` and ran on Tesla T4 in FP16. Its eight-case numerical check had maximum probability difference `0.00015977` from the CPU reference and identical predicted classes. The CPU preflight also passed. See the saved [GPU audit](../results/kaggle-calibrated-encoder/deployment-audit.json).

After the exact version finishes successfully, inspect `deployment-audit.json`, `prediction-audit.json` and the output file listing. Check remaining daily submissions and existing accepted attempts, then submit that version once:

```bash
kaggle_skill=../nvidia-kaggle/skills/nvidia-kaggle-skill
python "$kaggle_skill/scripts/submission_quota.py" name-that-llm --by-user --as-json
python "$kaggle_skill/scripts/submit_kernel.py" "$submission_work/notebook" \
  --file submission.parquet -v VERSION --message 'UNIQUE DESCRIPTION' \
  --poll-interval 30 --timeout 32400
```

Kaggle reruns the notebook against hidden test data. A successful public-example execution is only preflight. Record the competition submission ID and returned public score separately from CV. Before retrying a failed or interrupted client, inspect the existing submission and the skill's local history.
