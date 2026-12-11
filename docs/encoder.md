# Encoder

For the current measured result, use the [calibrated inference workflow](calibration.md) and [complete OOF results](encoder-results.md). The underlying models use the [epoch-selection/refit workflow](encoder-comparison.md). The commands below describe the core uncalibrated entry point and its original small pilot configuration.

Entry point: `python -m name_that_llm.encoder`. The initial recipe uses [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) with an immutable revision and an 18-class head. Settings are in [configs/deberta-v3-base.json](../configs/deberta-v3-base.json): three epochs, learning rate 2e-5, maximum length 512, batch size 8 with two accumulation steps, and bf16 on one GPU.

Trainable weights are explicitly loaded in fp32; Trainer applies the configured mixed precision to computation. This avoids inheriting fp16 parameters from the pretrained checkpoint through Transformers' automatic dtype selection.

The loss callback divides summed cross-entropy by the number of examples in the full accumulated batch. DeBERTa's built-in loss ignores `num_items_in_batch`, which otherwise causes incorrect scaling in the pinned Trainer. The callback also handles a short final batch.

Optional `head_learning_rate` assigns a separate rate to the classifier/pooler. `layerwise_lr_decay` reduces the rate toward lower encoder layers and embeddings for the RoBERTa/DeBERTa parameter layout. Biases and normalization vectors receive no weight decay. Defaults retain the uniform learning rate; the discriminative configs record their explicit rates and decay factor.

The experimental `model_head="style"` option adds an independent 64-unit numeric style branch to RoBERTa. Its 31 per-text features use fixed formulas and no corpus fitting; feature names/version are saved with the model. Text and style logits are added, with an optional auxiliary style-only cross-entropy term. `style_learning_rate` controls that branch separately. Use the repository inference command for these checkpoints so the custom class and feature extraction are restored; vanilla AutoModel loading omits this branch. The initial recipe is `configs/roberta-base-style.json`.

Each fold fits on the protocol's 96 inner-training prompts, selects its checkpoint on 24 validation prompts, and predicts the 30 outer-test prompts. The selection metric is balanced accuracy. The outer-test dataset has no labels inside Trainer. A `train_full` refit is a separate later recipe; record that distinction when comparing models.

## Environment

The encoder dependencies are separate from the CPU baseline dependencies. With the project environment active, install the CUDA build first, then the remaining pinned packages from PyPI:

```bash
env -u PIP_EXTRA_INDEX_URL -u PIP_FIND_LINKS PIP_CONFIG_FILE=/dev/null \
  python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu130
env -u PIP_EXTRA_INDEX_URL -u PIP_FIND_LINKS PIP_CONFIG_FILE=/dev/null \
  python -m pip install --index-url https://pypi.org/simple -r requirements-encoder.txt
python -m pip check
```

PyTorch installation variants are documented [here](https://pytorch.org/get-started/previous-versions/). The code targets the pinned [Transformers Trainer API](https://huggingface.co/docs/transformers/v5.13.1/en/main_classes/trainer). No package installation is performed by the training script.

## Check the plan without downloading or training

Run commands from the repository root:

```bash
python -m name_that_llm.encoder train \
  --data ~/ai/nlp-project/data/train.csv \
  --output ~/ai/nlp-project/outputs/deberta-base \
  --folds 0 --dry-run
```

This checks the data, protocol, configuration and selected output paths. It works with the base dependencies and does not import the encoder runtime or create a run directory.

## Training commands

Choose an available GPU using `nvidia-smi`. The example below selects GPU 1; the script requires exactly one visible GPU for CUDA execution.

```bash
CUDA_VISIBLE_DEVICES=1 python -m name_that_llm.encoder train \
  --data ~/ai/nlp-project/data/train.csv \
  --output ~/ai/nlp-project/outputs/deberta-base \
  --folds 0
```

After inspecting the pilot, use the same configuration/code/environment for the remaining folds:

```bash
CUDA_VISIBLE_DEVICES=1 python -m name_that_llm.encoder train \
  --data ~/ai/nlp-project/data/train.csv \
  --output ~/ai/nlp-project/outputs/deberta-base \
  --folds 1 2 3 4

python -m name_that_llm.encoder collect \
  --data ~/ai/nlp-project/data/train.csv \
  --run-dir ~/ai/nlp-project/outputs/deberta-base
```

Changing the recipe creates a new run: choose a new output directory. Existing folds are never silently overwritten or resumed. `collect` requires all folds, compatible run identities and the exact shared OOF contract.

Per-fold artifacts are `run.json` (data/code/config/software identity and status), `partition_ids.json`, `tokenization.json` (lengths and truncation counts), `oof.csv`, `metrics.json`, and `model/` with weights, tokenizer, class mapping and `encoder.json`. Intermediate checkpoints remain under `checkpoints/`. Collection writes the complete `oof.csv` and `metrics.json` at the run root.

## Offline inference

Inference accepts a CSV with `id,text` and one or more saved local model directories. Multiple checkpoints are combined by averaging their probabilities. Model/tokenizer loading is local-only.

```bash
CUDA_VISIBLE_DEVICES=1 python -m name_that_llm.encoder infer \
  --input ~/ai/nlp-project/data/test.csv \
  --checkpoints ~/ai/nlp-project/outputs/deberta-base/fold_0/model \
  --output ~/ai/nlp-project/outputs/deberta-base/submission.parquet
```

Pass all five `fold_N/model` paths to average the fold models. The output contains only `id,model` and preserves input order. GPU inference uses the saved precision setting; CPU inference uses fp32 and is available with `--device cpu`.

## Checks and current validation scope

```bash
python -m unittest discover -s tests -v
```

Tests use a tiny locally created DeBERTa model with random weights. They check inner/outer separation, checkpoint metadata, OOF collection, save/reload, offline inference, fp32 loading from half-precision weights, and gradient equivalence between accumulated microbatches and a full batch. The gradient check includes uneven and partial batches. Training orchestration is mocked; tests take no optimizer steps. Runtime tests require the optional encoder dependencies and otherwise skip; data/config tests still run with the base environment. Real pretrained-model pilots are separate from these unit tests.
