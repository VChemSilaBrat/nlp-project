"""Train one encoder on shared folds, collect OOF results, and run offline inference."""

import argparse
from dataclasses import asdict, dataclass, replace
from functools import partial
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

from .evaluation import evaluate_predictions, prediction_frame
from .protocol import load_data, load_protocol


@dataclass(frozen=True)
class EncoderConfig:
    model_name: str = "microsoft/deberta-v3-base"
    revision: str | None = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
    use_safetensors: bool = False
    max_length: int = 512
    epochs: int = 3
    learning_rate: float = 2e-5
    head_learning_rate: float | None = None
    layerwise_lr_decay: float = 1.0
    model_head: str = "standard"
    style_learning_rate: float | None = None
    style_loss_weight: float = 0.0
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    train_batch_size: int = 8
    eval_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    seed: int = 42
    device: str = "cuda"
    precision: str = "bf16"

    def validate(self):
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a nonempty string")
        if type(self.seed) is not int or self.seed < 0 or type(self.use_safetensors) is not bool:
            raise ValueError("Invalid seed or use_safetensors")
        for name in ("max_length", "epochs", "train_batch_size", "eval_batch_size", "gradient_accumulation_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if self.head_learning_rate is not None and (not np.isfinite(self.head_learning_rate) or self.head_learning_rate <= 0):
            raise ValueError("head_learning_rate must be positive and finite")
        if not np.isfinite(self.layerwise_lr_decay) or not 0 < self.layerwise_lr_decay <= 1:
            raise ValueError("layerwise_lr_decay must be in (0, 1]")
        if self.model_head not in ("standard", "style"):
            raise ValueError("Unsupported model_head")
        if self.style_learning_rate is not None and (not np.isfinite(self.style_learning_rate) or self.style_learning_rate <= 0):
            raise ValueError("style_learning_rate must be positive and finite")
        if not np.isfinite(self.style_loss_weight) or self.style_loss_weight < 0:
            raise ValueError("style_loss_weight must be finite and nonnegative")
        if self.model_head == "standard" and (self.style_learning_rate is not None or self.style_loss_weight != 0):
            raise ValueError("Style options require model_head=style")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0 or not 0 <= self.warmup_ratio <= 1:
            raise ValueError("Invalid weight_decay or warmup_ratio")
        if self.device not in ("cpu", "cuda") or self.precision not in ("fp32", "bf16", "fp16"):
            raise ValueError("Unsupported device or precision")
        if self.device == "cpu" and self.precision != "fp32":
            raise ValueError("CPU runs use precision=fp32")
        if not Path(self.model_name).is_dir() and not re.fullmatch(r"[0-9a-f]{40}", self.revision or ""):
            raise ValueError("Remote pretrained models need an immutable 40-character revision")


def load_config(path):
    return EncoderConfig(**json.loads(Path(path).read_text()))


def _libraries():
    try:
        import torch
        from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                                  DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
    except ImportError as exc:
        raise RuntimeError("Install requirements-encoder.txt in the encoder environment") from exc
    return SimpleNamespace(torch=torch, AutoConfig=AutoConfig, AutoModel=AutoModelForSequenceClassification,
                           AutoTokenizer=AutoTokenizer, Collator=DataCollatorWithPadding,
                           Trainer=Trainer, Arguments=TrainingArguments, set_seed=set_seed)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def training_plan(data, protocol, config, folds):
    config.validate()
    protocol.validate_frame(data)
    folds = list(folds)
    if not folds or len(folds) != len(set(folds)) or any(f not in range(protocol.n_splits) for f in folds):
        raise ValueError("Select unique valid outer folds")
    parts = []
    for fold in folds:
        split = protocol.split(data, fold)
        parts.append({"fold": fold, "train_rows": len(split.train), "valid_rows": len(split.valid),
                      "test_rows": len(split.test), "fold_seed": config.seed + fold})
    return {"protocol_id": protocol.protocol_id, "config": asdict(config), "folds": parts,
            "checkpoint_selection": "inner validation balanced accuracy", "refit_on_train_full": False}


def _check_device(libraries, device, precision="fp32"):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("This entry point supports one process and one GPU")
    if device == "cuda":
        if not libraries.torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; use a CUDA PyTorch build or explicitly select CPU")
        if libraries.torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
        if precision == "bf16" and not libraries.torch.cuda.is_bf16_supported():
            raise ValueError("The selected GPU does not support bf16")
    elif device != "cpu":
        raise ValueError(f"Unsupported device: {device}")


class TokenizedTexts:
    """Map-style dataset; outer-test labels are deliberately omitted."""

    def __init__(self, rows, tokenizer, max_length, labels=None, *, model_head="standard"):
        if rows.empty:
            raise ValueError("Cannot tokenize an empty dataset")
        self.ids = rows["id"].tolist()
        texts = rows["text"].tolist()
        self.style = None
        if model_head == "style":
            from .style_features import style_features
            self.style = np.stack([style_features(text) for text in texts])
        elif model_head != "standard":
            raise ValueError("Unsupported model_head")
        raw = tokenizer(texts, truncation=False, padding=False, verbose=False)
        lengths = np.asarray([len(tokens) for tokens in raw["input_ids"]])
        self.encodings = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.encodings = {key: value for key, value in self.encodings.items() if key in tokenizer.model_input_names}
        self.targets = None
        if labels is not None:
            mapping = {label: index for index, label in enumerate(labels)}
            self.targets = [mapping[label] for label in rows["model"]]
        self.stats = {"rows": len(rows), "max_tokens_before_truncation": int(lengths.max()),
                      "median_tokens_before_truncation": float(np.median(lengths)),
                      "truncated_rows": int((lengths > max_length).sum()), "max_length": max_length}

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, index):
        item = {key: value[index] for key, value in self.encodings.items()}
        if self.targets is not None:
            item["labels"] = self.targets[index]
        if self.style is not None:
            item["style_features"] = self.style[index].tolist()
        return item


def probabilities_from_logits(logits, n_labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != n_labels or not np.isfinite(logits).all():
        raise ValueError("Classifier logits must be a finite rows-by-labels matrix")
    shifted = logits - logits.max(axis=1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=1, keepdims=True)


def _metric_function(labels):
    def compute(result):
        predicted = probabilities_from_logits(result.predictions, len(labels)).argmax(axis=1)
        return {"balanced_accuracy": float(balanced_accuracy_score(result.label_ids, predicted)),
                "macro_f1": float(f1_score(result.label_ids, predicted, labels=list(range(len(labels))),
                                           average="macro", zero_division=0))}
    return compute


def _classification_loss(outputs, labels, num_items_in_batch=None, *, style_weight=0.0):
    """Normalize over the entire accumulated batch, including a short final batch."""
    from torch.nn.functional import cross_entropy
    count = labels.numel() if num_items_in_batch is None else num_items_in_batch
    loss = cross_entropy(outputs.logits.float(), labels, reduction="sum") / count
    if style_weight:
        loss = loss + style_weight * cross_entropy(outputs.style_logits.float(), labels, reduction="sum") / count
    return loss


def _load_base(config, labels, fold_seed):
    libraries = _libraries()
    libraries.set_seed(fold_seed)
    local = Path(config.model_name).is_dir()
    options = {"revision": None if local else config.revision, "local_files_only": local,
               "trust_remote_code": False,
               "cache_dir": str(Path.home() / "ai/nlp-project/data/huggingface")}
    tokenizer = libraries.AutoTokenizer.from_pretrained(config.model_name, **options)
    model_class = libraries.AutoModel
    extra = {}
    if config.model_head == "style":
        from .style_model import RobertaStyleForSequenceClassification
        model_class = RobertaStyleForSequenceClassification
        model_config = libraries.AutoConfig.from_pretrained(config.model_name, **options)
        model_config.num_labels = len(labels)
        model_config.id2label = dict(enumerate(labels))
        model_config.label2id = {label: i for i, label in enumerate(labels)}
        model_config.problem_type = "single_label_classification"
        model_config.style_loss_weight = config.style_loss_weight
        extra["config"] = model_config
    label_options = {} if extra else {"num_labels": len(labels), "id2label": dict(enumerate(labels)),
                                      "label2id": {label: i for i, label in enumerate(labels)},
                                      "problem_type": "single_label_classification"}
    model = model_class.from_pretrained(
        config.model_name, **options, **extra, **label_options, use_safetensors=config.use_safetensors,
        dtype=libraries.torch.float32)
    return model, tokenizer


def _optimizer_groups(model, config):
    """Apply a head LR and depth-dependent encoder LRs without decaying biases or norms."""
    groups = {}
    depth = model.config.num_hidden_layers
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        rate = config.learning_rate
        if name.startswith("style_head."):
            rate = config.style_learning_rate or config.head_learning_rate or rate
        elif name.startswith(("classifier.", "pooler.")):
            rate = config.head_learning_rate or rate
        else:
            layer = re.search(r"\.encoder\.layer\.(\d+)\.", name)
            if layer:
                rate *= config.layerwise_lr_decay ** (depth - 1 - int(layer.group(1)))
            elif ".embeddings." in name:
                rate *= config.layerwise_lr_decay ** depth
        decay = config.weight_decay if parameter.ndim > 1 else 0.0
        group = groups.setdefault((rate, decay), {"params": [], "lr": rate, "weight_decay": decay})
        group["params"].append(parameter)
    return list(groups.values())


def make_trainer(model, tokenizer, train, valid, labels, config, directory, fold_seed):
    libraries = _libraries()
    steps_per_epoch = math.ceil(len(train) / (config.train_batch_size * config.gradient_accumulation_steps))
    warmup_steps = math.ceil(steps_per_epoch * config.epochs * config.warmup_ratio)
    arguments = libraries.Arguments(
        output_dir=str(directory), num_train_epochs=config.epochs,
        learning_rate=config.learning_rate, weight_decay=config.weight_decay,
        warmup_steps=warmup_steps, per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        eval_strategy="epoch" if valid is not None else "no",
        save_strategy="epoch" if valid is not None else "no", save_total_limit=1,
        save_only_model=True,
        load_best_model_at_end=valid is not None,
        metric_for_best_model="balanced_accuracy" if valid is not None else None, greater_is_better=True,
        seed=fold_seed, data_seed=fold_seed, use_cpu=config.device == "cpu",
        bf16=config.precision == "bf16", fp16=config.precision == "fp16",
        optim="adamw_torch", report_to="none", push_to_hub=False, disable_tqdm=True,
        logging_steps=10, dataloader_num_workers=0, dataloader_drop_last=False,
        dataloader_pin_memory=config.device == "cuda",
    )
    trainer = libraries.Trainer(
        model=model, args=arguments, train_dataset=train, eval_dataset=valid,
        processing_class=tokenizer, data_collator=libraries.Collator(tokenizer=tokenizer),
        compute_metrics=_metric_function(labels),
        compute_loss_func=partial(_classification_loss, style_weight=config.style_loss_weight),
    )
    if config.head_learning_rate is not None or config.layerwise_lr_decay != 1.0 or config.style_learning_rate is not None:
        # Trainer has already placed the model on its target device.
        trainer.optimizer = libraries.torch.optim.AdamW(
            _optimizer_groups(trainer.model, config), lr=config.learning_rate,
            betas=(arguments.adam_beta1, arguments.adam_beta2), eps=arguments.adam_epsilon)
    return trainer


def _run_metadata(protocol, config):
    versions = {}
    for name in ("torch", "transformers", "accelerate", "tokenizers", "huggingface-hub", "safetensors",
                 "sentencepiece", "numpy", "pandas", "scikit-learn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    code_files = [Path(__file__).with_name(name) for name in
                  ("encoder.py", "encoder_selection.py", "style_features.py", "style_model.py", "protocol.py", "evaluation.py")]
    code_files = [path for path in code_files if path.exists()]
    code_hash = _signature({path.name: _hash_file(path) for path in code_files})
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
                             capture_output=True, text=True)
        git_revision = git.stdout.strip() if git.returncode == 0 else None
    except OSError:
        git_revision = None
    result = {"version": 1, "protocol_id": protocol.protocol_id,
              "data_fingerprint": protocol.metadata["data_fingerprint"], "labels": list(protocol.labels),
              "config": asdict(config), "software": versions, "code_hash": code_hash,
              "git_revision": git_revision}
    if Path(config.model_name).is_dir():
        result["local_model_files"] = {p.name: _hash_file(p) for p in sorted(Path(config.model_name).iterdir())
                                       if p.is_file() and p.suffix in (".json", ".bin", ".model", ".safetensors")}
    result["run_id"] = _signature(result)
    return result


def train_fold(data, protocol, config, fold, run_directory):
    training_plan(data, protocol, config, [fold])
    libraries = _libraries()
    _check_device(libraries, config.device, config.precision)
    directory = Path(run_directory) / f"fold_{fold}"
    if directory.exists():
        raise ValueError(f"Refusing to overwrite an existing fold: {directory}")
    run = _run_metadata(protocol, config)
    for path in Path(run_directory).glob("fold_*/run.json"):
        if json.loads(path.read_text())["run_id"] != run["run_id"]:
            raise ValueError("Existing folds use different data, code, dependencies or configuration")
    directory.mkdir(parents=True)
    run.update({"fold": fold, "fold_seed": config.seed + fold, "status": "running",
                "fit_partition": "inner_train", "checkpoint_selection": "inner_validation"})
    _write_json(directory / "run.json", run)
    try:
        split = protocol.split(data, fold)
        model, tokenizer = _load_base(config, protocol.labels, config.seed + fold)
        train = TokenizedTexts(split.train, tokenizer, config.max_length, protocol.labels, model_head=config.model_head)
        valid = TokenizedTexts(split.valid, tokenizer, config.max_length, protocol.labels, model_head=config.model_head)
        test = TokenizedTexts(split.test, tokenizer, config.max_length, model_head=config.model_head)
        _write_json(directory / "tokenization.json", {"train": train.stats, "valid": valid.stats, "test": test.stats})
        _write_json(directory / "partition_ids.json", {name: getattr(split, name)["id"].tolist()
                                                       for name in ("train", "valid", "test")})
        trainer = make_trainer(model, tokenizer, train, valid, protocol.labels, config,
                               directory / "checkpoints", config.seed + fold)
        trainer.train()
        if (trainer.state.best_model_checkpoint is None or
                not Path(trainer.state.best_model_checkpoint).is_dir() or
                trainer.state.best_metric is None or not np.isfinite(trainer.state.best_metric)):
            raise RuntimeError("Training did not select an inner-validation checkpoint")
        model_directory = directory / "model"
        trainer.save_model(model_directory)
        tokenizer.save_pretrained(model_directory)
        probabilities = probabilities_from_logits(trainer.predict(test).predictions, len(protocol.labels))
        predictions = prediction_frame(split.test, probabilities, protocol.labels, fold=fold, protocol=protocol)
        scores = evaluate_predictions(data, predictions, protocol, fold=fold)
        predictions.to_csv(directory / "oof.csv", index=False)
        _write_json(directory / "metrics.json", scores)
        run.update({"status": "complete", "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
                    "best_validation_balanced_accuracy": float(trainer.state.best_metric),
                    "max_length": config.max_length})
        _write_json(model_directory / "encoder.json", run)
        _write_json(directory / "run.json", run)
        del trainer, model
        gc.collect()
        if config.device == "cuda":
            libraries.torch.cuda.empty_cache()
        return scores
    except Exception as exc:
        run.update({"status": "failed", "error_type": type(exc).__name__})
        _write_json(directory / "run.json", run)
        raise


def collect_oof(data, protocol, run_directory):
    frames = []
    run_ids = set()
    for fold in range(protocol.n_splits):
        directory = Path(run_directory) / f"fold_{fold}"
        run = json.loads((directory / "run.json").read_text())
        if (run["status"] != "complete" or run["fold"] != fold or run["protocol_id"] != protocol.protocol_id
                or run["data_fingerprint"] != protocol.metadata["data_fingerprint"]
                or run["labels"] != list(protocol.labels)):
            raise ValueError(f"Incomplete or incompatible fold {fold}")
        run_ids.add(run["run_id"])
        frame = pd.read_csv(directory / "oof.csv", dtype={"id": str, "protocol_id": str,
                                                         "y_true": str, "y_pred": str}, keep_default_na=False)
        if not frame["fold"].eq(fold).all():
            raise ValueError(f"Prediction file is stored under the wrong fold: {fold}")
        frames.append(frame)
    if len(run_ids) != 1:
        raise ValueError("Cannot combine folds from different runs")
    predictions = pd.concat(frames, ignore_index=True)
    scores = evaluate_predictions(data, predictions, protocol)
    scores["run_id"] = run_ids.pop()
    predictions.to_csv(Path(run_directory) / "oof.csv", index=False)
    _write_json(Path(run_directory) / "metrics.json", scores)
    return scores


def predict_checkpoint(rows, protocol, checkpoint, *, device="cpu", batch_size=16):
    protocol.validate()
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    libraries = _libraries()
    checkpoint = Path(checkpoint)
    info = json.loads((checkpoint / "encoder.json").read_text())
    if (info["status"] != "complete" or info["protocol_id"] != protocol.protocol_id
            or info["labels"] != list(protocol.labels)
            or info["data_fingerprint"] != protocol.metadata["data_fingerprint"]):
        raise ValueError("Checkpoint does not match the shared protocol")
    precision = info["config"]["precision"] if device == "cuda" else "fp32"
    if precision not in ("fp32", "bf16", "fp16"):
        raise ValueError("Checkpoint contains an invalid inference precision")
    _check_device(libraries, device, precision)
    model_class = libraries.AutoModel
    if info["config"].get("model_head", "standard") == "style":
        from .style_model import RobertaStyleForSequenceClassification
        model_class = RobertaStyleForSequenceClassification
    model = model_class.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
                                                use_safetensors=True)
    actual = [model.config.id2label.get(i) for i in range(len(protocol.labels))]
    if actual != list(protocol.labels):
        raise ValueError("Checkpoint classifier label order does not match the protocol")
    tokenizer = libraries.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    dataset = TokenizedTexts(rows, tokenizer, info["max_length"], model_head=info["config"].get("model_head", "standard"))
    loader = libraries.torch.utils.data.DataLoader(dataset, batch_size=batch_size,
                                                   collate_fn=libraries.Collator(tokenizer=tokenizer), shuffle=False)
    model.to(device).eval()
    batches = []
    dtype = {"bf16": libraries.torch.bfloat16, "fp16": libraries.torch.float16}.get(precision)
    with (libraries.torch.inference_mode(),
          libraries.torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None)):
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            batches.append(model(**batch).logits.float().cpu().numpy())
    probabilities = probabilities_from_logits(np.concatenate(batches), len(protocol.labels))
    del model
    gc.collect()
    if device == "cuda":
        libraries.torch.cuda.empty_cache()
    return probabilities


def infer(input_path, protocol, checkpoints, output, *, device="cpu", batch_size=16):
    rows = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    if not {"id", "text"}.issubset(rows.columns) or rows.empty or rows["id"].duplicated().any():
        raise ValueError("Inference input needs unique IDs and text")
    if not rows[["id", "text"]].map(lambda value: bool(value.strip())).all().all():
        raise ValueError("Inference IDs and texts must be nonempty")
    checkpoints = [Path(path).resolve() for path in checkpoints]
    if not checkpoints or len(checkpoints) != len(set(checkpoints)):
        raise ValueError("Specify unique local checkpoints")
    total = np.zeros((len(rows), len(protocol.labels)), dtype=np.float64)
    for checkpoint in checkpoints:
        total += predict_checkpoint(rows, protocol, checkpoint, device=device, batch_size=batch_size)
    probabilities = total / len(checkpoints)
    submission = pd.DataFrame({"id": rows["id"], "model": np.asarray(protocol.labels)[probabilities.argmax(axis=1)]})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_parquet(output, index=False)
    return submission


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--protocol", type=Path, default=Path("protocol"))
    train.add_argument("--config", type=Path, default=Path("configs/deberta-v3-base.json"))
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--folds", type=int, nargs="+", default=[0])
    train.add_argument("--device", choices=("cpu", "cuda"))
    train.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    train.add_argument("--dry-run", action="store_true")
    collect = commands.add_parser("collect")
    collect.add_argument("--data", type=Path, required=True)
    collect.add_argument("--protocol", type=Path, default=Path("protocol"))
    collect.add_argument("--run-dir", type=Path, required=True)
    inference = commands.add_parser("infer")
    inference.add_argument("--input", type=Path, required=True)
    inference.add_argument("--protocol", type=Path, default=Path("protocol"))
    inference.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    inference.add_argument("--output", type=Path, required=True)
    inference.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    inference.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    if args.command == "train":
        data = load_data(args.data)
        config = load_config(args.config)
        if args.device:
            config = replace(config, device=args.device)
        if args.precision:
            config = replace(config, precision=args.precision)
        plan = training_plan(data, protocol, config, args.folds)
        existing = [fold for fold in args.folds if (args.output / f"fold_{fold}").exists()]
        if existing:
            raise ValueError(f"Selected output folds already exist: {existing}")
        if args.dry_run:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
            return
        for fold in args.folds:
            scores = train_fold(data, protocol, config, fold, args.output)
            print(f"fold {fold}: balanced_accuracy={scores['balanced_accuracy']:.6f}", flush=True)
    elif args.command == "collect":
        scores = collect_oof(load_data(args.data), protocol, args.run_dir)
        print(f"OOF balanced_accuracy={scores['balanced_accuracy']:.6f}, macro_f1={scores['macro_f1']:.6f}")
    else:
        submission = infer(args.input, protocol, args.checkpoints, args.output,
                           device=args.device, batch_size=args.batch_size)
        print(f"Wrote {len(submission)} rows to {args.output}")


if __name__ == "__main__":
    main()
