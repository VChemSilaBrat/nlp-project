"""Standalone offline inference: PyTorch/Transformers plus NumPy/Pandas, without training imports."""

import argparse
import gc
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def softmax(logits):
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Logits must be a finite matrix")
    exp = np.exp(values - values.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def calibrated_logits(logits, parameters):
    probabilities = softmax(logits)
    bias = np.asarray(parameters["bias"], dtype=float)
    temperature = parameters["temperature"]
    if bias.shape != (probabilities.shape[1],) or not np.isfinite(bias).all() or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid calibration parameters")
    return softmax(np.log(np.clip(probabilities, 1e-15, 1)) / temperature + bias)


def load_bundle(directory):
    directory = Path(directory).resolve()
    bundle = json.loads((directory / "nlp-calibrated-bundle.json").read_text())
    if bundle["version"] != 1:
        raise ValueError("Unsupported bundle version")
    for name, digest in bundle["shared_files"].items():
        if Path(name).name != name or file_hash(directory / name) != digest:
            raise ValueError(f"Bundle shared-file verification failed: {name}")
    calibration = json.loads((directory / "calibration.json").read_text())
    if calibration["protocol_id"] != bundle["protocol_id"] or calibration["labels"] != bundle["labels"]:
        raise ValueError("Calibration and bundle identities differ")
    sources = {entry["source_run_id"]: entry["weight"] for entry in calibration["components"]}
    source_weights = np.asarray(list(sources.values()), dtype=float)
    if (len(sources) != len(calibration["components"]) or not np.isfinite(source_weights).all()
            or (source_weights <= 0).any() or not np.isclose(source_weights.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("Invalid source weights")
    folds = {int(key) for key in calibration["folds"]}
    expected = {(source, fold) for source in sources for fold in folds}
    actual = [(entry["source_run_id"], entry["fold"]) for entry in bundle["models"]]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Bundle is missing or duplicating source/fold models")
    return bundle, calibration


class EncodedTexts:
    def __init__(self, texts, tokenizer, max_length):
        values = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.values = {name: values[name] for name in tokenizer.model_input_names if name in values}

    def __len__(self):
        return len(self.values["input_ids"])

    def __getitem__(self, index):
        return {name: value[index] for name, value in self.values.items()}


def predict(rows, assets, work_directory, *, device="auto", precision="auto", batch_size=16, fold=None, threads=4):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    if batch_size <= 0 or threads <= 0:
        raise ValueError("Batch size and thread count must be positive")
    assets = Path(assets).resolve()
    bundle, calibration = load_bundle(assets)
    labels = bundle["labels"]
    if len(labels) != 18 or len(set(labels)) != len(labels):
        raise ValueError("Expected the complete 18-class label set")
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cuda = device.startswith("cuda")
    if cuda and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    if precision == "auto":
        precision = ("bf16" if torch.cuda.get_device_capability(device)[0] >= 8 else "fp16") if cuda else "fp32"
    if precision not in ("fp32", "fp16", "bf16") or (not cuda and precision != "fp32"):
        raise ValueError("Unsupported inference precision")
    if cuda and precision == "bf16" and torch.cuda.get_device_capability(device)[0] < 8:
        raise ValueError("Native bf16 requires compute capability 8 or newer")
    selected_folds = {int(key) for key in calibration["folds"]} if fold is None else {int(fold)}
    if not selected_folds <= {int(key) for key in calibration["folds"]}:
        raise ValueError("Unknown validation fold")
    models = [entry for entry in bundle["models"] if entry["fold"] in selected_folds]
    weights = {entry["source_run_id"]: entry["weight"] / len(selected_folds) for entry in calibration["components"]}
    audit = {"device": device, "precision": precision, "rows": len(rows), "models": len(models),
             "bundle_id": bundle["bundle_id"], "packages": {name: version(name) for name in
                ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors", "numpy", "pandas", "pyarrow")},
             "gpu": torch.cuda.get_device_name(device) if cuda else None}
    print(json.dumps(audit), flush=True)
    if rows.empty:
        return np.zeros((0, len(labels))), audit
    tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True, trust_remote_code=False)
    dataset = EncodedTexts(rows["text"].tolist(), tokenizer, bundle["max_length"])
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         collate_fn=DataCollatorWithPadding(tokenizer=tokenizer), num_workers=0)
    work_directory = Path(work_directory).resolve()
    work_directory.mkdir(parents=True, exist_ok=True)
    scaffold = work_directory / "model-loader"
    scaffold.mkdir(exist_ok=True)
    config_link = scaffold / "config.json"
    if config_link.is_symlink():
        config_link.unlink()
    elif config_link.exists():
        raise ValueError("Refusing to overwrite a non-symlink model config")
    config_link.symlink_to(assets / "config.json")
    total = np.zeros((len(rows), len(labels)), dtype=np.float64)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    started = time.monotonic()
    for number, entry in enumerate(models):
        path = assets / entry["file"]
        if Path(entry["file"]).name != entry["file"] or file_hash(path) != entry["sha256"]:
            raise ValueError(f"Model checksum mismatch: {entry['file']}")
        weight_link = scaffold / "model.safetensors"
        if weight_link.is_symlink():
            weight_link.unlink()
        elif weight_link.exists():
            raise ValueError("Refusing to overwrite a non-symlink weight file")
        weight_link.symlink_to(path)
        model = AutoModelForSequenceClassification.from_pretrained(
            scaffold, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch.float32)
        if [model.config.id2label.get(i) for i in range(len(labels))] != labels:
            raise ValueError("Model class order does not match the calibration")
        model.to(device).eval()
        parameters = calibration["folds"][str(entry["fold"])][entry["source_run_id"]]["parameters"]
        offset = 0
        with torch.inference_mode(), torch.autocast(device_type="cuda" if cuda else "cpu", dtype=dtype, enabled=dtype is not None):
            for batch in loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                logits = model(**batch).logits.float().cpu().numpy()
                calibrated = calibrated_logits(logits, parameters)
                total[offset:offset + len(logits)] += weights[entry["source_run_id"]] * calibrated
                offset += len(logits)
        if offset != len(rows):
            raise ValueError("Model predictions did not cover every input row")
        del model
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
        print(f"Model {number + 1}/{len(models)} complete; elapsed={time.monotonic() - started:.1f}s", flush=True)
    if not np.isfinite(total).all() or not np.allclose(total.sum(axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError("Invalid ensemble probabilities")
    audit["elapsed_seconds"] = time.monotonic() - started
    return total, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--probabilities", type=Path)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    rows = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    if not {"id", "text"}.issubset(rows.columns) or rows["id"].duplicated().any() or not rows["id"].map(lambda value: bool(value.strip())).all():
        raise ValueError("Test input requires unique nonempty IDs and text")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    probabilities, audit = predict(rows, args.assets, args.work_dir, device=args.device, precision=args.precision,
                                    batch_size=args.batch_size, fold=args.fold, threads=args.threads)
    labels = json.loads((args.assets / "nlp-calibrated-bundle.json").read_text())["labels"]
    output = pd.DataFrame({"id": rows["id"], "model": np.asarray(labels)[probabilities.argmax(axis=1)]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(args.output, index=False)
    if args.probabilities is not None:
        args.probabilities.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.probabilities, probabilities, allow_pickle=False)
    (args.work_dir / "runtime-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Wrote {len(output)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()
