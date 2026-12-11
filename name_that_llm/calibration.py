"""Fit inner-validation temperature/class biases and transfer them to full-training refits."""

import argparse
import gc
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold

from .encoder import (TokenizedTexts, _check_device, _hash_file, _libraries, _signature,
                      _write_json, predict_checkpoint)
from .evaluation import evaluate_predictions, prediction_frame, probability_columns
from .protocol import load_data, load_protocol


def fit_calibration(logits, labels, bias_penalty=0.01):
    logits, labels = np.asarray(logits, dtype=float), np.asarray(labels)
    if logits.ndim != 2 or not len(logits) or logits.shape[1] < 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite rows-by-classes logits")
    if labels.shape != (len(logits),) or labels.dtype.kind not in "iu" or (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("Invalid calibration labels")
    if bias_penalty is not None and (not np.isfinite(bias_penalty) or bias_penalty < 0):
        raise ValueError("bias_penalty must be nonnegative or None")
    classes = logits.shape[1]
    targets = np.eye(classes)[labels]
    with_bias = bias_penalty is not None
    penalty = bias_penalty or 0.0

    def objective(theta):
        temperature = np.exp(theta[0])
        bias = theta[1:] - theta[1:].mean() if with_bias else np.zeros(classes)
        scaled = logits / temperature + bias
        logp = scaled - logsumexp(scaled, axis=1, keepdims=True)
        residual = (np.exp(logp) - targets) / len(labels)
        value = -(targets * logp).sum() / len(labels) + penalty * np.mean(bias ** 2)
        grad_t = -(residual * logits / temperature).sum()
        if with_bias:
            grad_b = residual.sum(axis=0) + 2 * penalty * bias / classes
            grad_b -= grad_b.mean()
            gradient = np.r_[grad_t, grad_b]
        else:
            gradient = np.array([grad_t])
        return value, gradient

    result = minimize(objective, np.zeros(classes + 1 if with_bias else 1), jac=True, method="L-BFGS-B",
                      bounds=[(np.log(0.5), np.log(8.0))] + ([(-4, 4)] * classes if with_bias else []),
                      options={"maxiter": 1000, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Calibration optimizer failed: {result.message}")
    bias = result.x[1:] - result.x[1:].mean() if with_bias else np.zeros(classes)
    return {"temperature": float(np.exp(result.x[0])), "bias": bias.tolist()}


def apply_calibration(logits, parameters):
    logits = np.asarray(logits, dtype=float)
    bias = np.asarray(parameters["bias"], dtype=float)
    temperature = parameters["temperature"]
    if (logits.ndim != 2 or not np.isfinite(logits).all() or bias.shape != (logits.shape[1],)
            or not np.isfinite(bias).all() or not np.isfinite(temperature) or temperature <= 0):
        raise ValueError("Invalid logits or calibration parameters")
    with np.errstate(over="ignore", invalid="ignore"):
        transformed = logits / temperature + bias
    if not np.isfinite(transformed).all():
        raise ValueError("Calibration produced nonfinite scores")
    return softmax(transformed, axis=1)


def calibrate_probabilities(probabilities, parameters):
    probabilities = np.asarray(probabilities, dtype=float)
    if (probabilities.ndim != 2 or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("Invalid probability matrix")
    return apply_calibration(np.log(np.clip(probabilities, 1e-15, 1)), parameters)


def probe_calibration(logit_arrays, labels, groups):
    """Compare a fixed method grid with group-held-out predictions inside inner validation."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    logit_arrays = [np.asarray(values) for values in logit_arrays]
    if not logit_arrays or any(values.shape != logit_arrays[0].shape for values in logit_arrays):
        raise ValueError("Calibration components must have matching shapes")
    methods = (("raw", None), ("temperature", None), ("bias_0.01", .01), ("bias_0.1", .1), ("bias_1.0", 1.0))
    results = []
    for method, penalty in methods:
        predictions = np.zeros_like(logit_arrays[0], dtype=float)
        for fit_idx, test_idx in GroupKFold(n_splits=4).split(labels, groups=groups):
            for values in logit_arrays:
                parameters = ({"temperature": 1., "bias": [0.] * values.shape[1]} if method == "raw"
                              else fit_calibration(values[fit_idx], labels[fit_idx], penalty))
                predictions[test_idx] += apply_calibration(values[test_idx], parameters) / len(logit_arrays)
        results.append({"method": method, "inner_group_cv_ba": float(balanced_accuracy_score(labels, predictions.argmax(axis=1))),
                        "inner_group_cv_log_loss": float(log_loss(labels, predictions, labels=list(range(predictions.shape[1]))))})
    return {"scope": "four group-held-out calibrator splits inside inner validation", "results": results,
            "selected": max(results, key=lambda row: row["inner_group_cv_ba"]), "outer_scores_computed": False}


def inner_logits(data, protocol, run_directory, fold, cache_directory, *, device="cuda"):
    directory = Path(run_directory) / f"fold_{fold}"
    selection = json.loads((directory / "selection/selection.json").read_text())
    if (selection["protocol_id"] != protocol.protocol_id or selection["fold"] != fold
            or selection["data_fingerprint"] != protocol.metadata["data_fingerprint"]
            or selection["labels"] != list(protocol.labels)):
        raise ValueError("Selection does not match the requested protocol/fold")
    split = protocol.split(data, fold)
    rows = split.valid
    ids = json.loads((directory / "selection/partition_ids.json").read_text())
    if sorted(ids["train"]) != sorted(split.train["id"]) or sorted(ids["valid"]) != sorted(rows["id"]):
        raise ValueError("Selection partitions differ from the protocol")
    checkpoint = directory / "selection/checkpoints" / Path(selection["best_checkpoint"]).name
    precision = selection["config"]["precision"] if device == "cuda" else "fp32"
    identity = {"source_run_id": selection["run_id"], "fold": fold, "protocol_id": protocol.protocol_id,
                "data_fingerprint": protocol.metadata["data_fingerprint"], "precision": precision,
                "weights_sha256": _hash_file(checkpoint / "model.safetensors"),
                "config_sha256": _hash_file(checkpoint / "config.json")}
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache = cache_directory / f"{_signature(identity)}.npz"
    labels = rows["model"].map({label: i for i, label in enumerate(protocol.labels)}).to_numpy()
    if cache.exists():
        metadata = json.loads(cache.with_suffix(".json").read_text())
        if metadata["identity"] != identity:
            raise ValueError("Cached calibration logits have a different identity")
        with np.load(cache, allow_pickle=False) as values:
            if values["ids"].tolist() != rows["id"].tolist() or not np.array_equal(values["labels"], labels):
                raise ValueError("Cached calibration rows differ from inner validation")
            return values["logits"].copy(), labels, selection, _hash_file(cache)
    libraries = _libraries()
    _check_device(libraries, device, precision)
    model_class = libraries.AutoModel
    head = selection["config"].get("model_head", "standard")
    if head == "style":
        from .style_model import RobertaStyleForSequenceClassification
        model_class = RobertaStyleForSequenceClassification
    model = model_class.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
                                        use_safetensors=True, dtype=libraries.torch.float32)
    if [model.config.id2label.get(i) for i in range(len(protocol.labels))] != list(protocol.labels):
        raise ValueError("Selected checkpoint class order differs from the protocol")
    tokenizer = libraries.AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    dataset = TokenizedTexts(rows[["id", "text"]], tokenizer, selection["config"]["max_length"], model_head=head)
    loader = libraries.torch.utils.data.DataLoader(dataset, batch_size=selection["config"]["eval_batch_size"],
                                                   collate_fn=libraries.Collator(tokenizer=tokenizer), shuffle=False)
    model.to(device).eval()
    dtype = {"bf16": libraries.torch.bfloat16, "fp16": libraries.torch.float16}.get(precision)
    batches = []
    with (libraries.torch.inference_mode(),
          libraries.torch.autocast(device_type=device, dtype=dtype, enabled=dtype is not None)):
        for batch in loader:
            batches.append(model(**{key: value.to(device) for key, value in batch.items()}).logits.float().cpu().numpy())
    logits = np.concatenate(batches)
    observed = float(balanced_accuracy_score(labels, logits.argmax(axis=1)))
    if precision == selection["config"]["precision"] and abs(observed - selection["best_validation_balanced_accuracy"]) > 1e-12:
        raise ValueError("Selected checkpoint did not reproduce its validation score")
    np.savez(cache, logits=logits, labels=labels, ids=rows["id"].to_numpy(dtype=str))
    _write_json(cache.with_suffix(".json"), {"identity": identity, "validation_ba": observed,
                                           "selected_epoch": selection["best_epoch"]})
    del model, tokenizer
    gc.collect()
    if device == "cuda":
        libraries.torch.cuda.empty_cache()
    return logits, labels, selection, _hash_file(cache)


def validate_manifest(manifest, protocol):
    protocol.validate()
    if (manifest["version"] != 1 or manifest["protocol_id"] != protocol.protocol_id
            or manifest["data_fingerprint"] != protocol.metadata["data_fingerprint"]
            or manifest["labels"] != list(protocol.labels)):
        raise ValueError("Calibration manifest does not match the protocol")
    components = manifest["components"]
    source_ids = [item["source_run_id"] for item in components]
    weights = np.asarray([item["weight"] for item in components], dtype=float)
    if (not source_ids or len(set(source_ids)) != len(source_ids) or not np.isfinite(weights).all()
            or (weights <= 0).any() or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("Invalid calibration components or weights")
    if set(manifest["folds"]) != {str(fold) for fold in range(protocol.n_splits)}:
        raise ValueError("Calibration manifest must cover every fold")
    for fold, entries in manifest["folds"].items():
        if set(entries) != set(source_ids):
            raise ValueError("Calibration components differ across folds")
        for entry in entries.values():
            if sorted(entry["fit_prompt_ids"]) != sorted(protocol.metadata["inner_validation_prompts"][fold]):
                raise ValueError("Calibrator fit groups differ from inner validation")
            apply_calibration(np.zeros((1, len(protocol.labels))), entry["parameters"])


def fit_transfer(data, protocol, run_directories, cache_directory, output_directory, *, bias_penalty=0.01, device="cuda"):
    protocol.validate_frame(data)
    output_directory = Path(output_directory)
    if output_directory.exists():
        raise ValueError("Refusing to overwrite calibration artifacts")
    run_directories = [Path(path) for path in run_directories]
    if not run_directories or len(set(path.resolve() for path in run_directories)) != len(run_directories):
        raise ValueError("Provide unique completed encoder runs")
    source_ids, sources = [], []
    for directory in run_directories:
        info = json.loads((directory / "fold_0/run.json").read_text())
        source_ids.append(info["run_id"])
        frame = pd.read_csv(directory / "oof.csv", dtype={"id": str, "protocol_id": str}, keep_default_na=False)
        evaluate_predictions(data, frame, protocol)
        sources.append(frame.set_index("id"))
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Source run identities must be unique")
    manifest = {"version": 1, "protocol_id": protocol.protocol_id,
                "data_fingerprint": protocol.metadata["data_fingerprint"], "labels": list(protocol.labels),
                "fit_scope": "selected checkpoint inner validation; transferred to full-training refit",
                "bias_penalty": bias_penalty, "scipy_version": version("scipy"),
                "code_sha256": _hash_file(__file__),
                "components": [{"source_run_id": identity, "weight": 1 / len(source_ids)} for identity in source_ids],
                "folds": {}}
    frames = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        combined = np.zeros((len(split.test), len(protocol.labels)))
        manifest["folds"][str(fold)] = {}
        for directory, source_id, frame in zip(run_directories, source_ids, sources):
            info = json.loads((directory / f"fold_{fold}/run.json").read_text())
            if (info["status"] != "complete" or info["fold"] != fold or info["run_id"] != source_id
                    or info["protocol_id"] != protocol.protocol_id or info["labels"] != list(protocol.labels)
                    or info["data_fingerprint"] != protocol.metadata["data_fingerprint"]
                    or info["fit_partition"] != "outer_train"):
                raise ValueError("Incomplete or mixed source runs")
            partitions = json.loads((directory / f"fold_{fold}/partition_ids.json").read_text())
            if (sorted(partitions["train_full"]) != sorted(split.train_full["id"])
                    or sorted(partitions["test"]) != sorted(split.test["id"])):
                raise ValueError("Refit partitions differ from the protocol")
            logits, labels, selection, cache_hash = inner_logits(data, protocol, directory, fold, cache_directory, device=device)
            if selection["run_id"] != source_id:
                raise ValueError("Selected and refit checkpoints have different run identities")
            parameters = fit_calibration(logits, labels, bias_penalty)
            probabilities = frame.loc[split.test["id"], probability_columns(protocol.labels)].to_numpy()
            combined += calibrate_probabilities(probabilities, parameters) / len(source_ids)
            manifest["folds"][str(fold)][source_id] = {
                "parameters": parameters, "fit_ids": split.valid["id"].tolist(),
                "fit_prompt_ids": sorted(split.valid["prompt_id"].unique()), "cache_sha256": cache_hash,
                "selected_epoch": selection["best_epoch"]}
        frames.append(prediction_frame(split.test, combined, protocol.labels, fold=fold, protocol=protocol))
        print(f"Calibrated outer fold {fold}", flush=True)
    validate_manifest(manifest, protocol)
    predictions = pd.concat(frames, ignore_index=True)
    metrics = evaluate_predictions(data, predictions, protocol)
    metrics["mean_fold_balanced_accuracy"] = float(np.mean([item["balanced_accuracy"] for item in metrics["per_fold"]]))
    output_directory.mkdir(parents=True)
    predictions.to_csv(output_directory / "oof.csv", index=False)
    _write_json(output_directory / "metrics.json", metrics)
    _write_json(output_directory / "calibration.json", manifest)
    return metrics


def predict_calibrated(rows, protocol, manifest, checkpoints, *, device="cuda", batch_size=16, fold=None):
    validate_manifest(manifest, protocol)
    if fold is not None and fold not in range(protocol.n_splits):
        raise ValueError("Invalid outer fold")
    folds = list(range(protocol.n_splits)) if fold is None else [fold]
    weights = {item["source_run_id"]: item["weight"] for item in manifest["components"]}
    expected = {(source, number) for source in weights for number in folds}
    found = {}
    for path in checkpoints:
        path = Path(path)
        info = json.loads((path / "encoder.json").read_text())
        key = (info["run_id"], info["fold"])
        if key in found:
            raise ValueError("Duplicate calibrated checkpoint")
        found[key] = path
    if set(found) != expected:
        raise ValueError("Checkpoints do not match the required calibrated sources and folds")
    probabilities = np.zeros((len(rows), len(protocol.labels)))
    for (source, number), path in found.items():
        raw = predict_checkpoint(rows, protocol, path, device=device, batch_size=batch_size)
        parameters = manifest["folds"][str(number)][source]["parameters"]
        probabilities += weights[source] / len(folds) * calibrate_probabilities(raw, parameters)
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit")
    probe = commands.add_parser("probe")
    for command in (fit, probe):
        command.add_argument("--data", type=Path, required=True)
        command.add_argument("--runs", type=Path, nargs="+", required=True)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    fit.add_argument("--bias-penalty", type=float, default=0.01)
    probe.add_argument("--fold", type=int, default=0)
    infer = commands.add_parser("infer")
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument("--manifest", type=Path, required=True)
    infer.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--batch-size", type=int, default=16)
    for command in (fit, probe, infer):
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    if args.command == "probe":
        data = load_data(args.data)
        arrays = [inner_logits(data, protocol, run, args.fold, args.cache, device=args.device) for run in args.runs]
        labels = arrays[0][1]
        if any(not np.array_equal(values[1], labels) for values in arrays):
            raise ValueError("Calibration component labels differ")
        result = probe_calibration([values[0] for values in arrays], labels, protocol.split(data, args.fold).valid["prompt_id"])
        result["fold"] = args.fold
        args.output.parent.mkdir(parents=True, exist_ok=True)
        _write_json(args.output, result)
        print(json.dumps(result["selected"]))
    elif args.command == "fit":
        result = fit_transfer(load_data(args.data), protocol, args.runs, args.cache, args.output,
                              bias_penalty=args.bias_penalty, device=args.device)
        print(f"Mean-fold BA={result['mean_fold_balanced_accuracy']:.9f}; pooled BA={result['balanced_accuracy']:.9f}")
    else:
        rows = pd.read_csv(args.input, dtype=str, keep_default_na=False)
        if (not {"id", "text"}.issubset(rows.columns) or rows.empty or rows["id"].duplicated().any()
                or not rows[["id", "text"]].map(lambda value: bool(value.strip())).all().all()):
            raise ValueError("Inference requires unique nonempty IDs and texts")
        manifest = json.loads(args.manifest.read_text())
        probabilities = predict_calibrated(rows, protocol, manifest, args.checkpoints,
                                            device=args.device, batch_size=args.batch_size)
        result = pd.DataFrame({"id": rows["id"], "model": np.asarray(protocol.labels)[probabilities.argmax(axis=1)]})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
        print(f"Wrote {len(result)} calibrated predictions to {args.output}")


if __name__ == "__main__":
    main()
