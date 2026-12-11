"""Average complete OOF probability files using fixed, explicitly supplied weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import evaluate_predictions, prediction_frame, probability_columns
from .protocol import load_data, load_protocol


def blend_predictions(data, frames, protocol, weights=None):
    frames = list(frames)
    if not frames:
        raise ValueError("Provide at least one complete OOF file")
    weights = np.ones(len(frames), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if (weights.shape != (len(frames),) or not np.isfinite(weights).all()
            or (weights < 0).any() or weights.sum() <= 0):
        raise ValueError("Weights must be finite, nonnegative and match the OOF files")
    weights = weights / weights.sum()
    probabilities = np.zeros((len(data), len(protocol.labels)), dtype=float)
    for weight, frame in zip(weights, frames):
        evaluate_predictions(data, frame, protocol)
        aligned = frame.set_index("id").loc[data["id"], probability_columns(protocol.labels)]
        probabilities += weight * aligned.to_numpy()
    folds = data["prompt_id"].map(protocol.fold_by_prompt).to_numpy()
    return pd.concat([
        prediction_frame(data.loc[folds == fold], probabilities[folds == fold], protocol.labels,
                         fold=fold, protocol=protocol)
        for fold in range(protocol.n_splits)
    ], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite ensemble artifacts")
    data, protocol = load_data(args.data), load_protocol(args.protocol)
    frames = [pd.read_csv(path, dtype={"id": str, "protocol_id": str, "y_true": str, "y_pred": str},
                          keep_default_na=False) for path in args.predictions]
    blended = blend_predictions(data, frames, protocol, args.weights)
    scores = evaluate_predictions(data, blended, protocol)
    scores["mean_fold_balanced_accuracy"] = float(np.mean([row["balanced_accuracy"] for row in scores["per_fold"]]))
    weights = np.ones(len(frames)) if args.weights is None else np.asarray(args.weights, dtype=float)
    manifest = {"method": "fixed_probability_average", "protocol_id": protocol.protocol_id,
                "weights": (weights / weights.sum()).tolist(),
                "sources": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                            for path in args.predictions]}
    args.output.mkdir(parents=True)
    blended.to_csv(args.output / "oof.csv", index=False)
    for name, value in (("metrics.json", scores), ("manifest.json", manifest)):
        (args.output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    print(f"Mean-fold BA={scores['mean_fold_balanced_accuracy']:.9f}; pooled BA={scores['balanced_accuracy']:.9f}; macro-F1={scores['macro_f1']:.9f}")


if __name__ == "__main__":
    main()
