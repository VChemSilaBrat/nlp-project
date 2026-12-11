"""Compare aligned complete OOF files with a paired prompt-group bootstrap."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import evaluate_predictions
from .protocol import load_data, load_protocol


def compare_predictions(data, baseline, candidate, protocol, *, resamples=10000, seed=42):
    if type(resamples) is not int or resamples <= 0:
        raise ValueError("resamples must be a positive integer")
    data = data.sort_values("id").reset_index(drop=True)
    scores, predicted = {}, {}
    for name, frame in (("baseline", baseline), ("candidate", candidate)):
        scores[name] = evaluate_predictions(data, frame, protocol)
        scores[name]["mean_fold_balanced_accuracy"] = float(np.mean(
            [row["balanced_accuracy"] for row in scores[name]["per_fold"]]))
        predicted[name] = frame.set_index("id").loc[data["id"], "y_pred"].to_numpy()
    group_codes, groups = pd.factorize(data["prompt_id"], sort=True)
    mapping = {label: i for i, label in enumerate(protocol.labels)}
    labels = data["model"].map(mapping).to_numpy()
    support = np.zeros((len(groups), len(protocol.labels)), dtype=np.int64)
    np.add.at(support, (group_codes, labels), 1)
    correct = {}
    for name, values in predicted.items():
        counts = np.zeros_like(support)
        np.add.at(counts, (group_codes, labels), values == data["model"].to_numpy())
        correct[name] = counts
    weights = np.random.default_rng(seed).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)), size=resamples)
    sampled_support = weights @ support
    if (sampled_support == 0).any():
        raise ValueError("Some group-bootstrap samples lack a class")
    delta = ((weights @ (correct["candidate"] - correct["baseline"])) / sampled_support).mean(axis=1)
    return {
        "protocol_id": protocol.protocol_id, "n_rows": len(data), "n_prompts": len(groups),
        "models": scores,
        "mean_fold_ba_difference": scores["candidate"]["mean_fold_balanced_accuracy"] - scores["baseline"]["mean_fold_balanced_accuracy"],
        "pooled_ba_difference": scores["candidate"]["balanced_accuracy"] - scores["baseline"]["balanced_accuracy"],
        "paired_prompt_bootstrap": {"resamples": resamples, "seed": seed,
                                    "pooled_ba_difference_95ci": np.quantile(delta, [0.025, 0.975]).tolist()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    def read(path):
        return pd.read_csv(path, dtype={"id": str, "protocol_id": str, "y_true": str, "y_pred": str},
                           keep_default_na=False)
    result = compare_predictions(load_data(args.data), read(args.baseline), read(args.candidate),
                                 load_protocol(args.protocol), resamples=args.resamples, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Mean-fold BA gain: {100 * result['mean_fold_ba_difference']:.4f} percentage points")
    print(f"Paired prompt 95% CI for pooled BA difference: {result['paired_prompt_bootstrap']['pooled_ba_difference_95ci']}")


if __name__ == "__main__":
    main()
