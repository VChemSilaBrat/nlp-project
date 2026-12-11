"""Create and load the team's immutable prompt-grouped evaluation split."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

DATA_COLUMNS = ["id", "prompt_id", "text", "model"]


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def validate_data(data):
    if not set(DATA_COLUMNS).issubset(data.columns):
        raise ValueError(f"Training data must contain {DATA_COLUMNS}")
    if data.empty:
        raise ValueError("Training data is empty")
    for column in DATA_COLUMNS:
        if not data[column].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"Column {column!r} must contain nonempty strings")
    if data["id"].duplicated().any():
        raise ValueError("Training IDs must be unique")


def data_fingerprint(data):
    validate_data(data)
    return _digest(data[DATA_COLUMNS].sort_values("id").to_dict("records"))


def load_data(path):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    validate_data(data)
    return data


@dataclass
class FoldData:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    @property
    def train_full(self):
        """Outer-training data for a refit after inner validation selects the recipe."""
        return pd.concat([self.train, self.valid]).sort_index()


@dataclass
class Protocol:
    metadata: dict
    fold_by_prompt: dict[str, int]

    @property
    def labels(self):
        return tuple(self.metadata["labels"])

    @property
    def n_splits(self):
        return self.metadata["n_splits"]

    @property
    def protocol_id(self):
        return self.metadata["protocol_id"]

    def validate(self):
        payload = {key: value for key, value in self.metadata.items() if key != "protocol_id"}
        expected = _digest({"metadata": payload, "folds": self.fold_by_prompt})[:16]
        if self.protocol_id != expected:
            raise ValueError("Protocol ID mismatch: metadata or fold assignments changed")
        if self.metadata["version"] != 1 or self.n_splits < 2:
            raise ValueError("Unsupported protocol version or fold count")
        if len(self.labels) < 2 or len(set(self.labels)) != len(self.labels):
            raise ValueError("Protocol needs at least two unique labels")
        if set(self.fold_by_prompt.values()) != set(range(self.n_splits)):
            raise ValueError("Fold assignments must cover every fold")
        if len(self.fold_by_prompt) != self.metadata["n_prompts"]:
            raise ValueError("Prompt count does not match the protocol")
        for fold in range(self.n_splits):
            outer_train = {p for p, assigned in self.fold_by_prompt.items() if assigned != fold}
            inner_list = self.metadata["inner_validation_prompts"][str(fold)]
            inner = set(inner_list)
            if len(inner) != len(inner_list) or not inner or not inner < outer_train:
                raise ValueError(f"Invalid inner-validation groups for fold {fold}")

    def validate_frame(self, data):
        self.validate()
        if data_fingerprint(data) != self.metadata["data_fingerprint"]:
            raise ValueError("Training data differs from the frozen protocol dataset")

    def split(self, data, fold):
        self.validate_frame(data)
        if fold not in range(self.n_splits):
            raise ValueError(f"Unknown fold: {fold}")
        is_test = data["prompt_id"].map(self.fold_by_prompt).eq(fold)
        is_valid = data["prompt_id"].isin(self.metadata["inner_validation_prompts"][str(fold)])
        result = FoldData(data.loc[~is_test & ~is_valid].copy(),
                          data.loc[is_valid].copy(), data.loc[is_test].copy())
        for name in ("train", "valid", "test"):
            part = getattr(result, name)
            if set(part["model"]) != set(self.labels):
                raise ValueError(f"Fold {fold} {name} does not cover every label")
        return result


def build_protocol(data, source_sha256, *, seed=42, n_splits=5, inner_fraction=0.2, shuffle=True):
    validate_data(data)
    if not 0 < inner_fraction < 1:
        raise ValueError("inner_fraction must be between zero and one")
    if not 2 <= n_splits <= data["prompt_id"].nunique():
        raise ValueError("n_splits must be between two and the number of prompts")
    ordered = data.sort_values("id").reset_index(drop=True)
    folds = {}
    inner = {}
    splitter = GroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=seed if shuffle else None)
    for fold, (train_indices, test_indices) in enumerate(splitter.split(ordered, groups=ordered["prompt_id"])):
        folds.update({prompt: fold for prompt in ordered.iloc[test_indices]["prompt_id"].unique()})
        outer_train = ordered.iloc[train_indices]
        inner_split = GroupShuffleSplit(n_splits=1, test_size=inner_fraction,
                                       random_state=seed + fold + 1)
        _, validation_indices = next(inner_split.split(outer_train, groups=outer_train["prompt_id"]))
        inner[str(fold)] = sorted(outer_train.iloc[validation_indices]["prompt_id"].unique())
    metadata = {
        "version": 1,
        "seed": seed,
        "n_splits": n_splits,
        "inner_fraction": inner_fraction,
        "splitter": f"GroupKFold(shuffle={shuffle}); GroupShuffleSplit inner validation",
        "sklearn_version": sklearn_version,
        "source_sha256": source_sha256,
        "data_fingerprint": data_fingerprint(ordered),
        "n_rows": len(ordered),
        "n_prompts": len(folds),
        "labels": sorted(ordered["model"].unique()),
        "class_counts": {label: int(count) for label, count in ordered["model"].value_counts().sort_index().items()},
        "exact_duplicate_text_rows": int(ordered["text"].duplicated().sum()),
        "inner_validation_prompts": inner,
    }
    metadata["protocol_id"] = _digest({"metadata": metadata, "folds": folds})[:16]
    protocol = Protocol(metadata, folds)
    for fold in range(n_splits):
        protocol.split(ordered, fold)
    return protocol


def save_protocol(protocol, directory):
    protocol.validate()
    directory = Path(directory)
    if (directory / "metadata.json").exists() or (directory / "folds.csv").exists():
        existing = load_protocol(directory)
        if existing.protocol_id != protocol.protocol_id:
            raise ValueError("A different protocol already exists; choose a new directory")
        return
    directory.mkdir(parents=True, exist_ok=True)
    rows = [{"prompt_id": prompt, "fold": fold} for prompt, fold in sorted(protocol.fold_by_prompt.items())]
    pd.DataFrame(rows).to_csv(directory / "folds.csv", index=False)
    (directory / "metadata.json").write_text(json.dumps(protocol.metadata, indent=2, ensure_ascii=False) + "\n")


def load_protocol(directory="protocol"):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    assignments = pd.read_csv(directory / "folds.csv", dtype={"prompt_id": str}, keep_default_na=False)
    if set(assignments.columns) != {"prompt_id", "fold"} or assignments["prompt_id"].duplicated().any():
        raise ValueError("Invalid or duplicate prompt assignments")
    if not pd.api.types.is_integer_dtype(assignments["fold"]):
        raise ValueError("Fold assignments must be integers")
    protocol = Protocol(metadata, dict(zip(assignments["prompt_id"], assignments["fold"].map(int))))
    protocol.validate()
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("protocol"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true", help="Match unshuffled GroupKFold notebooks")
    args = parser.parse_args()
    data = load_data(args.data)
    protocol = build_protocol(data, hashlib.sha256(args.data.read_bytes()).hexdigest(), seed=args.seed,
                              shuffle=not args.no_shuffle)
    save_protocol(protocol, args.output)
    print(f"Protocol {protocol.protocol_id}: {len(data)} rows, {protocol.metadata['n_prompts']} prompts")
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        print(f"fold {fold}: train={len(split.train)}, valid={len(split.valid)}, test={len(split.test)}")


if __name__ == "__main__":
    main()
