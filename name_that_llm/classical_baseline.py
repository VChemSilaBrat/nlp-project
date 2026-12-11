"""Reproduce Anna's combined word/character TF-IDF baseline on frozen prompt folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .encoder import _write_json
from .evaluation import evaluate_predictions, prediction_frame
from .protocol import load_data, load_protocol


def make_pipeline(c=50.0):
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                     lowercase=False, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2,
                                     lowercase=False, sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(C=c, max_iter=1000, random_state=42)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--c", type=float, default=50.0)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite baseline artifacts")
    data, protocol = load_data(args.data), load_protocol(args.protocol)
    protocol.validate_frame(data)
    args.output.mkdir(parents=True)
    frames = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        model = make_pipeline(args.c)
        model.fit(split.train_full["text"], split.train_full["model"])
        frame = prediction_frame(split.test, model.predict_proba(split.test["text"]), model.classes_,
                                 fold=fold, protocol=protocol)
        scores = evaluate_predictions(data, frame, protocol, fold=fold)
        frame.to_csv(args.output / f"fold_{fold}.csv", index=False)
        print(f"fold {fold}: BA={scores['balanced_accuracy']:.9f}", flush=True)
        frames.append(frame)
    oof = pd.concat(frames, ignore_index=True)
    scores = evaluate_predictions(data, oof, protocol)
    scores["mean_fold_balanced_accuracy"] = float(np.mean([row["balanced_accuracy"] for row in scores["per_fold"]]))
    scores["C"] = args.c
    scores["fit_partition"] = "outer_train"
    oof.to_csv(args.output / "oof.csv", index=False)
    _write_json(args.output / "metrics.json", scores)
    print(f"mean fold BA={scores['mean_fold_balanced_accuracy']:.12f}; "
          f"pooled OOF BA={scores['balanced_accuracy']:.12f}", flush=True)


if __name__ == "__main__":
    main()
