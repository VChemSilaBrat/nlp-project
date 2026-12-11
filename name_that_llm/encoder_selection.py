"""Select epochs on inner validation, refit from pretrained weights, and score outer folds."""

import argparse
from dataclasses import asdict, replace
import gc
import json
from pathlib import Path

import numpy as np

from .encoder import (TokenizedTexts, _check_device, _libraries, _load_base, _run_metadata,
                      _signature, _write_json, collect_oof, load_config, make_trainer,
                      probabilities_from_logits, training_plan)
from .evaluation import evaluate_predictions, prediction_frame
from .protocol import load_data, load_protocol


def selection_identity(protocol, config):
    info = _run_metadata(protocol, config)
    info.pop("run_id")
    info["training_strategy"] = "inner_epoch_selection_then_fresh_outer_train_refit"
    # Source hashes identify the implementation; documentation-only commits do not change a run.
    info["run_id"] = _signature({key: value for key, value in info.items() if key != "git_revision"})
    return info


def _cleanup(config):
    gc.collect()
    if config.device == "cuda":
        _libraries().torch.cuda.empty_cache()


def select_epochs(data, protocol, config, fold, run_directory):
    """This stage never tokenizes or predicts outer-test texts."""
    training_plan(data, protocol, config, [fold])
    _check_device(_libraries(), config.device, config.precision)
    directory = Path(run_directory) / f"fold_{fold}" / "selection"
    info = selection_identity(protocol, config)
    selected = directory / "selection.json"
    if selected.exists():
        result = json.loads(selected.read_text())
        if result["run_id"] != info["run_id"] or result["fold"] != fold:
            raise ValueError("Saved selection uses a different recipe, protocol or fold")
        return result
    if directory.exists():
        raise ValueError(f"Incomplete selection exists; choose a new run: {directory}")
    directory.mkdir(parents=True)
    split = protocol.split(data, fold)
    model, tokenizer = _load_base(config, protocol.labels, config.seed + fold)
    train = TokenizedTexts(split.train, tokenizer, config.max_length, protocol.labels, model_head=config.model_head)
    valid = TokenizedTexts(split.valid, tokenizer, config.max_length, protocol.labels, model_head=config.model_head)
    _write_json(directory / "partition_ids.json", {"train": train.ids, "valid": valid.ids})
    trainer = make_trainer(model, tokenizer, train, valid, protocol.labels, config,
                           directory / "checkpoints", config.seed + fold)
    trainer.train()
    if (trainer.state.best_model_checkpoint is None or trainer.state.best_metric is None
            or not np.isfinite(trainer.state.best_metric)):
        raise RuntimeError("Inner validation did not select a checkpoint")
    best_state = json.loads((Path(trainer.state.best_model_checkpoint) / "trainer_state.json").read_text())
    best_epoch = float(best_state["epoch"])
    if not best_epoch.is_integer() or not 1 <= best_epoch <= config.epochs:
        raise ValueError("Epoch selection requires a completed integer epoch")
    result = {**info, "fold": fold, "best_epoch": int(best_epoch),
              "best_validation_balanced_accuracy": float(trainer.state.best_metric),
              "best_checkpoint": str(Path(trainer.state.best_model_checkpoint).resolve()),
              "history": trainer.state.log_history,
              "train_rows": len(train), "validation_rows": len(valid),
              "outer_test_evaluated": False}
    _write_json(selected, result)
    del model, trainer
    _cleanup(config)
    return result


def refit_and_predict(data, protocol, config, fold, run_directory):
    training_plan(data, protocol, config, [fold])
    _check_device(_libraries(), config.device, config.precision)
    directory = Path(run_directory) / f"fold_{fold}"
    selected = json.loads((directory / "selection/selection.json").read_text())
    info = selection_identity(protocol, config)
    if selected["run_id"] != info["run_id"] or selected["fold"] != fold:
        raise ValueError("Selection and refit identities differ")
    if (directory / "run.json").exists() or (directory / "model").exists():
        raise ValueError("Refusing to overwrite a started refit")
    epochs = selected["best_epoch"]
    if type(epochs) is not int or not 1 <= epochs <= config.epochs:
        raise ValueError("Invalid selected epoch count")
    fit_config = replace(config, epochs=epochs)
    info.update({"fold": fold, "fold_seed": config.seed + fold, "status": "running",
                 "fit_partition": "outer_train", "checkpoint_selection": "inner_validation",
                 "selected_epochs": epochs, "fit_config": asdict(fit_config),
                 "best_validation_balanced_accuracy": selected["best_validation_balanced_accuracy"],
                 "max_length": config.max_length})
    _write_json(directory / "run.json", info)
    try:
        split = protocol.split(data, fold)
        # Re-initialize from the pinned base. No validation-selected weights carry into refit.
        model, tokenizer = _load_base(fit_config, protocol.labels, config.seed + fold)
        train = TokenizedTexts(split.train_full, tokenizer, config.max_length, protocol.labels, model_head=config.model_head)
        test = TokenizedTexts(split.test, tokenizer, config.max_length, model_head=config.model_head)
        _write_json(directory / "partition_ids.json", {"train_full": train.ids, "test": test.ids})
        _write_json(directory / "tokenization.json", {"train_full": train.stats, "test": test.stats})
        trainer = make_trainer(model, tokenizer, train, None, protocol.labels, fit_config,
                               directory / "refit", config.seed + fold)
        training_result = trainer.train()
        model_directory = directory / "model"
        trainer.save_model(model_directory)
        tokenizer.save_pretrained(model_directory)
        probabilities = probabilities_from_logits(trainer.predict(test).predictions, len(protocol.labels))
        predictions = prediction_frame(split.test, probabilities, protocol.labels, fold=fold, protocol=protocol)
        scores = evaluate_predictions(data, predictions, protocol, fold=fold)
        predictions.to_csv(directory / "oof.csv", index=False)
        _write_json(directory / "metrics.json", scores)
        info.update({"status": "complete", "training_metrics": training_result.metrics})
        _write_json(model_directory / "encoder.json", info)
        _write_json(directory / "run.json", info)
        del model, trainer
        _cleanup(config)
        return scores
    except Exception as exc:
        info.update({"status": "failed", "error_type": type(exc).__name__})
        _write_json(directory / "run.json", info)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "refit", "run", "collect"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    data, protocol, config = load_data(args.data), load_protocol(args.protocol), load_config(args.config)
    training_plan(data, protocol, config, args.folds)
    if args.stage == "collect":
        scores = collect_oof(data, protocol, args.output)
        mean = float(np.mean([row["balanced_accuracy"] for row in scores["per_fold"]]))
        print(f"OOF BA={scores['balanced_accuracy']:.6f}; mean fold BA={mean:.6f}", flush=True)
        return
    for fold in args.folds:
        if args.stage in ("select", "run"):
            selected = select_epochs(data, protocol, config, fold, args.output)
            print(f"fold {fold}: selected epoch {selected['best_epoch']}, "
                  f"inner BA={selected['best_validation_balanced_accuracy']:.6f}", flush=True)
        if args.stage in ("refit", "run"):
            scores = refit_and_predict(data, protocol, config, fold, args.output)
            print(f"fold {fold}: outer BA={scores['balanced_accuracy']:.6f}", flush=True)


if __name__ == "__main__":
    main()
