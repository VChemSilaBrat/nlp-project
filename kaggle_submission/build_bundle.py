"""Build a flat, hashed inference-only asset directory for a private Kaggle Dataset."""

import argparse
import json
import os
from pathlib import Path
import shutil

from .inference import file_hash, load_bundle


def build_bundle(run_directories, calibration_path, output, wheels, runtime_versions, owner, license_file):
    output = Path(output)
    if output.exists():
        raise ValueError("Refusing to overwrite a bundle")
    calibration = json.loads(Path(calibration_path).read_text())
    source_ids = {entry["source_run_id"] for entry in calibration["components"]}
    folds = {int(value) for value in calibration["folds"]}
    output.mkdir(parents=True)
    shared = {}
    models = []
    seen = set()
    expected_shared = None
    total_bytes = 0
    for run in map(Path, run_directories):
        for fold in sorted(folds):
            directory = run / f"fold_{fold}/model"
            info = json.loads((directory / "encoder.json").read_text())
            key = (info["run_id"], info["fold"])
            if (key in seen or key[0] not in source_ids or key[1] != fold or info["status"] != "complete"
                    or info["protocol_id"] != calibration["protocol_id"] or info["labels"] != calibration["labels"]
                    or info["data_fingerprint"] != calibration["data_fingerprint"]
                    or info["config"].get("model_head", "standard") != "standard"):
                raise ValueError("A model does not match the calibrated standard-encoder recipe")
            seen.add(key)
            current = {name: file_hash(directory / name) for name in ("config.json", "tokenizer.json", "tokenizer_config.json")}
            if expected_shared is None:
                expected_shared = current
                for name, digest in current.items():
                    shutil.copy2(directory / name, output / name)
                    shared[name] = digest
            elif current != expected_shared:
                raise ValueError("Models do not share identical configuration and tokenization")
            filename = f"model-{len(models):02d}.safetensors"
            source = directory / "model.safetensors"
            try:
                os.link(source, output / filename)
            except OSError:
                shutil.copy2(source, output / filename)
            digest = file_hash(output / filename)
            total_bytes += source.stat().st_size
            models.append({"file": filename, "source_run_id": key[0], "fold": fold,
                           "sha256": digest, "bytes": source.stat().st_size})
    if seen != {(source, fold) for source in source_ids for fold in folds}:
        raise ValueError("Bundle does not cover all calibration members")
    for source, name in ((Path(calibration_path), "calibration.json"),
                         (Path(__file__).with_name("inference.py"), "inference.py"),
                         (Path(license_file), "LICENSE-roberta.txt")):
        shutil.copy2(source, output / name)
        shared[name] = file_hash(output / name)
    runtime = json.loads(Path(runtime_versions).read_text())
    wheel_hashes = {}
    for wheel in sorted(Path(wheels).glob("*.whl")):
        shutil.copy2(wheel, output / wheel.name)
        wheel_hashes[wheel.name] = file_hash(output / wheel.name)
    if not wheel_hashes:
        raise ValueError("No offline runtime wheels supplied")
    bundle = {"version": 1, "competition": "name-that-llm", "protocol_id": calibration["protocol_id"],
              "data_fingerprint": calibration["data_fingerprint"], "labels": calibration["labels"],
              "max_length": 512, "config_file": "config.json", "shared_files": shared, "models": models,
              "runtime": {"wheels": wheel_hashes, "python_minor": "3.13", "packages": runtime,
                           "from_image": ["torch", "numpy", "pandas", "pyarrow"]},
              "total_weight_bytes": total_bytes}
    import hashlib
    bundle["bundle_id"] = hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    (output / "nlp-calibrated-bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    description = ("Private inference assets for the HSE Name That LLM project: ten unchanged RoBERTa-base refits "
                   "and inner-validation temperature/class-bias calibration. Underlying RoBERTa weights are MIT licensed; "
                   "see LICENSE-roberta.txt and https://huggingface.co/FacebookAI/roberta-base. "
                   "Runtime wheels retain their included third-party licenses. Project-specific artifacts are private; "
                   "no CC0 relicensing is intended. Competition data were used for training under their stated CC BY-SA 4.0 terms. "
                   "This dataset does not include raw competition data, optimizer states, OOF labels or credentials.")
    metadata = {"id": f"{owner}/nlp-calibrated-roberta-assets-20261208",
                "title": "NLP Calibrated Roberta Assets 20261208", "isPrivate": True,
                "licenses": [{"name": "other"}], "description": description,
                "subtitle": "Private calibrated encoder inference assets"}
    (output / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (output / "README.txt").write_text(description + "\n\nBundle: " + bundle["bundle_id"] +
        "\nPublic Kaggle score is not included. CV pooled balanced accuracy: 0.3685831469052946.\n")
    load_bundle(output)
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--runtime-versions", type=Path, required=True)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--license-file", type=Path, required=True)
    args = parser.parse_args()
    bundle = build_bundle(args.runs, args.calibration, args.output, args.wheels, args.runtime_versions, args.owner, args.license_file)
    print(json.dumps({key: bundle[key] for key in ("bundle_id", "total_weight_bytes", "protocol_id")}, indent=2))


if __name__ == "__main__":
    main()
