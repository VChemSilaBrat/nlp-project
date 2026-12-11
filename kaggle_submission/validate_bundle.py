"""Compare a bundle with original CPU inference and attach synthetic runtime checks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inference import file_hash, load_bundle, predict
from name_that_llm.calibration import predict_calibrated
from name_that_llm.protocol import load_protocol


def validate_bundle(assets, runs, protocol_path, output):
    assets, output = Path(assets), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    bundle, manifest = load_bundle(assets)
    checkpoints = {}
    for run in map(Path, runs):
        for fold in manifest["folds"]:
            path = run / f"fold_{fold}/model"
            info = json.loads((path / "encoder.json").read_text())
            key = (info["run_id"], int(info["fold"]))
            if key in checkpoints:
                raise ValueError("Duplicate source/fold checkpoint")
            checkpoints[key] = path
    expected = {(m["source_run_id"], m["fold"]) for m in bundle["models"]}
    if set(checkpoints) != expected:
        raise ValueError("Reference checkpoints differ from bundle members")
    for entry in bundle["models"]:
        source = checkpoints[(entry["source_run_id"], entry["fold"])]
        if file_hash(source / "model.safetensors") != entry["sha256"]:
            raise ValueError("Reference and bundled weights differ")
    texts = [
        "The river bends beyond the old bridge. At dusk, the village grows quiet and the windows begin to glow.",
        "We compare two algorithms by counting the operations they perform. A linear scan visits each item once, so its running time grows with the input size.",
        "A careful experiment separates observations from explanations. Repeating the measurement helps reveal which patterns persist and which arise from noise.",
        "“A useful distinction,” she said, “is between uncertainty and ignorance”—and she added a small note: neither disappears merely because a number looks precise.",
        "First, collect the records.\n- Check their identifiers.\n- Preserve the original order.\nFinally, write a reproducible result.",
        "",
        "A scientist records the measurements, checks the instruments, compares the observations, and explains the uncertainty. " * 50,
        "If x equals 2 and y equals 3, their sum is 5. The example is simple; the same method applies to a larger collection of values.",
    ]
    rows = pd.DataFrame({"id": [f"audit-{i:02d}" for i in range(len(texts))], "text": texts})
    reference = predict_calibrated(rows, load_protocol(protocol_path), manifest,
                                   list(checkpoints.values()), device="cpu", batch_size=16)
    packaged, runtime = predict(rows, assets, output / "runtime", device="cpu", precision="fp32",
                                batch_size=16, threads=8)
    np.testing.assert_allclose(packaged, reference, atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(packaged.argmax(1), reference.argmax(1))
    rows.to_csv(assets / "audit-inputs.csv", index=False)
    np.save(assets / "audit-reference.npy", reference, allow_pickle=False)
    bundle["audit"] = {"inputs": "audit-inputs.csv", "reference": "audit-reference.npy",
                       "reference_precision": "cpu-fp32", "rows": len(rows), "synthetic_only": True,
                       "absolute_tolerance": {"fp32": 0.0001, "fp16": 0.005, "bf16": 0.02}}
    for name in ("audit-inputs.csv", "audit-reference.npy"):
        bundle["shared_files"][name] = file_hash(assets / name)
    old_id = bundle.pop("bundle_id")
    bundle["bundle_id"] = hashlib.sha256(json.dumps(bundle, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    (assets / "nlp-calibrated-bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    readme = assets / "README.txt"
    readme.write_text(readme.read_text().replace("Bundle: " + old_id, "Bundle: " + bundle["bundle_id"]))
    record = {"status": "passed", "bundle_id": bundle["bundle_id"], "rows": len(rows),
              "models": len(checkpoints), "max_probability_difference": float(np.max(np.abs(packaged - reference))),
              "predicted_labels_identical": True, "source_weight_hashes_match": True,
              "synthetic_only": True, "runtime": runtime}
    (output / "validation.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(validate_bundle(args.assets, args.runs, args.protocol, args.output), indent=2))


if __name__ == "__main__":
    main()
