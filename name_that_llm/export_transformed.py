"""Export transformed views of train.csv with a SHA-256 manifest for frozen encoder inference."""

import argparse
import hashlib
import json
from pathlib import Path

from .protocol import load_data
from .transforms import PERTURBATION_NAMES, TRANSFORMATION_SLUGS, apply_transformation, transformation_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/transformed-views-for-encoder"))
    parser.add_argument("--names", nargs="+", default=list(PERTURBATION_NAMES))
    args = parser.parse_args()

    data = load_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    cov = transformation_coverage(data["text"], names=["Original", *args.names])
    cov.to_csv(args.output / "coverage.csv", index=False)

    manifest = {"source_rows": len(data), "views": []}
    for name in args.names:
        slug = TRANSFORMATION_SLUGS[name]
        out_path = args.output / f"train_{slug}.csv"
        frame = data[["id", "prompt_id"]].copy()
        frame["text"] = apply_transformation(data["text"], name)
        frame.to_csv(out_path, index=False)
        manifest["views"].append({
            "transformation": name,
            "slug": slug,
            "file": out_path.name,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
        })
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Exported {len(args.names)} transformed CSVs + manifest to {args.output}")


if __name__ == "__main__":
    main()
