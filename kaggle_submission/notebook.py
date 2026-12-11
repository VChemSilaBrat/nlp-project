"""Generate the private offline Kaggle notebook for an immutable model dataset."""

import argparse
import json
from pathlib import Path

import nbformat


DEFAULT_TITLE = "Name That LLM Calibrated GPU 20261208"


def make_notebook(owner, dataset, folder, *, title=DEFAULT_TITLE, machine="NvidiaL4X1"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    bootstrap = r'''import hashlib, json, os, subprocess, sys
from pathlib import Path

manifests = list(Path('/kaggle/input').rglob('nlp-calibrated-bundle.json'))
assert len(manifests) == 1, f'Expected one model bundle, found {len(manifests)}'
assets = manifests[0].parent
bundle = json.loads(manifests[0].read_text())
expected_python = tuple(map(int, bundle['runtime']['python_minor'].split('.')))
assert sys.version_info[:2] == expected_python, (sys.version, expected_python)
runtime = Path('/kaggle/temp/nlp-submit-runtime')
runtime.mkdir(parents=True, exist_ok=True)
vendor = runtime / 'vendor'
pip_temp = runtime / 'pip-temp'
pip_temp.mkdir(exist_ok=True)
wheels = []
for name, digest in bundle['runtime']['wheels'].items():
    assert Path(name).name == name and name.endswith('.whl')
    path = assets / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    wheels.append(str(path))
install_env = dict(os.environ, TMPDIR=str(pip_temp), PIP_CONFIG_FILE='/dev/null')
subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-cache-dir',
                '--upgrade', '--target', str(vendor), *wheels], check=True, env=install_env)
run_env = dict(os.environ, PYTHONPATH=str(vendor), CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_PROGRESS_BARS='1', TMPDIR=str(pip_temp))
print('Bundle:', bundle['bundle_id'], 'models:', len(bundle['models']))
'''
    audit = r'''import numpy as np
import pandas as pd

# Synthetic cases check package/runtime parity without reading competition training data.
audit_output = runtime / 'audit.parquet'
audit_probabilities = runtime / 'audit.npy'
audit_work = runtime / 'audit-work'
subprocess.run([sys.executable, str(assets / 'inference.py'), '--assets', str(assets),
                '--input', str(assets / bundle['audit']['inputs']), '--output', str(audit_output),
                '--probabilities', str(audit_probabilities), '--work-dir', str(audit_work),
                '--device', 'auto', '--precision', 'auto', '--batch-size', '16', '--threads', '4'],
               check=True, env=run_env)
observed = np.load(audit_probabilities, allow_pickle=False)
expected = np.load(assets / bundle['audit']['reference'], allow_pickle=False)
audit_info = json.loads((audit_work / 'runtime-audit.json').read_text())
assert observed.shape == expected.shape
maximum_error = float(np.max(np.abs(observed - expected)))
tolerance = bundle['audit']['absolute_tolerance'][audit_info['precision']]
assert maximum_error <= tolerance, (maximum_error, tolerance)
audit_info['synthetic_max_probability_difference'] = maximum_error
audit_info['synthetic_tolerance'] = tolerance
audit_info['synthetic_argmax_agreement'] = float(np.mean(observed.argmax(1) == expected.argmax(1)))
Path('/kaggle/working/deployment-audit.json').write_text(json.dumps(audit_info, indent=2))
print('Synthetic package/runtime audit:', json.dumps(audit_info))
'''
    inference = r'''test_path = Path('/kaggle/input/competitions/name-that-llm/test.csv')
if not test_path.exists():
    test_path = Path('/kaggle/input/name-that-llm/test.csv')
assert test_path.is_file(), 'Competition test.csv is not mounted'
output = Path('/kaggle/working/submission.parquet')
prediction_work = runtime / 'prediction-work'
subprocess.run([sys.executable, str(assets / 'inference.py'), '--assets', str(assets),
                '--input', str(test_path), '--output', str(output), '--work-dir', str(prediction_work),
                '--device', 'auto', '--precision', 'auto', '--batch-size', '16', '--threads', '4'],
               check=True, env=run_env)
test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
submission = pd.read_parquet(output)
assert submission.columns.tolist() == ['id', 'model']
assert submission['id'].tolist() == test['id'].tolist()
assert submission['id'].is_unique and not submission.isna().any().any()
assert set(submission['model']) <= set(bundle['labels'])
prediction_audit = json.loads((prediction_work / 'runtime-audit.json').read_text())
prediction_audit['submission_rows'] = len(submission)
prediction_audit['submission_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
Path('/kaggle/working/prediction-audit.json').write_text(json.dumps(prediction_audit, indent=2))
print('Submission validated:', json.dumps(prediction_audit))
'''
    notebook = nbformat.v4.new_notebook(cells=[
        nbformat.v4.new_markdown_cell(
            "# Name That LLM — calibrated RoBERTa ensemble\n\n"
            "Private submission of ten frozen encoder refits with inner-validation temperature/class-bias calibration. "
            "All assets and runtime wheels are attached; inference uses no network, test labels or peer-test balancing. "
            "The public test is only an example; the row count is read from the mounted test file at execution time."),
        nbformat.v4.new_code_cell(bootstrap), nbformat.v4.new_code_cell(audit), nbformat.v4.new_code_cell(inference),
    ])
    notebook.metadata.kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
    notebook.metadata.language_info = {"name": "python"}
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, "notebook-cell", "exec")
    nbformat.write(notebook, folder / "submission.ipynb")
    slug = title.lower().replace(" ", "-")
    metadata = {"id": f"{owner}/{slug}", "title": title, "code_file": "submission.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": machine != "cpu", "enable_tpu": False, "enable_internet": False,
                "dataset_sources": [dataset], "competition_sources": ["name-that-llm"],
                "kernel_sources": [], "model_sources": []}
    if machine != "cpu":
        metadata["machine_shape"] = machine
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--machine", default="NvidiaL4X1")
    parser.add_argument("--title", default=DEFAULT_TITLE)
    args = parser.parse_args()
    print(json.dumps(make_notebook(args.owner, args.dataset, args.output, title=args.title, machine=args.machine), indent=2))


if __name__ == "__main__":
    main()
