from pathlib import Path
import argparse
import pandas as pd
import hashlib
import json

FINGERPRINT = '1f250cfc910d338657232fae1f1ac1b70a090be1d1a393883146110c11ba47ad'

def load_data(path):
    data = pd.read_csv(path, dtype=str, keep_default_na=False)
    columns = ['id', 'prompt_id', 'text', 'model']
    if not set(columns).issubset(data.columns):
        raise ValueError('Expected Name That LLM training CSV')
    if not data.id.is_unique or data.duplicated(['prompt_id','model']).any():
        raise ValueError('Duplicate IDs or prompt/model pairs')
    digest = hashlib.sha256(json.dumps(data[columns].sort_values('id').to_dict('records'), sort_keys=True, ensure_ascii=False, separators=(',',':')).encode()).hexdigest()
    if digest != FINGERPRINT:
        raise ValueError('Training dataset fingerprint does not match the recorded experiment')
    return data

def arguments(description, *, folds=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--train', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    if folds:
        parser.add_argument('--folds', type=Path, default=Path('protocol/folds.csv'))
    return parser.parse_args()
