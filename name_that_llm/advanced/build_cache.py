"""Build the historical 149-column feature cache locally from extracted features."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from name_that_llm.classical_features import extract_features
from name_that_llm.linguistic.common import load_data


def build(train, syntax, semantic, protocol, classical, out):
    data = load_data(train)
    groups = json.loads(Path(__file__).with_name('feature_groups.json').read_text())
    meta = json.loads((protocol / 'metadata.json').read_text())
    assert meta['protocol_id'] == '80f87eb441971756'
    foldmap = pd.read_csv(protocol / 'folds.csv', dtype={'prompt_id': str}).set_index('prompt_id').fold
    result = data[['id', 'prompt_id', 'model']].copy()
    result['fold'] = result.prompt_id.map(foldmap)
    assert result.fold.notna().all()
    old = pd.DataFrame([extract_features(t) for t in data.text])
    # The archived experiments used 62 columns before removal of three constants.
    old['newline_ratio'] = [t.count('\n') / max(len(t), 1) for t in data.text]
    old['punct_#'] = [t.count('#') / max(len(t), 1) for t in data.text]
    import re
    old['word_indeed'] = [w.count('indeed') / max(len(w), 1) for w in (re.findall(r'\b\w+\b', t.lower()) for t in data.text)]
    old = old.add_prefix('old_')
    def aligned(path):
        frame = pd.read_csv(path, dtype={'id': str, 'prompt_id': str, 'model': str}).set_index('id')
        assert frame.index.is_unique and set(frame.index) == set(data.id)
        frame = frame.loc[data.id].reset_index(drop=True)
        assert np.array_equal(frame.model, data.model) and np.array_equal(frame.prompt_id, data.prompt_id)
        return frame
    syn = aligned(syntax)
    sem = aligned(semantic).add_prefix('sem_')
    matrix = pd.concat([old, syn.drop(columns=['prompt_id', 'model']), sem.drop(columns=['sem_prompt_id', 'sem_model'])], axis=1)
    result = pd.concat([result, matrix[groups['extended']]], axis=1)
    assert result.shape == (2699, 153)
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / 'features.csv', index=False)
    (out / 'groups.json').write_text(json.dumps(groups, indent=2))
    shutil.copyfile(protocol / 'metadata.json', out / 'metadata.json')
    for name in ['combined_tuned', 'style', 'ensemble']:
        shutil.copyfile(classical / name / 'oof.csv', out / f'{name}.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['train', 'syntax', 'semantic', 'out']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path('protocol'))
    parser.add_argument('--classical', type=Path, default=Path('results/classical'))
    args = parser.parse_args()
    build(args.train, args.syntax, args.semantic, args.protocol, args.classical, args.out)


if __name__ == '__main__':
    main()
