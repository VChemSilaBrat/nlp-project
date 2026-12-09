"""Run TF-IDF ablations on the frozen team folds.
Usage: python -m name_that_llm.tfidf_ablation --data train.csv --output outputs/tfidf-ablation
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/tfidf-ablation'))
    args = parser.parse_args()
    train = pd.read_csv(args.data, dtype=str, keep_default_na=False)

    import re
    import unicodedata
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    def no_markdown(text):
        # Keep visible link text, remove link destinations
        text = re.sub(r'!?\[([^\]\n]*)\]\([^)\n]*\)', r'\1', text)
        # Remove fenced code markers, keep the code
        text = re.sub(r'(?m)^[ \t]*(`{3,}|~{3,})[^\n]*$', '', text)
        # Remove headings, quotes, list markers and horizontal rules
        text = re.sub(r'(?m)^[ \t]*(?:#{1,6}[ \t]+|(?:>[ \t]*)+|[-+*][ \t]+|\d+[.)][ \t]+)', '', text)
        text = re.sub(r'(?m)^[ \t]*(?:[-*_][ \t]*){3,}$', '', text)
        # Remove paired emphasis and inline code markers, preserve contents
        for marker in ('**', '__', '~~', '*', '_', '`'):
            m = re.escape(marker)
            text = re.sub(m + r'([^\n]+?)' + m, r'\1', text)
        return text

    def no_punctuation(text):
        return ''.join(' ' if unicodedata.category(c).startswith('P') else c
                       for c in text)

    def no_em_dash(text):
        return text.replace('—', ' ')

    def normalize_apostrophes(text):
        return text.translate(str.maketrans({'’': "'", '‘': "'", 'ʼ': "'"}))

    def no_stopwords(text):
        # Preserve case and punctuation outside removed word tokens
        return re.sub(r"\b\w+\b", lambda m: '' if m.group().lower() in ENGLISH_STOP_WORDS
                      else m.group(), text)

    def combined_normalization(text):
        return no_punctuation(no_markdown(text)).lower()

    transformations = {
        'Original': lambda x: x,
        'No Markdown': no_markdown,
        'No punctuation': no_punctuation,
        'No em dash': no_em_dash,
        'Normalized apostrophes': normalize_apostrophes,
        'Lowercase': str.lower,
        'No stopwords': no_stopwords,
        'Combined normalization': combined_normalization
    }

    texts = {name: train['text'].map(fn) for name, fn in transformations.items()}


    from sklearn.pipeline import Pipeline, FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    final_tfidf = Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(
                analyzer='word',
                ngram_range=(1, 2),
                min_df=2,
                lowercase=False,
                sublinear_tf=True
            )),
            ('char', TfidfVectorizer(
                analyzer='char',
                ngram_range=(2, 5),
                min_df=2,
                lowercase=False,
                sublinear_tf=True
            ))
        ])),
        ('clf', LogisticRegression(
            C=5,
            max_iter=1000,
            random_state=42
        ))
    ])

    from sklearn.base import clone
    from sklearn.metrics import balanced_accuracy_score, f1_score

    import hashlib
    import json

    # Exact prompt assignments from protocol/folds.csv
    PROMPTS_BY_FOLD = {
        0: ['p009', 'p012', 'p018', 'p019', 'p026', 'p029', 'p030', 'p031', 'p036', 'p045', 'p055', 'p056', 'p064', 'p068', 'p069', 'p073', 'p076', 'p078', 'p082', 'p104', 'p108', 'p110', 'p118', 'p127', 'p128', 'p131', 'p132', 'p141', 'p143', 'p145'],
        1: ['p000', 'p004', 'p010', 'p011', 'p015', 'p016', 'p022', 'p027', 'p028', 'p032', 'p040', 'p042', 'p044', 'p051', 'p060', 'p065', 'p066', 'p067', 'p075', 'p081', 'p085', 'p086', 'p096', 'p105', 'p109', 'p122', 'p133', 'p137', 'p142', 'p146'],
        2: ['p005', 'p007', 'p023', 'p024', 'p025', 'p033', 'p034', 'p035', 'p039', 'p043', 'p047', 'p049', 'p053', 'p062', 'p070', 'p077', 'p080', 'p084', 'p093', 'p094', 'p095', 'p097', 'p101', 'p111', 'p113', 'p114', 'p117', 'p123', 'p138', 'p148'],
        3: ['p002', 'p003', 'p006', 'p008', 'p013', 'p017', 'p038', 'p046', 'p050', 'p054', 'p059', 'p061', 'p063', 'p072', 'p079', 'p083', 'p089', 'p098', 'p100', 'p112', 'p115', 'p119', 'p120', 'p125', 'p126', 'p134', 'p135', 'p136', 'p139', 'p147'],
        4: ['p001', 'p014', 'p020', 'p021', 'p037', 'p041', 'p048', 'p052', 'p057', 'p058', 'p071', 'p074', 'p087', 'p088', 'p090', 'p091', 'p092', 'p099', 'p102', 'p103', 'p106', 'p107', 'p116', 'p121', 'p124', 'p129', 'p130', 'p140', 'p144', 'p149'],
    }
    C_BY_FOLD = {0: 50, 1: 5, 2: 50, 3: 1, 4: 5}
    PROTOCOL_ID = '80f87eb441971756'
    EXPECTED_FINGERPRINT = '1f250cfc910d338657232fae1f1ac1b70a090be1d1a393883146110c11ba47ad'

    records = train[['id', 'prompt_id', 'text', 'model']].sort_values('id').to_dict('records')
    fingerprint = hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False,
                                            separators=(',', ':')).encode()).hexdigest()
    assert fingerprint == EXPECTED_FINGERPRINT, 'Dataset differs from team protocol'
    fold_by_prompt = {prompt: fold for fold, prompts in PROMPTS_BY_FOLD.items() for prompt in prompts}
    assert len(fold_by_prompt) == 150
    assert set(train['prompt_id']) == set(fold_by_prompt)
    y = train['model'].to_numpy()
    groups = train['prompt_id'].to_numpy()
    fold_ids = train['prompt_id'].map(fold_by_prompt).to_numpy()
    splits = [(np.flatnonzero(fold_ids != fold), np.flatnonzero(fold_ids == fold)) for fold in range(5)]
    labels = sorted(train['model'].unique())
    print('Team protocol:', PROTOCOL_ID, '| C:', C_BY_FOLD)

    oof = {(name, mode): np.empty(len(train), dtype=object)
           for name in transformations for mode in ('Frozen', 'Retrained')}
    fold_rows = []

    def record(name, mode, fold, te, pred):
        oof[name, mode][te] = pred
        fold_rows.append({
            'transformation': name, 'mode': mode, 'fold': fold,
            'balanced_accuracy': balanced_accuracy_score(y[te], pred),
            'macro_f1': f1_score(y[te], pred, average='macro', labels=labels, zero_division=0)
        })

    for fold, (tr, te) in enumerate(splits):
        assert not set(groups[tr]) & set(groups[te])
        print(f'Fold {fold + 1}/5: train={len(tr)}, test={len(te)}', flush=True)
        original = clone(final_tfidf).set_params(clf__C=C_BY_FOLD[fold]).fit(texts['Original'].iloc[tr], y[tr])
        for name, values in texts.items():
            pred = original.predict(values.iloc[te])
            record(name, 'Frozen', fold, te, pred)

            if name == 'Original':
                retrained_pred = pred
            else:
                model = clone(final_tfidf).set_params(clf__C=C_BY_FOLD[fold]).fit(values.iloc[tr], y[tr])
                retrained_pred = model.predict(values.iloc[te])
                del model

            record(name, 'Retrained', fold, te, retrained_pred)
            print(f'  {name}: frozen={balanced_accuracy_score(y[te], pred):.4f}, '
                  f'retrained={balanced_accuracy_score(y[te], retrained_pred):.4f}', flush=True)
        del original

    fold_results = pd.DataFrame(fold_rows)
    rows = []
    for (name, mode), pred in oof.items():
        assert all(p in labels for p in pred)
        rows.append({
            'transformation': name, 'mode': mode,
            'balanced_accuracy': balanced_accuracy_score(y, pred),
            'macro_f1': f1_score(y, pred, labels=labels, average='macro', zero_division=0)
        })

    summary = pd.DataFrame(rows)
    baseline = summary.loc[summary['transformation'].eq('Original') &
                           summary['mode'].eq('Frozen'), 'balanced_accuracy'].iloc[0]
    summary['delta_ba'] = summary['balanced_accuracy'] - baseline
    comparison = summary.pivot(index='transformation', columns='mode',
                               values='balanced_accuracy').reindex(list(transformations))

    import matplotlib.pyplot as plt

    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    ax = comparison.plot.barh(figsize=(10, 6))
    ax.axvline(baseline, linestyle='--', color='gray', label='Original baseline')
    ax.set_xlabel('Balanced Accuracy')
    ax.set_ylabel('')
    ax.invert_yaxis()
    ax.legend()
    plt.tight_layout()
    plt.savefig(output / 'comparison.png', dpi=160, bbox_inches='tight')
    plt.close()

    summary.to_csv(output / 'summary.csv', index=False)
    fold_results.to_csv(output / 'fold_results.csv', index=False)
    pd.DataFrame({'id': train['id'], 'prompt_id': groups, 'fold': fold_ids, 'protocol_id': PROTOCOL_ID, 'y_true': y,
                  **{f'{name}__{mode}': pred for (name, mode), pred in oof.items()}
                 }).to_csv(output / 'oof.csv', index=False)
    examples = []
    for name, values in texts.items():
        for i in np.flatnonzero((values != train['text']).to_numpy())[:10]:
            examples.append({'id': train['id'].iloc[i], 'transformation': name, 'original': train['text'].iloc[i], 'transformed': values.iloc[i]})
    pd.DataFrame(examples).to_csv(output / 'transformation_examples.csv', index=False)
    pd.DataFrame([{'transformation': name, 'changed_count': int((v != train['text']).sum()), 'changed_fraction': float((v != train['text']).mean())} for name, v in texts.items()]).to_csv(output / 'transformation_coverage.csv', index=False)
    (output / 'protocol_info.json').write_text(json.dumps({'protocol_id': PROTOCOL_ID, 'data_fingerprint': fingerprint, 'C_by_fold': C_BY_FOLD}, indent=2))


if __name__ == "__main__":
    main()
