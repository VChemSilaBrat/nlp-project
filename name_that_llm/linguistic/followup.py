"""Post-hoc descriptive contrasts and paired prompt-level inference.
Run: python -m name_that_llm.linguistic.followup PATH_TO_SYNTAX_OUTPUT PATH_TO_OUTPUT
Inputs are generated locally by name_that_llm.linguistic.syntax, not committed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def run(source, out):
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(source / 'features.csv', dtype={'id': str, 'prompt_id': str})
    o = pd.read_csv(source / 'oof_predictions.csv', dtype={'id': str, 'prompt_id': str})
    assert f[['id','prompt_id','model']].equals(o[['id','prompt_id','model']])
    assert not f.duplicated(['prompt_id','model']).any()
    assert o.groupby('prompt_id').fold.nunique().max() == 1
    f = f[f.groupby('prompt_id').model.transform('size') == f.model.nunique()].copy()
    f['adj_per_100_nouns'] = 100 * f.pos_ADJ / f.pos_NOUN.replace(0, np.nan)
    f['family'] = np.where(f.model.str.startswith('gemini-'), 'Gemini', 'Other')
    rng = np.random.default_rng(42)
    rows = []
    for col in ['pos_ADJ','dep_amod','adj_per_100_nouns']:
        means = f.groupby(['prompt_id','family'])[col].mean().unstack().dropna()
        d = (means.Gemini - means.Other).to_numpy()
        b = d[rng.integers(len(d), size=(10000,len(d)))].mean(axis=1)
        lo,hi = np.quantile(b,[.025,.975])
        rows.append(dict(feature=col,n_prompts=len(d),gemini_mean=means.Gemini.mean(),other_mean=means.Other.mean(),difference=d.mean(),ci_low=lo,ci_high=hi,positive_prompts=int((d>0).sum())))
    pd.DataFrame(rows).to_csv(out/'gemini_matched_contrasts.csv',index=False)
    # Class-balanced weights reproduce pooled balanced accuracy. Bootstrap and
    # sign flips resample entire prompts; class weights remain fixed at observed counts.
    w = 1 / (o.model.map(o.model.value_counts()) * o.model.nunique())
    d = (o.lexical_plus_syntax.eq(o.model).astype(int)-o.lexical.eq(o.model).astype(int))*w
    prompt_d = d.groupby(o.prompt_id).sum().to_numpy()
    n = len(prompt_d)
    b = prompt_d[rng.integers(n,size=(10000,n))].sum(axis=1)
    extreme = 0
    for _ in range(100):
        simulated = (rng.choice([-1,1],size=(1000,n))*prompt_d).sum(axis=1)
        extreme += int((np.abs(simulated)>=abs(prompt_d.sum())-1e-12).sum())
    lo,hi=np.quantile(b,[.025,.975])
    pd.DataFrame([dict(comparison='lexical_plus_syntax - lexical',delta_ba=prompt_d.sum(),ci_low=lo,ci_high=hi,p_permutation=(extreme+1)/100001,n_prompts=n,bootstrap_draws=10000,permutation_draws=100000)]).to_csv(out/'ensemble_contrast.csv',index=False)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('out',type=Path); a=p.parse_args(); run(a.source,a.out)
