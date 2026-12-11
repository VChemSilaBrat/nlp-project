"""Compare fixed OOF representations on the same prompt-grouped protocol."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from name_that_llm.protocol import load_data, load_protocol


def run(root, train, out, seed=42, n_boot=10000, n_perm=100000):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = load_protocol(root / 'protocol/anna-groupkfold')
    data = load_data(train).sort_values('id').reset_index(drop=True)
    protocol.validate_frame(data)
    labels = np.array(protocol.labels)
    cols = ['p__' + l for l in labels]
    y = data.model.to_numpy()
    folds = data.prompt_id.map(protocol.fold_by_prompt).to_numpy()
    paths = {
        'T': 'stylometry-anna-groupkfold/tfidf_tuned/oof.csv',
        'S': 'stylometry-anna-groupkfold/style_vova_catboost/oof.csv',
        'R': 'calibrated-encoder/oof.csv',
        'D': 'team-delex-integration/lex_delex_oof.csv',
        'TS_existing': 'stylometry-anna-groupkfold/late_fusion_tfidf_style_vova/oof.csv',
        'TSR_existing': 'stylometry-anna-groupkfold/blend_encoder_50_50_late_vova/oof.csv',
        'DS_existing': 'team-delex-integration/late_delex_oof.csv',
        'DSR_existing': 'team-delex-integration/team50_delex_oof.csv',
        'T_refit': 'team-delex-integration/lexical_refit_oof.csv',
    }
    probs = {}
    for key, rel in paths.items():
        df = pd.read_csv(root / 'results' / rel, dtype={'id':str}).sort_values('id')
        assert len(df) == len(data) and df.id.is_unique, key
        assert np.array_equal(df.id, data.id) and np.array_equal(df.y_true, y), key
        assert np.array_equal(df.fold, folds) and set(df.protocol_id) == {protocol.protocol_id}, key
        assert set(c for c in df if c.startswith('p__')) == set(cols), key
        p = df[cols].to_numpy(float)
        assert np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6), key
        assert np.array_equal(labels[p.argmax(1)], df.y_pred), key
        probs[key] = p
    for k in ('TS', 'TR', 'SR', 'TSR', 'DS', 'DR', 'DSR'):
        probs[k] = np.mean([probs[c] for c in k], axis=0)
    # Fixed out-of-fold predictions, not a new independent model-selection test.
    preds = {k:labels[p.argmax(1)] for k,p in probs.items()}
    correct = {k:(p==y) for k,p in preds.items()}
    _, g = np.unique(data.prompt_id, return_inverse=True)
    yi = np.searchsorted(labels,y)
    G, C = len(np.unique(g)), len(labels)
    support = np.zeros((G,C), int)
    np.add.at(support,(g,yi),1)
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(G, np.full(G,1/G),size=n_boot)
    den = boot @ support
    assert (den>0).all()
    hits = {}
    for k,v in correct.items():
        a = np.zeros((G,C),int)
        np.add.at(a,(g,yi),v.astype(int))
        hits[k]=a
    bs = {k:((boot @ h)/den).mean(1) for k,h in hits.items()}
    metrics=[]
    for k in probs:
        lo,hi=np.quantile(bs[k],[.025,.975])
        metrics.append(dict(model=k, balanced_accuracy=balanced_accuracy_score(y,preds[k]),macro_f1=f1_score(y,preds[k],average='macro'),ba_ci_low=lo,ba_ci_high=hi,n_correct=int(correct[k].sum())))
    pd.DataFrame(metrics).to_csv(out/'model_comparison.csv',index=False)
    # Exchange model identities jointly within each prompt; fixed class denominators.
    pairs={'component_addition':[('TS','T'),('TS','S'),('TR','T'),('TR','R'),('SR','S'),('SR','R'),('TSR','TS'),('TSR','TR'),('TSR','SR')],
           'delex_replacement':[('D','T'),('DS','TS'),('DR','TR'),('DSR','TSR'),('DS_existing','TS_existing'),('DSR_existing','TSR_existing')],
           }
    tests=[]
    for family, comparisons in pairs.items():
        diffs=np.stack([((hits[a]-hits[b])/support.sum(0)).mean(1) for a,b in comparisons],axis=1)
        observed=diffs.sum(0)
        exceed=np.zeros(len(comparisons),int)
        for start in range(0,n_perm,2000):
            signs=rng.integers(0,2,size=(min(2000,n_perm-start),G),dtype=np.int8).astype(float)*2-1
            exceed+=(np.abs(signs@diffs)>=np.abs(observed)-1e-12).sum(0)
        p=(exceed+1)/(n_perm+1)
        order=np.argsort(p); adjusted=np.empty_like(p)
        adjusted[order]=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
        for i,(a,b) in enumerate(comparisons):
            lo,hi=np.quantile(bs[a]-bs[b],[.025,.975])
            tests.append(dict(family=family,model=a,reference=b,delta_ba=observed[i],ci_low=lo,ci_high=hi,p_permutation=p[i],p_holm=adjusted[i]))
    pd.DataFrame(tests).to_csv(out/'statistical_comparisons.csv',index=False)
    meta=dict(protocol_id=protocol.protocol_id,data_fingerprint=protocol.metadata['data_fingerprint'],n_rows=len(data),n_prompts=G,n_classes=C,seed=seed,n_boot=n_boot,n_perm=n_perm,paths=paths,refit_max_probability_difference=float(np.max(np.abs(probs['T']-probs['T_refit']))))
    (out/'protocol_info.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--train',required=True)
    p.add_argument('--out',default='results/research-synthesis')
    args=p.parse_args()
    run(args.root,args.train,args.out)
