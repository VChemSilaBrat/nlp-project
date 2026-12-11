"""Reproduction script ported from the original experiment notebook."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    import json, zipfile, shutil
    import numpy as np
    import pandas as pd
    from catboost import CatBoostClassifier
    from sklearn.metrics import balanced_accuracy_score, f1_score
    def display(value):
        print(value.to_string() if hasattr(value, "to_string") else value)

    root = args.cache
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(root/'features.csv', dtype={'id':str,'prompt_id':str,'model':str})
    groups = json.loads((root/'groups.json').read_text())
    meta = json.loads((root/'metadata.json').read_text())
    labels = np.array(meta['labels'])
    assert meta['protocol_id'] == '80f87eb441971756'
    assert len(data)==2699 and data.id.is_unique and data.prompt_id.nunique()==150
    assert data.groupby('prompt_id').fold.nunique().eq(1).all()
    assert data.groupby('fold').prompt_id.nunique().eq(30).all()
    assert set(data.model)==set(labels)
    y = data.model.to_numpy()
    folds = data.fold.to_numpy()
    X = data.drop(columns=['id','prompt_id','model','fold']).replace([np.inf,-np.inf],np.nan)
    print('Protocol:', meta['protocol_id'])
    print('Rows:',len(data),'Features:',X.shape[1])
    display(pd.Series({k:len(v) for k,v in groups.items()},name='features'))

    predictions = {}
    for name in ['combined_tuned','style','ensemble']:
        a = pd.read_csv(root/f'{name}.csv',dtype={'id':str}).set_index('id').loc[data.id]
        assert np.array_equal(a.fold.to_numpy(),folds)
        assert np.array_equal(a.y_true.to_numpy(),y)
        assert a.protocol_id.eq(meta['protocol_id']).all()
        p = a[['p__'+l for l in labels]].to_numpy()
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        predictions['previous_'+name] = p

    fold_results=[]
    for name, original_columns in groups.items():
        probs=np.zeros((len(data),len(labels)))
        for k in range(5):
            tr=folds!=k
            te=folds==k
            columns=[c for c in original_columns if X.loc[tr,c].nunique(dropna=False)>1]
            model=CatBoostClassifier(iterations=500,depth=5,learning_rate=0.05,
                loss_function='MultiClass',random_seed=42,verbose=False,
                allow_writing_files=False,thread_count=4)
            model.fit(X.loc[tr,columns],y[tr])
            p=model.predict_proba(X.loc[te,columns])[:,[list(model.classes_).index(l) for l in labels]]
            probs[te]=p
            pred=labels[p.argmax(axis=1)]
            score=balanced_accuracy_score(y[te],pred)
            fold_results.append(dict(model=name,fold=k,n_features=len(columns),balanced_accuracy=score,macro_f1=f1_score(y[te],pred,average='macro')))
            print(name,k,round(score,4),flush=True)
        predictions[name]=probs
        np.save(out/f'{name}_probabilities.npy',probs)
    pd.DataFrame(fold_results).to_csv(out/'fold_results.csv',index=False)

    predictions['tfidf_extended_70_30']=0.7*predictions['previous_combined_tuned']+0.3*predictions['extended']
    predictions['previous_ensemble_plus_extended_80_20']=0.8*predictions['previous_ensemble']+0.2*predictions['extended']
    oof=data[['id','prompt_id','model','fold']].copy()
    rows=[]
    for name,p in predictions.items():
        pred=labels[p.argmax(axis=1)]
        oof[name]=pred
        rows.append(dict(model=name,balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro')))
        np.save(out/f'{name}_probabilities.npy',p)
    summary=pd.DataFrame(rows).sort_values('balanced_accuracy',ascending=False)
    summary.to_csv(out/'summary.csv',index=False)
    oof.to_csv(out/'oof.csv',index=False)
    (out/'labels.json').write_text(json.dumps(labels.tolist()))
    (out/'groups.json').write_text(json.dumps(groups,indent=2))
    (out/'protocol_info.json').write_text(json.dumps({'protocol_id':meta['protocol_id'],'data_fingerprint':meta['data_fingerprint'],'n_rows':len(data)},indent=2))
    display(summary)

    rng=np.random.default_rng(42)
    prompt_codes,_=pd.factorize(data.prompt_id,sort=True)
    class_codes=pd.Categorical(y,categories=labels).codes
    n_groups=data.prompt_id.nunique()
    counts=np.zeros((n_groups,len(labels)))
    np.add.at(counts,(prompt_codes,class_codes),1)
    weights=rng.multinomial(n_groups,np.full(n_groups,1/n_groups),size=10000)
    den=weights@counts
    valid=(den>0).all(axis=1)
    weights=weights[valid];den=den[valid]
    comparisons=[('extended','old'),('extended','extended_without_semantic'),('tfidf_extended_70_30','previous_combined_tuned'),('previous_ensemble_plus_extended_80_20','previous_ensemble')]
    intervals=[]
    for a,b in comparisons:
        diff=(oof[a].to_numpy()==y).astype(float)-(oof[b].to_numpy()==y).astype(float)
        mat=np.zeros_like(counts)
        np.add.at(mat,(prompt_codes,class_codes),diff)
        boot=((weights@mat)/den).mean(axis=1)
        point=balanced_accuracy_score(y,oof[a])-balanced_accuracy_score(y,oof[b])
        intervals.append(dict(model=a,reference=b,delta_ba=point,ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    intervals=pd.DataFrame(intervals)
    intervals.to_csv(out/'paired_bootstrap.csv',index=False)
    display(intervals)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ax=summary.sort_values('balanced_accuracy').plot.barh(x='model',y='balanced_accuracy',legend=False,figsize=(10,6))
    ax.axvline(1/18,linestyle='--',label='Chance')
    ax.set_xlabel('Balanced Accuracy');ax.set_ylabel('');ax.legend()
    plt.tight_layout();plt.savefig(out/'comparison.png',dpi=180,bbox_inches='tight');plt.close()

if __name__ == "__main__":
    main()
