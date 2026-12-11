"""Reproduction script ported from the original experiment notebook."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--train', required=True, type=Path)
    args = parser.parse_args()
    import hashlib, json, zipfile, shutil
    import numpy as np
    import pandas as pd
    from scipy.special import softmax
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.metrics.pairwise import euclidean_distances
    from catboost import CatBoostClassifier
    def display(value):
        print(value.to_string() if hasattr(value, "to_string") else value)
    O=args.out; O.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.train,dtype=str,keep_default_na=False)
    fingerprint=hashlib.sha256(json.dumps(d[['id','prompt_id','text','model']].sort_values('id').to_dict('records'),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    root=args.cache
    meta=json.loads((root/'metadata.json').read_text()); groups=json.loads((root/'groups.json').read_text())
    assert meta['protocol_id']=='80f87eb441971756' and fingerprint==meta['data_fingerprint']
    f=pd.read_csv(root/'features.csv',dtype={'id':str,'prompt_id':str,'model':str}).set_index('id')
    assert d.id.is_unique and f.index.is_unique and set(d.id)==set(f.index)
    f=f.loc[d.id].reset_index(drop=True)
    assert np.array_equal(f.model,d.model) and np.array_equal(f.prompt_id,d.prompt_id)
    labels=np.array(meta['labels']); y=d.model.to_numpy(); folds=f.fold.to_numpy(); texts=d.text.to_numpy()
    assert len(d)==2699 and len(labels)==18 and set(folds)==set(range(5))
    assert f.groupby('prompt_id').fold.nunique().eq(1).all()
    assert f.groupby('fold').prompt_id.nunique().eq(30).all()
    foldmap=f.groupby('prompt_id').fold.first().map(int).to_dict()
    meta_payload={k:v for k,v in meta.items() if k!='protocol_id'}
    assert hashlib.sha256(json.dumps({'metadata':meta_payload,'folds':foldmap},sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()[:16]==meta['protocol_id']
    X=f[groups['extended']].replace([np.inf,-np.inf],np.nan)
    assert X.shape==(2699,149)
    family=lambda s: next(p for p in ['claude','gemini','glm','gpt','kimi','qwen'] if s.startswith(p))
    yfam=np.array([family(s) for s in y]); fams=sorted(set(yfam))
    print('Verified:',meta['protocol_id'],X.shape, pd.Series(yfam).value_counts().to_dict())

    def tfidf():
        return FeatureUnion([(a,TfidfVectorizer(analyzer=a,ngram_range=g,min_df=2,lowercase=False,sublinear_tf=True,dtype=np.float64)) for a,g in [('word',(1,2)),('char',(2,5))]])

    def lr(): return LogisticRegression(C=5,max_iter=1000,random_state=42)

    def aligned(clf, x, order=labels):
        return clf.predict_proba(x)[:,[list(clf.classes_).index(k) for k in order]]

    from scipy.sparse import hstack
    opening=np.array([' '.join(t.split()[:30]) for t in texts]); ending=np.array([' '.join(t.split()[-30:]) for t in texts])

    def fit_predict(tr,te):
        out={}
        v=tfidf(); a=v.fit_transform(texts[tr]); b=v.transform(texts[te])
        out['flat']=aligned(lr().fit(a,y[tr]),b)
        aa=[a]; bb=[b]
        for t in [opening,ending]:
            v=tfidf(); aa.append(.5*v.fit_transform(t[tr])); bb.append(.5*v.transform(t[te]))
        a=hstack(aa,format='csr'); b=hstack(bb,format='csr'); del aa,bb
        out['position']=aligned(lr().fit(a,y[tr]),b)
        fc=lr().fit(a,yfam[tr]); fp=aligned(fc,b,fams)
        hp=np.zeros((len(te),len(labels)))
        for j,fam in enumerate(fams):
            ix=np.array([i for i,l in enumerate(labels) if family(l)==fam]); mask=yfam[tr]==fam
            hp[:,ix]=fp[:,j,None] if len(ix)==1 else fp[:,j,None]*aligned(lr().fit(a[mask],y[tr][mask]),b,labels[ix])
        out['hierarchical']=hp
        del a,b
        cols=[c for c in X if X.iloc[tr][c].nunique(dropna=True)>1]
        imp=SimpleImputer(strategy='median'); scaler=StandardScaler()
        a=scaler.fit_transform(imp.fit_transform(X.iloc[tr][cols])); b=scaler.transform(imp.transform(X.iloc[te][cols]))
        centers=np.stack([a[y[tr]==l].mean(axis=0) for l in labels])
        out['centroid']=softmax(-euclidean_distances(b,centers,squared=True)/a.shape[1],axis=1)
        out['lda']=aligned(LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(a,y[tr]),b)
        for name,key in [('old','old'),('extended','extended')]:
            cols=[c for c in groups[key] if X.iloc[tr][c].nunique(dropna=False)>1]
            cb=CatBoostClassifier(iterations=500,depth=5,learning_rate=.05,loss_function='MultiClass',random_seed=42,verbose=False,allow_writing_files=False,thread_count=4)
            cb.fit(X.iloc[tr][cols],y[tr]); out[name]=aligned(cb,X.iloc[te][cols])
        for p in out.values(): assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        return out

    def score(p,idx): return balanced_accuracy_score(y[idx],labels[p.argmax(axis=1)])
    def mix(p,w): return sum(float(v)*p[k] for k,v in w.items())
    base={'flat':.56,'old':.24,'extended':.20}
    # Limited, predefined blend grid. Keep the exact Baseline 2.0 recipe as a candidate.
    candidates=[base]
    for lexical in ['flat','position','hierarchical']:
        for l in [.4,.6,.8]:
            for extra in [None,'lda']:
                w={lexical:l,'old':(1-l)*.5,'extended':(1-l)*.5}
                if extra: w={k:v*.9 for k,v in w.items()}; w[extra]=.1
                candidates.append(w)
    for h in [.15,.3]:
        candidates.append({'position':.6-h,'hierarchical':h,'old':.2,'extended':.2})
    assert all(abs(sum(w.values())-1)<1e-10 for w in candidates)
    print('Predefined blend candidates:',len(candidates))

    oof={}; selection=[]; fold_results=[]
    for k in range(5):
        te=np.flatnonzero(folds==k); full=np.flatnonzero(folds!=k)
        iv=d.prompt_id.isin(meta['inner_validation_prompts'][str(k)]).to_numpy()
        va=np.flatnonzero(iv); tr=np.flatnonzero((folds!=k)&~iv)
        assert len(set(d.prompt_id.iloc[tr]))==96 and len(set(d.prompt_id.iloc[va]))==24 and not np.any(iv & (folds==k))
        print('Fold',k,'inner fit',flush=True)
        p=fit_predict(tr,va)
        val_scores=[score(mix(p,w),va) for w in candidates]
        best=int(np.argmax(val_scores)); w=candidates[best]
        selection.append({'fold':k,'candidate':best,'weights':w,'inner_ba':val_scores[best],'inner_baseline2_ba':val_scores[0]})
        print('Selected',w,'inner BA',val_scores[best],flush=True)
        del p
        print('Fold',k,'outer fit',flush=True)
        p=fit_predict(full,te); p['baseline2_fixed']=mix(p,base); p['optimized']=mix(p,w)
        for name,prob in p.items():
            if name not in oof: oof[name]=np.full((len(d),len(labels)),np.nan)
            oof[name][te]=prob
            fold_results.append({'fold':k,'model':name,'balanced_accuracy':score(prob,te),'macro_f1':f1_score(y[te],labels[prob.argmax(1)],average='macro')})
        pd.DataFrame(fold_results).to_csv(O/'fold_results.csv',index=False)
        (O/'selection.json').write_text(json.dumps(selection,indent=2))
        print('Outer BA:',{name:round(score(prob,te),4) for name,prob in p.items()},flush=True)


    rows=[]; result=d[['id','prompt_id','model']].assign(fold=folds)
    for name,p in oof.items():
        assert np.isfinite(p).all() and np.allclose(p.sum(axis=1),1)
        pred=labels[p.argmax(1)]; result[name]=pred
        rows.append({'model':name,'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'family_balanced_accuracy':balanced_accuracy_score(yfam,[family(s) for s in pred])})
        np.save(O/f'{name}_probabilities.npy',p)
    summary=pd.DataFrame(rows).sort_values('balanced_accuracy',ascending=False); display(summary)
    summary.to_csv(O/'summary.csv',index=False); result.to_csv(O/'oof.csv',index=False)
    (O/'labels.json').write_text(json.dumps(labels.tolist())); (O/'protocol_info.json').write_text(json.dumps({'protocol_id':meta['protocol_id'],'data_fingerprint':fingerprint}))
    gc,_=pd.factorize(d.prompt_id,sort=True); yc=pd.Categorical(y,categories=labels).codes
    counts=np.zeros((150,18)); np.add.at(counts,(gc,yc),1)
    rng=np.random.default_rng(42); W=rng.multinomial(150,np.full(150,1/150),size=10000); den=W@counts
    contrasts=[('optimized','baseline2_fixed'),('position','flat'),('hierarchical','position'),('lda','centroid')]; intervals=[]
    for a,b in contrasts:
        delta=(result[a].to_numpy()==y).astype(float)-(result[b].to_numpy()==y).astype(float)
        mat=np.zeros_like(counts); np.add.at(mat,(gc,yc),delta)
        boot=(W@mat/den).mean(1)
        intervals.append({'model':a,'reference':b,'delta_ba':balanced_accuracy_score(y,result[a])-balanced_accuracy_score(y,result[b]),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975)})
    pd.DataFrame(intervals).to_csv(O/'paired_bootstrap.csv',index=False); display(pd.DataFrame(intervals))

if __name__ == "__main__":
    main()
