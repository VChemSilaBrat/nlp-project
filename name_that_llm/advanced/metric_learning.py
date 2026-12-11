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

    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(2)
    Y=np.array([list(labels).index(m) for m in y]); G=d.prompt_id.to_numpy()
    class Encoder(nn.Module):
        def __init__(self,p,k):
            super().__init__()
            self.encoder=nn.Sequential(nn.Linear(p,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,32))
            self.head=nn.Linear(32,k)
        def forward(self,x):
            z=F.normalize(self.encoder(x),dim=1)
            return z,5*self.head(z)

    def fit_metric(a,b,yy,gg,weight,seed,epochs=35):
        torch.manual_seed(seed); rng=np.random.default_rng(seed)
        net=Encoder(a.shape[1],len(labels)); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        A=torch.tensor(a,dtype=torch.float32); T=torch.tensor(yy,dtype=torch.long)
        pos=[np.flatnonzero((yy==yy[i])&(gg!=gg[i])) for i in range(len(yy))]
        neg=[np.flatnonzero((yy!=yy[i])&(gg==gg[i])) for i in range(len(yy))]
        assert all(len(v)>0 for v in pos+neg)
        for _ in range(epochs):
            net.train()
            for ix in np.array_split(rng.permutation(len(yy)),int(np.ceil(len(yy)/128))):
                z,logits=net(A[ix]); loss=F.cross_entropy(logits,T[ix])
                if weight:
                    pp=np.array([rng.choice(pos[i]) for i in ix]); nn_idx=np.array([rng.choice(neg[i]) for i in ix])
                    zp,_=net(A[pp]); zn,_=net(A[nn_idx]); loss=loss+weight*F.triplet_margin_loss(z,zp,zn,margin=.3)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            z,_=net(A); zz,logits=net(torch.tensor(b,dtype=torch.float32))
            cent=F.normalize(torch.stack([z[T==i].mean(0) for i in range(len(labels))]),dim=1)
            return logits.argmax(1).numpy(),(zz@cent.T).argmax(1).numpy()


    names=['lda','ce_head','ce_centroid','triplet_head','triplet_centroid']; oof={name:np.full(len(Y),-1) for name in names}; rows=[]
    for k in range(5):
        tr=folds!=k; te=~tr
        imp=SimpleImputer(strategy='median'); a=imp.fit_transform(X.loc[tr]); b=imp.transform(X.loc[te]); sc=StandardScaler(); a=sc.fit_transform(a); b=sc.transform(b)
        oof['lda'][te]=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(a,Y[tr]).predict(b)
        for name,weight in [('ce',0.),('triplet',1.)]:
            h,c=fit_metric(a,b,Y[tr],G[tr],weight,42+k); oof[name+'_head'][te]=h; oof[name+'_centroid'][te]=c
        for name in names: rows.append(dict(fold=k,model=name,balanced_accuracy=balanced_accuracy_score(Y[te],oof[name][te])))
        print('Fold',k,[(r['model'],round(r['balanced_accuracy'],4)) for r in rows[-5:]],flush=True)
    assert all((v>=0).all() for v in oof.values())
    summary=pd.DataFrame([dict(model=name,balanced_accuracy=balanced_accuracy_score(Y,v),macro_f1=f1_score(Y,v,average='macro')) for name,v in oof.items()]); display(summary)
    summary.to_csv(O/'summary.csv',index=False); pd.DataFrame(rows).to_csv(O/'fold_results.csv',index=False)
    pd.DataFrame({'id':d.id,'prompt_id':G,'model':y,'fold':folds,**{name:labels[v] for name,v in oof.items()}}).to_csv(O/'oof.csv',index=False)


    w=1/np.bincount(Y)[Y]/len(labels); rng=np.random.default_rng(42); uniq=np.unique(G); gi=np.searchsorted(uniq,G); B=rng.integers(0,len(uniq),(10000,len(uniq))); tests=[]
    for a,b in [('triplet_head','ce_head'),('triplet_centroid','ce_centroid'),('triplet_head','lda'),('ce_head','lda')]:
        delta=(oof[a]==Y).astype(float)-(oof[b]==Y); by=np.bincount(gi,weights=w*delta,minlength=len(uniq)); den=np.bincount(gi,weights=w,minlength=len(uniq)); boot=by[B].sum(1)/den[B].sum(1)
        tests.append(dict(model=a,reference=b,delta=by.sum(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    res=pd.DataFrame(tests); display(res); res.to_csv(O/'paired_bootstrap.csv',index=False)
    (O/'protocol_info.json').write_text(json.dumps({'protocol_id':meta['protocol_id'],'epochs':35,'seed':'42+fold','triplet_weight':1,'margin':.3,'features':149,'bootstrap':'fixed OOF, prompt resampling, no multiplicity correction'},indent=2))


if __name__ == "__main__":
    main()
