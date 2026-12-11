"""Compare fixed held-out predictions from the two frozen robustness runs."""
import argparse
from pathlib import Path
from itertools import combinations
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--classical',type=Path,required=True)
    p.add_argument('--roberta',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    def read(path):
        with zipfile.ZipFile(path) as z: return pd.read_csv(z.open('oof.csv'))
    c,r=read(args.classical),read(args.roberta)
    r['model']='RoBERTa'
    models=['TF-IDF','Stylometry','RoBERTa']; transforms=list(r.transformation.unique())
    ref=r[r.transformation.eq('Original')].sort_values('id').reset_index(drop=True)
    assert len(ref)==2699 and ref.id.is_unique and ref.prompt_id.nunique()==150
    assert set(ref.protocol_id)=={'27814285d5038e03'}
    labels=sorted(ref.y_true.unique()); cols=['p__'+x for x in labels]
    y=ref.y_true.to_numpy(); groups=ref.prompt_id.to_numpy(); _,g=np.unique(groups,return_inverse=True)
    weights=1/(len(labels)*pd.Series(y).map(pd.Series(y).value_counts()).to_numpy())
    probs={}; correct={}; rows=[]
    for m in models:
        d=r if m=='RoBERTa' else c[c.model.eq(m)]
        assert len(d)==len(ref)*len(transforms) and not d.duplicated(['id','transformation']).any()
        for t in transforms:
            a=d[d.transformation.eq(t)].sort_values('id').reset_index(drop=True)
            for k in ['id','fold','y_true','protocol_id']: assert a[k].equals(ref[k]),(m,t,k)
            if 'prompt_id' in a: assert a.prompt_id.equals(ref.prompt_id), (m,t,'prompt_id')
            v=a[cols].to_numpy(); assert np.isfinite(v).all() and (v>=0).all() and np.allclose(v.sum(1),1,atol=1e-5)
            assert np.array_equal(np.array(labels)[v.argmax(1)],a.y_pred.to_numpy())
            probs[m,t]=v
    for t in transforms:
        probs['Equal-weight ensemble',t]=np.mean([probs[m,t] for m in models],axis=0)
    all_models=models+['Equal-weight ensemble']
    for m in all_models:
        for t in transforms:
            pred=np.array(labels)[probs[m,t].argmax(1)]; correct[m,t]=(pred==y).astype(float)
            rows.append(dict(model=m,transformation=t,balanced_accuracy=balanced_accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro')))
    s=pd.DataFrame(rows); s['delta_ba_pp']=100*(s.balanced_accuracy-s.model.map(s[s.transformation.eq('Original')].set_index('model').balanced_accuracy)); s.to_csv(args.out/'summary.csv',index=False)
    # Fixed-OOF prompt-cluster bootstrap: recompute class denominators for each resample.
    G=len(np.unique(g)); Y=np.eye(len(labels))[np.searchsorted(labels,y)]
    counts=np.zeros((G,len(labels))); np.add.at(counts,g,Y)
    rng=np.random.default_rng(42); boot=rng.multinomial(G,np.full(G,1/G),size=10000); den=boot@counts
    rng=np.random.default_rng(43); signs=rng.integers(0,2,size=(100000,G),dtype=np.int8)*2-1
    def compare(d):
        a=np.zeros_like(counts); np.add.at(a,g,Y*d[:,None]); observed=100*np.sum(d*weights)
        bs=100*np.mean((boot@a)/den,axis=1); contributions=np.bincount(g,weights=d*weights,minlength=G)
        null=100*(signs@contributions); pv=(1+np.count_nonzero(np.abs(null)>=abs(observed)-1e-12))/(len(null)+1)
        return observed,*np.quantile(bs,[.025,.975]),pv
    tests=[]
    for t in transforms:
        if t=='Original':continue
        for a,b in combinations(all_models,2):
            # Positive means A loses more accuracy than B.
            d=correct[a,'Original']-correct[a,t]-correct[b,'Original']+correct[b,t]
            tests.append((a,b,t,*compare(d)))
    q=pd.DataFrame(tests,columns=['model_a','model_b','transformation','drop_a_minus_b_pp','ci_low','ci_high','p_raw']); order=np.argsort(q.p_raw); adj=np.empty(len(q)); adj[order]=np.minimum(1,np.maximum.accumulate(q.p_raw.to_numpy()[order]*(len(q)-np.arange(len(q))))); q['p_holm']=adj; q.to_csv(args.out/'paired_drop_comparisons.csv',index=False)
    print(s.to_string(index=False)); print('Validated rows:',len(c)+len(r),'comparisons:',len(q))
if __name__=='__main__': main()
