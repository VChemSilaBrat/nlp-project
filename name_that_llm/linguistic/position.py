import numpy as np,pandas as pd,zipfile,json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,f1_score
from pathlib import Path


from .common import load_data, arguments

def run(train, folds, O):
    d=load_data(train)
    f=pd.read_csv(folds)
    d=d.merge(f,on="prompt_id",validate="many_to_one")
    assert len(d)==2699 and d.id.is_unique and d.fold.nunique()==5
    O.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42); results=[]; pred=[]
    for k in [12,30]:
     for pos in ['first','middle','last','random']:
      x=[]
      for w in d.text.str.split():
       assert len(w)>=k
       s={'first':0,'middle':(len(w)-k)//2,'last':len(w)-k}.get(pos)
       if s is None:s=int(rng.integers(len(w)-k+1))
       x.append(' '.join(w[s:s+k]))
      x=np.array(x); p=np.empty(len(d),dtype=object)
      for fold in sorted(d.fold.unique()):
       tr=d.fold.ne(fold).to_numpy(); te=~tr
       v=FeatureUnion([(a,TfidfVectorizer(analyzer=a,ngram_range=g,min_df=2,lowercase=False,sublinear_tf=True)) for a,g in [('word',(1,2)),('char',(2,5))]])
       X=v.fit_transform(x[tr]); y=v.transform(x[te]); clf=LogisticRegression(C=5,max_iter=1000,random_state=42).fit(X,d.model[tr]);p[te]=clf.predict(y)
      row=dict(words=k,position=pos,balanced_accuracy=balanced_accuracy_score(d.model,p),macro_f1=f1_score(d.model,p,average='macro'));results.append(row); print(row,flush=True)
      pred.append(d[['id','prompt_id','model','fold']].assign(words=k,position=pos,prediction=p))
      pd.DataFrame(results).to_csv(O/'summary.csv',index=False);pd.concat(pred).to_csv(O/'oof.csv',index=False)


    pp=pd.concat(pred); groups=sorted(d.prompt_id.unique()); labels=sorted(d.model.unique()); idx=pd.MultiIndex.from_product([groups,labels]); counts=d.groupby(['prompt_id','model']).size().reindex(idx,fill_value=0).to_numpy().reshape(len(groups),len(labels)); W=np.random.default_rng(42).multinomial(len(groups),np.ones(len(groups))/len(groups),size=10000); den=W@counts
    out=[]
    for k in (12,30):
        q=pp[pp.words.eq(k)]; scores={}
        for pos,g in q.groupby('position'):
            a=g.assign(correct=g.model.eq(g.prediction)).groupby(['prompt_id','model']).correct.sum().reindex(idx,fill_value=0).to_numpy().reshape(counts.shape); scores[pos]=(W@a/den).mean(1)
        for pos in ('first','last','random'):
            delta=(scores[pos]-scores['middle'])*100; out.append(dict(words=k,contrast=pos+' - middle',ci_low=np.quantile(delta,.025),ci_high=np.quantile(delta,.975)))
    pd.DataFrame(out).to_csv(O/'intervals.csv',index=False)
    print(pd.DataFrame(results)); print(pd.DataFrame(out))

if __name__=='__main__':
    a=arguments('Position-specific TF-IDF',folds=True)
    run(a.train,a.folds,a.out)
