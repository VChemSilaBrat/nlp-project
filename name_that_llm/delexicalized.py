"""Reproduce the controlled delexicalized TF-IDF replacement experiment."""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from scipy.sparse import hstack
from threadpoolctl import threadpool_limits

KEEP = {'PRON','DET','AUX','ADP','CCONJ','SCONJ','PART'}

def delexicalize(doc):
    return ' '.join(t.text.lower() if t.pos_ in KEEP or t.is_punct else '@'+t.pos_ for t in doc if not t.is_space)


def main():
    import spacy
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--repo', type=Path, default=Path('.'))
    parser.add_argument('--parser', default='en_core_web_sm')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.repo / 'protocol/anna-groupkfold'
    d = pd.read_csv(args.train, dtype=str, keep_default_na=False).sort_values('id').reset_index(drop=True)
    nlp = spacy.load(args.parser, disable=['ner'])
    assert nlp.meta['version'] == '3.8.0', 'Use the parser version from the experiment'
    info = {'parser': nlp.meta['version']}
    paths = {k: args.repo / 'results/stylometry-anna-groupkfold' / v for k,v in {
        'lexical':'tfidf_tuned', 'style':'style_vova_catboost',
        'late':'late_fusion_tfidf_style_vova', 'team50':'blend_encoder_50_50_late_vova'}.items()}
    paths['encoder'] = args.repo / 'results/calibrated-encoder'
    meta=json.loads((root/'metadata.json').read_text())
    fingerprint=hashlib.sha256(json.dumps(d[['id','prompt_id','text','model']].to_dict('records'),sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    assert fingerprint==meta['data_fingerprint']
    assert meta['protocol_id']=='27814285d5038e03'
    labels=np.array(meta['labels']); y=d.model.to_numpy(); texts=d.text.to_numpy()
    foldmap=pd.read_csv(root/'folds.csv',dtype={'prompt_id':str}).set_index('prompt_id').fold
    assert foldmap.index.is_unique and set(foldmap.index)==set(d.prompt_id)
    folds=d.prompt_id.map(foldmap).to_numpy(); assert set(folds)==set(range(5))
    assert d.id.is_unique and len(d)==2699 and len(labels)==18
    payload={k:v for k,v in meta.items() if k!='protocol_id'}
    assert hashlib.sha256(json.dumps({'metadata':payload,'folds':foldmap.map(int).to_dict()},sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()[:16]==meta['protocol_id']
    rep = pd.DataFrame({'delex': [delexicalize(doc) for doc in nlp.pipe(texts,batch_size=64)]}, index=d.id)
    assert rep.delex.str.strip().ne('').all()
    print('Verified',meta['protocol_id'],len(d),'texts; parser version',info['parser'])

    pcols=['p__'+s for s in labels]
    def read_oof(name):
        a=pd.read_csv(paths[name]/'oof.csv',dtype={'id':str,'protocol_id':str}).set_index('id')
        assert a.index.is_unique and set(a.index)==set(d.id)
        a=a.loc[d.id]
        assert a.protocol_id.eq(meta['protocol_id']).all() and np.array_equal(a.fold,folds) and np.array_equal(a.y_true,y)
        p=a[pcols].to_numpy(float)
        assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
        assert np.array_equal(labels[p.argmax(1)],a.y_pred)
        return p
    P={k:read_oof(k) for k in ['lexical','style','late','encoder','team50']}
    C={i['fold']:i['C'] for i in json.loads((paths['lexical']/'metrics.json').read_text())['meta']['selection']}
    alpha={i['fold']:i['weight_first'] for i in json.loads((paths['late']/'metrics.json').read_text())['meta']['selection']}
    w=np.array([alpha[k] for k in folds])[:,None]
    assert np.allclose(P['late'],w*P['lexical']+(1-w)*P['style'],atol=1e-12,rtol=0)
    assert np.allclose(P['team50'],.5*P['late']+.5*P['encoder'],atol=1e-12,rtol=0)
    for k,p in P.items(): print(k,balanced_accuracy_score(y,labels[p.argmax(1)]))
    print('C:',C,'TF-IDF fusion weights:',alpha)

    def lexical_vectorizer():
        return FeatureUnion([(a,TfidfVectorizer(analyzer=a,ngram_range=g,min_df=2,lowercase=False,sublinear_tf=True)) for a,g in [('word',(1,2)),('char',(2,5))]])
    def tag_vectorizer():
        return TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,5),min_df=2,sublinear_tf=True)
    # The same lexical C as the team's saved model is reused, not optimized on test folds.
    P['lexical_refit']=np.full_like(P['lexical'],np.nan)
    P['lex_delex']=np.full_like(P['lexical'],np.nan)
    seq=rep.delex.to_numpy()
    for k in range(5):
        tr=np.flatnonzero(folds!=k); te=np.flatnonzero(folds==k)
        assert not set(d.prompt_id.iloc[tr]) & set(d.prompt_id.iloc[te])
        v=lexical_vectorizer(); a=v.fit_transform(texts[tr]); b=v.transform(texts[te])
        t=tag_vectorizer(); c=t.fit_transform(seq[tr]); e=t.transform(seq[te])
        with threadpool_limits(limits=4):
            for name,x,z in [('lexical_refit',a,b),('lex_delex',hstack([a,.5*c],format='csr'),hstack([b,.5*e],format='csr'))]:
                model=LogisticRegression(C=C[k],max_iter=1000,random_state=42).fit(x,y[tr])
                P[name][te]=model.predict_proba(z)[:,[list(model.classes_).index(s) for s in labels]]
                print('Fold',k,name,balanced_accuracy_score(y[te],labels[P[name][te].argmax(1)]),flush=True)
        del a,b,c,e,x,z,model,v,t
    for name in ['lexical_refit','lex_delex']: assert np.isfinite(P[name]).all() and np.allclose(P[name].sum(1),1)
    print('Refit vs saved lexical probability max difference:',np.abs(P['lexical_refit']-P['lexical']).max())
    print('Refit vs saved lexical prediction disagreements:',np.sum(P['lexical_refit'].argmax(1)!=P['lexical'].argmax(1)))
    # Paired refit comparison controls for software/environment differences.
    P['late_refit']=w*P['lexical_refit']+(1-w)*P['style']
    P['late_delex']=w*P['lex_delex']+(1-w)*P['style']
    P['team50_refit']=.5*P['encoder']+.5*P['late_refit']
    P['team50_delex']=.5*P['encoder']+.5*P['late_delex']

    O=args.output; O.mkdir(parents=True,exist_ok=True)
    rows=[]; fold_rows=[]
    for name,p in P.items():
        pred=labels[p.argmax(1)]
        rows.append({'model':name,'balanced_accuracy':balanced_accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro')})
        for k in range(5):
            m=folds==k; fold_rows.append({'model':name,'fold':k,'balanced_accuracy':balanced_accuracy_score(y[m],pred[m])})
        pd.DataFrame(p,columns=pcols).assign(id=d.id,fold=folds,protocol_id=meta['protocol_id'],y_true=y,y_pred=pred).to_csv(O/f'{name}_oof.csv',index=False)
    summary=pd.DataFrame(rows); print(summary.to_string(index=False)); summary.to_csv(O/'summary.csv',index=False)
    pd.DataFrame(fold_rows).to_csv(O/'fold_results.csv',index=False)
    # Paired prompt bootstrap, fixed OOF predictions; exploratory unadjusted intervals.
    gc,groups=pd.factorize(d.prompt_id,sort=True); yc=pd.Categorical(y,categories=labels).codes
    counts=np.zeros((len(groups),len(labels))); np.add.at(counts,(gc,yc),1)
    rng=np.random.default_rng(42); W=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)),size=10000); den=W@counts
    contrasts=[('lex_delex','lexical_refit'),('late_delex','late_refit'),('team50_delex','team50_refit'),('team50_delex','team50')]
    rows=[]
    for a,b in contrasts:
        pa=labels[P[a].argmax(1)]; pb=labels[P[b].argmax(1)]
        delta=(pa==y).astype(float)-(pb==y).astype(float)
        mat=np.zeros_like(counts); np.add.at(mat,(gc,yc),delta)
        boot=(W@mat/den).mean(1)
        rows.append({'model':a,'reference':b,'delta_ba':balanced_accuracy_score(y,pa)-balanced_accuracy_score(y,pb),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975)})
    contrasts=pd.DataFrame(rows); print(contrasts.to_string(index=False)); contrasts.to_csv(O/'paired_bootstrap.csv',index=False)
    (O/'protocol_info.json').write_text(json.dumps({'protocol_id':meta['protocol_id'],'data_fingerprint':fingerprint,'parser':info['parser'],'C':C,'lexical_weights':alpha,'delex_feature_weight':.5,'encoder_weight':.5},indent=2))

if __name__ == "__main__":
    main()
