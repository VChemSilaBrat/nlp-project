import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import load_data, arguments

def display(frame):
    print(frame.to_string() if hasattr(frame, 'to_string') else frame)

from .rhetoric import extract
from collections import Counter
from difflib import SequenceMatcher

def rate(n, den):
    return 100 * n / max(den, 1)

def coord_heads(head):
    result = [head]
    for child in head.children:
        if child.dep_ == 'conj':
            result.extend(coord_heads(child))
    return result

def syntax(doc, row):
    tokens = [t for t in doc if not t.is_space and not t.is_punct]
    sentences = list(doc.sents)
    seq = [[t.pos_ for t in s if not t.is_space and not t.is_punct] for s in sentences]
    lengths = np.array([len(s) for s in seq if s], dtype=float)
    n = len(tokens)
    deps = Counter(t.dep_ for t in tokens)
    pos = Counter(t.pos_ for t in tokens)
    f = {f'pos_{k}':rate(pos[k],n) for k in ['NOUN','PROPN','VERB','AUX','ADJ','ADV','PRON','DET','ADP','CCONJ','SCONJ','PART','NUM','INTJ','X']}
    f.update({f'dep_{k}':rate(deps[k],n) for k in ['advcl','relcl','ccomp','xcomp','acl','conj','nsubjpass','auxpass','mark','appos','amod','advmod','neg','csubj']})
    f['mean_dependency_depth'] = np.mean([len(list(t.ancestors)) for t in tokens]) if n else 0
    f['mean_dependency_distance'] = np.mean([abs(t.i-t.head.i) for t in tokens]) if n else 0
    f['gerund_rate'] = rate(sum(t.tag_=='VBG' for t in tokens),n)
    f['infinitive_rate'] = rate(sum(t.morph.get('VerbForm')==['Inf'] for t in tokens),n)
    f['mean_sentence_max_depth'] = np.mean([max((len(list(t.ancestors)) for t in s),default=0) for s in sentences]) if sentences else 0
    pairs = [(a,b) for a,b in zip(seq,seq[1:]) if a and b]
    f['adjacent_pos_similarity'] = np.mean([SequenceMatcher(None,a,b,autojunk=False).ratio() for a,b in pairs]) if pairs else 0
    f['adjacent_pos_prefix'] = np.mean([a[:3]==b[:3] for a,b in pairs]) if pairs else 0
    f['sentence_template_unique_ratio'] = len(set(map(tuple,seq)))/max(len(seq),1)
    r = {'rhythm_n_sentences':len(lengths), 'rhythm_mean_length':float(lengths.mean()) if len(lengths) else 0,
         'rhythm_cv':float(lengths.std()/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_first_relative':float(lengths[0]/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_last_relative':float(lengths[-1]/max(lengths.mean(),1)) if len(lengths) else 0,
         'rhythm_slope':float(np.polyfit(np.linspace(0,1,len(lengths)),lengths/max(lengths.mean(),1),1)[0]) if len(lengths)>1 else 0,
         'rhythm_mean_jump':float(np.abs(np.diff(lengths)).mean()/max(lengths.mean(),1)) if len(lengths)>1 else 0,
         'rhythm_alternation':float(np.mean(np.diff(lengths)[:-1]*np.diff(lengths)[1:]<0)) if len(lengths)>2 else 0}
    groups=[]
    for t in tokens:
        if t.dep_=='conj' or not any(c.dep_=='conj' for c in t.children): continue
        heads=sorted(coord_heads(t),key=lambda x:x.i)
        k=len(heads)
        if k<2: continue
        same_pos=len({h.pos_ for h in heads})==1
        groups.append({'id':row.id,'prompt_id':row.prompt_id,'model':row.model,'size':k,'same_pos':same_pos,'heads':' | '.join(h.text for h in heads),'head_pos':' | '.join(h.pos_ for h in heads),'sentence':t.sent.text})
    f['coord_rate']=rate(len(groups),n)
    for k in [2,3,4]: f[f'coord_{k}_rate']=rate(sum(g['size']==k for g in groups),n)
    f['coord_5plus_rate']=rate(sum(g['size']>=5 for g in groups),n)
    f['coord_three_share']=sum(g['size']==3 for g in groups)/max(len(groups),1)
    f['coord_three_parallel_rate']=rate(sum(g['size']==3 and g['same_pos'] for g in groups),n)
    def representation(fn):
        return ' SENTBOUNDARY '.join(' '.join(fn(t) for t in s if not t.is_space and not t.is_punct) for s in sentences)
    return f,r,groups,representation(lambda t:t.pos_),representation(lambda t:t.dep_),representation(lambda t:t.pos_+'_'+t.dep_)


def run(train, OUT):
    import spacy
    nlp=spacy.load("en_core_web_sm", disable=["ner"])
    print("spaCy:",spacy.__version__,"model:",nlp.meta["version"])
    data=load_data(train)
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]; matches=[]
    for r in data.itertuples(index=False):
        f,audit=extract(r.text)
        rows.append({'id':r.id,'prompt_id':r.prompt_id,'model':r.model,**f})
        matches.extend({'id':r.id,'prompt_id':r.prompt_id,'model':r.model,'feature':k,'sentence_index':i,'match':m,'context':s} for k,i,m,s in audit)
    features=pd.DataFrame(rows); hits=pd.DataFrame(matches)
    print(features.shape)

    syntax_rows=[]; rhythm_rows=[]; coord=[]; reps=[]
    for i,(row,doc) in enumerate(zip(data.itertuples(index=False),nlp.pipe(data.text,batch_size=32))):
        f,r,g,p,d,j=syntax(doc,row)
        syntax_rows.append(f); rhythm_rows.append(r); coord.extend(g); reps.append((p,d,j))
        if (i+1)%300==0: print('Parsed',i+1,flush=True)
    S=pd.DataFrame(syntax_rows).fillna(0); R=pd.DataFrame(rhythm_rows).fillna(0)
    G=pd.DataFrame(coord); T=pd.DataFrame(reps,columns=['pos','dep','pos_dep'])
    assert len(S)==len(data)==len(T)
    G.to_csv(OUT/'coordination_candidates.csv',index=False)
    if not G.empty:
        audit=pd.concat([g.sample(min(5,len(g)),random_state=42) for _,g in G.assign(size_group=G['size'].clip(upper=5)).groupby(['model','size_group'])],ignore_index=True)
        audit['valid_coordination']=''; audit['actual_size']=''; audit['parallel_structure']=''
        audit.to_csv(OUT/'coordination_audit.csv',index=False)
        counts=pd.crosstab(G.model,G['size'].clip(upper=5)); shares=counts.div(counts.sum(axis=1),axis=0)
        counts.to_csv(OUT/'coordination_counts.csv'); shares.to_csv(OUT/'coordination_shares.csv')
        display(shares)
        shares.plot.bar(stacked=True,figsize=(13,5)); plt.ylabel('Share among detected groups'); plt.tight_layout(); plt.savefig(OUT/'coordination_distribution.png',dpi=150); plt.show()


    from scipy.stats import friedmanchisquare
    from statsmodels.stats.multitest import multipletests
    numeric=pd.concat([features.drop(columns=['id','prompt_id','model']),S,R],axis=1)
    assert numeric.columns.is_unique
    all_features=pd.concat([data[['id','prompt_id','model']],numeric],axis=1)
    all_features.to_csv(OUT/'features.csv',index=False)
    all_features.groupby('model')[numeric.columns].mean().to_csv(OUT/'model_means.csv')
    tests=[]
    for col in numeric:
        p=all_features.pivot(index='prompt_id',columns='model',values=col).dropna()
        if np.ptp(p.to_numpy())==0: continue
        stat,pv=friedmanchisquare(*p.to_numpy().T)
        if np.isfinite(pv): tests.append({'feature':col,'n_prompts':len(p),'kendall_w':stat/(len(p)*(p.shape[1]-1)),'p':pv})
    tests=pd.DataFrame(tests)
    tests['p_holm']=multipletests(tests.p,method='holm')[1]
    tests=tests.sort_values('kendall_w',ascending=False); tests.to_csv(OUT/'matched_prompt_tests.csv',index=False); display(tests.head(20))

    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline, FeatureUnion
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from catboost import CatBoostClassifier
    labels=np.sort(data.model.unique())
    y=data.model.to_numpy()
    struct_cols=['n_sentences','n_paragraphs','sentence_length_cv','paragraph_length_cv','mean_sentence_words','first_sentence_fraction','last_sentence_fraction','adjacent_same_start','question_rate','list_runs','list_three_runs','has_list']
    rhet_cols=[c for c in features if c not in ['id','prompt_id','model','n_words']+struct_cols]
    X={'length':numeric[['n_words']], 'rhetoric':numeric[rhet_cols], 'structure':numeric[struct_cols], 'syntax':S,'rhythm':R,'all_numeric':numeric}
    # Remove constant columns only via the estimators; no label-dependent feature selection.
    for frame in X.values(): assert np.isfinite(frame.to_numpy()).all()

    def logreg(): return LogisticRegression(C=1,max_iter=1500,random_state=42)
    def numeric_model(): return make_pipeline(StandardScaler(),logreg())
    def tags_model(): return make_pipeline(TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,ngram_range=(1,5),min_df=2,sublinear_tf=True),logreg())
    def lexical_model():
        return make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,lowercase=False,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,lowercase=False,sublinear_tf=True))]),LogisticRegression(C=5,max_iter=1000,random_state=42))
    configs={k:(numeric_model,v) for k,v in X.items()}
    configs.update({k:(tags_model,T[k]) for k in T})
    configs['lexical']=(lexical_model,data.text)
    configs['numeric_catboost']=(lambda:CatBoostClassifier(iterations=500,depth=5,learning_rate=.05,random_seed=42,verbose=False,thread_count=4,allow_writing_files=False),numeric)
    names=list(configs)+['lexical_plus_syntax']
    pred={k:np.zeros((len(data),len(labels))) for k in names}; folds=np.full(len(data),-1)
    for fold,(tr,te) in enumerate(GroupKFold(n_splits=5).split(data,groups=data.prompt_id)):
        folds[te]=fold
        for name,(factory,frame) in configs.items():
            model=factory().fit(frame.iloc[tr],y[tr]); p=model.predict_proba(frame.iloc[te]); pred[name][te]=p[:,[list(model.classes_).index(l) for l in labels]]
            print(fold,name,round(balanced_accuracy_score(y[te],labels[pred[name][te].argmax(1)]),4),flush=True)
        pred['lexical_plus_syntax'][te]=.8*pred['lexical'][te]+.1*pred['pos_dep'][te]+.1*pred['numeric_catboost'][te]
    assert (folds>=0).all()
    summary=[]; fold_results=[]
    oof=data[['id','prompt_id','model']].copy(); oof['fold']=folds
    for name,p in pred.items():
        assert np.allclose(p.sum(1),1)
        yp=labels[p.argmax(1)]; oof[name]=yp
        summary.append({'model':name,'balanced_accuracy':balanced_accuracy_score(y,yp),'macro_f1':f1_score(y,yp,average='macro')})
        for f in range(5):
            m=folds==f; fold_results.append({'model':name,'fold':f,'balanced_accuracy':balanced_accuracy_score(y[m],yp[m])})
    summary=pd.DataFrame(summary).sort_values('balanced_accuracy',ascending=False); display(summary)
    summary.to_csv(OUT/'summary.csv',index=False); pd.DataFrame(fold_results).to_csv(OUT/'fold_results.csv',index=False); oof.to_csv(OUT/'oof_predictions.csv',index=False)
    summary.sort_values('balanced_accuracy').plot.barh(x='model',y='balanced_accuracy',legend=False,figsize=(9,6)); plt.axvline(1/18,linestyle='--',color='gray'); plt.tight_layout(); plt.savefig(OUT/'classification.png',dpi=150); plt.show()

if __name__ == '__main__':
    args=arguments('Syntactic fingerprints and prompt-grouped classification')
    run(args.train,args.out)
