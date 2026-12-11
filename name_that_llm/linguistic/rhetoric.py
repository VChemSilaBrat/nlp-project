import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import load_data, arguments

def display(frame):
    print(frame.to_string() if hasattr(frame, 'to_string') else frame)

import re

patterns = {
    'not_but': r'\bnot\b[^.!?;\n]{1,140}?\bbut\b',
    'not_just': r'\bnot\s+(?:just|only|merely|simply)\b[^.!?;\n]{1,140}?(?:\bbut\b|[—–])',
    'rather_than': r'\brather than\b',
    'instead_of': r'\binstead of\b',
    'concession_open': r'^(?:although|though|even though|while|whereas)\b',
    'negative_inversion': r'^(?:not only|never|rarely|seldom|only then|only later)\s+(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|should)\b',
    'it_cleft_candidate': r'^it\s+(?:is|was|[’\']s)\s+[^.!?;]{1,90}?\s+(?:that|who)\b',
    'what_cleft_candidate': r'^what\s+[^.!?;]{1,100}?\s+(?:is|was)\b',
    'ing_open_candidate': r'^\w+ing\b[^.!?;]{1,100}?,',
    'hedging': r'\b(?:perhaps|possibly|arguably|may|might|could|tends to|likely|in part)\b',
    'reformulation': r'\b(?:in other words|that is to say|put differently)\b',
    'example_marker': r'\b(?:for example|for instance|consider the case)\b',
    'conclusion_marker': r'\b(?:ultimately|in summary|in conclusion|to sum up|the bottom line|in short|overall)\b',
    'emphasis': r'\b(?:more importantly|crucially|it is important to note|the key (?:point|is))\b',
    'ordinal_marker': r'^(?:first(?:ly)?|second(?:ly)?|third(?:ly)?|finally)\b',
}
compiled = {k: re.compile(v,re.I) for k,v in patterns.items()}
word_re = re.compile(r"\b[\w]+(?:['’][\w]+)*\b")
bullet_re = re.compile(r'^\s*(?:[-*+•]|\d{1,2}[.)])\s+\S')
# High-precision-ish surface candidate: three short comma-separated spans ending in and/or.
# This counts comma coordination, not syntactic parallelism; manual audit is essential.
coord_re = re.compile(r'\b[^,;.!?\n]{1,70},\s*[^,;.!?\n]{1,70},\s*(?:and|or)\s+[^,;.!?\n]{1,70}', re.I)

def sentences(t):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n+',t) if s.strip()]

def cv(values):
    return float(np.std(values)/np.mean(values)) if values and np.mean(values)>0 else 0.

def extract(t):
    sents=sentences(t); words=word_re.findall(t); nw=max(len(words),1)
    paras=[p for p in re.split(r'\n\s*\n',t.strip()) if p.strip()]
    lengths=[len(word_re.findall(s)) for s in sents]
    plens=[len(word_re.findall(p)) for p in paras]
    f={'n_words':nw,'n_sentences':len(sents),'n_paragraphs':len(paras),
       'sentence_length_cv':cv(lengths),'paragraph_length_cv':cv(plens),
       'mean_sentence_words':float(np.mean(lengths)) if lengths else 0,
       'question_rate':100*t.count('?')/nw,
       'first_sentence_fraction':lengths[0]/nw if lengths else 0,
       'last_sentence_fraction':lengths[-1]/nw if lengths else 0}
    audit=[]
    for key,pat in compiled.items():
        hits=[(i,m.group(),s) for i,s in enumerate(sents) for m in pat.finditer(s)]
        f[key]=100*len(hits)/nw
        for i,m,s in hits: audit.append((key,i,m,s))
    hits=[(i,m.group(),s) for i,s in enumerate(sents) for m in coord_re.finditer(s)]
    f['comma_three_candidate']=100*len(hits)/nw
    for i,m,s in hits: audit.append(('comma_three_candidate',i,m,s))
    runs=[]; run=[]
    for line in t.splitlines()+['']:
        if bullet_re.match(line): run.append(line)
        elif run:
            if len(run)>=2: runs.append(run)
            run=[]
    f['list_runs']=len(runs); f['list_three_runs']=sum(len(r)==3 for r in runs)
    f['has_list']=int(bool(runs))
    for r in runs: audit.append(('formal_list',-1,str(len(r)),'\n'.join(r)))
    starts=[tuple(w.lower() for w in word_re.findall(s)[:2]) for s in sents]
    f['adjacent_same_start']=sum(a==b and len(a)==2 for a,b in zip(starts,starts[1:]))/max(len(starts)-1,1)
    return f,audit


def run(train, OUT):
    data=load_data(train)
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]; matches=[]
    for r in data.itertuples(index=False):
        f,audit=extract(r.text)
        rows.append({'id':r.id,'prompt_id':r.prompt_id,'model':r.model,**f})
        matches.extend({'id':r.id,'prompt_id':r.prompt_id,'model':r.model,'feature':k,'sentence_index':i,'match':m,'context':s} for k,i,m,s in audit)
    features=pd.DataFrame(rows); hits=pd.DataFrame(matches)
    features.to_csv(OUT/'features.csv',index=False)
    # Stratified candidate audit, not an estimate of detector recall.
    audit=pd.concat([g.sample(min(3,len(g)),random_state=42) for _,g in hits.groupby(['feature','model'])],ignore_index=True)
    audit.to_csv(OUT/'audit_candidates.csv',index=False)
    print('Features:',features.shape,'Candidate hits:',len(hits))

    from scipy.stats import friedmanchisquare
    cols=[c for c in features.columns if c not in ['id','prompt_id','model','list_three_runs']]
    means=features.groupby('model')[cols].mean()
    means.to_csv(OUT/'model_means.csv')
    list_stats=features.groupby('model').agg(texts=('id','size'),texts_with_lists=('has_list','sum'),list_runs=('list_runs','sum'),three_runs=('list_three_runs','sum'))
    list_stats['three_share']=list_stats.three_runs/list_stats.list_runs.replace(0,np.nan)
    list_stats.to_csv(OUT/'formal_lists.csv')
    results=[]
    for c in cols:
        pivot=features.pivot(index='prompt_id',columns='model',values=c).dropna()
        if (pivot.nunique(axis=1)<=1).all(): stat,p=0.,1.
        else: stat,p=friedmanchisquare(*pivot.to_numpy().T)
        results.append({'feature':c,'complete_prompts':len(pivot),'friedman_stat':stat,'p_value':p,'kendall_W':stat/(len(pivot)*(pivot.shape[1]-1))})
    stats=pd.DataFrame(results).sort_values('p_value').reset_index(drop=True)
    stats['p_holm']=np.minimum(1,np.maximum.accumulate(stats.p_value.to_numpy()*np.arange(len(stats),0,-1)))
    stats.to_csv(OUT/'matched_prompt_tests.csv',index=False)
    display(stats.head(15)); display(list_stats.sort_values('three_share',ascending=False))

    # Heatmap of model-mean z-scores (each column standardized across models)
    selected=[c for c in list(patterns)+['comma_three_candidate','adjacent_same_start','sentence_length_cv','paragraph_length_cv','has_list'] if means[c].std()>0]
    z=(means[selected]-means[selected].mean())/means[selected].std()
    fig,ax=plt.subplots(figsize=(15,8)); im=ax.imshow(z,cmap='coolwarm',aspect='auto',vmin=-3,vmax=3)
    ax.set_xticks(range(len(selected)),selected,rotation=60,ha='right'); ax.set_yticks(range(len(z)),z.index); fig.colorbar(im,ax=ax,label='Across-model z-score'); fig.tight_layout(); fig.savefig(OUT/'fingerprints.png',dpi=180); plt.show()

if __name__ == '__main__':
    args=arguments('Rhetorical and structural fingerprints')
    run(args.train,args.out)
