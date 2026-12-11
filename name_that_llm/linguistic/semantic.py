import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import load_data, arguments

def display(frame):
    print(frame.to_string() if hasattr(frame, 'to_string') else frame)

def run(train, OUT):
    import spacy
    from scipy.stats import friedmanchisquare
    from sentence_transformers import SentenceTransformer
    data=load_data(train)
    OUT.mkdir(parents=True,exist_ok=True)
    nlp = spacy.blank('en')
    nlp.add_pipe('sentencizer')
    sentences = [[s.text.strip() for s in doc.sents if s.text.strip()] for doc in nlp.pipe(data.text, batch_size=128)]
    flat = [s for ss in sentences for s in ss]
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    emb = encoder.encode(flat, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    print(len(flat), emb.shape)

    rows=[]
    pairs=[]
    positions=[]
    start=0
    for meta, ss in zip(data.itertuples(index=False), sentences):
        k=len(ss)
        e=emb[start:start+k]; start+=k
        sim=e @ e.T
        tri=np.triu_indices(k,1)
        row=dict(id=meta.id,prompt_id=meta.prompt_id,model=meta.model,n_sent=k,n_words=len(meta.text.split()))
        row.update(adjacent_similarity=float(np.diag(sim,1).mean()) if k>1 else np.nan,
                   first_last_similarity=float(sim[0,-1]) if k>1 else np.nan,
                   all_pair_similarity=float(sim[tri].mean()) if k>1 else np.nan,
                   max_previous_second=float(sim[1,0]) if k>1 else np.nan,
                   max_previous_third=float(sim[2,:2].max()) if k>2 else np.nan,
                   max_previous_fourth=float(sim[3,:3].max()) if k>3 else np.nan)
        rows.append(row)
        for i,j in zip(*tri):
            pairs.append(dict(id=meta.id,prompt_id=meta.prompt_id,model=meta.model,i=i,j=j,similarity=float(sim[i,j]),sentence_a=ss[i],sentence_b=ss[j]))
        for j in range(1,k):
            positions.append(dict(id=meta.id,model=meta.model,prompt_id=meta.prompt_id,position=j+1,previous_max=float(sim[j,:j].max())))
    features=pd.DataFrame(rows)
    features.to_csv(OUT/'features.csv',index=False)
    pair_df=pd.DataFrame(pairs)
    # Sample both highly similar and ordinary pairs for manual review.
    audit=pd.concat([g.nlargest(3,'similarity') for _,g in pair_df.groupby('model')]+[g.sample(min(5,len(g)),random_state=42) for _,g in pair_df.groupby('model')]).drop_duplicates(['id','i','j'])
    audit['manual_redundancy']=''
    audit.to_csv(OUT/'audit_candidates.csv',index=False)
    pd.DataFrame(positions).to_csv(OUT/'position_similarity.csv',index=False)
    cols=['adjacent_similarity','first_last_similarity','all_pair_similarity','max_previous_second','max_previous_third','max_previous_fourth']
    means=features.groupby('model')[cols].mean()
    means.to_csv(OUT/'model_means.csv')
    display(means.round(4))

    def holm(p):
        p=np.asarray(p); order=np.argsort(p); result=np.empty(len(p)); result[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
        return result

    def matched_tests(frame):
        results=[]
        for c in cols:
            wide=frame.pivot(index='prompt_id',columns='model',values=c).reindex(columns=sorted(data.model.unique())).dropna()
            if len(wide)<2: continue
            q,p=friedmanchisquare(*wide.to_numpy().T)
            if not np.isfinite(p): continue
            results.append(dict(feature=c,n_prompts=len(wide),statistic=q,p_value=p,kendall_w=q/(len(wide)*17)))
        r=pd.DataFrame(results)
        if len(r): r['p_holm']=holm(r.p_value)
        return r
    r=matched_tests(features); r.to_csv(OUT/'matched_prompt_tests.csv',index=False); display(r)
    # Within each exact sentence-count stratum, descriptive model means (not a matched test).
    stratified=features.groupby(['model','n_sent'])[cols].agg(['mean','count'])
    stratified.to_csv(OUT/'sentence_count_stratified.csv')
    fig,ax=plt.subplots(figsize=(11,6)); means[['adjacent_similarity','first_last_similarity','all_pair_similarity']].plot.bar(ax=ax); ax.set_ylabel('Mean cosine similarity'); fig.tight_layout(); fig.savefig(OUT/'similarity.png',dpi=180); plt.show()

if __name__=='__main__':
    a=arguments('Semantic cohesion and sentence progression')
    run(a.train,a.out)
