import argparse
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, friedmanchisquare
from pathlib import Path

def run(source, out):
    f=pd.read_csv(source/'features.csv'); o=pd.read_csv(source/'oof_predictions.csv')
    assert f[['id','prompt_id','model']].equals(o[['id','prompt_id','model']])
    cols=[c for c in f if c.startswith(('pos_','dep_'))]+['mean_dependency_depth','mean_dependency_distance','gerund_rate','infinitive_rate','mean_sentence_max_depth','adjacent_pos_similarity','adjacent_pos_prefix','sentence_template_unique_ratio']
    f=f[f.prompt_id.isin(f.groupby('prompt_id').size().loc[lambda x:x==18].index)].copy(); f=f.sort_values(['prompt_id','model']); labels=sorted(f.model.unique()); pids=sorted(f.prompt_id.unique()); a=f[cols].to_numpy().reshape(len(pids),18,-1); print('finite',np.isfinite(a).all(),a.shape)
    # Remove prompt-specific mean; scale by pooled residual SD, discard constant features.
    r=a-a.mean(axis=1,keepdims=True); sd=r.std(axis=(0,1)); keep=sd>1e-10; r=r[:,:,keep]/sd[keep]; cols=np.array(cols)[keep];
    # dispersion around each model centroid and separation from others, normalized by number of features
    cent=r.mean(axis=0); dist=np.sqrt(((r-cent)**2).mean(axis=2)); diversity=np.sqrt((dist**2).mean(axis=0)); separation=np.sqrt(((cent-cent.mean(axis=0))**2).mean(axis=1));
    rec=pd.DataFrame({c:o[c].eq(o.model).groupby(o.model).mean() for c in ['pos','syntax','numeric_catboost','lexical','lexical_plus_syntax']})
    # bootstrap complete prompts, recompute centroids; scaling held fixed
    rng=np.random.default_rng(42); boot=[]
    for i in range(10000):
     b=r[rng.integers(len(r),size=len(r))]; boot.append(np.sqrt(((b-b.mean(axis=0))**2).mean(axis=(0,2))))
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    tab=pd.DataFrame({'model':labels,'dispersion':diversity,'ci_low':lo,'ci_high':hi,'centroid_separation':separation}).set_index('model').join(rec).sort_values('dispersion'); print(tab.round(4).to_string());
    correlations=[]
    for c in rec:
        for measure in ['dispersion','centroid_separation']:
            rho,p=spearmanr(tab[measure],tab[c]); correlations.append(dict(classifier=c,measure=measure,rho=rho,p_value=p))
    # Friedman on leave-one-prompt-out distance from each model's centroid, avoiding self influence
    loo=(r.sum(axis=0)[None,:,:]-r)/(len(r)-1); d=np.sqrt(((r-loo)**2).mean(axis=2)); test=friedmanchisquare(*d.T); print('friedman',test,'W',test.statistic/(len(r)*17)); print('cols',len(cols))
    out.mkdir(parents=True,exist_ok=True);tab.to_csv(out/'model_diversity.csv'); pd.DataFrame(d,index=pids,columns=labels).to_csv(out/'prompt_distances.csv');
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,7)); t=tab.iloc[::-1]; ax.errorbar(t.dispersion,range(len(t)),xerr=[t.dispersion-t.ci_low,t.ci_high-t.dispersion],fmt='o',capsize=3);ax.set_yticks(range(len(t)),t.index);ax.set_xlabel('Prompt-centered syntactic dispersion (RMS)');ax.set_title('Within-model stylistic variation');fig.tight_layout();fig.savefig(out/'diversity.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5));ax.scatter(tab.dispersion,tab.pos);ax.set(xlabel='Syntactic dispersion',ylabel='POS-only recall',title='Style variability versus recognizability');fig.tight_layout();fig.savefig(out/'diversity_recall.png',dpi=180)

    pd.DataFrame(correlations).to_csv(out/'correlations.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('source',type=Path); p.add_argument('out',type=Path); a=p.parse_args(); run(a.source,a.out)
