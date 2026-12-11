"""Regenerate the completed frozen classical robustness run using the existing team code."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import zipfile
from sklearn.metrics import balanced_accuracy_score, f1_score
import pathlib
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from name_that_llm.protocol import load_data,load_protocol
from name_that_llm.robustness import load_stage2_hyperparams
from name_that_llm.stylometry import transform_stylometry,FEATURE_NAMES
from name_that_llm.stylometry_experiments import build_catboost,build_tfidf_vectorizer,aligned_proba
from name_that_llm.transforms import TRANSFORMATIONS,apply_transformation
from name_that_llm.evaluation import prediction_frame
from threadpoolctl import threadpool_limits

def run(data_path,root,out):
 data=load_data(pathlib.Path(data_path)); protocol=load_protocol(root/'protocol/anna-groupkfold'); protocol.validate_frame(data)
 c,_=load_stage2_hyperparams(root/'results/stylometry-anna-groupkfold',protocol); print(protocol.protocol_id,c,flush=True)
 assert protocol.protocol_id=='27814285d5038e03'
 views={v:apply_transformation(data.text,v) for v in TRANSFORMATIONS}; X={v:transform_stylometry(t).set_axis(data.index,axis=0) for v,t in views.items()}; print('features done',flush=True)
 parts=[]
 with threadpool_limits(limits=4):
  for fold in range(protocol.n_splits):
   split=protocol.split(data,fold); tr=split.train_full.index; te=split.test.index; y=split.train_full.model
   vec=build_tfidf_vectorizer(); clf=LogisticRegression(C=c[fold],max_iter=1000,random_state=42).fit(vec.fit_transform(views['Original'].loc[tr]),y)
   st=build_catboost(thread_count=4); st.fit(X['Original'].loc[tr,list(FEATURE_NAMES)],y)
   for v in views:
    for m,p in [('TF-IDF',aligned_proba(clf,vec.transform(views[v].loc[te]),protocol.labels)),('Stylometry',aligned_proba(st,X[v].loc[te,list(FEATURE_NAMES)],protocol.labels))]:
     fr=prediction_frame(split.test,p,protocol.labels,fold=fold,protocol=protocol); fr['model']=m; fr['transformation']=v; parts.append(fr)
   print('fold',fold,flush=True)
   pd.concat(parts).to_csv(out,index=False)
 return pd.concat(parts,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,required=True,help='Local output directory (outside Git)')
    args=parser.parse_args()
    DATA=args.train; ROOT=args.root; OUT=args.out
    OUT.mkdir(parents=True,exist_ok=True)
    oof=run(DATA,ROOT,OUT/'oof.csv')
    data=load_data(DATA); protocol=load_protocol(ROOT/'protocol/anna-groupkfold'); protocol.validate_frame(data)
    assert len(oof)==2*9*len(data) and not oof.duplicated(['model','transformation','id']).any()
    rows=[]
    for (m,v),p in oof.groupby(['model','transformation'],sort=False):
        a=p.set_index('id').loc[data.id]; assert np.array_equal(a.y_true.to_numpy(),data.model.to_numpy())
        assert np.array_equal(a.fold.to_numpy(),data.prompt_id.map(protocol.fold_by_prompt).to_numpy())
        rows.append({'model':m,'transformation':v,'balanced_accuracy':balanced_accuracy_score(a.y_true,a.y_pred),'macro_f1':f1_score(a.y_true,a.y_pred,average='macro')})
    summary=pd.DataFrame(rows)
    orig=summary[summary.transformation.eq('Original')].set_index('model').balanced_accuracy
    summary['delta_ba_pp']=100*(summary.balanced_accuracy-summary.model.map(orig))
    summary.to_csv(OUT/'summary.csv',index=False)
    ref=pd.read_csv(ROOT/'results/robustness-anna-groupkfold/summary.csv'); ref=ref[(ref['mode']=='Frozen') & ref.model.isin(['tfidf_tuned','style_vova'])].copy(); ref.model=ref.model.map({'tfidf_tuned':'TF-IDF','style_vova':'Stylometry'})
    check=summary.merge(ref[['model','transformation','balanced_accuracy','macro_f1']],on=['model','transformation'],suffixes=('_new','_reference'))
    check['ba_difference_pp']=100*(check.balanced_accuracy_new-check.balanced_accuracy_reference)
    check.to_csv(OUT/'reproduction_check.csv',index=False)
    audit={'protocol_id':protocol.protocol_id,'data_fingerprint':protocol.metadata['data_fingerprint'],'n_rows':len(data),'n_prompts':data.prompt_id.nunique(),'n_predictions':len(oof),'mode':'Frozen','versions':{p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','catboost','scipy']},'C_by_fold':load_stage2_hyperparams(ROOT/'results/stylometry-anna-groupkfold',protocol)[0]}
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2))
    print(summary.to_string(index=False)); print('Reference deviations (pp):',check.groupby('model').ba_difference_pp.apply(lambda s:s.abs().max()).to_dict())
    archive=OUT.parent/'classical_robustness_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['oof.csv','summary.csv','reproduction_check.csv','audit.json']:
            z.write(OUT/name,name)
    print('Saved:',archive)


if __name__=='__main__':
    main()
