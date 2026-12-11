"""Regenerate frozen encoder OOF predictions using authorized fold-specific assets."""
import argparse
import json
import os
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score
from name_that_llm.protocol import load_data, load_protocol
from name_that_llm.transforms import TRANSFORMATIONS, PERTURBATION_NAMES, apply_transformation
from kaggle_submission.inference import load_bundle, predict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=Path('protocol/anna-groupkfold'))
    parser.add_argument('--out',type=Path,required=True,help='Local output directory (outside Git)')
    args=parser.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for the recorded fp16 configuration')
    assets=args.assets.resolve(); OUT=args.out
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=load_protocol(args.protocol)
    data=load_data(args.train)
    protocol.validate_frame(data)
    META=protocol.metadata
    if protocol.protocol_id!='27814285d5038e03':
        raise ValueError('Wrong protocol for the recorded robustness experiment')
    data=data.sort_values('id').reset_index(drop=True)
    data['fold']=data.prompt_id.map(protocol.fold_by_prompt)
    labels=list(protocol.labels)
    PRECISION='fp16'; BATCH_SIZE=16
    bundle, calibration=load_bundle(assets)
    assert bundle['protocol_id']==META['protocol_id']
    assert bundle['data_fingerprint']==META['data_fingerprint']
    assert calibration['data_fingerprint']==META['data_fingerprint']
    assert bundle['labels']==labels
    assert {m['source_run_id'] for m in bundle['models']}=={'8722e47eaad303b6','a6c20f247d695406'}
    assert len(bundle['models'])==10
    for m in bundle['models']:
        assert (assets/m['file']).is_file(), m['file']
    print('Bundle validated:',bundle['bundle_id'])
    print('Transformations:',list(TRANSFORMATIONS))

    names=['Original',*PERTURBATION_NAMES]
    records=[]; audits=[]
    for fold in range(5):
        part=data.loc[data.fold==fold].copy().reset_index(drop=True)
        views=[]
        for name in names:
            v=part[['id','prompt_id','fold','model']].copy()
            v['transformation']=name
            v['text']=apply_transformation(part.text,name)
            views.append(v)
        rows=pd.concat(views,ignore_index=True)
        prob,audit=predict(rows,assets,OUT/'work',device='cuda:0',precision=PRECISION,batch_size=BATCH_SIZE,fold=fold)
        result=rows.drop(columns='text').rename(columns={'model':'y_true'})
        result['y_pred']=np.array(labels)[prob.argmax(1)]
        result['protocol_id']=META['protocol_id']
        for i,label in enumerate(labels): result['p__'+label]=prob[:,i]
        result.to_csv(OUT/f'fold_{fold}.csv',index=False)
        records.append(result); audits.append(audit)
        print('Finished fold',fold,flush=True)
    oof=pd.concat(records,ignore_index=True)
    assert len(oof)==len(data)*len(names) and not oof.duplicated(['id','transformation']).any()
    summary=[]
    for name in names:
        x=oof.loc[oof.transformation==name]
        summary.append({'model':'calibrated_roberta','transformation':name,'mode':'Frozen','balanced_accuracy':balanced_accuracy_score(x.y_true,x.y_pred),'macro_f1':f1_score(x.y_true,x.y_pred,average='macro')})
    summary=pd.DataFrame(summary)
    summary['delta_ba_pp']=100*(summary.balanced_accuracy-summary.balanced_accuracy.iloc[0])
    summary.to_csv(OUT/'summary.csv',index=False)
    oof.to_csv(OUT/'oof.csv',index=False)
    ref_ba=0.3685831469052946
    ref_f1=0.35467612304031443
    check={'protocol_id':META['protocol_id'],'data_fingerprint':META['data_fingerprint'],'bundle_id':bundle['bundle_id'],'reference_original_ba':ref_ba,'reference_original_macro_f1':ref_f1,'observed_original_ba':float(summary.balanced_accuracy.iloc[0]),'observed_original_macro_f1':float(summary.macro_f1.iloc[0]),'audits':audits}
    (OUT/'audit.json').write_text(json.dumps(check,indent=2))
    print('Original BA difference, pp:',100*(summary.balanced_accuracy.iloc[0]-ref_ba))
    if abs(summary.balanced_accuracy.iloc[0]-ref_ba)>0.005: print('WARNING: baseline differs by more than 0.5 pp; investigate before comparison.')
    print(summary.to_string(index=False))

    import zipfile
    archive=OUT.parent/'roberta_robustness_results.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for name in ['summary.csv','oof.csv','audit.json']:
            z.write(OUT/name,name)
    print(archive,archive.stat().st_size)


if __name__=='__main__':
    main()
