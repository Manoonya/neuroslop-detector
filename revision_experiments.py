"""Pre-specified retrospective ablations; NEVER replaces submission weights.

Run freeze before any new collection or experiment, then ablation/diagnostics.
Public test was inspected previously; no independent-test claim is made for it.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import argparse, hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from compare_architecture import fit_transfer, transfer_scores
from evaluate import core
from experiment import threshold
from portable_features import crop
from research import dataset, augmented, write_json

OUT=Path('results_revision')
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def freeze():
    OUT.mkdir(exist_ok=True)
    p=OUT/'protocol.json'
    if p.exists(): raise FileExistsError('Keep original protocol; use a separate project for another experiment')
    model=joblib.load('submission/model.joblib')
    write_json(p,{'created_utc':datetime.now(timezone.utc).isoformat(),
      'model_sha256':digest('submission/model.joblib'),'threshold':model['threshold'],
      'split_sha256':digest('results/split.csv'),'public_sha256':digest('data/public.parquet'),
      'deployment_policy':'Keep existing model and threshold irrespective of all new results. No test-based selection.',
      'ablation':['public_only','filtered_110_existing','filtered_balanced_generator_language','raw_mass_matched'],
      'balance':'Equal effective mass per generator x language in synthetic TRAIN only; total synthetic weight 110. Public weights 1. Same fixed architecture and seed; threshold from public validation F1.',
      'raw':'All raw TRAIN generations, deduplicated; total synthetic weight 110. No validation/test augmentation. Filter effect remains partly confounded with text diversity and class-weight calculation.',
      'external':'New StackExchange historical questions, pages 2-4 ordered by votes, last edit <=2021; deterministic hash selection, exclude prior normalized text/URL overlaps. Target 20 human sources per language x genre (QA, code-QA, science-QA). Qwen2.5-3B MLX 4-bit rewrites, greedy, max1024tokens. Score once with frozen model. Report all attempts and technical-pass subset, never filter by detector score.',
      'external_limits':'Source-disjoint documents, not necessarily unseen hostnames or LLM pretraining data. Historical human labels are assumed, not verified. Science-QA is not scientific abstracts.',
      'cc':'Supplement 2024/2026 RU domains using fixed original direct-index procedure, quota 30, exclude existing IDs and year/text hashes. No collection stopping based on scores. Historical diagnostics are retrospective.',
      'public_test_status':'Already inspected in prior development; all public ablations exploratory, not a new independent test.',
      'precision_confound':'Balancing does not disentangle Phi family from its 4-bit precision. No unsupported causal claim.'})
    print('Protocol frozen',p,flush=True)
def checked():
    p=json.loads((OUT/'protocol.json').read_text())
    assert digest('submission/model.joblib')==p['model_sha256']
    assert digest('results/split.csv')==p['split_sha256']
    return p
def ablation():
    checked(); public=dataset(); full=augmented(public,'results_v2/local_mps/paired.parquet')
    tr=public[public.split.eq('train')].copy(); ft=full[full.split.eq('train')].copy()
    synth=~ft.id.isin(public.id); assert synth.sum()==110
    w=np.ones(len(ft));counts=ft.loc[synth].groupby(['generator','lang']).id.transform('size')
    w[synth.to_numpy()]=110/(len(ft.loc[synth].groupby(['generator','lang']))*counts.to_numpy())
    ft.assign(sample_weight=w).loc[synth,['id','generator','lang','sample_weight']].to_csv(OUT/'balanced_train_weights.csv',index=False)
    raw=pd.read_json('results_v2/local_mps/generated.jsonl',lines=True,dtype={'id':str})
    known=public.set_index('id'); assert set(raw.source_id)<=set(known.index)
    assert (raw.split==raw.source_id.map(known.split)).all()
    raw=raw[raw.split.eq('train')].drop_duplicates('text');raw=raw[~raw.text.isin(public.text)]
    rt=pd.concat([tr,raw],ignore_index=True);rw=np.r_[np.ones(len(tr)),np.full(len(raw),110/len(raw))]
    specs=[('public_only',tr,None),('filtered_110_existing',ft,None),
           ('filtered_balanced_generator_language',ft,w),('raw_mass_matched',rt,rw)]
    rows=[]; test_predictions={}
    for name,train,weights in specs:
        predpath=OUT/(name+'_predictions.csv')
        if predpath.exists():
            scored=pd.read_csv(predpath,dtype={'id':str}); scores=public[['id']].merge(scored,on='id',validate='one_to_one').score.to_numpy()
        else:
            print('Fitting',name,len(train),flush=True)
            model=joblib.load('submission/model.joblib') if name=='filtered_110_existing' else fit_transfer(train,weights)
            scores=transfer_scores(model,public.text)
            public[['id','split']].assign(score=scores).to_csv(predpath,index=False)
        val=public.split.eq('val');cut=threshold(public.label[val].to_numpy(),scores[val])
        # Record validation threshold before any test evaluation.
        write_json(OUT/(name+'_validation_decision.json'),{'threshold':cut,'source':'public validation F1','deployment_change':False})
        for split in ['val','test']:
            m=public.split.eq(split);s=scores[m];y=public.label[m].to_numpy()
            rows.append({'variant':name,'split':split,'n_train':len(train),'synthetic_rows':len(train)-len(tr),
                         'synthetic_weight':float(len(train)-len(tr) if weights is None else np.sum(weights[len(tr):])),
                         'threshold':cut,**core(y,s,(s>=cut).astype(int))})
        test_predictions[name]=scores[public.split.eq('test')]
        pd.DataFrame(rows).to_csv(OUT/'augmentation_ablation.csv',index=False)
        print(rows[-2:],flush=True)
    # Paired group bootstrap on the SAME public test, uncertainty not model selection.
    test=public[public.split.eq('test')].reset_index(drop=True); idx=test.groupby('group_id').indices
    groups=list(idx);rng=np.random.default_rng(42);deltas={n:[] for n in test_predictions if n!='filtered_110_existing'}
    from sklearn.metrics import average_precision_score
    for _ in range(1000):
        sample=np.concatenate([idx[g] for g in rng.choice(groups,len(groups),replace=True)])
        y=test.label.iloc[sample]
        if y.nunique()!=2:continue
        base=average_precision_score(y,test_predictions['filtered_110_existing'][sample])
        for n in deltas:deltas[n].append(float(average_precision_score(y,test_predictions[n][sample])-base))
    write_json(OUT/'ablation_paired_bootstrap.json',{n:{'delta_ap_vs_existing':float(average_precision_score(test.label,test_predictions[n])-average_precision_score(test.label,test_predictions['filtered_110_existing'])),'ci95':np.percentile(v,[2.5,97.5]).tolist(),'n_boot':len(v)} for n,v in deltas.items()})
    checked()
def diagnostics():
    p=checked();model=joblib.load('submission/model.joblib');public=dataset()
    cc=pd.read_parquet('results_v2/local_mps/cc_documents.parquet')
    old=cc[cc.year.lt(2022)].copy();pub=public[public.split.eq('test')&public.label.eq(0)].copy()
    frames=[]
    for name,d in [('historical_cc',old),('public_test_human',pub)]:
        texts=d.text.map(crop).tolist();d=d.copy()
        d['tfidf_score']=model['tfidf'].predict_proba(texts)[:,1];d['style_score']=model['style'].predict_proba(texts)[:,1]
        d['score']=.75*d.tfidf_score+.25*d.style_score;d['pred']=(d.score>=p['threshold']).astype(int)
        d['length']=d.text.str.len();d['length_bin']=pd.cut(d.length,[0,1000,3000,8000,np.inf],right=False,labels=['<1k','1k-3k','3k-8k','>=8k'])
        d['cohort']=name;frames.append(d)
    data=pd.concat(frames,ignore_index=True)
    data.drop(columns='text').to_csv(OUT/'historical_components.csv',index=False)
    summaries=[]
    for keys,d in data.groupby(['cohort','lang']):
        summaries.append(dict(zip(['cohort','lang'],keys))|{'n':len(d),'fpr':float(d.pred.mean()),'median_length':float(d.length.median()),'fraction_short':float((d.length<1000).mean()),'tfidf_score_mean':float(d.tfidf_score.mean()),'style_score_mean':float(d.style_score.mean())})
    pd.DataFrame(summaries).to_csv(OUT/'historical_shift.csv',index=False)
    old=data[data.cohort.eq('historical_cc')]
    old.groupby(['lang','domain']).agg(n=('id','size'),false_positives=('pred','sum'),fpr=('pred','mean'),median_length=('length','median'),tfidf_mean=('tfidf_score','mean'),style_mean=('style_score','mean')).to_csv(OUT/'historical_domains.csv')
    data.groupby(['cohort','lang','length_bin'],observed=True).agg(n=('id','size'),fpr=('pred','mean')).to_csv(OUT/'historical_length_strata.csv')
    write_json(OUT/'historical_interpretation.json',{'model_unchanged':True,'threshold_unchanged':True,'purpose':'Diagnose domain/language/length shift; not infer LLM prevalence in pre-2022 pages. Component probabilities use different scales; averages are descriptive, not causal feature attribution. No threshold adjustment to force historical zero.'})
    print('Historical diagnostics saved',len(old),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','ablation','diagnostics']);a=p.parse_args()
    {'freeze':freeze,'ablation':ablation,'diagnostics':diagnostics}[a.stage]()
