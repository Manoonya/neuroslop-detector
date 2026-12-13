"""Rebuild the CatBoost/TF-IDF comparator; does not replace submitted weights.

Run compare_architecture.py and refresh_final.py to select/install final weights.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from research import dataset, save_evaluation, write_json

out=Path('results_v2/local_mps')
public=dataset()
scores=[]
for name in ['features','tfidf']:
    p=pd.read_csv(out/f'{name}_public.csv',dtype={'id':str}).set_index('id')
    scores.append(p.loc[public.id,'score'].to_numpy())
train=public.split.eq('train').to_numpy(); val=public.split.eq('val').to_numpy()
means=[float(s[train].mean()) for s in scores]
scales=[float(s[train].std()) for s in scores]
assert min(scales)>0
normalized=[(s-m)/d for s,m,d in zip(scores,means,scales)]
candidates=[]
for weight in [0.,.25,.5,.75,1.]:
    s=weight*normalized[0]+(1-weight)*normalized[1]
    candidates.append({'feature_weight':weight,'validation_pr_auc':float(average_precision_score(public.label[val],s[val]))})
best=max(candidates,key=lambda r:r['validation_pr_auc'])
weight=best['feature_weight']
score=weight*normalized[0]+(1-weight)*normalized[1]
destination=Path('results_final');destination.mkdir(exist_ok=True)
cut=save_evaluation(public,score,'baseline',destination)
artifact={'kind':'ensemble','components':[joblib.load(out/'model.joblib'),
          {'kind':'tfidf','pipeline':joblib.load(out/'tfidf.joblib')}],
          'weights':[weight,1-weight],'means':means,'scales':scales,'threshold':cut}
joblib.dump(artifact,destination/'baseline.joblib',compress=3)
write_json(destination/'baseline_selection.json',{'criterion':'validation average precision',
    'candidate_feature_weights':[0,.25,.5,.75,1],'candidates':candidates,'selected':best,
    'threshold_criterion':'validation F1','threshold':cut,
    'score_normalization':'means and standard deviations computed on train predictions only',
    'deployment_scope':'CPU style/TF-IDF ensemble; embedding and LLM methods are research comparators',
    'artifact':'results_final/baseline.joblib','refitted_after_test':False})
print(best,flush=True)
