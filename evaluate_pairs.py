"""Evaluate frozen methods on held-out paired sources only."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from evaluate import evaluate
from predict import score_texts
from research import encode, judge_scores, write_json

out=Path('results_v2/local_mps')
data=pd.read_parquet(out/'paired.parquet')
data=data[data.split.eq('test')].reset_index(drop=True)
assert data.source_id.nunique()==data[data.label.eq(0)].id.nunique()
methods={}
for name,path in [('features',out/'model.joblib'),('cpu_ensemble',Path('submission/model.joblib'))]:
    m=joblib.load(path);methods[name]=(score_texts(m,data.text.tolist()),m['threshold'])
m=joblib.load(out/'tfidf.joblib')
methods['tfidf']=(m.decision_function(data.text.str[:10000]),json.loads((out/'tfidf_metrics.json').read_text())['threshold'])
m=joblib.load(out/'embedding_classifier.joblib')
methods['embeddings']=(m['classifier'].decision_function(encode(data,out)),m['threshold'])
methods['judge']=(judge_scores(data,out),0.)
for name,(scores,cut) in methods.items():
    predictions=pd.DataFrame({'id':data.id,'score':scores,'pred':(scores>=cut).astype(int)})
    predictions.to_csv(out/f'{name}_paired_predictions.csv',index=False)
    write_json(out/f'{name}_paired_metrics.json',evaluate(data,predictions,n_boot=100,seed=42))
print('Held-out paired evaluation complete:',len(data),'documents',flush=True)
