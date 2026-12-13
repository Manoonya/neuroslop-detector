"""Evaluate frozen models on independently collected human-assumed OOD controls."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from predict import score_texts
from research import encode,judge_scores


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='results_v2/ood.parquet')
    p.add_argument('--results',default='results_v2/local');p.add_argument('--with-judge',action='store_true');a=p.parse_args()
    out=Path(a.results);df=pd.read_parquet(a.data).reset_index(drop=True)
    if not df.label.eq(0).all():raise ValueError('This evaluator expects human-only OOD controls')
    methods={};m=joblib.load(out/'model.joblib');methods['features']=(score_texts(m,df.text.tolist()),m['threshold'])
    m=joblib.load(out/'tfidf.joblib');cut=json.loads((out/'tfidf_metrics.json').read_text())['threshold']
    methods['tfidf']=(m.decision_function(df.text.str[:10000]),cut)
    if Path('submission/model.joblib').exists():
        final=joblib.load('submission/model.joblib')
        methods['cpu_ensemble']=(score_texts(final,df.text.tolist()),final['threshold'])
    if (out/'embedding_classifier.joblib').exists():
        m=joblib.load(out/'embedding_classifier.joblib');methods['embeddings']=(m['classifier'].decision_function(encode(df,out)),m['threshold'])
    if a.with_judge:methods['judge']=(judge_scores(df,out),0.)
    rows=[]
    for name,(s,cut) in methods.items():
        d=df.assign(score=s,pred=(s>=cut).astype(int));d.drop(columns='text').to_csv(out/f'{name}_ood_predictions.csv',index=False)
        for (genre,lang),g in d.groupby(['genre','lang']):
            rows.append({'method':name,'genre':genre,'lang':lang,'n':len(g),'false_positive_rate':g.pred.mean()})
    pd.DataFrame(rows).to_csv(out/'ood_metrics.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
