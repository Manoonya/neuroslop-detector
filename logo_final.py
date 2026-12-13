"""Repeat final architecture selection with each public generator removed.

Train/validation exclude the held-out generator, all original hostname groups
stay fixed, and the test contains the held-out generator plus human controls.
Other research comparators retain their previously computed identical folds.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
import json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from compare_architecture import fit_transfer, transfer_scores
from research import dataset, augmented, train_feature, feature_scores, write_json
from experiment import threshold, predict_frame
from evaluate import evaluate

def main():
    out=Path('results_v2/local_mps');dest=Path('results_final/logo');dest.mkdir(exist_ok=True)
    public=dataset();full=augmented(public,out/'paired.parquet');rows=[];decisions=[]
    for index,generator in enumerate(sorted(public.loc[public.label.eq(1),'generator'].unique())):
        target=dest/f'fold_{index}.json'
        if target.exists():
            item=json.loads(target.read_text());rows.append(item['metrics']);decisions.append(item['selection']);continue
        started=time.perf_counter()
        tr=full.split.eq('train')&full.generator.ne(generator)
        va=(public.split.eq('val')&public.generator.ne(generator)).to_numpy()
        te=(public.split.eq('test')&((public.label==0)|(public.generator==generator))).to_numpy()
        train_public=(public.split.eq('train')&public.generator.ne(generator)).to_numpy()
        print('LOGO start',index,generator,flush=True)
        style=train_feature(full.loc[tr]);a=feature_scores(style,public.text)
        pipe=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=3,
            max_features=300000,sublinear_tf=True),LogisticRegression(C=4,class_weight='balanced',
            max_iter=2000,random_state=42)).fit(full.loc[tr,'text'].str[:10000],full.loc[tr,'label'])
        b=pipe.decision_function(public.text.str[:10000])
        a=(a-a[train_public].mean())/a[train_public].std()
        b=(b-b[train_public].mean())/b[train_public].std()
        mixtures=[w*a+(1-w)*b for w in [0,.25,.5,.75,1]]
        base=max(mixtures,key=lambda s:average_precision_score(public.label.values[va],s[va]))
        transferred=transfer_scores(fit_transfer(full.loc[tr]),public.text)
        ap_base=float(average_precision_score(public.label.values[va],base[va]))
        ap_transfer=float(average_precision_score(public.label.values[va],transferred[va]))
        chosen='transfer' if ap_transfer>ap_base else 'baseline'
        s=transferred if chosen=='transfer' else base
        cut=threshold(public.label.values[va],s[va]);p=predict_frame(public,s,cut)
        p.loc[te].to_csv(dest/f'fold_{index}_predictions.csv',index=False)
        metric={'method':'cpu_ensemble','held_out_generator':generator,'threshold':cut,
                **evaluate(public.loc[te],p.loc[te],n_boot=0)}
        decision={'generator':generator,'selected':chosen,'baseline_validation_ap':ap_base,
                  'transfer_validation_ap':ap_transfer,'threshold':cut,'seconds':time.perf_counter()-started}
        write_json(target,{'metrics':metric,'selection':decision});rows.append(metric);decisions.append(decision)
        print('LOGO done',decision,flush=True)
    old=pd.read_csv(out/'logo.csv').query("method != 'cpu_ensemble'")
    # Match the original flat metric CSV schema; full slice metrics remain in fold JSONs.
    for row,decision in zip(rows,decisions):
        row['held_out_generator']=decision['generator']
        row['threshold']=decision['threshold']
    final=pd.DataFrame(rows)[list(old.columns)]
    pd.concat([old,final]).to_csv(out/'logo.csv',index=False)
    write_json(Path('results_final/logo_selection.json'),decisions)
    print('Final LOGO complete',flush=True)

if __name__=='__main__':main()
