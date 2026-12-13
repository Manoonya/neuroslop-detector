"""Estimate prevalence with language-specific error correction and cluster bootstrap.

Input documents must carry year, lang, domain, text and id. Domain/year quotas
estimate those sampled strata, not the global Common Crawl prevalence.
"""
import argparse
import json
from itertools import product
from statistics import NormalDist
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from predict import score_texts


def corrected(q, fpr, tpr):
    if tpr <= fpr:
        raise ValueError('Prevalence is unidentified: TPR <= FPR')
    return float(np.clip((q-fpr)/(tpr-fpr),0,1))


def wilson(values):
    # Bonferroni allocation for the three rates q, FPR, TPR. This also
    # prevents a zero-width interval when no positives occur in a small stratum.
    n=len(values);rate=float(np.mean(values));z=NormalDist().inv_cdf(1-.05/6)
    scale=1+z*z/n
    center=(rate+z*z/(2*n))/scale
    width=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/scale
    return max(0.,center-width),min(1.,center+width)


def cluster_sample(df, rng, column):
    groups=list(df.groupby(column,sort=True).indices.values())
    return df.iloc[np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])]


def estimate(documents, calibration, n_boot=1000, seed=42):
    required={'year','lang','domain','id','pred'}
    if not required<=set(documents):raise ValueError(f'Missing columns: {required-set(documents)}')
    if documents.empty:raise ValueError('No CC documents; collect real records first')
    if documents.id.duplicated().any():raise ValueError('Duplicate document IDs')
    if not documents.pred.isin([0,1]).all() or not calibration.pred.isin([0,1]).all():
        raise ValueError('pred must be binary')
    if n_boot < 100:raise ValueError('Use at least 100 bootstrap repetitions')
    rng=np.random.default_rng(seed);rows=[];diagnostics=[]
    for (year,lang,domain),sample in documents.groupby(['year','lang','domain']):
        cal=calibration[calibration.lang==lang]
        if cal.label.nunique()!=2:
            raise ValueError(f'No two-class calibration for {lang}; do not silently pool languages')
        fpr=cal.loc[cal.label==0,'pred'].mean();tpr=cal.loc[cal.label==1,'pred'].mean()
        q=float(sample.pred.mean());point=corrected(q,fpr,tpr)
        estimates=[];unidentified=0
        for _ in range(n_boot):
            c=cluster_sample(cal,rng,'group_id' if 'group_id' in cal else 'id')
            d=cluster_sample(sample,rng,'group_id' if 'group_id' in sample else ('url' if 'url' in sample else 'id'))
            if c.label.nunique()!=2:
                unidentified+=1;continue
            fp=c.loc[c.label==0,'pred'].mean();tp=c.loc[c.label==1,'pred'].mean()
            if tp<=fp:unidentified+=1;continue
            estimates.append(corrected(float(d.pred.mean()),fp,tp))
        if len(estimates)<.95*n_boot:
            raise ValueError(f'Unstable correction for {lang}/{domain}/{year}: {unidentified}/{n_boot} unidentified replicates')
        lo,hi=np.quantile(estimates,[.025,.975])
        qi=wilson(sample.pred)
        fi=wilson(cal.loc[cal.label==0,'pred']);ti=wilson(cal.loc[cal.label==1,'pred'])
        if ti[0]<=fi[1]:
            lo,hi=0.,1.
        else:
            bounds=[corrected(qq,ff,tt) for qq,ff,tt in product(qi,fi,ti)]
            lo=min(lo,min(bounds));hi=max(hi,max(bounds))
        rows.append(dict(year=int(year),lang=lang,domain=domain,n_docs=len(sample),raw_share=q,
                         corrected_share=point,ci_low=float(lo),ci_high=float(hi)))
        diagnostics.append(dict(year=int(year),lang=lang,domain=domain,fpr=float(fpr),tpr=float(tpr),
            calibration_n=len(cal),unidentified_bootstrap=unidentified,
            pre_2022_nonzero=bool(int(year)<2022 and point>.05),
            note='Cluster-bootstrap interval widened by Bonferroni-Wilson rate bounds to avoid boundary degeneracy. Approximate under cluster dependence. Does not cover temporal/domain distribution shift.'))
    return pd.DataFrame(rows),diagnostics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--documents',required=True);p.add_argument('--calibration',required=True)
    p.add_argument('--model',default='submission/model.joblib');p.add_argument('--output',default='cc_share.csv')
    p.add_argument('--n-boot',type=int,default=1000);a=p.parse_args()
    model=joblib.load(a.model);docs=pd.read_parquet(a.documents);cal=pd.read_parquet(a.calibration)
    if 'split' in cal and not cal.split.eq('test').all():raise ValueError('Calibration must contain only held-out test rows')
    for df in [docs,cal]:
        scores=np.concatenate([score_texts(model,df.text.iloc[i:i+32].tolist()) for i in range(0,len(df),32)])
        df['score']=scores;df['pred']=(scores>=model['threshold']).astype(int)
    result,diagnostics=estimate(docs,cal,a.n_boot)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(out,index=False)
    out.with_suffix('.diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2))
    docs.drop(columns='text').to_csv(out.with_suffix('.document_predictions.csv'),index=False)
    print(result.to_string(index=False))

if __name__=='__main__':main()
