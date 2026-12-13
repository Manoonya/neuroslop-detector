"""Install the validation-selected model and refresh all frozen CPU evaluations.

No generation, downloads, or threshold tuning on test/OOD are performed here.
Run compare_architecture.py first. LOGO is separately rebuilt by logo_final.py.
"""
import json, shutil, hashlib, re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from predict import score_texts
from research import dataset, save_evaluation, write_json, errors
from evaluate import evaluate, core

R=Path('results_v2/local_mps'); F=Path('results_final')

def main():
    decision=json.loads((F/'architecture_selection.json').read_text())
    if not (F/'baseline_metrics.json').exists():
        for source,target in [('cpu_ensemble_metrics.json','baseline_metrics.json'),
                              ('final_selection.json','baseline_selection.json')]:
            shutil.copy(R/source,F/target)
        shutil.copy('submission/model.joblib',F/'baseline.joblib')
    chosen=F/('transfer.joblib' if decision['selected']=='transfer' else 'baseline.joblib')
    shutil.copy(chosen,'submission/model.joblib')
    model=joblib.load(chosen);cut=model['threshold'];public=dataset()
    def scored(data):
        s=np.concatenate([score_texts(model,data.text.iloc[i:i+32].tolist())
                          for i in range(0,len(data),32)])
        return data.assign(score=s,pred=(s>=cut).astype(int))
    scored_public=scored(public)
    save_evaluation(public,scored_public.score.to_numpy(),'cpu_ensemble',R,cut=cut)
    write_json(R/'final_selection.json',{**decision,'threshold':cut,
        'threshold_criterion':'validation F1','artifact':'submission/model.joblib',
        'artifact_sha256':hashlib.sha256(Path('submission/model.joblib').read_bytes()).hexdigest(),
        'refitted_after_test':False})
    errors(public,R)
    pairs=pd.read_parquet(R/'paired.parquet').query("split == 'test'").reset_index(drop=True)
    p=scored(pairs)[['id','score','pred']]
    p.to_csv(R/'cpu_ensemble_paired_predictions.csv',index=False)
    write_json(R/'cpu_ensemble_paired_metrics.json',evaluate(pairs,p,n_boot=100,seed=42))
    data=pd.read_parquet(R/'robustness.parquet');s=scored(data)
    s.drop(columns='text').to_csv(R/'cpu_ensemble_robustness_predictions.csv',index=False)
    summary=pd.read_csv(R/'robustness_summary.csv').query("method != 'cpu_ensemble'")
    rows=[]
    for (mode,lang,label),g in s.groupby(['mode','lang','label']):
        rows.append(dict(method='cpu_ensemble',mode=mode,lang=lang,label=label,n=len(g),
                         positive_rate=g.pred.mean(),meaning='TPR' if label else 'FPR'))
    pd.concat([summary,pd.DataFrame(rows)]).to_csv(R/'robustness_summary.csv',index=False)
    for mode in ['paraphrased_llm','edited_human']:
        part=s[s['mode']==mode].merge(s[s['mode']=='original'][['id','pred']],
            left_on='source_id',right_on='id',suffixes=('','_original'))
        write_json(R/f'cpu_ensemble_{mode}_paired.json',dict(n=len(part),
            original_positive_rate=float(part.pred_original.mean()),
            modified_positive_rate=float(part.pred.mean()),
            positive_to_negative_fraction=float(((part.pred_original==1)&(part.pred==0)).mean())))
    from audit_attack_edits import audit_edits
    audit_edits(R)
    ood=scored(pd.read_parquet('results_v2/ood.parquet'))
    ood.drop(columns='text').to_csv(R/'cpu_ensemble_ood_predictions.csv',index=False)
    rows=[dict(method='cpu_ensemble',genre=genre,lang=lang,n=len(g),false_positive_rate=g.pred.mean())
          for (genre,lang),g in ood.groupby(['genre','lang'])]
    old=pd.read_csv(R/'ood_metrics.csv').query("method != 'cpu_ensemble'")
    pd.concat([old,pd.DataFrame(rows)]).to_csv(R/'ood_metrics.csv',index=False)
    # External controls transferred from the first study. Only external sources
    # are kept: no old public-based synthetic records with incompatible splits.
    humans=pd.read_parquet('data/external_ood/ood_human.parquet')
    generated=pd.read_parquet('data/external_ood/generations.parquet').query("kind == 'ood'")
    generated.to_parquet('data/external_ood/generations.parquet',index=False)
    selected=humans[humans.id.isin(generated.source_id)].copy()
    selected['source_id']=selected.id;selected['group_id']=selected.id
    generated=generated.assign(group_id=generated.source_id,label=1)
    external=pd.concat([selected,generated],ignore_index=True)
    external['label']=external.label.astype(int)
    normalized=lambda t: re.sub(r'\s+',' ',t).strip().lower()
    assert not set(external.text.map(normalized)) & set(public.text.map(normalized))
    external.to_parquet('data/external_ood/evaluation.parquet',index=False)
    e=scored(external);e[['id','source_id','domain','label','score','pred']].to_csv(F/'external_ood_predictions.csv',index=False)
    rows=[]
    for domain,g in e.groupby('domain'):
        rows.append({'domain':domain,'n':len(g),'n_sources':g.source_id.nunique(),
                     **core(g.label.values,g.score.values,g.pred.values)})
    pd.DataFrame(rows).to_csv(F/'external_ood_metrics.csv',index=False)
    write_json(F/'external_ood_audit.json',{'n':len(external),'sources':selected.id.nunique(),
        'training_overlap_normalized_exact':0,'used_for_training_or_selection':False,
        'limitation':'Only English, eight sources per genre. Human labels follow benchmark provenance; rewrites may change facts. Semantic overlap with pretraining is unknown.'})
    print('All frozen CPU evaluations refreshed',flush=True)

if __name__=='__main__':main()
