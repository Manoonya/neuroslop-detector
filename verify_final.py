"""Check consistency between shipped weights, predictions, metrics and notebook."""
import ast, hashlib, json, zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
import joblib
import numpy as np
import pandas as pd
from evaluate import core
from research import dataset, augmented
from predict import score_texts

def main():
    root=Path(__file__).resolve().parent
    import os
    os.chdir(root)
    R=Path('results_v2/local_mps');F=Path('results_final')
    model=joblib.load('submission/model.joblib')
    selection=json.loads((R/'final_selection.json').read_text())
    assert selection['artifact_sha256']==hashlib.sha256(Path('submission/model.joblib').read_bytes()).hexdigest()
    assert selection['selected']=='transfer' and model['kind']=='transfer'
    assert model['threshold']==selection['threshold']
    public=dataset();full=augmented(public,R/'paired.parquet')
    assert len(full[full.split.eq('train')])==2576
    shipped=pd.read_csv('submission/public_predictions.csv',dtype={'id':str})
    expected=pd.read_csv(R/'cpu_ensemble_public.csv',dtype={'id':str})
    assert shipped.id.is_unique and set(shipped.id)==set(public.id)
    joined=expected.merge(shipped,on='id',suffixes=('_expected','_shipped'),validate='one_to_one')
    assert np.allclose(joined.score_expected,joined.score_shipped,atol=1e-12,rtol=0)
    assert (joined.pred_expected==joined.pred_shipped).all()
    data=public.merge(shipped,on='id',validate='one_to_one')
    recorded=json.loads((R/'cpu_ensemble_metrics.json').read_text())
    for split,key in [('test','test'),('val','validation'),(None,'public_mixed')]:
        d=data if split is None else data[data.split.eq(split)]
        actual=core(d.label.values,d.score.values,d.pred.values)
        for name,value in actual.items():assert abs(value-recorded[key][name])<1e-10,(key,name)
    assert np.array_equal(data.pred,(data.score>=model['threshold']).astype(int))
    sample=data.sample(20,random_state=42)
    assert np.allclose(score_texts(model,sample.text.tolist()),sample.score,atol=1e-12,rtol=0)
    folds=json.loads((F/'logo_selection.json').read_text())
    logo=pd.read_csv(R/'logo.csv');final=logo[logo.method.eq('cpu_ensemble')]
    assert len(final)==len(folds)==6 and final.notna().all().all()
    for index,decision in enumerate(folds):
        pred=pd.read_csv(F/f'logo/fold_{index}_predictions.csv',dtype={'id':str})
        d=public.merge(pred,on='id',validate='one_to_one')
        assert d.split.eq('test').all()
        assert (d.label.eq(0)|d.generator.eq(decision['generator'])).all()
        assert np.array_equal(d.pred,(d.score>=decision['threshold']).astype(int))
        actual=core(d.label.values,d.score.values,d.pred.values)
        row=final[final.held_out_generator.eq(decision['generator'])].iloc[0]
        for key in ['pr_auc','tpr_at_fpr_1pct','f1']:assert abs(actual[key]-row[key])<1e-10
    cc=pd.read_csv('cc_share.csv');cc_pred=pd.read_csv(R/'cc_share.document_predictions.csv')
    for row in cc.itertuples():
        d=cc_pred[cc_pred.year.eq(row.year)&cc_pred.lang.eq(row.lang)&cc_pred.domain.eq(row.domain)]
        assert len(d)==row.n_docs and abs(d.pred.mean()-row.raw_share)<1e-12
    coverage=json.loads((R/'cc_coverage.json').read_text())
    assert len(cc_pred)==coverage['n']==699
    assert np.array_equal(cc_pred.pred,(cc_pred.score>=model['threshold']).astype(int))
    for p in root.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
    nb=json.loads(Path('NLP_final_Colab_Kaggle.ipynb').read_text())
    assert nb['nbformat']==4
    for c in nb['cells']:
        if c['cell_type']=='code':ast.parse(''.join(c['source']))
    bench=json.loads(Path('submission/benchmark.json').read_text())
    assert all(bench[k] for k in ['repeat_sample_exact','repeat_edges_exact','default_cli_verified','repeat_3000_exact'])
    resources=json.loads(Path('submission/resource_profile.json').read_text())
    assert resources['predictions_match_shipped'] and resources['documents']==3000
    assert resources['model_sha256']==selection['artifact_sha256']
    assert resources['peak_rss_bytes']<64*1024**3 and resources['seconds_including_startup']<1800
    from pypdf import PdfReader
    assert len(PdfReader('output/pdf/neuroslop-report.pdf').pages)==10
    assert len(PdfReader('output/pdf/NLP_final_presentation.pdf').pages)==19
    protocol=json.loads(Path('results_revision/protocol.json').read_text())
    assert protocol['model_sha256']==selection['artifact_sha256']
    assert protocol['threshold']==model['threshold']
    assert protocol['split_sha256']==hashlib.sha256(Path('results/split.csv').read_bytes()).hexdigest()
    external=pd.read_parquet('data/external_revision/evaluation.parquet')
    assert len(external)==200 and external.id.is_unique
    assert external.groupby('group_id').label.agg(['count','sum']).eq([2,1]).all().all()
    assert np.array_equal(external.pred,(external.score>=model['threshold']).astype(int))
    normalized=lambda series:series.str.replace(r'\s+',' ',regex=True).str.strip().str.lower()
    assert not set(normalized(external.text)) & set(normalized(public.text))
    assert np.allclose(score_texts(model,external.text.tolist()),external.score,atol=1e-12,rtol=0)
    em=pd.read_csv('results_revision/external_new_metrics.csv')
    actual=core(external.label.to_numpy(),external.score.to_numpy(),external.pred.to_numpy())
    er=em[em.scope.eq('all_attempts')&em.lang.eq('all')].iloc[0]
    for key,value in actual.items():assert abs(value-er[key])<1e-10
    ab=pd.read_csv('results_revision/augmentation_ablation.csv')
    assert len(ab)==8 and ab.variant.nunique()==4
    current=ab[ab.variant.eq('filtered_110_existing')&ab.split.eq('test')].iloc[0]
    assert abs(current.pr_auc-recorded['test']['pr_auc'])<1e-12
    weights=pd.read_csv('results_revision/balanced_train_weights.csv')
    totals=weights.groupby(['generator','lang']).sample_weight.sum()
    assert len(totals)==6 and np.allclose(totals,110/6) and abs(weights.sample_weight.sum()-110)<1e-10
    result={'status':'passed','model_sha256':selection['artifact_sha256'],
            'public_rows':len(shipped),'test_rows':int(data.split.eq('test').sum()),
            'logo_folds':6,'cc_documents':len(cc_pred),'presentation_pdf_pages':19,
            'report_pdf_pages':10,
            'new_external_documents':len(external),'ablation_variants':4,'frozen_model_unchanged':True,
            'notebook':'code cells parse; cloud execution not performed',
            'checked':'weights/predictions/metrics/threshold/LOGO/CC/manifest-ready files'}
    (F/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
