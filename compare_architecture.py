"""Transfer the first project's fixed architecture to the final grouped split.

No old fitted weights or old split metrics are reused. The training corpus is
exactly the same public + synthetic train corpus as the main research methods.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from portable_features import crop, StyleFeatures
from research import dataset, augmented, save_evaluation, write_json

def fit_transfer(train, sample_weight=None):
    texts=train.text.map(crop).tolist()
    vector=make_pipeline(
        TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=3,
                        max_features=300000,sublinear_tf=True,dtype=np.float32),
        LogisticRegression(C=16,max_iter=1500,class_weight='balanced',
                           solver='liblinear',random_state=42))
    kwargs={} if sample_weight is None else {'logisticregression__sample_weight':sample_weight}
    vector.fit(texts,train.label,**kwargs)
    style=make_pipeline(StyleFeatures(),HistGradientBoostingClassifier(
        max_leaf_nodes=31,max_iter=200,l2_regularization=2,learning_rate=.07,
        random_state=42,early_stopping=False))
    kwargs={} if sample_weight is None else {'histgradientboostingclassifier__sample_weight':sample_weight}
    style.fit(texts,train.label,**kwargs)
    return {'kind':'transfer','tfidf':vector,'style':style,
            'weights':[.75,.25],'max_chars':12000}

def transfer_scores(model,texts):
    texts=[crop(t) for t in texts]
    return .75*model['tfidf'].predict_proba(texts)[:,1]+.25*model['style'].predict_proba(texts)[:,1]

def main():
    out=Path('results_final');out.mkdir(exist_ok=True)
    public=dataset();full=augmented(public,'results_v2/local_mps/paired.parquet')
    tr=full[full.split.eq('train')]
    print('Fit transferred architecture:',len(tr),'train rows',flush=True)
    model=fit_transfer(tr)
    scores=transfer_scores(model,public.text)
    val=public.split.eq('val').to_numpy()
    baseline=json.loads((out/'baseline_metrics.json').read_text())
    candidate_ap=float(average_precision_score(public.label[val],scores[val]))
    decision={'criterion':'validation average precision, larger is better; ties retain baseline',
              'baseline_validation_ap':baseline['validation']['pr_auc'],
              'transfer_validation_ap':candidate_ap,
              'selected':'transfer' if candidate_ap>baseline['validation']['pr_auc'] else 'baseline',
              'fixed_transfer_config':{'tfidf_C':16,'hgb_leaves':31,'weights':[.75,.25]},
              'training_rows':len(tr),'public_split':'results/split.csv',
              'old_fitted_weights_reused':False,
              'limitation':'Public test results of earlier versions had already been inspected; this is a retrospective extension, not a new independent test.'}
    # Persist the validation-only decision before calculating candidate test metrics.
    write_json(out/'architecture_selection.json',decision)
    print(json.dumps(decision,ensure_ascii=False),flush=True)
    model['threshold']=save_evaluation(public,scores,'transfer',out)
    joblib.dump(model,out/'transfer.joblib',compress=3)

if __name__=='__main__':main()
