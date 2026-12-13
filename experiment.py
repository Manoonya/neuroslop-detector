import argparse
import json
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, FeatureUnion
from evaluate import evaluate

SEED = 42

def clean(text):
    return text if len(text) <= 12000 else text[:4000]+'\n'+text[len(text)//2-2000:len(text)//2+2000]+'\n'+text[-4000:]

def stats(text):
    n = max(len(text), 1)
    t = clean(text)
    m = max(len(t), 1)
    words = re.findall(r'[^\W\d_]+', t.lower())
    w = max(len(words), 1)
    counts = Counter(words)
    sents = [len(z.split()) for z in re.split(r'[.!?。！？]+', t) if z.strip()] or [0]
    lines = [len(z) for z in t.splitlines() if z.strip()] or [0]
    chunks = [words[i:i+100] for i in range(0, len(words), 100)] or [[]]
    out = [np.log1p(n), np.log1p(len(words)), sum('а' <= c.lower() <= 'я' or c.lower()=='ё' for c in t)/m,
           sum('a' <= c.lower() <= 'z' for c in t)/m,
           len(re.findall(r'(?m)^\s*#{1,6}\s',t))/m, len(re.findall(r'(?m)^\s*[-*+]\s',t))/m,
           t.count('**')/m, t.count('\n')/m]
    out += [np.mean([len(set(z))/max(len(z),1) for z in chunks]), sum(c==1 for c in counts.values())/max(len(counts),1), max(counts.values(),default=0)/w,
            np.mean(sents), np.std(sents), np.median(sents), np.mean(lines), np.std(lines),
            np.mean([len(z) for z in words] or [0]), np.std([len(z) for z in words] or [0]),
            len(set(zip(words,words[1:])))/max(w-1,1), len(set(zip(words,words[1:],words[2:])))/max(w-2,1),
            sum(c.isdigit() for c in t)/m, sum(c.isupper() for c in t)/m, sum(c.isspace() for c in t)/m]
    out += [t.count(c)/m for c in '.,:;!?—–-()[]{}"«»/|`#*_=+@%']
    out += [len(re.findall(p,t,flags=re.I))/m for p in [r'https?://',r'<[^>]+>',r'\b(in conclusion|overall|in summary|furthermore|however|moreover)\b',r'\b(таким образом|в заключение|кроме того|однако|важно отметить)\b',r'\n\s*\d+[.)]\s',r'\n\s*\n']]
    return out

def threshold(y,s):
    p,r,t = precision_recall_curve(y,s)
    return float(t[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])

def predict_frame(df, score, cut):
    return pd.DataFrame({'id': df.id.values, 'score': score, 'pred': (score>=cut).astype(int)})

def run(df,out,holdout=None,extended=False):
    out.mkdir(parents=True,exist_ok=True)
    df = df.copy().reset_index(drop=True)
    df['group_id'] = df.url.map(lambda u: (urlsplit(u).hostname or u).removeprefix('www.'))
    folds = list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(df,df.label,df.group_id))
    _,te = folds[0]; _,va = folds[1]
    tr = np.setdiff1d(np.arange(len(df)),np.r_[te,va])
    if holdout:
        tr = tr[df.generator.iloc[tr].values!=holdout]; va = va[df.generator.iloc[va].values!=holdout]
        te = te[(df.label.iloc[te].values==0)|(df.generator.iloc[te].values==holdout)]
    for a,b in [(tr,va),(tr,te),(va,te)]: assert not set(df.group_id.iloc[a]) & set(df.group_id.iloc[b])
    assert len(set(df.id))==len(df)
    pd.concat([df.iloc[i][['id','group_id','generator','label']].assign(split=name) for name,i in [('train',tr),('val',va),('test',te)]]).to_csv(out/'split.csv',index=False)
    df.iloc[te].drop(columns='text').to_csv(out/'test_labels.csv',index=False)
    texts = df.text.map(clean).tolist(); y=df.label.values
    x=np.asarray([stats(t) for t in df.text],dtype=np.float32)
    result={}; scores={}; models={}
    def record(name, model, va_score, te_score):
        cut=threshold(y[va],va_score); pred=predict_frame(df.iloc[te],te_score,cut); pred.to_csv(out/f'{name}.csv',index=False)
        result[name]=evaluate(df.iloc[te].reset_index(drop=True),pred,n_boot=100,seed=SEED)
        result[name]['threshold']=cut
        scores[name]=(va_score,te_score); models[name]=model
        (out/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(name,{k:round(result[name][k],4) for k in ['pr_auc','tpr_at_fpr_1pct','f1']},flush=True)
    for name,xx in [('confounders',x[:,:8]),('style',x[:,8:]),('style_full',x)]:
        model=CatBoostClassifier(iterations=250,depth=5,learning_rate=.07,verbose=False,random_seed=SEED,thread_count=4,allow_writing_files=False)
        model.fit(xx[tr],y[tr]);record(name,model,model.predict(xx[va],prediction_type='RawFormulaVal'),model.predict(xx[te],prediction_type='RawFormulaVal'))
    base=make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),max_features=300000,sublinear_tf=True,min_df=3),LogisticRegression(C=4,max_iter=2000,class_weight='balanced'))
    prefix=df.text.str[:10000].tolist(); base.fit([prefix[i] for i in tr],y[tr]);record('baseline',base,base.decision_function([prefix[i] for i in va]),base.decision_function([prefix[i] for i in te]))
    if not extended:
        if not holdout:
            joblib.dump({'style':models['style_full'],'threshold':result['style_full']['threshold']},out/'model.joblib',compress=3)
        return result
    hybrid=make_pipeline(FeatureUnion([('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=150000,sublinear_tf=True,dtype=np.float32)),('word',TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=60000,sublinear_tf=True,dtype=np.float32))]),LogisticRegression(C=8,max_iter=1000,class_weight='balanced'))
    hybrid.fit([texts[i] for i in tr],y[tr]);record('hybrid_tfidf',hybrid,hybrid.decision_function([texts[i] for i in va]),hybrid.decision_function([texts[i] for i in te]))
    av=(scores['hybrid_tfidf'][0]+scores['style_full'][0])/2; at=(scores['hybrid_tfidf'][1]+scores['style_full'][1])/2
    record('ensemble',None,av,at)
    if not holdout:
        joblib.dump({'hybrid':hybrid,'style':models['style_full'],'threshold':result['ensemble']['threshold']},out/'model.joblib',compress=3)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/public.parquet');p.add_argument('--out',default='results');p.add_argument('--holdout');p.add_argument('--local-pickle',action='store_true');p.add_argument('--extended',action='store_true');a=p.parse_args()
    df=pd.read_pickle(a.data) if a.local_pickle else pd.read_parquet(a.data)
    run(df,Path(a.out),a.holdout,a.extended)

if __name__=='__main__':main()
