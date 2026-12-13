"""Confounders, approximate lexical duplicates, and paired held-out evaluation."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from catboost import CatBoostClassifier
from research import dataset, augmented, stats, clean, write_json, save_evaluation, SEED

out=Path('results_v2/local_mps')
public=dataset()
pairs=pd.read_parquet(out/'paired.parquet')
full=augmented(public,out/'paired.parquet')

# This is a lexical audit on the same bounded windows as the feature method,
# not a claim that semantic duplicates have all been found.
vectorizer=HashingVectorizer(analyzer='char',ngram_range=(5,5),n_features=2**20,
                            alternate_sign=False,binary=True,norm='l2')
x=vectorizer.transform(public.text.map(clean))
records=[]
for start in range(0,len(public),128):
    similarity=(x[start:start+128]@x.T).tocoo()
    for i,j,s in zip(similarity.row,similarity.col,similarity.data):
        i+=start
        if i<j and s>=.90:
            a,b=public.iloc[i],public.iloc[j]
            records.append({'id_a':a.id,'id_b':b.id,'cosine':float(s),
                'split_a':a.split,'split_b':b.split,'cross_split':a.split!=b.split,
                'label_a':int(a.label),'label_b':int(b.label)})
    if start%512==0:print('duplicate audit',start,flush=True)
pd.DataFrame(records,columns=['id_a','id_b','cosine','split_a','split_b','cross_split','label_a','label_b']).to_csv(out/'near_duplicate_candidates.csv',index=False)
write_json(out/'near_duplicate_audit.json',{'n_candidates':len(records),
    'cross_split':sum(r['cross_split'] for r in records),'threshold':.90,
    'method':'binary hashed character 5-gram cosine on bounded head/middle/tail windows',
    'limitation':'Candidate audit only; boilerplate may trigger matches; semantic duplicates are not certified absent.'})

def summarize(df,name):
    features=np.asarray([stats(t) for t in df.text])
    frame=df.assign(markdown_density=features[:,4]+features[:,5]+features[:,6],
                    newline_density=features[:,7],short=df.length.lt(1000))
    frame.groupby(['lang','label']).agg(n=('id','size'),median_length=('length','median'),
        mean_markdown_density=('markdown_density','mean'),short_fraction=('short','mean')).to_csv(out/f'{name}_confounders.csv')
    return features

summarize(public,'public');summarize(pairs,'pairs')
features=summarize(full,'augmented')
tr=full.split.eq('train').to_numpy()
for name,cols in [('confounders_only',slice(0,8)),('style_without_length_language_format',slice(8,None))]:
    model=CatBoostClassifier(iterations=350,depth=5,learning_rate=.06,verbose=False,
                            random_seed=SEED,thread_count=2,allow_writing_files=False)
    model.fit(features[tr,cols],full.label.values[tr])
    scores=model.predict(features[:len(public),cols],prediction_type='RawFormulaVal')
    save_evaluation(public,scores,name,out)

source=public.set_index('id')
generated=pairs[pairs.label.eq(1)].copy()
generated['copied_exactly']=generated.apply(lambda r:clean(r.text).strip().lower()==clean(source.loc[r.source_id,'text']).strip().lower(),axis=1)
generated[['id','source_id','generator','lang','mode','copied_exactly']].to_csv(out/'generated_copy_audit.csv',index=False)
print('Extended audit complete',flush=True)
