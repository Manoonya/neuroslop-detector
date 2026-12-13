"""Merge real collection batches and estimate corrected sampled-stratum shares."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from cc_share import estimate
from predict import score_texts
from research import write_json

out=Path('results_v2/local_mps')
parts=[]
for folder in ['cc','cc_fallback','cc_extra','cc_direct','cc_targeted','cc_revision']:
    p=Path('results_v2')/folder/'documents.jsonl'
    if p.exists():
        parts.append(pd.read_json(p,lines=True,dtype={'id':str}).assign(collection_batch=folder))
docs=pd.concat(parts,ignore_index=True).drop_duplicates('id').drop_duplicates(['year','text_sha256'])
docs=docs.sort_values(['year','lang','domain','id']).reset_index(drop=True)
docs.to_parquet(out/'cc_documents.parquet',index=False)
cal=pd.read_parquet(out/'test_labels.parquet')
assert cal.split.eq('test').all()
model=joblib.load('submission/model.joblib')
for frame in [docs,cal]:
    values=np.concatenate([score_texts(model,frame.text.iloc[i:i+32].tolist()) for i in range(0,len(frame),32)])
    frame['score']=values;frame['pred']=(values>=model['threshold']).astype(int)
shares,diagnostics=estimate(docs,cal,n_boot=1000,seed=42)
shares.to_csv('cc_share.csv',index=False)
shares.to_csv(out/'cc_share.csv',index=False)
write_json(out/'cc_share.diagnostics.json',diagnostics)
docs.drop(columns='text').to_csv(out/'cc_share.document_predictions.csv',index=False)
pooled=docs.assign(group_id=docs.domain,domain='all_sampled_domains')
aggregate,aggregate_diagnostics=estimate(pooled,cal,n_boot=1000,seed=42)
aggregate.to_csv(out/'cc_year_language.csv',index=False)
write_json(out/'cc_year_language.diagnostics.json',aggregate_diagnostics)
coverage={'n':len(docs),'years':sorted(map(int,docs.year.unique())),
          'languages':sorted(docs.lang.unique()),'domains':sorted(docs.domain.unique()),
          'n_domains':docs.domain.nunique(),'source_batches':['cc','cc_fallback','cc_extra','cc_direct','cc_targeted','cc_revision'],
          'fallback':'Last crawl of year, first index page, limited quota; selected after index errors',
          'direct_index':'Random compressed CDXJ blocks from the public cluster.idx master index; middle crawl of year; bounded WARC attempts',
          'targeted_supplement':'Selected domains in 2024 and 2026; exact main hosts only, quota five; availability-driven supplement',
          'revision_supplement':'2024/2026, RU candidate main hosts cyberforum.ru/mybook.ru/softsearch.ru/220-volt.ru, quota30, max40 WARC attempts, existing IDs/year-text hashes excluded. Fixed model and score-independent collection; protocol in results_revision/protocol.json.',
          'scope':'Convenience strata in fifteen public-frequent candidate domains; not globally largest CC domains and not a web prevalence estimate',
          'aggregation':'Document-weighted pooled sampled pages; unequal quotas and missing strata; pooled bootstrap clusters by domain'}
write_json(out/'cc_coverage.json',coverage)
print(coverage,flush=True)
