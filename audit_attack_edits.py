"""Describe near-copies separately; edit-distance heuristics are not semantic labels."""
import re
from difflib import SequenceMatcher
from pathlib import Path
import pandas as pd

def audit_edits(out=Path('results_v2/local_mps')):
    public=pd.read_parquet('data/public.parquet').set_index('id')
    attacks=pd.read_json(out/'attacks.jsonl',lines=True,dtype={'id':str,'source_id':str})
    normalize=lambda text:re.sub(r'\s+',' ',text).strip().lower()
    rows=[]
    for r in attacks.itertuples():
        original=normalize(public.loc[r.source_id,'text']);modified=normalize(r.text)
        similarity=SequenceMatcher(None,original,modified,autojunk=False).ratio()
        rows.append({'id':r.id,'source_id':r.source_id,'mode':r.mode,'lang':r.lang,
                     'normalized_exact_copy':original==modified,'character_similarity':similarity,
                     'near_copy':similarity>=.95})
    audit=pd.DataFrame(rows);audit.to_csv(out/'attack_edit_strength.csv',index=False)
    summaries=[];quality_summaries=[]
    quality=pd.read_csv(out/'attack_quality_audit.csv')[['id','quality_ok']]
    for method in ['features','tfidf','embeddings','judge','cpu_ensemble']:
        p=pd.read_csv(out/f'{method}_robustness_predictions.csv',dtype={'id':str})
        joined=audit.merge(p[['id','pred']],on='id',validate='one_to_one')
        joined=joined.merge(quality,on='id',validate='one_to_one')
        original=p[p['mode'].eq('original')].set_index('id').pred
        joined['original_pred']=joined.source_id.map(original)
        assert joined.original_pred.notna().all()
        for scope,subset in [('all_attempts',joined),('technical_pass',joined[joined.quality_ok])]:
            for mode,g in subset.groupby('mode'):
                quality_summaries.append({'method':method,'scope':scope,'mode':mode,'n':len(g),
                    'original_positive_rate':g.original_pred.mean(),'modified_positive_rate':g.pred.mean()})
        for (mode,near_copy),g in joined.groupby(['mode','near_copy']):
            summaries.append({'method':method,'mode':mode,'near_copy':near_copy,'n':len(g),
                              'positive_rate':g.pred.mean(),
                              'interpretation':'Near-copy human edits have ambiguous authorship; rate is not verified recall.'})
    pd.DataFrame(summaries).to_csv(out/'attack_edit_strength_metrics.csv',index=False)
    pd.DataFrame(quality_summaries).to_csv(out/'attack_quality_metrics.csv',index=False)
    return audit

if __name__=='__main__':print(audit_edits().groupby(['mode','near_copy']).size())
