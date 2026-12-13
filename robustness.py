"""Held-out paraphrase attacks and LLM-edited-human boundary cases.

Uses frozen validation thresholds. Every modification inherits its source group;
none of these texts enter classifier training. Metrics for label=1-only attacks
are TPR, not a misleading PR-AUC on a single class.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from research import dataset, load_llm, resolve_model, encode, judge_scores, write_json, JUDGE, SEED
from predict import score_texts


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default='results_v2/gpu');p.add_argument('--per-class-language',type=int,default=10)
    p.add_argument('--data',default='data/public.parquet');p.add_argument('--split',default='results/split.csv')
    p.add_argument('--with-judge',action='store_true');a=p.parse_args();out=Path(a.out)
    public=dataset(a.data,a.split)
    test=public[(public.split=='test')&public.lang.isin(['en','ru'])&public.length.between(700,5000)]
    sources=pd.concat([g.sample(min(a.per_class_language,len(g)),random_state=SEED) for _,g in test.groupby(['lang','label'])])
    target=out/'attacks.jsonl'
    done={json.loads(l)['id'] for l in target.read_text().splitlines()} if target.exists() else set()
    use_mlx=os.environ.get('NEUROSLOP_JUDGE_MLX')=='1'
    if use_mlx:
        from mlx_backend import load_qwen, generate_prompt
        model,tokenizer,backend=load_qwen()
    else:
        tokenizer,model=load_llm(JUDGE,out)
        backend={'backend':'transformers','dtype':str(model.dtype)}
    with target.open('a',encoding='utf-8') as f:
        for _,r in sources.iterrows():
            mode='paraphrased_llm' if r.label else 'edited_human'
            identity=hashlib.sha256((r.id+mode+JUDGE+'v1').encode()).hexdigest()[:24]
            if identity in done:continue
            task=('Paraphrase the following text, changing vocabulary, sentence structure and paragraph organization while preserving its factual meaning.' if r.label else
                  'Edit the following human-written text for clarity and style. Rewrite sentences substantially but preserve the facts and original voice.')
            prompt=task+' Use the same language and approximately the same length. Return only the revised document.\n<DOCUMENT>\n'+r.text+'\n</DOCUMENT>'
            if use_mlx:
                text,hit_limit=generate_prompt(model,tokenizer,prompt)
            else:
                rendered=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
                inputs=tokenizer(rendered,return_tensors='pt',truncation=True,max_length=2048).to(model.device)
                with torch.inference_mode():
                    generated=model.generate(**inputs,max_new_tokens=1024,do_sample=False,pad_token_id=tokenizer.pad_token_id)
                text=tokenizer.decode(generated[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip()
                hit_limit=generated.shape[1]-inputs.input_ids.shape[1]>=1024
            if not text:raise ValueError('Empty attack response')
            item={'id':identity,'text':text,'label':1,'original_label':int(r.label),'source_id':r.id,'lang':r.lang,
                  'group_id':r.group_id,'split':'test','mode':mode,'generator':JUDGE,'length':len(text),
                  'prompt':prompt,'revision':resolve_model(JUDGE,out),'hit_token_limit':hit_limit,
                  'runtime':backend}
            f.write(json.dumps(item,ensure_ascii=False)+'\n');f.flush()
            print('attack',mode,r.id,flush=True)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    attacks=pd.read_json(target,lines=True,dtype={'id':str,'source_id':str})
    from langdetect import detect,DetectorFactory,LangDetectException
    DetectorFactory.seed=SEED
    def detected_language(text):
        try:return detect(text[:10000])
        except LangDetectException:return 'unknown'
    audit=attacks[['id','source_id','lang','mode','length','hit_token_limit']].copy()
    audit['detected_lang']=attacks.text.map(detected_language)
    audit['length_ratio']=audit.length/audit.source_id.map(sources.set_index('id').length)
    audit['quality_ok']=(audit.detected_lang.eq(audit.lang)&audit.length_ratio.between(.3,3)&~audit.hit_token_limit)
    audit.to_csv(out/'attack_quality_audit.csv',index=False)
    originals=sources.assign(mode='original',source_id=sources.id,original_label=sources.label)
    data=pd.concat([originals,attacks],ignore_index=True);data.to_parquet(out/'robustness.parquet',index=False)
    models={}
    feature=joblib.load(out/'model.joblib')
    models['features']=(score_texts(feature,data.text.tolist()),feature['threshold'])
    tfidf=joblib.load(out/'tfidf.joblib');cut=json.loads((out/'tfidf_metrics.json').read_text())['threshold']
    models['tfidf']=(tfidf.decision_function(data.text.str[:10000]),cut)
    if Path('submission/model.joblib').exists():
        final=joblib.load('submission/model.joblib')
        models['cpu_ensemble']=(score_texts(final,data.text.tolist()),final['threshold'])
    if (out/'embedding_classifier.joblib').exists():
        embedding=joblib.load(out/'embedding_classifier.joblib')
        models['embeddings']=(embedding['classifier'].decision_function(encode(data,out)),embedding['threshold'])
    if a.with_judge:models['judge']=(judge_scores(data,out),0.)
    summaries=[]
    for name,(scores,cut) in models.items():
        scored=data.assign(score=scores,pred=(scores>=cut).astype(int))
        scored.drop(columns='text').to_csv(out/f'{name}_robustness_predictions.csv',index=False)
        for (mode,lang,label),g in scored.groupby(['mode','lang','label']):
            summaries.append({'method':name,'mode':mode,'lang':lang,'label':label,'n':len(g),
                              'positive_rate':g.pred.mean(),'meaning':'TPR' if label else 'FPR'})
        for mode in ['paraphrased_llm','edited_human']:
            pairs=scored[scored['mode']==mode].merge(scored[scored['mode']=='original'][['id','pred']],left_on='source_id',right_on='id',suffixes=('','_original'))
            write_json(out/f'{name}_{mode}_paired.json',{'n':len(pairs),
                'original_positive_rate':float(pairs.pred_original.mean()),'modified_positive_rate':float(pairs.pred.mean()),
                'positive_to_negative_fraction':float(((pairs.pred_original==1)&(pairs.pred==0)).mean())})
    pd.DataFrame(summaries).to_csv(out/'robustness_summary.csv',index=False)

if __name__=='__main__':main()
