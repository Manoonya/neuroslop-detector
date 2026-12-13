"""Collect small pre-2022 human-assumed Q&A/scientific OOD controls.

These are weak human labels based on date, not verified authorship. They measure
false-positive behavior; this human-only sample cannot estimate detection recall.
"""
import argparse
import hashlib
import html
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default='results_v2/ood.parquet');a=p.parse_args()
    session=requests.Session();session.headers['User-Agent']='NeuroslopAcademicProject/0.1'
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=2,status_forcelist=[429,500,502,503,504])))
    rows=[];errors=[]
    for site,lang in [('stackoverflow','en'),('rus','ru'),('russian','ru')]:
        try:
            r=session.get('https://api.stackexchange.com/2.3/questions',params={'site':site,'pagesize':30,
                'todate':1640995199,'sort':'votes','order':'desc','filter':'withbody'},timeout=60)
            r.raise_for_status();body=r.json()
            if 'error_id' in body:raise ValueError(body)
            for q in body['items']:
                if q.get('last_edit_date',q['creation_date'])>1640995199:
                    continue
                text=html.unescape(q['title']+'\n'+re.sub('<[^>]+>',' ',q['body']))
                rows.append({'id':f'se-{site}-{q["question_id"]}','text':text,'label':0,'lang':lang,
                    'domain':site+'.stackexchange.com' if site!='stackoverflow' else 'stackoverflow.com',
                    'genre':'code_qa' if '<code>' in q['body'] else 'qa','url':q['link'],
                    'license':q.get('content_license','See source page'),'date':datetime.fromtimestamp(q['creation_date'],timezone.utc).isoformat(),
                    'label_basis':'pre-2022 publication; human assumed, not independently verified'})
            if body.get('backoff'):time.sleep(body['backoff'])
        except Exception as e:errors.append({'source':site,'error':str(e)})
    try:
        r=session.get('https://export.arxiv.org/api/query',params={'search_query':'cat:cs.CL AND submittedDate:[201801010000 TO 202112312359]',
            'start':0,'max_results':40,'sortBy':'submittedDate','sortOrder':'ascending'},timeout=90)
        r.raise_for_status();ns={'a':'http://www.w3.org/2005/Atom'}
        for entry in ET.fromstring(r.text).findall('a:entry',ns):
            if entry.findtext('a:updated',default='9999',namespaces=ns)[:4]>'2021':
                continue
            url=entry.findtext('a:id',namespaces=ns)
            text=entry.findtext('a:title',default='',namespaces=ns)+'\n'+entry.findtext('a:summary',default='',namespaces=ns)
            rows.append({'id':'arxiv-'+hashlib.sha256(url.encode()).hexdigest()[:16], 'text':text,'label':0,'lang':'en',
                'domain':'arxiv.org','genre':'scientific','url':url,'license':'Per-paper arXiv license; see record',
                'date':entry.findtext('a:published',namespaces=ns),'label_basis':'pre-2022 submission; human assumed'})
    except Exception as e:errors.append({'source':'arxiv','error':str(e)})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.with_suffix('.collection.json').write_text(json.dumps({'errors':errors,'n':len(rows),
        'limitations':'Convenience sample: highly voted Q&A and early arXiv cs.CL records. Weak human labels. No claim of representative out-of-domain accuracy.'},ensure_ascii=False,indent=2))
    if not rows:raise RuntimeError('No OOD records collected')
    df=pd.DataFrame(rows).drop_duplicates('id').drop_duplicates('text');df['length']=df.text.str.len()
    # The russian site discusses the language in English; detect actual language.
    from langdetect import detect,DetectorFactory
    DetectorFactory.seed=42
    df['lang']=df.text.map(lambda s:detect(s[:10000]))
    df=df[df.lang.isin(['en','ru'])]
    df['generator']='human';df['group_id']=df.url;df.to_parquet(out,index=False)
    print(df.groupby(['genre','lang']).size().to_string())

if __name__=='__main__':main()
