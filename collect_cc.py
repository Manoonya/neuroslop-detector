"""Small, reproducible Common Crawl index/WARC sample; no paid services.

Index pages are sampled uniformly, records within sampled pages uniformly.
This is a convenience sample within selected domains/crawls, not a random
sample of the web. All skipped records/errors are written to the manifest.
"""
import argparse
import hashlib
import io
import json
import random
import time
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Five highest-frequency domains in each language of organizer public data.
# These are NOT the largest domains of Common Crawl as a whole.
DOMAINS=['github.com','wikidata.org','expatistan.com','stackoverflow.com','wowprogress.com',
         'cyberforum.ru','allrecipes.com','mybook.ru','softsearch.ru','220-volt.ru']


def main():
    from warcio.archiveiterator import ArchiveIterator
    import trafilatura
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed=42
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--years',nargs='+',type=int,default=[2018,2020,2022,2024,2026])
    p.add_argument('--domains',nargs='+',default=DOMAINS)
    p.add_argument('--per-domain',type=int,default=30)
    p.add_argument('--request-timeout',type=int,default=30)
    p.add_argument('--request-retries',type=int,default=1)
    p.add_argument('--max-records',type=int,default=60)
    p.add_argument('--crawl-position',choices=['middle','last'],default='middle')
    p.add_argument('--page-policy',choices=['random','first'],default='random')
    p.add_argument('--catalog-file',help='Reuse a previously downloaded Common Crawl catalog')
    p.add_argument('--out',default='results_v2/cc');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='NeuroslopAcademicProject/0.1 (small research sample)'
    session.mount('https://',HTTPAdapter(max_retries=Retry(total=a.request_retries,backoff_factor=2,status_forcelist=[429,500,502,503,504])))
    if a.catalog_file:
        catalogs=json.loads(Path(a.catalog_file).read_text())
    else:
        catalogs=session.get('https://index.commoncrawl.org/collinfo.json',timeout=a.request_timeout);catalogs.raise_for_status()
        catalogs=catalogs.json()
    (out/'catalogs.json').write_text(json.dumps(catalogs,indent=2))
    rng=random.Random(42);file=out/'documents.jsonl';log=out/'collection_log.jsonl'
    existing=[json.loads(line) for line in file.read_text().splitlines()] if file.exists() else []
    seen={r['id'] for r in existing};digests={(r['year'],r['text_sha256']) for r in existing}
    for year in a.years:
        options=sorted([c for c in catalogs if c['id'].startswith(f'CC-MAIN-{year}-')],key=lambda c:c['id'])
        if not options:
            with log.open('a') as f:f.write(json.dumps({'year':year,'error':'No crawl available'})+'\n')
            continue
        crawl=options[-1] if a.crawl_position=='last' else options[len(options)//2]
        for domain in a.domains:
            count=sum(r['year']==year and r['domain']==domain for r in existing)
            if count>=a.per_domain:continue
            attempts=0
            params={'url':domain,'matchType':'domain','output':'json','pageSize':1,'filter':['status:200','mime:text/html']}
            try:
                time.sleep(1)
                pages=session.get(crawl['cdx-api'],params={**params,'showNumPages':'true'},timeout=a.request_timeout)
                pages.raise_for_status();n_pages=int(pages.json()['pages'])
                order=[0] if a.page_policy=='first' and n_pages else rng.sample(range(n_pages),min(5,n_pages))
                for page in order:
                    time.sleep(1)
                    response=session.get(crawl['cdx-api'],params={**params,'page':page},timeout=a.request_timeout)
                    response.raise_for_status()
                    records=[]
                    for line in response.text.splitlines():
                        if not line.strip():continue
                        try:records.append(json.loads(line))
                        except json.JSONDecodeError as error:
                            with log.open('a') as f:f.write(json.dumps({'year':year,'domain':domain,'page':page,'error':'Malformed or truncated index row: '+str(error)})+'\n')
                    rng.shuffle(records)
                    for record in records[:max(100,a.per_domain*5)]:
                        if attempts>=a.max_records:break
                        identity=hashlib.sha256((crawl['id']+record['url']).encode()).hexdigest()[:24]
                        if identity in seen:continue
                        attempts+=1
                        try:
                            offset=int(record['offset']);length=int(record['length'])
                            if length>5_000_000:continue
                            response=session.get('https://data.commoncrawl.org/'+record['filename'],
                                headers={'Range':f'bytes={offset}-{offset+length-1}'},timeout=a.request_timeout)
                            response.raise_for_status()
                            if response.status_code!=206:raise ValueError('Server did not honor byte range')
                            text=None
                            for warc in ArchiveIterator(io.BytesIO(response.content)):
                                if warc.rec_type=='response':
                                    text=trafilatura.extract(warc.content_stream().read(),include_comments=False,include_tables=True)
                                    break
                            if not text or len(text)<100:continue
                            lang=detect(text[:10000])
                            if lang not in ['ru','en']:continue
                            digest=hashlib.sha256(text.encode()).hexdigest()
                            if (year,digest) in digests:continue
                            row={'id':identity,'text':text,'year':year,'lang':lang,'domain':domain,
                                'url':record['url'],'crawl':crawl['id'],'timestamp':record['timestamp'],
                                'warc_filename':record['filename'],'warc_offset':offset,'warc_length':length,
                                'index_page':page,'index_pages':n_pages,'text_sha256':digest,
                                'license':'Source website terms; CC archive does not grant blanket content rights'}
                            with file.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                            existing.append(row);seen.add(identity);digests.add((year,digest));count+=1
                            if count>=a.per_domain:break
                        except Exception as error:
                            with log.open('a') as f:f.write(json.dumps({'year':year,'domain':domain,'url':record['url'],'error':str(error)})+'\n')
                    if count>=a.per_domain or attempts>=a.max_records:break
                print(year,domain,count,flush=True)
            except Exception as error:
                with log.open('a') as f:f.write(json.dumps({'year':year,'domain':domain,'error':str(error)})+'\n')
    if not existing:raise RuntimeError('No real documents collected; inspect collection_log.jsonl')
    pd.DataFrame(existing).to_parquet(out/'documents.parquet',index=False)
    (out/'sampling.json').write_text(json.dumps({'seed':42,'years':a.years,'domains':a.domains,
        'quota':a.per_domain,'n':len(existing),'max_records_per_stratum':a.max_records,
        'request_timeout':a.request_timeout,'request_retries':a.request_retries,
        'crawl_position':a.crawl_position,'page_policy':a.page_policy,
        'extraction':'trafilatura, >=100 chars, detected ru/en',
        'scope':'Top domains in supplied public corpus, NOT globally top Common Crawl domains; no global prevalence claim.',
        'limitations':'One middle crawl per year; max 5 index pages per domain; quotas and extraction filters cause selection bias; year is crawl year, not publication year.'},indent=2))

if __name__=='__main__':main()
