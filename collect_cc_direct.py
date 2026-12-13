"""Read public CDXJ block indexes directly when the index API is unavailable.

Official format: https://www.commoncrawl.org/cdxj-index
Sample up to three compressed index blocks per requested domain and crawl.
"""
import argparse,bisect,gzip,hashlib,io,json,random,time
from pathlib import Path
from urllib.parse import urlsplit
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from warcio.archiveiterator import ArchiveIterator
import trafilatura
from langdetect import detect,DetectorFactory
from collect_cc import DOMAINS

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--out',default='results_v2/cc_direct')
p.add_argument('--per-domain',type=int,default=10)
p.add_argument('--years',type=int,nargs='+',default=[2018,2020,2022,2024,2026])
p.add_argument('--domains',nargs='+')
p.add_argument('--root-host-only',action='store_true')
p.add_argument('--cache-dir',default='.cache/cc_indexes')
p.add_argument('--exclude',help='Existing corpus parquet: exclude IDs and year/text duplicates')
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
cache=Path(a.cache_dir);cache.mkdir(parents=True,exist_ok=True)
DetectorFactory.seed=42
session=requests.Session();session.headers['User-Agent']='NeuroslopAcademicProject/0.2 (small research sample)'
session.mount('https://',HTTPAdapter(max_retries=Retry(total=2,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
catalog=json.loads(Path('results_v2/cc/catalogs.json').read_text())
domains=a.domains or DOMAINS+['timeanddate.com','fatsecret.com','wordpress.org','fixya.com','ideas.repec.org']
target=out/'documents.jsonl';log=out/'collection_log.jsonl'
rows=[json.loads(s) for s in target.read_text().splitlines()] if target.exists() else []
seen={r['id'] for r in rows};digests={(r['year'],r['text_sha256']) for r in rows}
if a.exclude:
    prior=pd.read_parquet(a.exclude)
    seen.update(prior.id);digests.update(zip(prior.year,prior.text_sha256))
def error(**data):
    with log.open('a') as f:f.write(json.dumps(data,ensure_ascii=False)+'\n')
def get_range(url,start,length):
    r=session.get(url,headers={'Range':f'bytes={start}-{start+length-1}'},timeout=30)
    r.raise_for_status()
    if r.status_code!=206 or len(r.content)!=length:raise ValueError('Byte range not honored or truncated')
    return r.content

for year in a.years:
    options=sorted([c for c in catalog if c['id'].startswith(f'CC-MAIN-{year}-')],key=lambda c:c['id'])
    crawl=options[len(options)//2]['id']
    base=f'https://data.commoncrawl.org/cc-index/collections/{crawl}/indexes/'
    master=cache/(crawl+'.idx')
    if not master.exists():
        print('Downloading master index',crawl,flush=True)
        try:
            with session.get(base+'cluster.idx',stream=True,timeout=60) as response:
                response.raise_for_status();expected=int(response.headers.get('Content-Length',0))
                temporary=master.with_suffix('.part')
                with temporary.open('wb') as f:
                    for block in response.iter_content(1024*1024):f.write(block)
                if expected and temporary.stat().st_size!=expected:raise ValueError('Truncated master index')
                temporary.replace(master)
        except Exception as e:
            error(year=year,crawl=crawl,error=str(e));continue
    blocks=[];keys=[]
    for line in master.open():
        fields=line.rstrip('\n').split('\t')
        if len(fields)<4:continue
        key=fields[0].rsplit(' ',1)[0]
        keys.append(key);blocks.append((fields[1],int(fields[2]),int(fields[3])))
    assert all(keys[i]<=keys[i+1] for i in range(len(keys)-1))
    print('Index ready',crawl,len(blocks),'blocks',flush=True)
    for domain in domains:
        count=sum(r['year']==year and r['domain']==domain for r in rows)
        if count>=a.per_domain:continue
        prefix=','.join(reversed(domain.split('.')))
        if a.root_host_only:prefix+=')'
        lo=max(0,bisect.bisect_left(keys,prefix)-1)
        hi=bisect.bisect_right(keys,prefix+'~')
        rng=random.Random(int.from_bytes(hashlib.sha256(f'42:{year}:{domain}:direct-v1'.encode()).digest()[:8],'big'))
        candidates=list(range(lo,max(lo+1,hi)));rng.shuffle(candidates)
        attempts=0
        for number in candidates[:3]:
            name,offset,length=blocks[number]
            try:
                payload=gzip.decompress(get_range(base+name,offset,length))
                records=[]
                for line in payload.decode('utf-8').splitlines():
                    parts=line.split(' ',2)
                    if len(parts)!=3:continue
                    row=json.loads(parts[2]);host=(urlsplit(row.get('url','')).hostname or '').removeprefix('www.')
                    if host!=domain and not host.endswith('.'+domain):continue
                    if a.root_host_only and host!=domain:continue
                    if str(row.get('status'))!='200' or row.get('mime')!='text/html':continue
                    row['timestamp']=parts[1];records.append(row)
                rng.shuffle(records)
                for record in records:
                    identity=hashlib.sha256((crawl+record['url']).encode()).hexdigest()[:24]
                    if identity in seen:continue
                    if attempts>=40:break
                    attempts+=1
                    try:
                        size=int(record['length']);position=int(record['offset'])
                        if size>5_000_000:continue
                        payload=get_range('https://data.commoncrawl.org/'+record['filename'],position,size)
                        text=None
                        for warc in ArchiveIterator(io.BytesIO(payload)):
                            if warc.rec_type=='response':
                                text=trafilatura.extract(warc.content_stream().read(),include_comments=False,include_tables=True);break
                        if not text or len(text)<100:continue
                        lang=detect(text[:10000])
                        if lang not in ['ru','en']:continue
                        digest=hashlib.sha256(text.encode()).hexdigest()
                        if (year,digest) in digests:continue
                        row={'id':identity,'text':text,'year':year,'lang':lang,'domain':domain,
                             'url':record['url'],'crawl':crawl,'timestamp':record['timestamp'],
                             'warc_filename':record['filename'],'warc_offset':position,'warc_length':size,
                             'cdx_filename':name,'cdx_block_offset':offset,'cdx_block_length':length,
                             'candidate_blocks':hi-lo,'text_sha256':digest,
                             'license':'Source website terms; CC archive does not grant blanket content rights'}
                        with target.open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                        rows.append(row);seen.add(identity);digests.add((year,digest));count+=1
                        if count>=a.per_domain:break
                    except Exception as e:error(year=year,domain=domain,url=record['url'],error=str(e))
            except Exception as e:error(year=year,domain=domain,cdx=name,offset=offset,error=str(e))
            if count>=a.per_domain or attempts>=40:break
            time.sleep(.5)
        print(year,domain,count,flush=True)
        time.sleep(.5)
    pd.DataFrame(rows).to_parquet(out/'documents.parquet',index=False)
if not rows:raise RuntimeError('No real documents collected')
pd.DataFrame(rows).to_parquet(out/'documents.parquet',index=False)
(out/'sampling.json').write_text(json.dumps({'seed':42,'years':a.years,'domains':domains,'quota':a.per_domain,
    'n':len(rows),'method':'Direct cluster.idx and random compressed CDXJ blocks, max 3 blocks and 40 WARC attempts per stratum',
    'root_host_only':a.root_host_only,
    'scope':'Fifteen public-frequent candidate domains; bounded convenience sample, not global top domains',
    'source':'https://www.commoncrawl.org/cdxj-index'},indent=2))
