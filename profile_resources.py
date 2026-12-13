"""Measure the shipped CLI on 3000 public documents in a fresh child process.

Optional profiling command for macOS/Linux. Does not modify model or predictions
used by the report. Peak RSS is for the inference process, excluding this driver.
"""
import hashlib,json,os,platform,resource,subprocess,sys,tempfile,time
from pathlib import Path
import pandas as pd

def main():
    root=Path(__file__).resolve().parent
    data=pd.read_parquet(root/'data/public.parquet').iloc[:3000]
    with tempfile.TemporaryDirectory(prefix='neuroslop-resources-') as directory:
        source=Path(directory)/'input.jsonl';destination=Path(directory)/'predictions.csv'
        data[['id','text']].to_json(source,orient='records',lines=True,force_ascii=False)
        env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        start=time.perf_counter()
        subprocess.run([sys.executable,str(root/'predict.py'),'--input',str(source),'--output',str(destination)],cwd=root,env=env,check=True)
        elapsed=time.perf_counter()-start
        usage=resource.getrusage(resource.RUSAGE_CHILDREN)
        rss_bytes=int(usage.ru_maxrss*(1 if sys.platform=='darwin' else 1024))
        expected=pd.read_csv(root/'submission/public_predictions.csv',dtype={'id':str})
        actual=pd.read_csv(destination,dtype={'id':str})
        expected=data[['id']].merge(expected,on='id',validate='one_to_one')
        assert actual.equals(expected)
    result={'documents':len(data),'seconds_including_startup':elapsed,
      'peak_rss_bytes':rss_bytes,'peak_rss_mib':rss_bytes/1024**2,
      'rss_source':'getrusage(RUSAGE_CHILDREN), one inference child; macOS bytes / Linux KiB',
      'python':platform.python_version(),'platform':platform.platform(),'device':'CPU','threads':4,
      'model_sha256':hashlib.sha256((root/'submission/model.joblib').read_bytes()).hexdigest(),
      'predictions_match_shipped':True,
      'scope':'First 3000 public rows. Peak resident memory is measured, not a bound for every possible input. Driver and OS excluded.'}
    (root/'submission/resource_profile.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
