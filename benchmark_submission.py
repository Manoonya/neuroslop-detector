"""Verify the actual shipped CPU artifact through the documented CLI."""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import evaluate

out=Path('submission');out.mkdir(exist_ok=True)
public=pd.read_parquet('data/public.parquet')
input_path=out/'public_input.jsonl'
public[['id','text']].to_json(input_path,orient='records',lines=True,force_ascii=False)
env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
def run(source,destination):
    start=time.perf_counter()
    subprocess.run([sys.executable,'predict.py','--model',str(out/'model.joblib'),
                    '--input',str(source),'--output',str(destination)],env=env,check=True)
    return time.perf_counter()-start
elapsed=run(input_path,out/'public_predictions.csv')
subprocess.run([sys.executable,'predict.py','--input',str(input_path),
                '--output',str(out/'default_cli_predictions.csv')],env=env,check=True)
assert (out/'public_predictions.csv').read_bytes()==(out/'default_cli_predictions.csv').read_bytes()
run('data/sample_input.jsonl',out/'sample_predictions.csv')
run('data/sample_input.jsonl',out/'sample_repeat.csv')
assert (out/'sample_predictions.csv').read_bytes()==(out/'sample_repeat.csv').read_bytes()
pred=pd.read_csv(out/'public_predictions.csv',dtype={'id':str})
assert pred.id.is_unique and set(pred.id)==set(public.id) and np.isfinite(pred.score).all()
metrics=evaluate(public,pred,n_boot=300,seed=42)
(out/'public_metrics_mixed.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2))
long_file=out/'edge_cases.jsonl'
edge=[{'id':'empty','text':''},{'id':'one','text':'я'},
      {'id':'long','text':('Пример длинного текста. '*30000)[:650000]}]
long_file.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in edge)+'\n')
long_seconds=run(long_file,out/'edge_predictions.csv')
run(long_file,out/'edge_repeat.csv')
assert (out/'edge_predictions.csv').read_bytes()==(out/'edge_repeat.csv').read_bytes()
input3000=out/'benchmark_3000.jsonl'
public.iloc[:3000][['id','text']].to_json(input3000,orient='records',lines=True,force_ascii=False)
times=[run(input3000,out/f'benchmark_3000_{i}.csv') for i in range(2)]
assert (out/'benchmark_3000_0.csv').read_bytes()==(out/'benchmark_3000_1.csv').read_bytes()
result={'n_public':len(public),'public_seconds_including_startup':elapsed,
        'default_cli_verified':True,'n_benchmark':3000,'benchmark_3000_seconds':times,
        'repeat_3000_exact':True,
        'seconds_scaled_to_3000':elapsed/len(public)*3000,'repeat_sample_exact':True,
        'edge_cases':['empty','one character','650000 characters'],'edge_seconds':long_seconds,
        'repeat_edges_exact':True,'python':platform.python_version(),'platform':platform.platform(),
        'hardware':'Apple M3 Pro, 18 GiB unified memory','device':'CPU',
        'network':'No model downloads or external API calls in predict.py; offline environment flags enabled',
        'limitation':'Time measured on public length distribution, not 3000 maximal-length documents.'}
(out/'benchmark.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(result,flush=True)
