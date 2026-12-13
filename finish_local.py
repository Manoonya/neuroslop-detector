"""Resume the remaining local research stages from row-level checkpoints."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
os.environ.update(NEUROSLOP_JUDGE_MLX='1',TOKENIZERS_PARALLELISM='false',
                  HF_HOME=str(Path('.cache/huggingface').resolve()),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
out='results_v2/local_mps'
commands=[
    ['research.py','judge','--out',out],
    ['robustness.py','--out',out,'--with-judge'],
    ['evaluate_ood.py','--results',out,'--with-judge'],
    ['research.py','errors','--out',out],
    ['research.py','logo','--out',out,'--pairs',out+'/paired.parquet'],
    ['logo_final.py'],
]
for command in commands:
    print('START',command,flush=True)
    started=time.perf_counter()
    subprocess.run([sys.executable,'-u',*command],check=True)
    print('DONE',command,'seconds',time.perf_counter()-started,flush=True)
Path(out,'local_llm_complete.json').write_text(json.dumps({'commands':commands,'status':'completed'}))
