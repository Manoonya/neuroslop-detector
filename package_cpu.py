"""Build the small, offline inference deliverable independently of research."""
import hashlib,json,zipfile
from pathlib import Path
root=Path(__file__).resolve().parent
files=['predict.py','portable_features.py','experiment.py','evaluate.py','requirements.txt',
       'submission/model.joblib','submission/benchmark.json','data/sample_input.jsonl']
manifest={name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files}
with zipfile.ZipFile(root/'neuroslop_cpu.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in files:z.write(root/name,'neuroslop_cpu/'+name)
    z.write(root/'submission/README_INFERENCE.md','neuroslop_cpu/README.md')
    z.writestr('neuroslop_cpu/manifest.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(root/'neuroslop_cpu.zip') as z:assert z.testzip() is None
print('Created',root/'neuroslop_cpu.zip')
