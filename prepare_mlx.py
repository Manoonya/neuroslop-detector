"""Create the exact optional 4-bit local research artifact; no upload."""
import json
from pathlib import Path
from mlx_lm.convert import convert

source={'model':'Qwen/Qwen2.5-3B-Instruct','revision':'aa8e72537993ba99e69dfaafa59ed015b17504d1',
        'bits':4,'group_size':64,'mlx_lm':'0.26.3'}
path=Path('.cache/qwen3b_mlx4')
if path.exists():
    assert json.loads((path/'source_revision.json').read_text())==source
    print('Existing pinned MLX conversion verified')
else:
    convert(hf_path=source['model'],revision=source['revision'],mlx_path=str(path),
            quantize=True,q_bits=4,q_group_size=64,trust_remote_code=False)
    (path/'source_revision.json').write_text(json.dumps(source))
