"""Reuse verified public embeddings, encoding only the newly generated rows."""
import hashlib
import json
from pathlib import Path
import numpy as np
from research import dataset, augmented, encode, resolve_model, EMBEDDER, write_json

base = Path('results_v2/local')
out = Path('results_v2/local_mps')
public = dataset()
full = augmented(public, out / 'paired.parquet')
revision = resolve_model(EMBEDDER, base)
manifest = json.loads((out / 'model_revisions.json').read_text())
assert manifest.get(EMBEDDER, revision) == revision
manifest[EMBEDDER] = revision
write_json(out / 'model_revisions.json', manifest)
original = encode(public, base)
extra = encode(full.iloc[len(public):].reset_index(drop=True), out)
fingerprint = hashlib.sha256((EMBEDDER + revision + 'e5-query-head-tail-v1').encode())
for text in full.text:
    fingerprint.update(hashlib.sha256(text.encode()).digest())
combined = np.concatenate([original, extra])
assert len(combined) == len(full) and np.isfinite(combined).all()
np.save(out / 'cache' / f'embeddings_{fingerprint.hexdigest()}.npy', combined)
print('Reused', len(original), 'public embeddings; encoded', len(extra), 'new rows', flush=True)
