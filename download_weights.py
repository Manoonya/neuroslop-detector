"""Download the published model atomically and verify its pinned SHA-256.

Only this explicit setup command uses network. predict.py is offline.
"""
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL='https://raw.githubusercontent.com/Manoonya/neuroslop-detector/7087f18a8d2b8558c1208c49900b073e599af0b3/model.joblib'
SHA256='6c4cd5baacadd9bad694c860e359bb55650d53d1181174070cdd17187f5c456d'

def main():
    target=Path(__file__).resolve().parent/'submission/model.joblib'
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==SHA256:
        print('Weights already present; SHA-256 verified');return
    target.parent.mkdir(exist_ok=True)
    with urlopen(URL,timeout=90) as response:payload=response.read()
    if hashlib.sha256(payload).hexdigest()!=SHA256:
        raise ValueError('Download checksum mismatch. Existing weights preserved. Download manually using the README link.')
    temporary=target.with_suffix('.download');temporary.write_bytes(payload);temporary.replace(target)
    print('Downloaded weights; SHA-256 verified')

if __name__=='__main__':main()
