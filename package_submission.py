"""Package one coherent final project; no environments, caches or old decks."""
import hashlib,json,zipfile
from pathlib import Path
from pypdf import PdfReader
from verify_final import main as verify

def main():
    root=Path(__file__).resolve().parent
    verify()
    assert len(PdfReader(root/'output/pdf/neuroslop-report.pdf').pages)<=10
    excluded_dirs={'__pycache__','.cache','cache','.cpu_env','.gpu_env','.git'}
    excluded_names={'submission_manifest.json','build_editable_report.py','CRITERIA_AND_REVISIONS.md','delivery_links.json'}
    excluded_outputs={'public_input.jsonl','edge_cases.jsonl','default_cli_predictions.csv',
        'sample_repeat.csv','edge_repeat.csv','benchmark_3000.jsonl','benchmark_3000_0.csv','benchmark_3000_1.csv'}
    files=[]
    for p in root.rglob('*'):
        rel=p.relative_to(root)
        if not p.is_file() or p.is_symlink():continue
        if excluded_dirs.intersection(rel.parts) or p.name in excluded_names:continue
        if p.suffix in {'.pyc','.log','.zip','.pptx'}:continue
        if rel.parts[:2]==('output','report_build'):continue
        if rel.parts[0]=='submission' and p.name in excluded_outputs:continue
        if p.name.endswith(('_cache.jsonl','_smoke.json')):continue
        files.append(p)
    manifest={p.relative_to(root).as_posix():{'bytes':p.stat().st_size,
        'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}
    m=root/'submission_manifest.json';m.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    archive=root.parent/'neuroslop_final_submission.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files)+[m]:z.write(p,'neuroslop_final/'+p.relative_to(root).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(manifest)+1
        for name,meta in manifest.items():
            b=z.read('neuroslop_final/'+name)
            assert len(b)==meta['bytes'] and hashlib.sha256(b).hexdigest()==meta['sha256']
    print('Packaged:',archive,'files:',len(manifest)+1,'bytes:',archive.stat().st_size)

if __name__=='__main__':main()
