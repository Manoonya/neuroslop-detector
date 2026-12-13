"""Create the portable Colab/Kaggle entry notebook without running cloud jobs."""
import json
from pathlib import Path
cells=[]
def md(s):cells.append(dict(cell_type='markdown',metadata={},source=s.splitlines(keepends=True)))
def code(s):cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=s.splitlines(keepends=True)))
md('''# Классификатор нейрослопа: финальный проект

Загрузите `neuroslop_final_submission.zip`. В Colab будет открыт диалог загрузки;
в Kaggle добавьте ZIP через Add Input. Для готовой модели достаточно CPU.
Ноутбук создаёт отдельное Python-окружение, проверяет контрольные суммы и запускает
единственные финальные веса из `submission/model.joblib`.

Исследовательские GPU-запуски ниже отключены по умолчанию. Сохранённые LLM-результаты
получены на Mac, частично с квантованием MLX. CUDA-повтор является отдельным
экспериментом и не обязан воспроизвести их побитово. Облачный запуск этого ноутбука
не проверялся в текущей работе; его Python-ячейки и локальный CPU-путь проверены.
''')
code('''from pathlib import Path
import os, sys, json, zipfile, subprocess, hashlib, shutil, tempfile
try:
    from google.colab import files
    uploaded = files.upload()
    archives = [Path(p) for p in uploaded if p.endswith('.zip')]
except ImportError:
    archives = list(Path('/kaggle/input').rglob('neuroslop_final_submission.zip'))
    if not archives: archives = list(Path.cwd().glob('neuroslop_final_submission.zip'))
assert len(archives) == 1, 'Нужен один neuroslop_final_submission.zip'
home = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/content')
if not home.exists(): home = Path.cwd()
work = Path(tempfile.mkdtemp(prefix='neuroslop-', dir=home))
with zipfile.ZipFile(archives[0]) as z:
    for item in z.infolist():
        assert (work / item.filename).resolve().is_relative_to(work.resolve()), 'Небезопасный путь'
        assert ((item.external_attr >> 16) & 0o170000) != 0o120000, 'Ссылка в архиве'
    z.extractall(work)
project = work / 'neuroslop_final'
os.chdir(project)
manifest = json.loads(Path('submission_manifest.json').read_text())
for name, meta in manifest.items():
    p = Path(name)
    assert p.stat().st_size == meta['bytes']
    assert hashlib.sha256(p.read_bytes()).hexdigest() == meta['sha256'], name
subprocess.run([sys.executable, '-m', 'venv', '.cpu_env'], check=True)
PY = str(project / '.cpu_env/bin/python')
subprocess.run([PY, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)
def run(*args, python=PY):
    subprocess.run([python, *args], check=True)
print('Проект:', project, '| Проверено файлов:', len(manifest))
''')
md('## Готовая модель и тесты\nМетрики считаются на фиксированном test. Вся public включает обучение и не даёт независимую оценку качества.')
code('''run('predict.py', '--input', 'data/sample_input.jsonl', '--output', 'sample_predictions.csv')
run('-c', "import pandas as pd; d=pd.read_parquet('data/public.parquet'); d[['id','text']].to_json('public_input.jsonl',orient='records',lines=True,force_ascii=False)")
run('predict.py', '--input', 'public_input.jsonl', '--output', 'public_predictions.csv')
run('evaluate.py', '--labels', 'results_v2/local_mps/test_labels.parquet', '--predictions', 'public_predictions.csv', '--out', 'rerun_test_metrics.json')
run('-m', 'unittest', 'test_pipeline', 'test_research', '-v')
from IPython.display import display, Markdown
display(Markdown(Path('REPORT_FINAL.md').read_text()))
''')
md('''## Необязательно: повтор обучения CPU

Установите `RUN_CPU_TRAINING = True`. Выполняется в копии проекта: исходные результаты
сдачи сохраняются. Используются те же группы и 110 готовых синтетических train-текстов.
Переобучение, шесть LOGO-экспериментов и bootstrap займут дольше инференса.
''')
code('''RUN_CPU_TRAINING = False
if RUN_CPU_TRAINING:
    experiment = work / 'cpu_reproduction'
    shutil.copytree(project, experiment, ignore=shutil.ignore_patterns('.cpu_env', '__pycache__'), dirs_exist_ok=True)
    os.chdir(experiment)
    for p in [Path('results_final/logo'), Path('results_final/baseline.joblib'), Path('results_final/baseline_metrics.json'), Path('results_final/baseline_selection.json')]:
        if p.is_dir(): shutil.rmtree(p)
        elif p.exists(): p.unlink()
    run('research.py', 'features', '--out', 'results_v2/local_mps', '--pairs', 'results_v2/local_mps/paired.parquet')
    run('select_final.py')
    run('compare_architecture.py')
    run('refresh_final.py')
    run('logo_final.py')
    run('finalize_cc.py')
    os.chdir(project)
''')
md('''## Дополнительные контрольные эксперименты

Сохранённые 100 внешних пар оцениваются готовыми весами. Модель и порог фиксированы
до сбора; новые метрики не используются для настройки. Запуск абляций опционален
и идёт в отдельной копии. Public-test уже изучался, поэтому абляции ретроспективны.
''')
code('''RUN_REVISION_CHECKS = False
if RUN_REVISION_CHECKS:
    revision = work / 'revision_reproduction'
    shutil.copytree(project, revision, ignore=shutil.ignore_patterns('.cpu_env', '.gpu_env', '__pycache__'), dirs_exist_ok=True)
    os.chdir(revision)
    for variant in ['public_only', 'filtered_110_existing', 'filtered_balanced_generator_language', 'raw_mass_matched']:
        Path(f'results_revision/{variant}_predictions.csv').unlink(missing_ok=True)
    run('revision_experiments.py', 'ablation')
    run('revision_experiments.py', 'diagnostics')
    run('external_revision.py', 'evaluate')
    os.chdir(project)
''')
md('''## Необязательно: новые GPU-эксперименты

Включите GPU и доступ к интернету. Для новых весов и кешей потребуется свободный диск;
платные API и ключи не нужны. Создаётся отдельное окружение с доступом к установленному
CUDA PyTorch. Записываем результаты в `results_gpu_new`, не заменяя отчёт сдачи.
Сначала проверяем наличие CUDA. По умолчанию повторяются E5 и zero-shot судья на
замороженных данных. Новая генерация включается отдельным флагом.
''')
code('''RUN_GPU_RESEARCH = False
GENERATE_NEW_CORPUS = False
if RUN_GPU_RESEARCH:
    subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', '.gpu_env'], check=True)
    GPU_PY = str(project / '.gpu_env/bin/python')
    run('-m', 'pip', 'install', '-q', '-r', 'requirements-research.txt', python=GPU_PY)
    run('-c', "import torch; assert torch.cuda.is_available(), 'Включите GPU'; print(torch.cuda.get_device_name(0))", python=GPU_PY)
    gpu_out = Path('results_gpu_new'); gpu_out.mkdir(exist_ok=True)
    shutil.copy('results_v2/local_mps/model_revisions.json', gpu_out / 'model_revisions.json')
    pairs = 'results_v2/local_mps/paired.parquet'
    if GENERATE_NEW_CORPUS:
        run('research.py', 'generate', '--out', str(gpu_out), '--per-language', '40', python=GPU_PY)
        pairs = str(gpu_out / 'paired.parquet')
    run('research.py', 'features', '--out', str(gpu_out), '--pairs', pairs, python=GPU_PY)
    run('research.py', 'embeddings', '--out', str(gpu_out), '--pairs', pairs, python=GPU_PY)
    run('research.py', 'judge', '--out', str(gpu_out), python=GPU_PY)
''')
md('## Скачать новые результаты\nСохраните их до завершения облачной сессии. Финальный исходный архив остаётся отдельным.')
code('''export = work / 'rerun_results'; export.mkdir(exist_ok=True)
for name in ['sample_predictions.csv', 'public_predictions.csv', 'rerun_test_metrics.json']:
    if Path(name).exists(): shutil.copy(name, export / name)
if Path('results_gpu_new').exists(): shutil.copytree('results_gpu_new', export / 'gpu', dirs_exist_ok=True)
if (work / 'revision_reproduction/results_revision').exists(): shutil.copytree(work / 'revision_reproduction/results_revision', export / 'revision', dirs_exist_ok=True)
archive = shutil.make_archive(str(work / 'neuroslop_rerun_results'), 'zip', export)
try:
    from google.colab import files
    files.download(archive)
except ImportError:
    print('Скачайте из Output:', archive)
''')
for i,c in enumerate(cells):c['id']=f'cell-{i:02d}'
nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},cells=cells)
Path('NLP_final_Colab_Kaggle.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=2))
