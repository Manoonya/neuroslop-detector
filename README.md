# Классификатор нейрослопа — финальный проект

Классификатор текстов, сгенерированных или переписанных языковыми моделями.
**Для проверки используется только `submission/model.joblib` и команда `predict.py`.**
Остальные модели сохранены для воспроизведения сравнительных экспериментов.

## Быстрый запуск

Python 3.11–3.13, CPU. Фактически проверено на Python 3.13.2 и macOS ARM64.
GPU и API-ключи не нужны. После установки зависимостей инференс работает без сети.
Рекомендуется 4 ГБ свободной RAM. В контрольном запуске на 3000 документах пиковая
резидентная память процесса составила 266 МиБ, время с запуском Python — 8,50 с.
Это измерение на public, без памяти ОС и загрузчика данных: `submission/resource_profile.json`.

```bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

Вход: UTF-8 JSONL, строковые `id` и `text`; выход: CSV `id,score,pred`.
Score — смесь вероятностных выходов TF-IDF/LR и HGB, не откалиброванная вероятность авторства.
Порог 0.535445206513 хранится в модели. Поддерживаются пустые и длинные тексты;
повторные ID и неверные типы вызывают ошибку, существующий выходной файл при ошибке сохраняется.

```bash
python predict.py --input data/sample_input.jsonl --output sample_predictions.csv
python -m unittest test_pipeline test_research -v
```

Проверка на всей публичной выборке:

```bash
python -c "import pandas as pd; pd.read_parquet('data/public.parquet')[['id','text']].to_json('public_input.jsonl',orient='records',lines=True,force_ascii=False)"
python predict.py --input public_input.jsonl --output public_predictions.csv
python evaluate.py --labels data/public.parquet --predictions public_predictions.csv --out public_metrics.json
```

Эта оценка включает обучающие документы. Для отложенной части используйте
`--labels results_v2/local_mps/test_labels.parquet` с тем же файлом предсказаний.

Два реальных запуска на 3000 public-подобных документах: **7.68 и 7.61 с**,
CSV совпали побайтово. Это не замер на 3000 максимально длинных текстах.
Подробности: `submission/benchmark.json`. Облачная машина и Linux не проверялись.

## Состав архива

Распакуйте `neuroslop_final_submission.zip` и перейдите в папку `neuroslop_final`. В архив включены код, данные, готовые веса и результаты экспериментов.

- `REPORT_FINAL.md` и `output/pdf/neuroslop-report.pdf` — один согласованный отчёт.
- `output/pdf/NLP_final_presentation.pdf` — презентация для защиты, 19 слайдов. Отчёт и презентация включены в сдачу в PDF.
- `DATA_CARD.md` — данные, происхождение, модели, фильтры, лицензии и ограничения.
- `submission/model.joblib` — единственные веса для разметки организаторами.
- `cc_share.csv` — оценки по году, языку и домену с поправкой и доверительными интервалами.
- `NLP_final_Colab_Kaggle.ipynb` — запуск готовой модели и отдельные необязательные GPU-эксперименты.
- `submission_manifest.json` — SHA-256 всех файлов архива, кроме самого manifest.

### Ссылки для сдачи и получение весов

[Папка проекта на Google Drive](https://drive.google.com/drive/folders/1u03M33Uj-2460YihfwL_nxnYePE3-2MI).
[ZIP проекта](https://drive.google.com/file/d/1X-eyioRsTysXIH5-rZChcttRRE1Zuen1/view). Доступ к файлам открыт на чтение по ссылке.
[Репозиторий проекта на GitHub](https://github.com/Manoonya/neuroslop-detector).
[Скачать model.joblib с GitHub](https://raw.githubusercontent.com/Manoonya/neuroslop-detector/7087f18a8d2b8558c1208c49900b073e599af0b3/model.joblib).
[Резервная копия весов на Google Drive](https://drive.google.com/file/d/1OuMsqX-tHy2iraYGYFynI3jS_kfY6crq/view).
Скачайте файл в `submission/model.joblib` либо используйте готовые веса из архива.
SHA-256: `6c4cd5baacadd9bad694c860e359bb55650d53d1181174070cdd17187f5c456d`.
Автоматическая загрузка с GitHub с проверкой SHA-256: `python download_weights.py`.
Ссылка на веса закреплена за конкретным коммитом. Код сбора, обучения и оценки опубликован в GitHub; данные и сохранённые результаты находятся в ZIP.

Если вы скачали только репозиторий, распакуйте ZIP проекта и работайте из его папки `neuroslop_final`: там уже есть все данные, результаты и веса. Исходные `.py`, зависимости и ноутбук совпадают с опубликованными в GitHub.
Скачивание не входит в замер времени инференса. При разметке сеть не используется.

## Финальная модель и результаты

Фиксированная смесь: 0.75 TF-IDF + LR (C=16) и 0.25 HGB на 44 признаках
(31 лист, 200 итераций, learning_rate=.07, L2=2). Обе ветви используют начало и конец
длинного текста, до 12001 символа с разделителем. Веса обучены заново.

Общий train: 2466 public + 110 синтетических train-текстов. Validation: 824 public;
test: 823 public, из них 199 LLM. Исходники и генерации наследуют hostname-группы.
Порог выбран по validation F1. Выбор между прежней смесью CatBoost/TF-IDF и перенесённой
архитектурой сделан по validation AP: 0.889846 против 0.900913.

На фиксированном public test: **PR-AUC 0.846566; F1 0.752525; TPR@FPR≤1% 0.442211.**
На всей public: AP 0.972465; эта оценка включает обучение и не измеряет обобщение.
Результаты test предыдущих вариантов уже анализировались. Поэтому оценка на этом
разбиении является ретроспективной. Закрытая выборка не использовалась и её качество неизвестно.
После оценки финальные веса не переобучались.

Все итоговые оценки пересчитаны для приложенных весов: public/test, новые пары, атаки,
ошибки, OOD и Common Crawl. LOGO заново обучен с исключением генератора из train и validation;
архитектура и порог выбирались отдельно внутри каждого fold.

## Где искать данные и эксперименты

`data/public.parquet` — исходная public без изменения. `results/split.csv` — единственное разбиение.
`results_v2/local_mps/paired.parquet` — 174 LLM + 78 human; 240 сырых ответов в `generated.jsonl`.
`results_v2/local_mps/` — основные сравнения CatBoost, TF-IDF, E5, судьи и финального ансамбля.
Суффикс `local_mps` обозначает происхождение исходного исследовательского запуска;
финальные CPU-оценки в этой папке обновлены, а не являются старой версией.
`results_v2/local/` — явно отдельная абляция без синтетического дополнения.
`results_final/baseline_*` — прежняя смесь на том же разбиении, только сравнение.
`results_final/transfer_*` — заново обученная архитектура первого пилота на едином разбиении.
`results_final/logo/` — новые шесть LOGO-folds и их предсказания.
`data/external_ood/` — внешние исходники и 24 переписывания из первого пилота; в обучение не входят.
`results_final/external_ood_metrics.csv` — их оценка заново, итоговыми весами.

Старые public-пары первого пилота с другим разбиением и его старые test-метрики не подмешивались.
Внешние пары первого пилота — 48 документов, по 8 источников на жанр, только en. Их нельзя считать большим независимым benchmark.

## Контрольные эксперименты

`results_revision/protocol.json` фиксирует модель, порог, разбиение и план до новых прогонов.
Веса сдачи **не менялись** по результатам новых экспериментов.

- `augmentation_ablation.csv`: финальный ансамбль без синтетики, с 110 отфильтрованными
  текстами, с балансом генератор × язык и с 153 сырыми текстами суммарного веса 110.
  Порог каждой абляции получен по validation. Public-test уже изучался, поэтому это
  ретроспективное исследование. Парные интервалы по hostname — `ablation_paired_bootstrap.json`.
- `data/external_revision/`: 100 новых human-источников и их реальные локальные
  переписывания. RU/EN Q&A и Q&A с кодом, EN научные вопросы. Отдельная RU-научная ячейка
  отсутствует. Выбор исходников и технические фильтры не используют score детектора.
  Новые пары не входят в обучение или подбор порога. Результаты всех попыток и отдельно
  технически прошедших пар с интервалами — `results_revision/external_new_metrics.csv`.
- `historical_shift.csv`, `historical_domains.csv`, `historical_length_strata.csv`:
  диагностика длины, языка и домена на страницах до 2022 года. Порог не подгонялся
  под нулевую историческую долю. Сравнение средних оценок ветвей не доказывает причинность.
- `results_v2/cc_revision/`: 86 дополнительных страниц по заранее заданным квотам;
  всего 699 CC-страниц. RU-2024: 36 вместо 10, RU-2026: 90 вместо 30.

Эффект квантования отдельно не измерен: выравнивание генераторов не устраняет
смешение Phi/4-bit и Qwen/BF16. Закрытая оценка и баллы неизвестны.

Повтор новых экспериментов на сохранённых данных, в отдельной копии проекта:

```bash
python revision_experiments.py ablation
python revision_experiments.py diagnostics
python external_revision.py evaluate
```

Абляция переиспользует сохранённые `results_revision/*_predictions.csv`. Для полного
переобучения удалите в копии четыре файла `public_only_predictions.csv`,
`filtered_110_existing_predictions.csv`, `filtered_balanced_generator_language_predictions.csv`,
`raw_mass_matched_predictions.csv`. Исходный протокол сохраняется; `freeze` повторно не запускайте.
Для нового исследования создайте отдельную копию и новый протокол, не подменяя этот прогон.

Новый сетевой сбор: `python external_revision.py collect`; генерация на Mac после установки
`requirements-mac.txt`: `python external_revision.py generate --model-path PATH_TO_QWEN_MLX`.
Путь содержит Qwen2.5-3B MLX 4-bit с ревизией из `source_revision.json`; подготовка описана
в `prepare_mlx.py`. 100 переписываний и снимки API уже включены, заново генерировать для оценки не нужно.
Сбор CC: `python collect_cc_direct.py --out results_v2/cc_revision --per-domain 30 --years 2024 2026 --domains cyberforum.ru mybook.ru softsearch.ru 220-volt.ru --root-host-only --exclude results_v2/local_mps/cc_documents.parquet`.
Повторный сетевой сбор может дать другой состав из-за доступности API/архива.

## Повтор CPU-исследования

Запускайте в отдельной копии проекта, чтобы сохранить исходные результаты сдачи.

```bash
python research.py features --out results_v2/local_mps --pairs results_v2/local_mps/paired.parquet
python select_final.py
python compare_architecture.py
python refresh_final.py
python logo_final.py
python finalize_cc.py
python benchmark_submission.py
python verify_final.py
```

`select_final.py` создаёт только baseline в `results_final/`, не заменяя финальные веса.
`refresh_final.py` устанавливает выбранную по validation модель и пересчитывает её оценки
на замороженных данных. `logo_final.py` использует кеш завершённых folds; при изменении
данных/моделей удалите **в копии проекта** `results_final/logo/` перед пересчётом.
Воспроизведение CPU не требует скачивания LLM или новой генерации.

## GPU, исходные генерации и исторический сбор

Ноутбук содержит отдельные опциональные CUDA-запуски E5, судьи и новой генерации.
Они записываются отдельно от результатов сдачи. Сохранённые LLM-результаты получены на Mac,
частично с 4-bit MLX; CUDA с другой точностью не обязана повторять ответы побитово.
`requirements-research.txt` и `requirements-mac.txt` отделены от CPU-зависимостей.
Ревизии моделей, промпты, seed и настройки сохраняются в данных и `model_revisions.json`.

Исходный сбор: `research.py generate`, `collect_ood.py`, `collect_cc.py`, `collect_cc_direct.py`;
полные параметры исходных прогонов — в `*_run.json`, журналах сбора и DATA_CARD.
`finish_local.py` — Mac/MLX-этапы, тяжёлые веса не включены. Повторный сетевой сбор
не гарантирует прежний корпус: доступность страниц и индекса меняется.

699 сохранённых WARC-страниц охватывают 15 частых в public доменов и годы
2018/2020/2022/2024/2026. Это выборка по доступности архива, не глобальный top-15 веба.
`finalize_cc.py` пересчитывает поправку и интервалы на замороженных страницах итоговой моделью.
До 2022 года остаются ложные срабатывания; надёжная оценка доли LLM во всём вебе не получена.

## Пересборка отчёта и архива

```bash
python -m pip install -r requirements-report.txt
python build_final_report.py
python build_notebook.py
python verify_final.py
python package_submission.py
```

PDF и Markdown отчёта генерируются из одних результатов. Презентация приложена в PDF;
после изменения экспериментов её цифры нужно обновить вместе с отчётом.
Исходные корпуса не следует перепубликовывать без проверки условий источников и организаторов.
