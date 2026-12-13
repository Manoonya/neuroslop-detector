# Классификатор LLM-текстов

Финальные веса бонусного проекта NLP, ЦУ × GigaChat. Автор: Мария Чурилова.

В этом репозитории опубликован файл `model.joblib`. Полный код, данные, результаты экспериментов, отчёт и инструкция запуска находятся в [архиве проекта на Google Drive](https://drive.google.com/file/d/1X-eyioRsTysXIH5-rZChcttRRE1Zuen1/view).

## Веса

[Скачать model.joblib](https://raw.githubusercontent.com/Manoonya/neuroslop-detector/7087f18a8d2b8558c1208c49900b073e599af0b3/model.joblib)

Размер: 2 065 293 байта.

SHA-256: `6c4cd5baacadd9bad694c860e359bb55650d53d1181174070cdd17187f5c456d`.

Фиксированная смесь 75% TF-IDF / Logistic Regression и 25% HistGradientBoosting. Рабочий порог: 0.535445206513. Веса после итоговой оценки не менялись.

## Запуск

Распакуйте архив проекта и перейдите в `neuroslop_final`. Веса уже включены в архив. Если скачиваете их отдельно, поместите файл в `submission/model.joblib`.

```bash
python -m pip install -r requirements.txt
python predict.py --input input.jsonl --output predictions.csv
```

Python 3.11–3.13, CPU; проверено на Python 3.13.2 и macOS ARM64. GPU, API-ключи и сеть при разметке не нужны.

Вход: JSONL со строковыми полями `id`, `text`. Выход: CSV `id,score,pred`.

## Результаты и ограничения

На фиксированной отложенной части public, 823 документа: PR-AUC 0.846566, F1 0.752525, TPR при FPR ≤ 1% — 0.442211. Результаты предыдущих вариантов на public уже анализировались, поэтому оценка ретроспективная. Закрытый тест не использовался, его результат неизвестен.

Высокий score не доказывает авторство и не оценивает качество текста. Перенос на новые жанры и исторические страницы ограничен; подробности приведены в отчёте внутри архива.
