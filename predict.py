"""Offline, bounded-memory JSONL -> CSV inference for the supplied CPU model."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from experiment import stats, clean


def score_texts(model, texts):
    if model.get('kind') == 'transfer':
        from portable_features import crop
        bounded = [crop(t) for t in texts]
        scores = (.75 * model['tfidf'].predict_proba(bounded)[:, 1]
                  + .25 * model['style'].predict_proba(bounded)[:, 1])
        if not np.isfinite(scores).all():
            raise ValueError('Model produced a non-finite score')
        return np.asarray(scores, dtype=float)
    if model.get('kind') == 'ensemble':
        parts = [score_texts(component, texts) for component in model['components']]
        scores = sum(weight * (part-mean) / scale for part, weight, mean, scale in
                     zip(parts, model['weights'], model['means'], model['scales']))
        if not np.isfinite(scores).all():raise ValueError('Model produced a non-finite score')
        return np.asarray(scores, dtype=float)
    if model.get('kind') == 'tfidf':
        scores=np.asarray(model['pipeline'].decision_function([t[:10000] for t in texts]),dtype=float)
        if not np.isfinite(scores).all():raise ValueError('Model produced a non-finite score')
        return scores
    x = np.asarray([stats(t) for t in texts], dtype=np.float32)
    scores = model['style'].predict(x, prediction_type='RawFormulaVal', thread_count=4)
    if 'hybrid' in model:
        scores = (scores + model['hybrid'].decision_function([clean(t) for t in texts])) / 2
    scores = np.asarray(scores, dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError('Model produced a non-finite score')
    return scores


def predict(input_path, output_path, model_path, batch_size=32):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError('Input and output must be different files')
    model = joblib.load(model_path)
    cut = float(model['threshold'])
    if not np.isfinite(cut):
        raise ValueError('Model threshold is not finite')
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    seen, batch = set(), []
    fd, temporary = tempfile.mkstemp(prefix='.predictions-', suffix='.csv', dir=destination.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as output:
            writer = csv.writer(output)
            writer.writerow(['id', 'score', 'pred'])

            def flush():
                scores = score_texts(model, [r['text'] for r in batch])
                for row, score in zip(batch, scores):
                    writer.writerow([row['id'], float(score), int(score >= cut)])
                batch.clear()

            with open(input_path, encoding='utf-8') as source:
                for number, line in enumerate(source, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(f'Line {number}: invalid JSON') from error
                    if not isinstance(row, dict) or not isinstance(row.get('id'), str) or not isinstance(row.get('text'), str):
                        raise ValueError(f'Line {number}: id and text must be strings')
                    if row['id'] in seen:
                        raise ValueError(f'Line {number}: duplicate id {row["id"]!r}')
                    seen.add(row['id'])
                    batch.append(row)
                    if len(batch) >= batch_size:
                        flush()
                if batch:
                    flush()
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return len(seen)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model', default=str(Path(__file__).parent / 'submission/model.joblib'))
    p.add_argument('--batch-size', type=int, default=32)
    a = p.parse_args()
    predict(a.input, a.output, a.model, a.batch_size)


if __name__ == '__main__':
    main()
