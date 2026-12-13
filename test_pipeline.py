"""Contract checks, including invalid input and worst-case text length."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from predict import predict

ROOT = Path(__file__).resolve().parent

class PredictContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = Path(self.tmp.name) / 'input.jsonl'
        self.out = Path(self.tmp.name) / 'out.csv'

    def run_model(self, rows, batch=2):
        self.src.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        predict(self.src, self.out, ROOT / 'submission/model.joblib', batch)
        with self.out.open(encoding='utf-8') as f:
            return list(csv.DictReader(f))

    def test_extremes_ids_and_batch_invariance(self):
        rows = [{'id': '001', 'text': ''}, {'id': 'ю,\n"', 'text': 'я'},
                {'id': 'long', 'text': 'Пример текста. ' * 46428},
                {'id': 'unicode', 'text': '中文 العربية 🙂'}]
        first = self.run_model(rows)
        second = self.run_model(rows, batch=1)
        self.assertEqual([r['id'] for r in first], [r['id'] for r in rows])
        self.assertEqual(first, second)
        self.assertTrue(all(np.isfinite(float(r['score'])) and r['pred'] in {'0', '1'} for r in first))

    def test_invalid_input_preserves_output(self):
        self.out.write_text('previous output', encoding='utf-8')
        for rows in [[{'id': 12, 'text': 'x'}], [{'id': 'x', 'text': None}],
                     [{'id': 'x', 'text': 'a'}, {'id': 'x', 'text': 'b'}]]:
            with self.assertRaises(ValueError):
                self.run_model(rows)
            self.assertEqual(self.out.read_text(), 'previous output')

    def test_empty(self):
        self.assertEqual(self.run_model([]), [])
        self.assertEqual(self.out.read_text().strip(), 'id,score,pred')

if __name__ == '__main__':
    unittest.main()
