from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'benchmarks'))
import biomedical_compare
import diagnose_splot
from splotdb import SplotDB


class LegacyBenchmarkTests(unittest.TestCase):
    def test_import_needs_no_models_packages_data_or_writes(self):
        with tempfile.TemporaryDirectory() as td:
            script = (
                'import sys, os; sys.path[:0] = ' + repr([str(ROOT/'benchmarks'), str(ROOT)]) + '; '
                'import biomedical_compare, diagnose_splot; '
                'assert not os.listdir(); '
                'assert not set(("torch", "sentence_transformers", "chromadb", "qdrant_client")) & set(sys.modules)')
            result = subprocess.run([sys.executable, '-S', '-c', script], cwd=td,
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_prepare_only_with_download_flag_still_does_not_download(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                biomedical_compare.main(['--data-dir', str(Path(td)/'nfcorpus'), '--download', '--prepare-only'])
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_existing_dataset_does_not_require_archive(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)/'nfcorpus'
            (root/'qrels').mkdir(parents=True)
            for name in ('corpus.jsonl', 'queries.jsonl', 'qrels/test.tsv'):
                (root/name).write_text('fixture')
            biomedical_compare.prepare_dataset(root)
            self.assertFalse((Path(td)/'nfcorpus.zip').exists())

    def test_comparison_metrics_remain_importable(self):
        recall, ndcg = biomedical_compare.evaluate(['a', 'b'], {'a': 2, 'b': 1})
        self.assertEqual((recall, ndcg), (1., 1.))

    def test_diagnostics_small_collection_uses_actual_exact_count(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'db.sqlite'
            with SplotDB(path) as db:
                db.create_collection('papers', 2)
                db.upsert('papers', 'a', 'one', [1., 0.])
                db.build_hnsw('papers')
                result = diagnose_splot.diagnose_vectors(db, 'papers', [[1., 0.]], k=10)
                self.assertEqual(result['hnsw_recall_at_k_vs_exact'], 1.)
            before = path.read_bytes()
            queries = Path(td)/'queries.jsonl'
            queries.write_text(json.dumps({'text': 'one'})+'\n')
            with redirect_stdout(io.StringIO()):
                diagnose_splot.main(['--db', str(path), '--collection', 'papers',
                                     '--query-file', str(queries), '--prepare-only'])
            self.assertEqual(path.read_bytes(), before)
