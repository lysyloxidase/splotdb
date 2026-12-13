from contextlib import redirect_stderr
import io
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from splotdb import SplotDB

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import splotdb_live_clinical_v01 as clinical_v1
import splotdb_live_clinical_v02 as clinical_v2
import splotdb_live_evidence_v01 as evidence
import splotdb_live_pubmed_v01 as pubmed
from benchmark_scifact_end_to_end import snapshot_db


class LiveCliTests(unittest.TestCase):
    def test_pubmed_results_preserve_source_freshness(self):
        with tempfile.TemporaryDirectory() as td, SplotDB(Path(td)/'db.sqlite') as db:
            db.create_collection('pubmed', 2)
            metadata = {'pmid': '1234', 'title': 'Alpha study',
                        'abstract': 'Alpha improves beta.', 'retrieved_at_utc': '2026-01-01T00:00:00Z',
                        'source_refresh': {'status': 'NOT_RETURNED_RETAINED',
                                           'annotations_require_review': True}}
            db.upsert('pubmed', '1234', 'Alpha improves beta.', [1., 0.], metadata)
            db.build_hnsw('pubmed')
            engine = pubmed.PubMedEngine.__new__(pubmed.PubMedEngine)
            engine.db, engine.stat, engine.device = db, {'documents': 1}, 'cpu'
            engine.args = SimpleNamespace(pool=10, ef_search=128, rerank_budget=10,
                top_docs=5, sentences=3, batch_size=8, max_length=256, threshold=.5)
            engine.embedder = Mock()
            engine.space = 'sentence-transformers/all-MiniLM-L6-v2#dim=2;norm=l2'
            engine.embedder.encode.return_value = [Mock(tolist=lambda: [1., 0.])]
            engine.med = engine.medtok = engine.torch = engine.det = engine.dettok = object()
            engine.stance = engine.stancetok = object()
            with patch.object(pubmed, 'score_med', return_value=[1.]), \
                 patch.object(pubmed, 'score_nli', return_value=[[.1, .8, .1]]):
                result = engine.query('Alpha improves beta.')['results'][0]
            self.assertEqual(result['retrieved_at_utc'], metadata['retrieved_at_utc'])
            self.assertEqual(result['source_refresh'], metadata['source_refresh'])

    def test_invalid_claims_fail_before_checkpoint_loading(self):
        for parse in (clinical_v1.parse_args, clinical_v2.parse_args, evidence.parse_args, pubmed.main):
            for claim in ('', 'tiny', 'a' * 1201):
                with self.subTest(parse=parse.__module__, claim_length=len(claim)):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                        parse(['--claim', claim])
                    self.assertEqual(error.exception.code, 2)

    def test_snapshots_with_uri_characters_preserve_source(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / 'source?#% space.db'
            with sqlite3.connect(source) as db:
                db.execute('CREATE TABLE example (value TEXT)')
                db.execute("INSERT INTO example VALUES ('preserved')")
                db.execute('CREATE TABLE documents (collection TEXT)')
                db.executemany('INSERT INTO documents VALUES (?)', [('scifact',)] * 5183)
            db.close()
            before = source.read_bytes()
            for i, snapshot in enumerate((pubmed.snapshot, snapshot_db)):
                target = Path(td) / f'snapshot{i}.db'
                snapshot(source, target)
                with sqlite3.connect(target) as copy:
                    self.assertEqual(copy.execute('SELECT value FROM example').fetchone()[0], 'preserved')
                copy.close()
                self.assertEqual(source.read_bytes(), before)
