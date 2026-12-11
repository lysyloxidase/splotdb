from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from splotdb import SplotDB


class ConcurrentReadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        path = Path(self.directory.name)/'db.sqlite'
        self.reader = SplotDB(path)
        self.reader.create_collection('papers', 2)
        self.reader.upsert('papers', 'a', 'original keyword', [1., 0.])
        self.reader.build_hnsw('papers')
        self.writer = SplotDB(path)

    def tearDown(self):
        self.writer.close()
        self.reader.close()
        self.directory.cleanup()

    def test_delete_during_approx_search_keeps_one_snapshot(self):
        index = self.reader._load_hnsw('papers')
        original_search = index.search
        def concurrent_delete(*args, **kwargs):
            matches = original_search(*args, **kwargs)
            self.writer.delete('papers', 'a')
            return matches
        with patch.object(index, 'search', side_effect=concurrent_delete):
            result = self.reader.search_approx('papers', [1., 0.])
        self.assertEqual(result[0]['text'], 'original keyword')
        self.assertFalse(self.reader._conn.in_transaction)
        with self.assertRaisesRegex(RuntimeError, 'stale'):
            self.reader.search_approx('papers', [1., 0.])
        self.assertFalse(self.reader._conn.in_transaction)

    def test_cold_index_load_uses_same_revision_as_vectors(self):
        self.reader._hnsw_cache.clear()
        revision = self.reader._revision
        def concurrent_update(collection):
            current = revision(collection)
            self.writer.upsert('papers', 'b', 'new', [0., 1.])
            return current
        with patch.object(self.reader, '_revision', side_effect=concurrent_update):
            result = self.reader.search_approx('papers', [1., 0.])
        self.assertEqual([x['id'] for x in result], ['a'])
        self.assertEqual(self.reader.stats('papers')['documents'], 2)

    def test_hybrid_does_not_mix_vector_and_keyword_snapshots(self):
        original_search = self.reader.search_approx
        def concurrent_insert(*args, **kwargs):
            matches = original_search(*args, **kwargs)
            self.writer.upsert('papers', 'b', 'keyword', [0., 1.])
            return matches
        with patch.object(self.reader, 'search_approx', side_effect=concurrent_insert):
            result = self.reader.search_hybrid('papers', [1., 0.], 'keyword', expand_graph=False)
        self.assertEqual([x['id'] for x in result], ['a'])
        next_result = self.reader.search_hybrid('papers', [1., 0.], 'keyword', expand_graph=False)
        self.assertEqual({x['id'] for x in next_result}, {'a', 'b'})
