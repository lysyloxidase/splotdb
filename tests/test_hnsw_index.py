import json
from contextlib import nullcontext
import unittest
from unittest.mock import patch
import zlib

from splotdb.hnsw import HNSWIndex


class IndexValidationTests(unittest.TestCase):
    def test_seed_must_be_an_integer(self):
        for seed in (True, float('inf'), float('nan'), '42'):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                HNSWIndex(seed=seed)

    def test_bad_vectors_do_not_modify_index_with_either_backend(self):
        for backend in ('default', 'stdlib'):
            with self.subTest(backend=backend):
                context = patch('splotdb.hnsw._np', None) if backend == 'stdlib' else nullcontext()
                with context:
                    index = HNSWIndex()
                    index.add('a', (1., 0.))
                    for vector in ((1.,), (float('nan'), 0.), (0., 0.), (True, 0), '10'):
                        with self.assertRaises(ValueError):
                            index.add('invalid', vector)
                        with self.assertRaises(ValueError):
                            index.search(vector)
                    self.assertEqual(list(index.vectors), ['a'])

    def test_corrupt_persisted_graph_is_rejected_at_load(self):
        index = HNSWIndex()
        index.add('a', (1., 0.))
        index.add('b', (0., 1.))
        def dangling(data): data['edges']['0']['a'] = ['missing']
        def entrypoint(data): data['entrypoint'] = 'missing'
        def missing_layer(data): data['edges'].pop('0')
        def duplicate(data): data['edges']['0']['a'] = ['b', 'b']
        for mutate in (dangling, entrypoint, missing_layer, duplicate):
            with self.subTest(mutation=mutate.__name__):
                data = json.loads(zlib.decompress(index.dumps()))
                mutate(data)
                with self.assertRaises(ValueError):
                    HNSWIndex.loads(zlib.compress(json.dumps(data).encode()), index.vectors)

    def test_round_trip_including_empty_index(self):
        index = HNSWIndex()
        restored = HNSWIndex.loads(index.dumps(), {})
        self.assertEqual(restored.search((1., 0.)), [])
        index.add('a', (1., 0.))
        index.add('b', (0., 1.))
        restored = HNSWIndex.loads(index.dumps(), index.vectors)
        self.assertEqual(restored.search((1., 0.)), index.search((1., 0.)))
