"""Audit P0 regression (C14): corpus <-> index identity, not a 5183 count. Offline."""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT/'tools'/'splotdb_live_evidence_v01.py'
spec=importlib.util.spec_from_file_location('splotdb_live_evidence_v01_audit_p0',PATH)
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)


def doc(i,title=None):
    return {'doc_id':int(i),'title':title or f'Title {i}','abstract':[f'Sentence one {i}. ',f' Sentence two {i}.']}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.dir=pathlib.Path(self.tmp.name)
        for name in ('det','stance'):
            (self.dir/name).mkdir(); (self.dir/name/'config.json').write_text('{}')

    def build(self,corpus_docs,db_rows,manifest=None,index_corpus=None):
        corpus=self.dir/'corpus.jsonl'
        corpus.write_text(''.join(json.dumps(d)+'\n' for d in corpus_docs),encoding='utf-8')
        db=self.dir/'index'/'splot.db'; db.parent.mkdir(exist_ok=True)
        if db.exists(): db.unlink()
        with contextlib.closing(sqlite3.connect(db)) as con:
            con.execute('CREATE TABLE documents(collection TEXT, id TEXT, text TEXT)')
            con.executemany('INSERT INTO documents VALUES(?,?,?)',[(mod.COLLECTION,str(i),t) for i,t in db_rows])
            con.execute("INSERT INTO documents VALUES('other','999999','x')")  # other collection ignored
            con.commit()
        if manifest is not None:
            (db.parent/'index_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
        ic=self.dir/'beir_corpus.jsonl'
        if index_corpus is not None: ic.write_text(index_corpus,encoding='utf-8')
        return argparse.Namespace(db=db,corpus=corpus,detector=self.dir/'det',stance=self.dir/'stance',index_corpus=ic)

    def engine(self,args):
        err=io.StringIO()
        with contextlib.redirect_stderr(err):
            e=mod.EvidenceEngine(args)
        return e,err.getvalue()


class TestIdentity(Fixture):
    def test_c14_repro_5183_bogus_ids_rejected(self):
        # Old code: only len(corpus)==5183 -> accepted a DB with none of these ids.
        docs=[doc(i) for i in range(5183)]
        rows=[(900000+i,mod.corpus_index_text(d)) for i,d in enumerate(docs)]
        with self.assertRaisesRegex(RuntimeError,r'Brak w bazie: 5183 \[0, 1, 2, 3, 4 \.\.\. \(\+5178\)\].*nadmiarowe w bazie: 5183 \[900000'):
            self.engine(self.build(docs,rows))

    def test_partial_mismatch_lists_ids(self):
        docs=[doc(i) for i in (1,2,3)]
        rows=[(1,mod.corpus_index_text(docs[0])),(2,mod.corpus_index_text(docs[1])),(77,'z')]
        with self.assertRaisesRegex(RuntimeError,r'Brak w bazie: 1 \[3\]; nadmiarowe w bazie: 1 \[77\]'):
            self.engine(self.build(docs,rows))

    def test_same_ids_text_drift_rejected(self):
        docs=[doc(i) for i in (1,2,3)]
        rows=[(d['doc_id'],mod.corpus_index_text(d)) for d in docs]; rows[1]=(2,'Title 2\nDifferent text.')
        with self.assertRaisesRegex(RuntimeError,r'różni się.*1 dokumentów \[2\]'):
            self.engine(self.build(docs,rows))

    def test_duplicate_corpus_ids_rejected(self):
        docs=[doc(1),doc(2),doc(2,'Other')]
        with self.assertRaisesRegex(RuntimeError,'Zduplikowane'):
            self.engine(self.build(docs,[(d['doc_id'],mod.corpus_index_text(d)) for d in docs[:2]]))

    def test_identity_ok_non_scifact_count_only_warns(self):
        # Old code raised "wymaga 5183" here; the count is now informative only.
        docs=[doc(i) for i in (10,20,30)]
        e,err=self.engine(self.build(docs,[(d['doc_id'],mod.corpus_index_text(d)) for d in docs]))
        self.assertEqual(e.identity['documents'],3)
        self.assertIn('UWAGA: 3 abstraktów',err)
        self.assertIsNone(e.identity['manifest'])
        self.assertEqual(e.identity['corpus_sha256'],hashlib.sha256(e.args.corpus.read_bytes()).hexdigest())

    def test_index_text_formula(self):
        self.assertEqual(mod.corpus_index_text({'title':' T ','abstract':[' a. ','','b. ']}),'T\na. b.')
        self.assertEqual(mod.corpus_index_text({'title':'','abstract':['a.']}),'a.')


class TestManifest(Fixture):
    def ok(self,manifest,index_corpus='beir\n'):
        docs=[doc(i) for i in (1,2)]
        return self.build(docs,[(d['doc_id'],mod.corpus_index_text(d)) for d in docs],manifest,index_corpus)

    def test_index_corpus_hash_match(self):
        sha=hashlib.sha256(b'beir\n').hexdigest()
        e,_=self.engine(self.ok({'corpus_sha256':sha,'documents':2}))
        self.assertEqual(e.identity['index_corpus_sha256'],sha)
        self.assertTrue(e.identity['manifest'].endswith('index_manifest.json'))

    def test_index_corpus_hash_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'nie zgadza się z corpus_sha256'):
            self.engine(self.ok({'corpus_sha256':'0'*64,'documents':2}))

    def test_index_corpus_unavailable(self):
        with self.assertRaisesRegex(RuntimeError,'niedostępny'):
            self.engine(self.ok({'corpus_sha256':'0'*64},index_corpus=None))

    def test_loaded_corpus_is_manifest_file(self):
        args=self.ok({'documents':2},index_corpus=None)
        sha=hashlib.sha256(args.corpus.read_bytes()).hexdigest()
        (args.db.parent/'index_manifest.json').write_text(json.dumps({'corpus_sha256':sha,'query_corpus_sha256':sha}))
        e,_=self.engine(args)
        self.assertIsNone(e.identity['index_corpus_sha256'])

    def test_query_corpus_hash_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'query_corpus_sha256'):
            self.engine(self.ok({'query_corpus_sha256':'0'*64}))

    def test_manifest_document_count_mismatch(self):
        with self.assertRaisesRegex(RuntimeError,'documents=5183, baza ma 2'):
            self.engine(self.ok({'documents':5183}))

    def test_explicit_manifest_path(self):
        args=self.ok(None); args.manifest=self.dir/'custom.json'
        args.manifest.write_text(json.dumps({'documents':9}))
        with self.assertRaisesRegex(RuntimeError,'documents=9'):
            self.engine(args)


class TestReportedCount(Fixture):
    def test_explicit_missing_manifest_is_an_error(self):
        docs=[doc(i) for i in (1,2)];args=self.build(docs,[(d['doc_id'],mod.corpus_index_text(d)) for d in docs])
        for bad in (self.dir/'typo_manifest.json',self.dir):
            args.manifest=bad
            with self.subTest(bad),self.assertRaisesRegex(RuntimeError,'nie istnieje lub nie jest plikiem'):self.engine(args)
        args.manifest=None;e,_=self.engine(args);self.assertIsNone(e.identity['manifest'])  # default location may be absent

    def test_bad_manifest_content_is_reported(self):
        docs=[doc(i) for i in (1,2)];rows=[(d['doc_id'],mod.corpus_index_text(d)) for d in docs]
        args=self.build(docs,rows);m=args.db.parent/'index_manifest.json'
        for text,msg in (('{not json','poprawnym JSON'),('[1]','obiektem JSON'),('{"documents": "2"}','liczbą całkowitą'),('{"documents": true}','liczbą całkowitą')):
            m.write_text(text)
            with self.subTest(text),self.assertRaisesRegex(RuntimeError,msg):self.engine(args)

    def test_snapshot_db_takes_expected_count(self):
        import importlib
        sys.path.insert(0,str(ROOT/'benchmarks'))
        bench=importlib.import_module('benchmark_scifact_end_to_end')
        import inspect
        self.assertEqual(inspect.signature(bench.snapshot_db).parameters['expected'].default,5183)

    def test_prepare_only_and_health_report_real_count(self):
        docs=[doc(i) for i in (1,2,3)]
        args=self.build(docs,[(d['doc_id'],mod.corpus_index_text(d)) for d in docs])
        out,err=io.StringIO(),io.StringIO()
        with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            mod.main(['--prepare-only','--db',str(args.db),'--corpus',str(args.corpus),
                      '--detector',str(args.detector),'--stance',str(args.stance),
                      '--index-corpus',str(args.index_corpus)])
        self.assertIn('3 abstraktów (zgodne z bazą)',out.getvalue())
        self.assertNotIn('5183 abstraktów',out.getvalue())
        e,_=self.engine(args)
        handler=mod.server_handler(e)
        h=handler.__new__(handler); h.path='/api/health'; sent={}
        h._json=lambda status,obj: sent.update(status=status,obj=obj)
        h.do_GET()
        self.assertEqual(sent['obj']['corpus_documents'],3)


if __name__=='__main__':unittest.main()
