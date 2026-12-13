"""C1 wiring: index writers record the embedding space and query readers check it (offline)."""
import importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from splotdb import SplotDB, embedding_space_id
spec=importlib.util.spec_from_file_location('ingest_for_space_tests',ROOT/'tools'/'splotdb_pubmed_ingest_v01.py')
ingest=importlib.util.module_from_spec(spec);spec.loader.exec_module(ingest)
import splotdb_live_pubmed_v01 as pubmed

XML=b'''<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>1234</PMID><Article><ArticleTitle>Study of ALS.</ArticleTitle>
<Abstract><AbstractText Label="RESULTS">We found reduced ATP.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>'''

class Emb:
    def __init__(self,model_id):self.model_id=model_id
    def get_sentence_embedding_dimension(self):return 3
    def encode(self,texts,**kw):return [[1.,0.,0.] for _ in texts]

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.dir=Path(self.d.name)
        self.papers=self.dir/'papers.jsonl';self.papers.write_text(json.dumps(ingest.parse_pubmed_xml(XML,'q','now')[0])+'\n')
    def tearDown(self):self.d.cleanup()

    def test_space_id_format_and_validation(self):
        self.assertEqual(embedding_space_id('sentence-transformers/all-MiniLM-L6-v2',384),'sentence-transformers/all-MiniLM-L6-v2#dim=384;norm=l2')
        self.assertNotEqual(embedding_space_id('m',3),embedding_space_id('m',3,normalize=False))
        for bad in (('',3),('m',0),('m',True),(None,3)):
            with self.subTest(bad),self.assertRaises(ValueError):embedding_space_id(*bad)

    def test_ingest_records_space_and_refuses_another(self):
        db=self.dir/'p.db';res=ingest.index_papers(self.papers,db,embedder=Emb('org/model-a'))
        self.assertEqual(res['embedding_space'],embedding_space_id('org/model-a',3))
        with SplotDB(db) as s:self.assertEqual(s.list_collections()[0]['embedding_space'],embedding_space_id('org/model-a',3))
        with self.assertRaises(ValueError):ingest.index_papers(self.papers,db,embedder=Emb('org/model-b'))

    def test_legacy_collection_without_space_adopts_it(self):
        db=self.dir/'legacy.db'
        with SplotDB(db) as s:s.create_collection('pubmed',3)
        ingest.index_papers(self.papers,db,embedder=Emb('org/model-a'))
        with SplotDB(db) as s:self.assertEqual(s.list_collections()[0]['embedding_space'],embedding_space_id('org/model-a',3))

    def test_live_query_in_wrong_space_is_refused(self):
        with SplotDB(self.dir/'db.sqlite') as db:
            db.create_collection('pubmed',2,embedding_space=embedding_space_id('index-model',2))
            db.upsert('pubmed','1','Alpha improves beta.',[1.,0.],{'pmid':'1','title':'A','abstract':'Alpha improves beta.'})
            db.build_hnsw('pubmed')
            engine=pubmed.PubMedEngine.__new__(pubmed.PubMedEngine)
            engine.db,engine.stat,engine.device=db,{'documents':1},'cpu'
            engine.args=SimpleNamespace(pool=10,ef_search=128,rerank_budget=10,top_docs=1,sentences=1,batch_size=1,max_length=32,threshold=.5)
            engine.embedder=Mock();engine.embedder.encode.return_value=[Mock(tolist=lambda:[1.,0.])]
            engine.space=embedding_space_id('another-model',2)
            with self.assertRaisesRegex(ValueError,'(?i)embedding space'):engine.query('Alpha improves beta.')
if __name__=='__main__':unittest.main()
