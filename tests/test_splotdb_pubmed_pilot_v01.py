"""Offline tests; no model downloads and no PubMed calls."""
from __future__ import annotations
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('splotdb_pubmed_ingest_v01',ROOT/'tools'/'splotdb_pubmed_ingest_v01.py')
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)

XML=b'''<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>1234</PMID><Article>
<ArticleTitle>Study of <i>mitochondria</i> in ALS.</ArticleTitle>
<Abstract><AbstractText Label="BACKGROUND">Mitochondrial deficits occur in ALS.</AbstractText>
<AbstractText Label="RESULTS">There were 20 patients. We found reduced ATP.</AbstractText></Abstract>
<Journal><Title>Journal X</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
<PublicationTypeList><PublicationType>Journal Article</PublicationType></PublicationTypeList>
</Article></MedlineCitation><PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/abc</ArticleId></ArticleIdList></PubmedData></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>2000</PMID><Article><ArticleTitle>No abstract.</ArticleTitle></Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>'''

class Tests(unittest.TestCase):
    def test_xml_main(self):
        docs=mod.parse_pubmed_xml(XML,'ALS','2026-11-22T00:00:00Z')
        self.assertEqual(len(docs),1)
        d=docs[0];self.assertEqual(d['pmid'],'1234')
        self.assertEqual(d['doi'],'10.1000/abc')
        self.assertEqual(d['publication_year'],2024)
        self.assertIn('BACKGROUND:',d['abstract'])
        self.assertEqual(d['annotation_status'],'NOT_ANNOTATED')
    def test_xml_missing_abstract(self):
        self.assertEqual(mod.parse_pubmed_xml(b'<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>3</PMID></MedlineCitation></PubmedArticle></PubmedArticleSet>','x','now'),[])
    def test_split_sentences(self):
        x=mod.split_sentences('One thing. Another thing! More things?')
        self.assertEqual(len(x),3)
    def test_skip_duplicate_and_preserve(self):
        with tempfile.TemporaryDirectory() as td:
            file=Path(td)/'papers.jsonl';doc=mod.parse_pubmed_xml(XML,'ALS','now')[0]
            self.assertEqual(mod.merge_to_jsonl(file,[doc,doc]),(1,1))
            self.assertEqual(mod.merge_to_jsonl(file,[doc]),(1,0))
            self.assertEqual(len(mod.read_jsonl(file)),1)
    def test_invalid_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'x.jsonl';f.write_text('{"pmid":"not-pmid"}')
            with self.assertRaises(ValueError):mod.read_jsonl(f)
    def test_invalid_email(self):
        with self.assertRaises(ValueError):mod.NCBIClient('')
    def test_restricted_endpoint(self):
        c=mod.NCBIClient('demo@example.org')
        with self.assertRaises(ValueError):c.request('other.domain',{})
    def test_search_order(self):
        class Fake:
            def request(self,*args,**kwargs):
                return json.dumps({'esearchresult':{'idlist':['1234','1234','9']}}).encode()
        self.assertEqual(mod.search_ids(Fake(),'ALS',100),['1234','9'])
    def test_fetch_mocked(self):
        class Fake:
            def request(self,endpoint,params,method='GET'):
                if endpoint=='esearch.fcgi':return json.dumps({'esearchresult':{'idlist':['1234','2000']}}).encode()
                return XML
        rows,n=mod.fetch_papers(Fake(),'als',20)
        self.assertEqual(n,2);self.assertEqual(len(rows),1)
    def test_refuse_scifact_db(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'p.jsonl';mod.merge_to_jsonl(f,mod.parse_pubmed_xml(XML,'als','now'))
            with self.assertRaises(ValueError):mod.index_papers(f,Path(td)/'scifact'/'splot.db',embedder=object())
    def test_index_and_inspect_offline(self):
        try:from splotdb import SplotDB
        except ImportError:self.skipTest('SplotDB module unavailable in test environment')
        class FakeEmbed:
            def get_sentence_embedding_dimension(self):return 3
            def encode(self,texts,normalize_embeddings=True,show_progress_bar=False):
                return [[1.0,0.0,0.0] for _ in texts]
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'papers.jsonl';db=Path(td)/'db'/'splot.db'
            mod.merge_to_jsonl(f,mod.parse_pubmed_xml(XML,'als','now'))
            result=mod.index_papers(f,db,embedder=FakeEmbed())
            self.assertEqual(result['upserted'],1)
            self.assertEqual(result['indexed_documents'],1)
            self.assertTrue(mod.inspect_db(db)['hnsw_fresh'])
            second=mod.index_papers(f,db,embedder=FakeEmbed())
            self.assertEqual(second['upserted'],0)
            self.assertEqual(second['skipped_unchanged'],1)
    def test_retraction_flag(self):
        src=XML.replace(b'<PublicationType>Journal Article</PublicationType>',b'<PublicationType>Retracted Publication</PublicationType>')
        self.assertTrue(mod.parse_pubmed_xml(src,'als','now')[0]['retraction_flag'])

    def test_metadata_change_is_indexed_without_reembedding(self):
        from splotdb import SplotDB
        class FakeEmbed:
            calls = 0
            def get_sentence_embedding_dimension(self): return 3
            def encode(self, texts, **kwargs):
                if list(texts) != [mod.PROBE_TEXT]:  # the vector-space fingerprint is not a document re-embedding
                    self.calls += 1
                return [[1., 0., 0.] for _ in texts]
        with tempfile.TemporaryDirectory() as td:
            source, database = Path(td)/'papers.jsonl', Path(td)/'index.db'
            record = mod.parse_pubmed_xml(XML, 'als', 'now')[0]
            source.write_text(json.dumps(record)+'\n')
            embedder = FakeEmbed()
            mod.index_papers(source, database, embedder=embedder)
            record['retraction_flag'] = True
            record['publication_types'] = ['Retracted Publication']
            source.write_text(json.dumps(record)+'\n')
            result = mod.index_papers(source, database, embedder=embedder)
            with SplotDB(database) as db:
                self.assertTrue(db.get('pubmed', 'PMID:1234')['metadata']['retraction_flag'])
            self.assertEqual(embedder.calls, 1)
            self.assertEqual(result['metadata_updated'], 1)
            self.assertEqual(result['skipped_unchanged'], 0)
            self.assertTrue(mod.inspect_db(database)['hnsw_fresh'])

    def test_read_only_inspection_handles_uri_characters_in_path(self):
        from splotdb import SplotDB
        with tempfile.TemporaryDirectory() as td:
            database = Path(td)/'research?#% index.db'
            with SplotDB(database) as db:
                db.create_collection('pubmed', 3)
            self.assertEqual(mod.inspect_db(database)['documents'], 0)

    def test_short_embedding_batch_fails_instead_of_silently_dropping_rows(self):
        class ShortEmbed:
            def get_sentence_embedding_dimension(self): return 3
            def encode(self, texts, **kwargs): return []
        with tempfile.TemporaryDirectory() as td:
            source = Path(td)/'papers.jsonl'
            mod.merge_to_jsonl(source, mod.parse_pubmed_xml(XML, 'als', 'now'))
            with self.assertRaises(ValueError):
                mod.index_papers(source, Path(td)/'index.db', embedder=ShortEmbed())

    def test_integer_and_string_pmids_are_the_same_identifier(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td)/'papers.jsonl'
            record = mod.parse_pubmed_xml(XML, 'als', 'now')[0]
            source.write_text(json.dumps(dict(record, pmid=1234))+'\n')
            self.assertEqual(mod.merge_to_jsonl(source, [record]), (1, 0))

    def test_refresh_updates_retraction_and_preserves_original_and_notes(self):
        with tempfile.TemporaryDirectory() as td:
            source, output = Path(td)/'old.jsonl', Path(td)/'new.jsonl'
            record = mod.parse_pubmed_xml(XML, 'original query', 'yesterday')[0]
            record['reviewer_note'] = 'Keep this human note'
            mod.merge_to_jsonl(source, [record])
            before = source.read_bytes()
            fresh_xml = XML.replace(b'Journal Article</PublicationType>', b'Retracted Publication</PublicationType>')
            client = Mock()
            client.request.return_value = fresh_xml
            report = mod.refresh_papers(client, source, output)
            updated = mod.read_jsonl(output)[0]
            self.assertTrue(updated['retraction_flag'])
            self.assertEqual(updated['reviewer_note'], record['reviewer_note'])
            self.assertEqual(updated['search_query'], 'original query')
            self.assertEqual(updated['source_refresh']['previous_retrieved_at_utc'], 'yesterday')
            self.assertEqual(report['refreshed'], 1)
            self.assertEqual(report['changed_pmids'], ['1234'])
            self.assertEqual(source.read_bytes(), before)
            client.request.assert_called_once_with('efetch.fcgi',
                {'db': 'pubmed', 'id': '1234', 'retmode': 'xml'}, method='POST')

    def test_refresh_missing_records_remain_marked_as_stale(self):
        with tempfile.TemporaryDirectory() as td:
            source, output = Path(td)/'old.jsonl', Path(td)/'new.jsonl'
            record = mod.parse_pubmed_xml(XML, 'query', 'old timestamp')[0]
            mod.merge_to_jsonl(source, [record, dict(record, pmid='5678')])
            client = Mock()
            client.request.return_value = XML
            report = mod.refresh_papers(client, source, output)
            missing = mod.read_jsonl(output)[1]
            self.assertEqual(report['not_refreshed_pmids'], ['5678'])
            self.assertEqual(missing['retrieved_at_utc'], 'old timestamp')
            self.assertEqual(missing['source_refresh']['status'], 'NOT_RETURNED_RETAINED')

    def test_refresh_text_change_requires_annotation_review(self):
        with tempfile.TemporaryDirectory() as td:
            source, output = Path(td)/'old.jsonl', Path(td)/'new.jsonl'
            record = mod.parse_pubmed_xml(XML, 'query', 'old')[0]
            record['annotation_status'] = 'MANUALLY_ANNOTATED'
            mod.merge_to_jsonl(source, [record])
            client = Mock()
            client.request.return_value = XML.replace(b'reduced ATP', b'increased ATP')
            mod.refresh_papers(client, source, output)
            updated = mod.read_jsonl(output)[0]
            self.assertEqual(updated['annotation_status'], 'NOT_ANNOTATED')
            self.assertTrue(updated['source_refresh']['annotations_require_review'])
            self.assertEqual(updated['source_refresh']['previous_annotation_status'], 'MANUALLY_ANNOTATED')
            second = Path(td)/'second.jsonl'
            mod.refresh_papers(client, output, second)
            again = mod.read_jsonl(second)[0]
            self.assertTrue(again['source_refresh']['annotations_require_review'])
            self.assertEqual(again['source_refresh']['previous_annotation_status'], 'MANUALLY_ANNOTATED')
            client.request.return_value = b'<PubmedArticleSet/>'
            third = Path(td)/'third.jsonl'
            mod.refresh_papers(client, second, third)
            missing = mod.read_jsonl(third)[0]
            self.assertEqual(missing['source_refresh']['status'], 'NOT_RETURNED_RETAINED')
            self.assertTrue(missing['source_refresh']['annotations_require_review'])
            self.assertEqual(missing['source_refresh']['previous_annotation_status'], 'MANUALLY_ANNOTATED')

    def test_refresh_failure_does_not_publish_partial_output(self):
        with tempfile.TemporaryDirectory() as td:
            source, output = Path(td)/'old.jsonl', Path(td)/'new.jsonl'
            record = mod.parse_pubmed_xml(XML, 'query', 'old')[0]
            mod.merge_to_jsonl(source, [record])
            before = source.read_bytes()
            for response in (b'<broken', XML.replace(b'<PMID>1234</PMID>', b'<PMID>9999</PMID>')):
                client = Mock()
                client.request.return_value = response
                with self.assertRaises((ValueError, mod.ET.ParseError)):
                    mod.refresh_papers(client, source, output)
                self.assertFalse(output.exists())
                self.assertEqual(source.read_bytes(), before)

    def test_refresh_refuses_overwrite_before_network(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td)/'old.jsonl'
            mod.merge_to_jsonl(source, mod.parse_pubmed_xml(XML, 'query', 'old'))
            client = Mock()
            with self.assertRaises(ValueError):
                mod.refresh_papers(client, source, source)
            output = Path(td)/'existing.jsonl'
            output.write_bytes(b'preserved')
            with self.assertRaises(FileExistsError):
                mod.refresh_papers(client, source, output)
            client.request.assert_not_called()
            self.assertEqual(output.read_bytes(), b'preserved')

    def test_refresh_rejects_duplicate_input(self):
        with tempfile.TemporaryDirectory() as td:
            source = Path(td)/'old.jsonl'
            record = mod.parse_pubmed_xml(XML, 'query', 'old')[0]
            source.write_text((json.dumps(record)+'\n') * 2)
            client = Mock()
            with self.assertRaises(ValueError):
                mod.refresh_papers(client, source, Path(td)/'new.jsonl')
            client.request.assert_not_called()

if __name__=='__main__':unittest.main()
