"""Regression tests for audit claims C9-C11 (offline; no model downloads, no PubMed calls)."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest import mock
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('splotdb_pubmed_ingest_v01',ROOT/'tools'/'splotdb_pubmed_ingest_v01.py')
mod=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=mod
spec.loader.exec_module(mod)

ARTICLE='''<PubmedArticle><MedlineCitation><PMID>1234</PMID><Article>
<ArticleTitle>{title}</ArticleTitle>{abstract}
<Journal><Title>Journal X</Title><JournalIssue><PubDate><Year>2024</Year></PubDate></JournalIssue></Journal>
{types}</Article></MedlineCitation></PubmedArticle>'''
ABSTRACT='<Abstract><AbstractText Label="RESULTS">We found reduced ATP.</AbstractText></Abstract>'

def article(title='Study of ALS.', abstract=ABSTRACT, types=('Journal Article',)):
    tl='' if types is None else '<PublicationTypeList>'+''.join(
        f'<PublicationType>{t}</PublicationType>' for t in types)+'</PublicationTypeList>'
    return ARTICLE.format(title=title, abstract=abstract, types=tl)

def xml(*articles): return ('<PubmedArticleSet>'+''.join(articles)+'</PubmedArticleSet>').encode()

class Emb:
    def __init__(self, model_id=None, revision=None, dims=3):
        if model_id: self.model_id=model_id
        if revision: self.revision=revision
        self.dims=dims
    def get_sentence_embedding_dimension(self): return self.dims
    def encode(self, texts, **kwargs): return [[1.]+[0.]*(self.dims-1) for _ in texts]

class OtherEmb(Emb): pass

class ShiftedEmb(Emb):
    """Same declared model and revision, different weights (e.g. fine-tuned in memory)."""
    def encode(self, texts, **kwargs): return [[0.]+[1.]+[0.]*(self.dims-2) for _ in texts]


class EmbedderIdentityC9(unittest.TestCase):
    def corpus(self, td, title='Study of ALS.'):
        f=Path(td)/'papers.jsonl'
        f.write_text(json.dumps(mod.parse_pubmed_xml(xml(article(title)),'q','now')[0])+'\n')
        return f

    def test_injected_identity_is_recorded_and_returned(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'i.db'
            res=mod.index_papers(self.corpus(td),db,embedder=Emb('org/model-a','rev1'))
            self.assertEqual(res['embedding_model'],'org/model-a')
            self.assertEqual(res['embedding_identity'],{'model':'org/model-a','revision':'rev1','dims':3,'normalize':True})
            stat=mod.inspect_db(db)
            self.assertEqual(stat['embedding_model'],'org/model-a')
            self.assertEqual(stat['embedding_identity']['revision'],'rev1')

    def test_different_model_same_dims_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'i.db'
            mod.index_papers(self.corpus(td),db,embedder=Emb('org/model-a'))
            with self.assertRaisesRegex(ValueError,'mismatch'):
                mod.index_papers(self.corpus(td,'Changed title.'),db,embedder=Emb('org/model-b'))
            self.assertEqual(mod.inspect_db(db)['embedding_model'],'org/model-a')

    def test_other_revision_or_dims_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'i.db'
            mod.index_papers(self.corpus(td),db,embedder=Emb('org/model-a','rev1'))
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                mod.index_papers(self.corpus(td,'Changed.'),db,embedder=Emb('org/model-a','rev2'))
            # Unknown revision on one side is not treated as a conflict.
            self.assertEqual(mod.index_papers(self.corpus(td),db,embedder=Emb('org/model-a'))['skipped_unchanged'],1)
            with self.assertRaises(ValueError):
                mod.index_papers(self.corpus(td),db,embedder=Emb('org/model-a','rev1',dims=4))

    def test_undeclared_embedder_uses_qualified_class_name(self):
        with tempfile.TemporaryDirectory() as td:
            db=Path(td)/'i.db'
            res=mod.index_papers(self.corpus(td),db,embedder=Emb())
            self.assertEqual(res['embedding_model'],f'{Emb.__module__}.Emb')
            self.assertEqual(mod.index_papers(self.corpus(td),db,embedder=Emb())['skipped_unchanged'],1)
            with self.assertRaises(ValueError):
                mod.index_papers(self.corpus(td,'Changed.'),db,embedder=OtherEmb())

    def test_default_model_marker_unchanged_and_legacy_db_upgraded(self):
        calls=[]
        def loader(name):
            calls.append(name); return Emb()
        fake=types.ModuleType('sentence_transformers'); fake.SentenceTransformer=loader
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(sys.modules,{'sentence_transformers':fake}):
            db=Path(td)/'i.db'
            res=mod.index_papers(self.corpus(td),db)
            self.assertEqual(calls,[mod.EMBED_MODEL])
            self.assertEqual(res['embedding_model'],mod.EMBED_MODEL)
            self.assertEqual(mod.inspect_db(db)['embedding_model'],mod.EMBED_MODEL)
            # A pre-fix DB carries only the name marker: accepted and upgraded with the identity.
            with sqlite3.connect(db) as c: c.execute("DELETE FROM schema_state WHERE key='pubmed_embedding_identity'")
            self.assertIsNone(mod.inspect_db(db)['embedding_identity'])
            self.assertEqual(mod.index_papers(self.corpus(td),db)['skipped_unchanged'],1)
            self.assertEqual(mod.inspect_db(db)['embedding_identity'],
                             {'model':mod.EMBED_MODEL,'revision':None,'dims':3,'normalize':True})


class ProbeFingerprintC9(unittest.TestCase):
    def test_same_name_different_vector_space_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'papers.jsonl';f.write_text(json.dumps(mod.parse_pubmed_xml(xml(article()),'q','now')[0])+'\n');db=Path(td)/'p.db'
            mod.index_papers(f,db,embedder=Emb('org/model-a','rev1'))
            mod.index_papers(f,db,embedder=Emb('org/model-a','rev1'))  # same space: accepted
            with self.assertRaisesRegex(ValueError,'Embedding space changed'):mod.index_papers(f,db,embedder=ShiftedEmb('org/model-a','rev1'))
    def test_legacy_db_without_probe_adopts_it(self):
        with tempfile.TemporaryDirectory() as td:
            f=Path(td)/'papers.jsonl';f.write_text(json.dumps(mod.parse_pubmed_xml(xml(article()),'q','now')[0])+'\n');db=Path(td)/'p.db'
            mod.index_papers(f,db,embedder=Emb('org/model-a'))
            with sqlite3.connect(db) as con:con.execute("DELETE FROM schema_state WHERE key='pubmed_embedding_probe'")
            mod.index_papers(f,db,embedder=Emb('org/model-a'))
            with sqlite3.connect(db) as con:self.assertIsNotNone(con.execute("SELECT value FROM schema_state WHERE key='pubmed_embedding_probe'").fetchone())


class DuplicateDiagnosticsC10(unittest.TestCase):
    def refresh(self, td, response, record=None):
        source,output=Path(td)/'old.jsonl',Path(td)/'new.jsonl'
        record=record or mod.parse_pubmed_xml(xml(article()),'q','old')[0]
        mod.merge_to_jsonl(source,[record])
        client=Mock(); client.request.return_value=response
        return source,output,client

    def test_parser_keeps_api_and_reports_duplicates(self):
        raw=xml(article('First version.'),article('Second version.'),article('First version.'))
        docs=mod.parse_pubmed_xml(raw,'q','now')
        self.assertEqual([(d['pmid'],d['title']) for d in docs],[('1234','First version.')])
        rows,diag=mod.parse_pubmed_xml_with_diagnostics(raw,'q','now')
        self.assertEqual(rows,docs)
        self.assertEqual(diag['duplicates'],[{'pmid':'1234','copies':3,'conflicting':True}])
        rows,diag=mod.parse_pubmed_xml_with_diagnostics(xml(article(),article()),'q','now')
        self.assertEqual(diag['duplicates'],[{'pmid':'1234','copies':2,'conflicting':False}])

    def test_parser_reports_records_returned_without_text(self):
        raw=xml(article(abstract=''),'<PubmedArticle><MedlineCitation><PMID>x</PMID></MedlineCitation></PubmedArticle>')
        rows,diag=mod.parse_pubmed_xml_with_diagnostics(raw,'q','now')
        self.assertEqual(rows,[])
        self.assertEqual(diag['returned_without_text'],
                         {'1234':{'publication_types':['Journal Article'],'retraction_flag':False}})
        self.assertEqual(diag['skipped_bad_pmid'],1)

    def test_refresh_raises_on_conflicting_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            source,output,client=self.refresh(td,xml(article(),article('Silently different.')))
            with self.assertRaisesRegex(ValueError,'duplicate PMID'):
                mod.refresh_papers(client,source,output)
            self.assertFalse(output.exists())

    def test_refresh_reports_identical_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            source,output,client=self.refresh(td,xml(article(),article()))
            report=mod.refresh_papers(client,source,output)
            self.assertEqual(report['duplicate_pmids'],['1234'])
            self.assertEqual(report['refreshed'],1)

    def test_refresh_distinguishes_returned_without_text(self):
        with tempfile.TemporaryDirectory() as td:
            source,output,client=self.refresh(td,xml(article(abstract='')))
            report=mod.refresh_papers(client,source,output)
            row=mod.read_jsonl(output)[0]
            self.assertEqual(report['not_refreshed_pmids'],['1234'])
            self.assertEqual(report['returned_without_text_pmids'],['1234'])
            self.assertEqual(row['source_refresh']['status'],'NOT_RETURNED_RETAINED')
            self.assertTrue(row['source_refresh']['returned_without_text'])
            self.assertEqual(report['changed_pmids'],[])


class StaleRefreshFlagsC10(unittest.TestCase):
    def test_returned_without_text_is_reset_on_next_refresh(self):
        with tempfile.TemporaryDirectory() as td:
            source=Path(td)/'old.jsonl';mod.merge_to_jsonl(source,[mod.parse_pubmed_xml(xml(article()),'q','old')[0]])
            client=Mock();client.request.return_value=xml(article(abstract=''))
            mod.refresh_papers(client,source,Path(td)/'r1.jsonl')
            self.assertTrue(mod.read_jsonl(Path(td)/'r1.jsonl')[0]['source_refresh']['returned_without_text'])
            client.request.return_value=xml()
            report=mod.refresh_papers(client,Path(td)/'r1.jsonl',Path(td)/'r2.jsonl');row=mod.read_jsonl(Path(td)/'r2.jsonl')[0]
            self.assertEqual(report['returned_without_text_pmids'],[]);self.assertFalse(row['source_refresh']['returned_without_text'])


class EvidenceInvalidationC11(unittest.TestCase):
    def run_refresh(self, td, response, old_types=('Journal Article',), status='ANNOTATED_SUPPORTS', name='new.jsonl', source=None):
        if source is None:
            source=Path(td)/'old.jsonl'
            record=mod.parse_pubmed_xml(xml(article(types=old_types)),'q','old')[0]
            record['annotation_status']=status
            mod.merge_to_jsonl(source,[record])
        output=Path(td)/name
        client=Mock(); client.request.return_value=response
        return mod.refresh_papers(client,source,output),mod.read_jsonl(output)[0],output

    def test_retraction_requires_review_and_records_invalidation(self):
        with tempfile.TemporaryDirectory() as td:
            report,row,out=self.run_refresh(td,xml(article(types=('Retracted Publication',))))
            sr=row['source_refresh']
            self.assertTrue(row['retraction_flag'])
            self.assertEqual(row['annotation_status'],'NOT_ANNOTATED')
            self.assertTrue(sr['annotations_require_review'])
            self.assertEqual(sr['previous_annotation_status'],'ANNOTATED_SUPPORTS')
            [inv]=sr['evidence_invalidated']
            self.assertEqual(inv['reason'],'RETRACTION_STATUS_CHANGED')
            self.assertEqual(inv['from'],{'publication_types':['Journal Article'],'retraction_flag':False})
            self.assertEqual(inv['to'],{'publication_types':['Retracted Publication'],'retraction_flag':True})
            # A later unchanged refresh keeps the invalidation and the review requirement.
            _,again,_=self.run_refresh(td,xml(article(types=('Retracted Publication',))),name='second.jsonl',source=out)
            self.assertEqual(again['source_refresh']['evidence_invalidated'],sr['evidence_invalidated'])
            self.assertTrue(again['source_refresh']['annotations_require_review'])
            self.assertEqual(again['source_refresh']['previous_annotation_status'],'ANNOTATED_SUPPORTS')

    def test_publication_type_change_requires_review(self):
        with tempfile.TemporaryDirectory() as td:
            _,row,_=self.run_refresh(td,xml(article(types=('Journal Article','Comment'))))
            self.assertEqual(row['source_refresh']['evidence_invalidated'][0]['reason'],'PUBLICATION_TYPES_CHANGED')
            self.assertTrue(row['source_refresh']['annotations_require_review'])
            self.assertEqual(row['annotation_status'],'NOT_ANNOTATED')

    def test_cleared_retraction_also_requires_review(self):
        with tempfile.TemporaryDirectory() as td:
            _,row,_=self.run_refresh(td,xml(article()),old_types=('Retracted Publication',))
            self.assertFalse(row['retraction_flag'])
            self.assertEqual(row['source_refresh']['evidence_invalidated'][0]['to']['retraction_flag'],False)
            self.assertTrue(row['source_refresh']['annotations_require_review'])

    def test_reordered_publication_types_are_not_a_change(self):
        with tempfile.TemporaryDirectory() as td:
            report,row,_=self.run_refresh(td,xml(article(types=('Randomized Controlled Trial','Journal Article'))),old_types=('Journal Article','Randomized Controlled Trial'))
            self.assertEqual(row['annotation_status'],'ANNOTATED_SUPPORTS');self.assertEqual(report['changed_pmids'],[])

    def test_unchanged_refresh_does_not_require_review(self):
        with tempfile.TemporaryDirectory() as td:
            _,row,_=self.run_refresh(td,xml(article()))
            self.assertEqual(row['annotation_status'],'ANNOTATED_SUPPORTS')
            self.assertFalse(row['source_refresh']['annotations_require_review'])
            self.assertNotIn('evidence_invalidated',row['source_refresh'])

    def test_retraction_returned_without_abstract_updates_retained_record(self):
        with tempfile.TemporaryDirectory() as td:
            report,row,_=self.run_refresh(td,xml(article(abstract='',types=('Retracted Publication',))))
            sr=row['source_refresh']
            self.assertTrue(row['retraction_flag'])
            self.assertEqual(row['publication_types'],['Retracted Publication'])
            self.assertIn('reduced ATP',row['abstract'])
            self.assertEqual(row['retrieved_at_utc'],'old')
            self.assertEqual(sr['status'],'NOT_RETURNED_RETAINED')
            self.assertTrue(sr['returned_without_text'])
            self.assertTrue(sr['annotations_require_review'])
            self.assertEqual(sr['previous_annotation_status'],'ANNOTATED_SUPPORTS')
            self.assertEqual(row['annotation_status'],'NOT_ANNOTATED')
            self.assertEqual(sr['evidence_invalidated'][0]['reason'],'RETRACTION_STATUS_CHANGED')
            self.assertEqual(report['changed_pmids'],['1234'])

    def test_no_text_without_publication_types_keeps_flags(self):
        with tempfile.TemporaryDirectory() as td:
            report,row,_=self.run_refresh(td,xml(article(abstract='',types=None)),old_types=('Retracted Publication',))
            self.assertTrue(row['retraction_flag'])
            self.assertEqual(row['annotation_status'],'ANNOTATED_SUPPORTS')
            self.assertNotIn('evidence_invalidated',row['source_refresh'])
            self.assertEqual(report['changed_pmids'],[])

if __name__=='__main__':unittest.main()
