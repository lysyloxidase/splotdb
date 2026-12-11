import sys, json, tempfile, unittest
from pathlib import Path
from urllib.parse import parse_qs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import splotdb_pubmed_heldout_v01 as h

DEV=[('1','A'),('2','A'),('31','B'),('32','B'),('90','C')]
def article(pmid,abstract=True,extra=''):
    ab=f'<Abstract><AbstractText Label="RESULTS">p = 0.0{int(pmid)%9+1} in {pmid} patients{extra}.</AbstractText></Abstract>' if abstract else ''
    cc='<CommentsCorrectionsList><CommentsCorrections RefType="ErratumFor"><PMID>31</PMID></CommentsCorrections></CommentsCorrectionsList>' if pmid=='50' else ''
    return f'<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article><ArticleTitle>Study {pmid}</ArticleTitle>{ab}</Article>{cc}</MedlineCitation></PubmedArticle>'

class FakeNCBI:
    """A: relevance 1..40; B: 30..70 (overlaps A); C: 80..120. PMIDs %7==0 lack an abstract, 45 is never returned,
    50 is an erratum for dev paper 31, 60 shares registry NCT01234567 with dev paper 90."""
    def __init__(self,esearch_extra=None,empty_efetch=False):self.calls=[];self.extra=esearch_extra or {};self.empty=empty_efetch
    def __call__(self,request,timeout=30):
        url=request.full_url;params=parse_qs(url.split('?',1)[1]) if '?' in url else parse_qs(request.data.decode());self.calls.append(params);f=self
        class R:
            def __enter__(s):return s
            def __exit__(s,*a):pass
            def read(s,n):
                if 'esearch' in url:
                    ids=[str(i) for i in {'A':range(1,41),'B':range(30,71),'C':range(80,121)}[params['term'][0]]]
                    return json.dumps({'esearchresult':{'count':str(len(ids)),'idlist':ids[:int(params['retmax'][0])],**f.extra}}).encode()
                if f.empty:return b'<PubmedArticleSet></PubmedArticleSet>'
                return ('<PubmedArticleSet>'+''.join(article(x,int(x)%7!=0,' (NCT01234567)' if x=='60' else '') for x in params['id'][0].split(',') if x!='45')+'</PubmedArticleSet>').encode()
        return R()

class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.dir=Path(self.d.name)
        rows=[{'pmid':p,'title':f'Study {p}','abstract':'trial NCT01234567' if p=='90' else 'x','search_query':q,'doi':''} for p,q in DEV]
        self.dev=self.dir/'dev.jsonl';self.dev.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    def tearDown(self):self.d.cleanup()
    def client(self,**kw):
        self.fake=FakeNCBI(**kw);return h.AnonymousNCBIClient(opener=self.fake,sleep=lambda s:None)
    def run_(self,out='held',**kw):return h.run(self.dev,self.dir/out,self.client(**{k:kw.pop(k) for k in ('esearch_extra','empty_efetch') if k in kw}),now='T',**kw)
    def rows(self,out='held'):return [json.loads(x) for x in (self.dir/out/'papers.jsonl').read_text().splitlines()]

    def test_next_ranks_first_query_wins_and_no_email(self):
        m=self.run_(pool=100,query_scale={})
        rows=self.rows();a=[r['pmid'] for r in rows if r['search_query']=='A'];b=[r['pmid'] for r in rows if r['search_query']=='B']
        self.assertEqual(a,['3','4'])            # next relevance ranks after dev papers 1, 2
        self.assertEqual(b,['30','33'])          # 30 and 33 also match A but were not selected there: still eligible for B
        self.assertTrue(all('email' not in c for c in self.fake.calls));self.assertTrue(all(c['tool']==['SplotDBResearchPilot'] for c in self.fake.calls))
        self.assertEqual(m['contact'],'anonymous (tool name only)')
        self.assertFalse({r['pmid'] for r in rows}&{p for p,_ in DEV})
    def test_statuses_and_leakage(self):
        # B needs 24 papers: walks 30..61 past dev (31, 32), no-abstract (35, 42, 49, 56), not-returned (45) and an erratum of dev 31 (50).
        self.run_(pool=100,scale=1.2,query_scale={1:10})
        pool={(r['query_index'],r['pmid']):r['status'] for r in map(json.loads,(self.dir/'held'/'pool.jsonl').read_text().splitlines())}
        self.assertEqual([pool[(1,p)] for p in ('31','35','45','50','60','70')],['DEV','NO_ABSTRACT','NOT_RETURNED','COMMENT_OR_CORRECTION_OF_DEV','SELECTED','NOT_REACHED'])
        b=[r for r in self.rows() if r['search_query']=='B'];self.assertEqual(len(b),24)
        p60=next(r for r in b if r['pmid']=='60');self.assertIn('SHARED_REGISTRY_ID:NCT01234567',p60['heldout']['leakage_flags'])
        self.assertEqual([r['heldout']['relevance_rank'] for r in b],sorted(r['heldout']['relevance_rank'] for r in b))
    def test_registry_and_title_flags(self):
        idx={'registry':{'NCT01234567'},'doi':{'10.1/x'},'titles':[h.norm_title('Edaravone in ALS: a post hoc analysis')]}
        flags,_=h.leakage({'title':'Edaravone in ALS - a post-hoc analysis','abstract':'NCT01234567','doi':'10.1/X'},{},idx)
        self.assertTrue(any(f.startswith('SHARED_REGISTRY_ID') for f in flags) and 'DOI_IN_DEV' in flags and any(f.startswith('NEAR_DUPLICATE_TITLE') for f in flags))
        self.assertEqual(h.registry_ids('MCI-186-19 and MCI186 19'),{'MCI18619'})
    def test_shortfall_refused_and_nothing_written(self):
        with self.assertRaises(RuntimeError):self.run_(pool=3,query_scale={})
        self.assertFalse((self.dir/'held').exists());self.assertEqual([p.name for p in self.dir.iterdir() if p.name.startswith('.')],[])
        m=self.run_(out='s',pool=3,query_scale={},allow_shortfall=True);self.assertGreater(sum(q['shortfall'] for q in m['queries']),0)
    def test_ncbi_errors_abort(self):
        for extra in ({'ERROR':'bad'},{'warninglist':{'phrasesignored':['and']}},{'errorlist':{'phrasesnotfound':['xyz']}}):
            with self.subTest(extra),self.assertRaises(RuntimeError):self.run_(out='e',pool=100,esearch_extra=extra)
        with self.assertRaises(RuntimeError):self.run_(out='e',pool=100,empty_efetch=True)
        self.assertFalse((self.dir/'e').exists())
    def test_manifest_and_validation(self):
        m=self.run_(pool=100)
        self.assertEqual(m['papers_sha256'],h.sha((self.dir/'held'/'papers.jsonl').read_bytes()));self.assertEqual(m['development_corpus_sha256'],h.sha(self.dev.read_bytes()))
        self.assertEqual(m['queries'][2]['target'],3);self.assertEqual(m['queries'][0]['development_ranks_now']['found_in_pool'],2)
        with self.assertRaises(FileExistsError):self.run_(pool=100)
        for bad in ({'pool':0},{'pool':10001},{'scale':0},{'scale':float('nan')}):
            with self.subTest(bad),self.assertRaises(ValueError):self.run_(out='v',**bad)
if __name__=='__main__':unittest.main()
