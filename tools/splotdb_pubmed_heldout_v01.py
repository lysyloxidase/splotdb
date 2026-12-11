#!/usr/bin/env python3
"""Fetch a held-out PubMed set disjoint from the development corpus by repeating its retrieval process.

Estimand: for each development query, in the development order, the Best Match (relevance) ranks that follow
the development papers, as of the retrieval date. PMIDs already in the development corpus or selected for an
earlier query are skipped (the same first-query-wins rule merge_to_jsonl applied), records without an abstract
are skipped, and comments/errata on development papers are excluded. Every record is annotated with leakage
flags (shared trial registry ID, DOI, near-identical title) instead of being dropped, so results can be reported
with and without them. Only NCBI E-utilities are contacted, anonymously (tool name only, no e-mail).
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shutil, tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
from splotdb_pubmed_ingest_v01 import NCBIClient, TOOL_NAME, flatten, parse_pubmed_xml

VERSION='v0.1'
TOOLS=Path(__file__).resolve().parent
FETCH_BATCH=60
MAX_POOL=9999   # ESearch returns at most 10,000 ids per request
# Clinical-trial query oversampled: rare statistics (effects, intervals) come almost entirely from it.
DEFAULT_QUERY_SCALE={2:3.0}
REGISTRY=re.compile(r'\b(?:NCT\d{8}|ISRCTN\d{8}|ACTRN\d{14}|ChiCTR[-\w]{6,20}|UMIN\d{9}|JPRN-\w+|EudraCT\s*(?:No\.?\s*)?\d{4}-\d{6}-\d{2}|\d{4}-\d{6}-\d{2}|MCI[ -]?186[ -]?(?:ALS[ -]?)?\d+)\b',re.I)

def sha(b):return hashlib.sha256(b).hexdigest()

class AnonymousNCBIClient(NCBIClient):
    """Same fixed host, retries and >=0.5 s spacing as NCBIClient, but sends only the tool name (no e-mail)."""
    def __init__(self,api_key=None,delay=0.5,**kw):
        super().__init__('anonymous@invalid',api_key=api_key,delay=delay,**kw)
        self.params={'tool':TOOL_NAME,**({'api_key':api_key} if api_key else {})}

def load_dev(path):
    """Read the development corpus once; hash and parse the same bytes."""
    raw=Path(path).read_bytes();rows=[json.loads(x) for x in raw.decode('utf-8').splitlines() if x.strip()]
    if not rows:raise ValueError('Empty development corpus')
    for i,r in enumerate(rows,1):
        if not str(r.get('pmid','')).isdigit() or not r.get('search_query'):raise ValueError(f'Development corpus line {i}: needs pmid and search_query')
    return rows,sha(raw)

def dev_queries(dev):
    counts=Counter(p['search_query'] for p in dev)
    return [(q,counts[q]) for q in dict.fromkeys(p['search_query'] for p in dev)]

def norm_title(t):return set(re.findall(r'[a-z0-9]+',(t or '').lower()))
def registry_ids(text):return {re.sub(r'[\s-]','',m.group()).upper() for m in REGISTRY.finditer(text or '')}

def search_pool(client,query,pool):
    data=json.loads(client.request('esearch.fcgi',{'db':'pubmed','term':query,'retmax':str(pool),'retmode':'json','sort':'relevance'}).decode('utf-8'))
    if 'ERROR' in data or 'esearchresult' not in data:raise RuntimeError(f'ESearch error for {query!r}: {data.get("ERROR")}')
    res=data['esearchresult']
    if res.get('ERROR') or res.get('errorlist',{}).get('phrasesnotfound') or res.get('errorlist',{}).get('fieldsnotfound'):raise RuntimeError(f'ESearch error for {query!r}: {res.get("errorlist") or res.get("ERROR")}')
    warn=res.get('warninglist',{})
    if warn.get('phrasesignored') or warn.get('quotedphrasesnotfound'):raise RuntimeError(f'ESearch ignored part of {query!r}: {warn}')
    ids=res.get('idlist')
    if not isinstance(ids,list) or any(not str(x).isdigit() for x in ids):raise RuntimeError('Unexpected PubMed ESearch response')
    return list(dict.fromkeys(str(x) for x in ids)),int(res['count']),res.get('querytranslation','')

def article_extras(raw):
    """Per-PMID XML facts the ingest parser drops: returned at all, databank accession numbers, comment/correction links."""
    root=ET.fromstring(raw)
    if root.find('.//ERROR') is not None:raise RuntimeError('EFetch returned an ERROR element')
    out={}
    for art in root.findall('.//PubmedArticle'):
        pmid=flatten(art.find('./MedlineCitation/PMID'))
        acc={flatten(x) for x in art.findall('.//DataBankList/DataBank/AccessionNumberList/AccessionNumber')}
        refs=[(x.get('RefType',''),flatten(x.find('./PMID'))) for x in art.findall('.//CommentsCorrectionsList/CommentsCorrections')]
        out[pmid]={'accessions':acc,'comment_refs':refs}
    return out

COMMENT_TYPES={'CommentOn','ErratumFor','RepublishedFrom','RetractionOf','ExpressionOfConcernFor','UpdateOf','PartialRetractionOf'}

def leakage(paper,extras,dev_index):
    ids=registry_ids(' '.join([paper['title'],paper['abstract']]+sorted(extras.get('accessions',()))))
    flags=[]
    shared=sorted(ids&dev_index['registry'])
    if shared:flags.append('SHARED_REGISTRY_ID:'+','.join(shared))
    if paper.get('doi') and paper['doi'].lower() in dev_index['doi']:flags.append('DOI_IN_DEV')
    t=norm_title(paper['title'])
    best=max((len(t&d)/len(t|d) for d in dev_index['titles'] if t|d),default=0.0)
    if best>=0.7:flags.append(f'NEAR_DUPLICATE_TITLE:{best:.2f}')
    return flags,ids

def run(dev_path,out_dir,client,pool=1000,scale=1.0,query_scale=None,now=None,allow_shortfall=False):
    if out_dir.exists():raise FileExistsError(out_dir)
    if not (1<=pool<=MAX_POOL):raise ValueError(f'pool must be 1..{MAX_POOL}')
    query_scale=DEFAULT_QUERY_SCALE if query_scale is None else query_scale
    if not (math.isfinite(scale) and 0<scale<=10) or any(not (math.isfinite(v) and 0<v<=10) for v in query_scale.values()):raise ValueError('scale factors must be in (0, 10]')
    dev,dev_sha=load_dev(dev_path)
    dev_ids={str(p['pmid']) for p in dev}
    dev_index={'registry':set().union(*(registry_ids(p['title']+' '+p['abstract']) for p in dev)),'doi':{p['doi'].lower() for p in dev if p.get('doi')},
               'titles':[norm_title(p['title']) for p in dev]}
    stamp=now or datetime.now(timezone.utc).isoformat()
    selected=set();papers=[];pool_rows=[];report=[]
    for qi,(query,n_dev) in enumerate(dev_queries(dev)):
        target=max(1,round(n_dev*scale*query_scale.get(qi,1.0)))
        ids,count,translation=search_pool(client,query,pool)
        rank={p:i+1 for i,p in enumerate(ids)}
        dev_here=[p for p in dev if p['search_query']==query]
        dev_ranks=sorted(rank.get(str(p['pmid']),0) for p in dev_here)
        got=[];status={};cursor=0;ids_l=ids
        # Walk the relevance list after removing development papers and earlier selections (first query wins).
        while len(got)<target and cursor<len(ids_l):
            batch=[]
            while cursor<len(ids_l) and len(batch)<FETCH_BATCH:
                p=ids_l[cursor];cursor+=1
                if p in dev_ids:status[p]='DEV';continue
                if p in selected:status[p]='EARLIER_QUERY';continue
                batch.append(p)
            if not batch:break
            raw=None
            for attempt in range(2):
                raw=client.request('efetch.fcgi',{'db':'pubmed','id':','.join(batch),'retmode':'xml'},method='POST')
                extras=article_extras(raw)
                if extras:break
            if not extras:raise RuntimeError('EFetch returned no records for a non-empty batch; refusing to skip ahead')
            parsed={x['pmid']:x for x in parse_pubmed_xml(raw,query,stamp)}
            for p in batch:
                if len(got)>=target:status[p]='NOT_REACHED';continue
                if p not in extras:status[p]='NOT_RETURNED';continue
                if p not in parsed:status[p]='NO_ABSTRACT';continue
                refs=[(t,r) for t,r in extras[p]['comment_refs'] if t in COMMENT_TYPES and r in dev_ids]
                if refs:status[p]='COMMENT_OR_CORRECTION_OF_DEV';continue
                flags,reg=leakage(parsed[p],extras[p],dev_index)
                paper=dict(parsed[p]);paper['heldout']={'query_index':qi,'relevance_rank':rank[p],'leakage_flags':flags,'registry_ids':sorted(reg)}
                got.append(paper);selected.add(p);status[p]='SELECTED'
        for p in ids_l[cursor:]:status.setdefault(p,'NOT_REACHED')
        pool_rows+=[{'query_index':qi,'pmid':p,'relevance_rank':rank[p],'status':status.get(p,'NOT_REACHED')} for p in ids]
        st=Counter(status.values())
        report.append({'query':query,'query_translation':translation,'development_count':n_dev,'target':target,'selected':len(got),'shortfall':target-len(got),
                       'esearch_count':count,'pool_retrieved':len(ids),'pool_truncated':count>len(ids),
                       'selected_rank_range':[min((g['heldout']['relevance_rank'] for g in got),default=None),max((g['heldout']['relevance_rank'] for g in got),default=None)],
                       'development_ranks_now':{'found_in_pool':sum(1 for r in dev_ranks if r),'max_rank':max(dev_ranks) if dev_ranks else None,
                                                'missing_from_pool':sum(1 for r in dev_ranks if not r)},
                       'status_counts':dict(st),'leakage_flagged':sum(1 for g in got if g['heldout']['leakage_flags'])})
        papers+=got
    shortfall=sum(r['shortfall'] for r in report)
    if shortfall and not allow_shortfall:raise RuntimeError(f'Held-out shortfall of {shortfall} papers (increase --pool or pass --allow-shortfall); nothing written')
    if sha(Path(dev_path).read_bytes())!=dev_sha:raise RuntimeError('Development corpus changed during the run')
    if dev_ids&{p['pmid'] for p in papers} or len({p['pmid'] for p in papers})!=len(papers):raise AssertionError('Held-out set overlaps development corpus or repeats a PMID')
    papers_text=''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in papers)
    manifest={'version':VERSION,'tool_sha256':sha(Path(__file__).read_bytes()),'ingest_module_sha256':sha((TOOLS/'splotdb_pubmed_ingest_v01.py').read_bytes()),
              'retrieved_at_utc':stamp,'contact':'anonymous (tool name only)','estimand':'Best Match ranks following the development papers per query, as of retrieved_at_utc',
              'development_corpus':str(dev_path),'development_corpus_sha256':dev_sha,'development_pmids_excluded':len(dev_ids),
              'pool_retmax':pool,'scale':scale,'query_scale':{str(k):v for k,v in query_scale.items()},'queries':report,'papers':len(papers),
              'papers_sha256':sha(papers_text.encode('utf-8')),'leakage_flagged_papers':sum(1 for p in papers if p['heldout']['leakage_flags']),
              'notes':['Leakage flags annotate, never exclude (except comments/errata on development papers); report results with and without flagged papers.',
                       'The clinical-trial query is oversampled by query_scale; per-query weights are development_count/selected if a dev-mix estimate is needed.',
                       'development_ranks_now shows Best Match drift since the development retrieval.']}
    # Publish atomically: build the directory next to the target, then rename it into place.
    tmp=Path(tempfile.mkdtemp(dir=out_dir.parent if out_dir.parent.exists() else None,prefix='.'+out_dir.name+'.'))
    try:
        (tmp/'papers.jsonl').write_text(papers_text,encoding='utf-8')
        (tmp/'pool.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in pool_rows),encoding='utf-8')
        manifest['pool_sha256']=sha((tmp/'pool.jsonl').read_bytes())
        (tmp/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        out_dir.parent.mkdir(parents=True,exist_ok=True);os.replace(tmp,out_dir)
    finally:
        if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)
    return manifest

def parse_query_scale(items):
    out={}
    for x in items or []:
        k,_,v=x.partition('=')
        if not k.isdigit() or not v:raise argparse.ArgumentTypeError(f'--query-scale expects INDEX=FACTOR, got {x!r}')
        out[int(k)]=float(v)
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dev-corpus',type=Path,default=Path('data/pubmed_pilot/papers.jsonl'))
    p.add_argument('--output-dir',type=Path,default=Path('data/pubmed_heldout_v01'))
    p.add_argument('--pool',type=int,default=1000,help=f'ESearch retmax per query, 1..{MAX_POOL}')
    p.add_argument('--scale',type=float,default=1.0,help='held-out size relative to the development per-query counts')
    p.add_argument('--query-scale',action='append',help='extra factor for one query, INDEX=FACTOR (default 2=3: clinical-trial query x3)')
    p.add_argument('--allow-shortfall',action='store_true')
    p.add_argument('--prepare-only',action='store_true',help='show the plan without contacting NCBI')
    a=p.parse_args(argv)
    if not a.dev_corpus.is_file():p.error(f'{a.dev_corpus} not found (run from the project root)')
    qs=parse_query_scale(a.query_scale) if a.query_scale else None
    dev,_=load_dev(a.dev_corpus);scales=DEFAULT_QUERY_SCALE if qs is None else qs
    if a.prepare_only:
        print(json.dumps({'queries':[{'index':i,'query':q,'development_count':n,'target':max(1,round(n*a.scale*scales.get(i,1.0)))} for i,(q,n) in enumerate(dev_queries(dev))],
                          'output_dir':str(a.output_dir),'pool':a.pool,'contact':'anonymous (tool name only)'},ensure_ascii=False,indent=2));return
    print(json.dumps(run(a.dev_corpus,a.output_dir,AnonymousNCBIClient(api_key=os.environ.get('NCBI_API_KEY')),a.pool,a.scale,qs,allow_shortfall=a.allow_shortfall),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
