#!/usr/bin/env python3
"""PubMed pilot: read E-utilities -> local JSONL -> independent SplotDB collection.

No PubMed labels, no truth assertion. Only fetch contacts NCBI; indexing offline.
"""
from __future__ import annotations
import argparse
from contextlib import closing
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
NCBI = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'
DEFAULT_JSONL = Path('data/pubmed_pilot/papers.jsonl')
DEFAULT_DB = Path('runs/pubmed_pilot/splot.db')
COLLECTION = 'pubmed'
TOOL_NAME = 'SplotDBResearchPilot'
METADATA_FIELDS = ('pmid', 'title', 'abstract', 'abstract_sections', 'doi',
    'journal', 'publication_year', 'publication_types', 'retraction_flag',
    'source', 'source_url', 'search_query', 'retrieved_at_utc', 'annotation_status', 'source_refresh')


def flatten(node):
    if node is None: return ''
    return ' '.join(''.join(node.itertext()).split())


def split_sentences(abstract):
    """Approximate sentence split for display (not gold rationale offsets)."""
    text = ' '.join(str(abstract).split())
    if not text: return []
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\[])', text) if x.strip()]


def parse_pubmed_xml(raw: bytes, search_query: str, retrieved_at_utc: str):
    """Parse original PubMed XML. Skip records lacking abstract/PMID."""
    root = ET.fromstring(raw)
    result = []
    seen = set()
    for article in root.findall('.//PubmedArticle'):
        medline = article.find('./MedlineCitation')
        if medline is None: continue
        pmid = flatten(medline.find('./PMID'))
        if not pmid.isdigit() or pmid in seen: continue
        data = medline.find('./Article')
        if data is None: continue
        title = flatten(data.find('./ArticleTitle'))
        nodes = data.findall('./Abstract/AbstractText')
        sections = []
        for node in nodes:
            val = flatten(node)
            if not val: continue
            label = ' '.join((node.get('Label') or node.get('NlmCategory') or '').split())
            sections.append({'label': label if label.upper() != 'UNASSIGNED' else '', 'text': val})
        abstract = ' '.join((f"{s['label']}: {s['text']}" if s['label'] else s['text']) for s in sections).strip()
        if not title or not abstract: continue
        date = data.find('./Journal/JournalIssue/PubDate')
        year = flatten(date.find('./Year')) if date is not None else ''
        if not year and date is not None:
            match = re.search(r'(18|19|20)\d{2}', flatten(date.find('./MedlineDate')))
            if match: year = match.group(0)
        if not re.fullmatch(r'\d{4}', year): year = ''
        doi = ''
        for node in article.findall('./PubmedData/ArticleIdList/ArticleId'):
            if node.attrib.get('IdType', '').lower() == 'doi':
                doi = flatten(node); break
        publication_types = [flatten(node) for node in data.findall('./PublicationTypeList/PublicationType') if flatten(node)]
        # Retractions need source inspection, never interpreted as valid standalone evidence.
        retraction_notice = any('retract' in typ.lower() for typ in publication_types)
        result.append({
            'pmid':pmid,'title':title,'abstract':abstract,'abstract_sections':sections,
            'doi':doi,'journal':flatten(data.find('./Journal/Title')),
            'publication_year':int(year) if year else None,
            'publication_types':publication_types,'retraction_flag':retraction_notice,
            'source':'PubMed','source_url':f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/',
            'search_query':search_query,'retrieved_at_utc':retrieved_at_utc,
            'annotation_status':'NOT_ANNOTATED',
        })
        seen.add(pmid)
    return result


class NCBIClient:
    """Fixed-host requests; conservative rate limit even when API key exists."""
    def __init__(self, email, api_key=None, delay=0.5, opener=urlopen, sleep=time.sleep, clock=time.monotonic):
        if not email or '@' not in email or len(email) > 254:
            raise ValueError('Podaj rzeczywisty adres kontaktowy przez --email lub NCBI_EMAIL')
        if delay < 0.4: raise ValueError('Delay must be >=0.4 s without API key')
        self.params = {'tool': TOOL_NAME, 'email': email}
        if api_key: self.params['api_key'] = api_key
        self.delay, self.opener, self.sleep, self.clock = delay, opener, sleep, clock
        self.last_call = None

    def request(self, endpoint: str, params: dict, method: str='GET') -> bytes:
        if endpoint not in ('esearch.fcgi','efetch.fcgi'): raise ValueError('Unknown endpoint')
        merged = {**params, **self.params}
        data = urlencode(merged).encode('utf-8')
        url = NCBI + endpoint
        for attempt in range(4):
            if self.last_call is not None:
                remaining = self.delay - (self.clock() - self.last_call)
                if remaining > 0: self.sleep(remaining)
            self.last_call = self.clock()
            request = Request(url + ('?' + data.decode('utf-8') if method=='GET' else ''),
                              data=(data if method=='POST' else None),
                              headers={'User-Agent':f'{TOOL_NAME}/0.1 (research)'} )
            try:
                with self.opener(request, timeout=30) as resp:
                    payload = resp.read(14_000_001)
                    if len(payload)>14_000_000: raise ValueError('NCBI response unexpectedly large')
                    return payload
            except HTTPError as ex:
                if ex.code not in (429,500,502,503,504) or attempt==3: raise
            except URLError:
                if attempt==3: raise
            self.sleep(min(12, 2 ** attempt * 2))
        raise RuntimeError('NCBI request failed')


def search_ids(client, query, n):
    data = json.loads(client.request('esearch.fcgi', {'db':'pubmed', 'term':query,
        'retmax':str(n),'retmode':'json','sort':'relevance'}).decode('utf-8'))
    ids = data['esearchresult']['idlist']
    if not isinstance(ids,list) or any(not str(x).isdigit() for x in ids):
        raise ValueError('Unexpected PubMed ESearch response')
    return list(dict.fromkeys(str(x) for x in ids))


def fetch_papers(client, query, n):
    pmids = search_ids(client, query, n)
    stamp = datetime.now(timezone.utc).isoformat()
    fetched = []
    for start in range(0,len(pmids),60):
        batch = pmids[start:start+60]
        xml = client.request('efetch.fcgi',{'db':'pubmed','id':','.join(batch),'retmode':'xml'},method='POST')
        fetched.extend(parse_pubmed_xml(xml,query,stamp))
    # Preserve ID ordering from ESearch (relevance) rather than EFetch order.
    by_id = {x['pmid']:x for x in fetched}
    return [by_id[p] for p in pmids if p in by_id], len(pmids)


def read_jsonl(path):
    if not Path(path).exists(): return []
    rows=[]
    for i,line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(),1):
        if not line.strip(): continue
        row=json.loads(line)
        if not isinstance(row,dict) or not str(row.get('pmid','')).isdigit():
            raise ValueError(f'Invalid JSONL PMID in {path}, line {i}')
        row['pmid'] = str(row['pmid'])
        rows.append(row)
    return rows


def merge_to_jsonl(path, incoming):
    from splotdb.storage import atomic_write_jsonl
    path=Path(path)
    existing=read_jsonl(path)
    seen = {x['pmid'] for x in existing}
    if len(seen) != len(existing):
        raise ValueError('Duplicate PMIDs in existing JSONL')
    additional=[]
    for x in incoming:
        if not isinstance(x, dict) or not str(x.get('pmid', '')).isdigit():
            raise ValueError('Invalid incoming PMID')
        x = dict(x, pmid=str(x['pmid']))
        if x['pmid'] not in seen:
            seen.add(x['pmid'])
            additional.append(x)
    if not additional: return len(existing), 0
    atomic_write_jsonl(path, existing + additional)
    return len(existing)+len(additional),len(additional)


def refresh_input(source, output):
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.resolve() == output.resolve():
        raise ValueError('Refresh requires a new output file; preserve the source corpus')
    if output.exists():
        raise FileExistsError(output)
    rows = read_jsonl(source)
    if not rows or len({r['pmid'] for r in rows}) != len(rows):
        raise ValueError('Refresh requires nonempty input with unique PMIDs')
    return rows


def refresh_papers(client, source, output):
    """Refetch saved PMIDs without a new search; publish a separate corpus.

    Records omitted by EFetch or lacking an abstract stay present and are
    explicitly marked as not refreshed. Failures never replace the source.
    """
    from splotdb.storage import atomic_write_jsonl, file_sha256
    source, output = Path(source), Path(output)
    before = file_sha256(source)
    existing = refresh_input(source, output)
    stamp = datetime.now(timezone.utc).isoformat()
    fetched = {}
    for start in range(0, len(existing), 60):
        requested = [row['pmid'] for row in existing[start:start + 60]]
        raw = client.request('efetch.fcgi', {'db': 'pubmed', 'id': ','.join(requested),
                             'retmode': 'xml'}, method='POST')
        for row in parse_pubmed_xml(raw, '', stamp):
            pmid = row['pmid']
            if pmid not in requested or pmid in fetched:
                raise ValueError('Unexpected or duplicate PMID in refresh response: ' + pmid)
            fetched[pmid] = row
    result, missing, changed_ids = [], [], []
    source_fields = set(METADATA_FIELDS) - {
        'search_query', 'retrieved_at_utc', 'annotation_status', 'source_refresh'}
    for old in existing:
        pmid = old['pmid']
        fresh = fetched.get(pmid)
        if fresh is None:
            missing.append(pmid)
            result.append({**old, 'source_refresh': {**(old.get('source_refresh') or {}),
                'status': 'NOT_RETURNED_RETAINED', 'attempted_at_utc': stamp}})
            continue
        changed = sorted(key for key in source_fields if old.get(key) != fresh.get(key))
        if changed:
            changed_ids.append(pmid)
        text_changed = bool({'title', 'abstract', 'abstract_sections'} & set(changed))
        prior_refresh = old.get('source_refresh') or {}
        needs_review = text_changed or prior_refresh.get('annotations_require_review', False)
        record = {**old, **fresh, 'search_query': old.get('search_query', ''),
                  'annotation_status': old.get('annotation_status', 'NOT_ANNOTATED'),
                  'source_refresh': {'status': 'REFRESHED', 'checked_at_utc': stamp,
                      'previous_retrieved_at_utc': old.get('retrieved_at_utc'),
                      'changed_fields': changed, 'annotations_require_review': needs_review}}
        if 'previous_annotation_status' in prior_refresh:
            record['source_refresh']['previous_annotation_status'] = prior_refresh['previous_annotation_status']
        if text_changed:
            record['source_refresh'].setdefault('previous_annotation_status', record['annotation_status'])
            record['annotation_status'] = 'NOT_ANNOTATED'
        result.append(record)
    if file_sha256(source) != before:
        raise RuntimeError('Source corpus changed during refresh; no output published')
    atomic_write_jsonl(output, result, overwrite=False)
    return {'records': len(result), 'refreshed': len(fetched), 'changed_pmids': changed_ids,
            'not_refreshed_pmids': missing, 'source_sha256': before,
            'output_sha256': file_sha256(output), 'output': str(output),
            'checked_at_utc': stamp}


def index_papers(path, db_path, batch_size=32, embedder=None):
    """Separate DB. Existing unchanged rows aren't re-embedded; rebuilt HNSW after new writes."""
    from splotdb import SplotDB
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 256:
        raise ValueError('batch_size must be an integer from 1 to 256')
    path,db_path=Path(path),Path(db_path)
    if 'scifact' in {p.lower() for p in db_path.parts}:
        raise ValueError('Refusing to modify a path containing scifact')
    if not path.is_file(): raise FileNotFoundError(path)
    # Refuse to index into an existing DB with another collection (including SciFact).
    if db_path.exists():
        uri=db_path.resolve().as_uri()+'?mode=ro'
        with closing(sqlite3.connect(uri,uri=True)) as preflight:
            try:
                names={r[0] for r in preflight.execute('SELECT name FROM collections')}
            except sqlite3.OperationalError as exc:
                raise ValueError('Existing target DB does not have a valid SplotDB schema') from exc
        if names - {COLLECTION}:
            raise ValueError(f'Refusing to write into a database with other collections: {sorted(names)}')
    rows=read_jsonl(path)
    if not rows: raise ValueError('Empty input JSONL')
    if len({r['pmid'] for r in rows})!=len(rows): raise ValueError('Duplicate PMIDs in JSONL')
    if embedder is None:
        from sentence_transformers import SentenceTransformer
        embedder=SentenceTransformer(EMBED_MODEL)
    dims=int(embedder.get_sentence_embedding_dimension())
    with SplotDB(db_path) as db:
        db.create_collection(COLLECTION,dims)
        key='pubmed_embedding_model'
        current=db._conn.execute('SELECT value FROM schema_state WHERE key=?',(key,)).fetchone()
        if current and current[0]!=EMBED_MODEL:
            raise ValueError(f'Embedding model mismatch; stored: {current[0]}')
        if current is None:
            with db._conn:
                db._conn.execute('INSERT INTO schema_state(key,value) VALUES (?,?)',(key,EMBED_MODEL))
        to_write=[]
        metadata_updated = skipped_unchanged = skipped_invalid = 0
        for row in rows:
            doc_id='PMID:'+str(row['pmid'])
            title=row.get('title','').strip();abstract=row.get('abstract','').strip()
            if not (title and abstract):
                skipped_invalid += 1
                continue
            text=f'{title}\n\n{abstract}'
            meta = {k: row.get(k) for k in METADATA_FIELDS}
            sha=hashlib.sha256(text.encode('utf-8')).hexdigest()
            existing=db._conn.execute('SELECT content_sha256, metadata FROM documents WHERE collection=? AND id=?',
                    (COLLECTION,doc_id)).fetchone()
            if existing and existing['content_sha256']==sha:
                if json.loads(existing['metadata']) != meta:
                    # Preserve the vector when only source metadata changed.
                    db.update_metadata(COLLECTION, doc_id, meta)
                    metadata_updated += 1
                else:
                    skipped_unchanged += 1
                continue
            to_write.append((doc_id,text,meta))
        for start in range(0,len(to_write),batch_size):
            batch=to_write[start:start+batch_size]
            embeddings=embedder.encode([t for _,t,_ in batch], normalize_embeddings=True,
                                       show_progress_bar=False)
            if len(embeddings) != len(batch):
                raise ValueError('Embedding model returned a different number of vectors than input texts')
            for (doc_id,text,meta),vec in zip(batch,embeddings):
                db.upsert(COLLECTION,doc_id,text,vec.tolist() if hasattr(vec,'tolist') else list(vec),meta)
            print(f'  Embedded {min(start+batch_size,len(to_write))}/{len(to_write)}',flush=True)
        state=db.hnsw_status(COLLECTION)
        if not state['fresh']:
            print('Building HNSW index...',flush=True)
            db.build_hnsw(COLLECTION)
        stats=db.stats(COLLECTION)
    return {'input_records':len(rows),'upserted':len(to_write)+metadata_updated,
            'embedded':len(to_write),'metadata_updated':metadata_updated,
            'skipped_unchanged':skipped_unchanged,'skipped_invalid':skipped_invalid,
            'indexed_documents':stats['documents'],'database':str(db_path),'embedding_model':EMBED_MODEL}


def inspect_db(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    uri=path.resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        row=db.execute('SELECT COUNT(*) FROM documents WHERE collection=?',(COLLECTION,)).fetchone()
        rev=db.execute('SELECT revision FROM collections WHERE name=?',(COLLECTION,)).fetchone()
        graph=db.execute('SELECT revision FROM hnsw_indexes WHERE collection=?',(COLLECTION,)).fetchone()
        marker=db.execute('SELECT value FROM schema_state WHERE key=?',('pubmed_embedding_model',)).fetchone()
    return {'documents':row[0] if row else 0,'hnsw_fresh':bool(rev and graph and rev[0]==graph[0]),
            'embedding_model':marker[0] if marker else None,'db':str(path)}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='action',required=True)
    f=subs.add_parser('fetch',help='Retrieve PubMed abstracts using official NCBI API')
    f.add_argument('--query',required=True,help='PubMed search query')
    f.add_argument('--max-results',type=int,default=100)
    f.add_argument('--email',default=os.environ.get('NCBI_EMAIL'))
    f.add_argument('--output',type=Path,default=DEFAULT_JSONL)
    f.add_argument('--prepare-only',action='store_true')
    r=subs.add_parser('refresh',help='Refetch saved PMIDs into a new corpus; keep the original')
    r.add_argument('--input',type=Path,default=DEFAULT_JSONL)
    r.add_argument('--output',type=Path,required=True)
    r.add_argument('--email',default=os.environ.get('NCBI_EMAIL'))
    r.add_argument('--prepare-only',action='store_true')
    i=subs.add_parser('index',help='Create/update independent SplotDB index from saved JSONL')
    i.add_argument('--input',type=Path,default=DEFAULT_JSONL)
    i.add_argument('--db',type=Path,default=DEFAULT_DB)
    i.add_argument('--batch-size',type=int,default=32)
    i.add_argument('--prepare-only',action='store_true')
    q=subs.add_parser('inspect',help='Read-only inspection of independent PubMed index')
    q.add_argument('--db',type=Path,default=DEFAULT_DB)
    a=p.parse_args(argv)
    if a.action=='fetch':
        if not 1<=a.max_results<=500 or not 3<=len(a.query.strip())<=600:p.error('max-results=1..500, query length 3..600')
        if not a.email:p.error('Use --email YOUR_EMAIL or NCBI_EMAIL environment variable')
        client=NCBIClient(a.email,api_key=os.environ.get('NCBI_API_KEY'))
        if a.prepare_only:
            print(f'OK: PubMed query prepared; max-results={a.max_results}; output={a.output}; no requests made')
            return
        papers,n_ids=fetch_papers(client,a.query.strip(),a.max_results)
        count,added=merge_to_jsonl(a.output,papers)
        print(f'PubMed returned {n_ids} IDs; valid abstracts={len(papers)}; new={added}; total={count}; saved={a.output}')
    elif a.action=='refresh':
        rows = refresh_input(a.input, a.output)
        if a.prepare_only:
            print(f'OK: {len(rows)} saved PMIDs; new corpus={a.output}; no requests or writes')
            return
        if not a.email:p.error('Use --email YOUR_EMAIL or NCBI_EMAIL environment variable')
        client=NCBIClient(a.email,api_key=os.environ.get('NCBI_API_KEY'))
        print(json.dumps(refresh_papers(client,a.input,a.output),indent=2,ensure_ascii=False))
    elif a.action=='index':
        if a.batch_size<1 or a.batch_size>256:p.error('batch-size must be 1..256')
        if a.prepare_only:
            rows=read_jsonl(a.input)
            print(f'OK: {len(rows)} records in {a.input}; target independent DB={a.db}; no embeddings or DB writes')
            return
        print(json.dumps(index_papers(a.input,a.db,batch_size=a.batch_size),indent=2,ensure_ascii=False))
    else:
        print(json.dumps(inspect_db(a.db),indent=2,ensure_ascii=False))


if __name__=='__main__': main()
