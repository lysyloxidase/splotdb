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


def _parse_article(article, search_query, retrieved_at_utc):
    """-> (pmid, record or None, publication info or None); record None without title/abstract."""
    medline = article.find('./MedlineCitation')
    if medline is None: return '', None, None
    pmid = flatten(medline.find('./PMID'))
    if not pmid.isdigit(): return '', None, None
    data = medline.find('./Article')
    if data is None: return pmid, None, None
    publication_types = [flatten(node) for node in data.findall('./PublicationTypeList/PublicationType') if flatten(node)]
    # Retractions need source inspection, never interpreted as valid standalone evidence.
    retraction_notice = any('retract' in typ.lower() for typ in publication_types)
    info = ({'publication_types': publication_types, 'retraction_flag': retraction_notice}
            if data.find('./PublicationTypeList') is not None else None)
    title = flatten(data.find('./ArticleTitle'))
    nodes = data.findall('./Abstract/AbstractText')
    sections = []
    for node in nodes:
        val = flatten(node)
        if not val: continue
        label = ' '.join((node.get('Label') or node.get('NlmCategory') or '').split())
        sections.append({'label': label if label.upper() != 'UNASSIGNED' else '', 'text': val})
    abstract = ' '.join((f"{s['label']}: {s['text']}" if s['label'] else s['text']) for s in sections).strip()
    if not title or not abstract: return pmid, None, info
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
    return pmid, {
        'pmid':pmid,'title':title,'abstract':abstract,'abstract_sections':sections,
        'doi':doi,'journal':flatten(data.find('./Journal/Title')),
        'publication_year':int(year) if year else None,
        'publication_types':publication_types,'retraction_flag':retraction_notice,
        'source':'PubMed','source_url':f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/',
        'search_query':search_query,'retrieved_at_utc':retrieved_at_utc,
        'annotation_status':'NOT_ANNOTATED',
    }, info


def parse_pubmed_xml_with_diagnostics(raw: bytes, search_query: str, retrieved_at_utc: str):
    """-> (records, diagnostics). Records as parse_pubmed_xml (first usable copy per PMID).

    diagnostics: duplicates [{pmid, copies, conflicting}], returned_without_text
    {pmid: publication info or None}, skipped_bad_pmid (count of unusable PMIDs).
    """
    root = ET.fromstring(raw)
    result, seen, copies, no_text, bad = [], set(), {}, {}, 0
    for article in root.findall('.//PubmedArticle'):
        pmid, record, info = _parse_article(article, search_query, retrieved_at_utc)
        if not pmid:
            bad += 1; continue
        copies.setdefault(pmid, []).append(json.dumps(record or info, sort_keys=True))
        if record is None:
            no_text.setdefault(pmid, info)
        elif pmid not in seen:
            seen.add(pmid); result.append(record)
    duplicates = [{'pmid': p, 'copies': len(c), 'conflicting': len(set(c)) > 1}
                  for p, c in copies.items() if len(c) > 1]
    return result, {'duplicates': duplicates, 'skipped_bad_pmid': bad,
                    'returned_without_text': {p: i for p, i in no_text.items() if p not in seen}}


def parse_pubmed_xml(raw: bytes, search_query: str, retrieved_at_utc: str):
    """Parse original PubMed XML. Skip records lacking abstract/PMID."""
    return parse_pubmed_xml_with_diagnostics(raw, search_query, retrieved_at_utc)[0]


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


EVIDENCE_FIELDS = ('publication_types', 'retraction_flag')


def _require_review(record):
    """Same invalidation as a text change: demote annotation, keep the previous status."""
    record['source_refresh']['annotations_require_review'] = True
    record['source_refresh'].setdefault('previous_annotation_status', record.get('annotation_status', 'NOT_ANNOTATED'))
    record['annotation_status'] = 'NOT_ANNOTATED'


def _log_evidence_change(record, old, changed, stamp):
    """Append retraction/publication-type changes to source_refresh.evidence_invalidated."""
    fields = [k for k in EVIDENCE_FIELDS if k in changed]
    if not fields: return False
    refresh = record['source_refresh']
    refresh['evidence_invalidated'] = list(refresh.get('evidence_invalidated') or []) + [{
        'reason': 'RETRACTION_STATUS_CHANGED' if 'retraction_flag' in fields else 'PUBLICATION_TYPES_CHANGED',
        'detected_at_utc': stamp, 'fields': fields,
        'from': {k: old.get(k) for k in fields}, 'to': {k: record.get(k) for k in fields}}]
    return True


def _differs(key, old, new):
    # NCBI may reorder publication types; only a different set is a change.
    if key == 'publication_types':
        return sorted(old or []) != sorted(new or [])
    return old != new


def refresh_papers(client, source, output):
    """Refetch saved PMIDs without a new search; publish a separate corpus.

    Records omitted by EFetch or lacking an abstract stay present and are
    explicitly marked as not refreshed; retraction/publication types returned
    without an abstract still update the retained record. Retraction or
    publication-type changes require annotation review like text changes.
    A conflicting duplicate PMID aborts. Failures never replace the source.
    """
    from splotdb.storage import atomic_write_jsonl, file_sha256
    source, output = Path(source), Path(output)
    before = file_sha256(source)
    existing = refresh_input(source, output)
    stamp = datetime.now(timezone.utc).isoformat()
    fetched, no_text, duplicates = {}, {}, []
    for start in range(0, len(existing), 60):
        requested = [row['pmid'] for row in existing[start:start + 60]]
        raw = client.request('efetch.fcgi', {'db': 'pubmed', 'id': ','.join(requested),
                             'retmode': 'xml'}, method='POST')
        rows, diag = parse_pubmed_xml_with_diagnostics(raw, '', stamp)
        # Unrequested text-less records carry nothing usable; ignored as before.
        bare = {p: i for p, i in diag['returned_without_text'].items() if p in requested}
        dup = {d['pmid']: d['conflicting'] for d in diag['duplicates'] if d['pmid'] in requested}
        for pmid in [row['pmid'] for row in rows] + list(bare):
            if pmid not in requested or pmid in fetched or pmid in no_text or dup.get(pmid):
                raise ValueError('Unexpected or duplicate PMID in refresh response: ' + pmid)
        duplicates.extend(dup)
        fetched.update((row['pmid'], row) for row in rows)
        no_text.update(bare)
    result, missing, changed_ids = [], [], []
    source_fields = set(METADATA_FIELDS) - {
        'search_query', 'retrieved_at_utc', 'annotation_status', 'source_refresh'}
    for old in existing:
        pmid = old['pmid']
        fresh = fetched.get(pmid)
        if fresh is None:
            missing.append(pmid)
            record = {**old, 'source_refresh': {**(old.get('source_refresh') or {}),
                'status': 'NOT_RETURNED_RETAINED', 'attempted_at_utc': stamp}}
            # Per-attempt facts are reset each refresh, so an earlier 'returned without text' cannot linger.
            record['source_refresh']['returned_without_text'] = pmid in no_text
            record['source_refresh']['changed_fields'] = []
            if pmid in no_text:
                info = no_text[pmid] or {}
                changed = sorted(k for k in info if _differs(k, old.get(k), info[k]))
                if changed:
                    changed_ids.append(pmid)
                    record.update(info)
                    record['source_refresh']['changed_fields'] = changed
                    _log_evidence_change(record, old, changed, stamp)
                    _require_review(record)
            result.append(record)
            continue
        changed = sorted(key for key in source_fields if _differs(key, old.get(key), fresh.get(key)))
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
        for key in ('previous_annotation_status', 'evidence_invalidated'):
            if key in prior_refresh:
                record['source_refresh'][key] = prior_refresh[key]
        if _log_evidence_change(record, old, changed, stamp) or text_changed:
            _require_review(record)
        result.append(record)
    if file_sha256(source) != before:
        raise RuntimeError('Source corpus changed during refresh; no output published')
    atomic_write_jsonl(output, result, overwrite=False)
    return {'records': len(result), 'refreshed': len(fetched), 'changed_pmids': changed_ids,
            'not_refreshed_pmids': missing, 'returned_without_text_pmids': [p for p in missing if p in no_text],
            'duplicate_pmids': duplicates, 'source_sha256': before,
            'output_sha256': file_sha256(output), 'output': str(output),
            'checked_at_utc': stamp}


PROBE_TEXT = 'Edaravone slowed functional decline in amyotrophic lateral sclerosis (hazard ratio 0.72, 95% CI 0.55-0.94).'
PROBE_MIN_COSINE = 0.999


def embedding_probe(embedder):
    """Fingerprint of the vector space: catches retrained or modified weights that keep the same model name."""
    out = embedder.encode([PROBE_TEXT], normalize_embeddings=True, show_progress_bar=False)
    if len(out) != 1:
        raise ValueError('Embedding model returned a different number of vectors than input texts')
    vec = [float(x) for x in out[0]]
    norm = sum(x * x for x in vec) ** 0.5 or 1.0
    return [round(x / norm, 6) for x in vec]


def embedder_identity(embedder, dims=None, model=None):
    """Vector-space identity: model id (+revision when known), dims, normalisation.

    Injected embedders may declare model_id/revision; otherwise the HF name or
    qualified class name identifies them. model overrides (the default loader).
    """
    def attr(obj, *names):
        for name in names:
            try: obj = getattr(obj, name)
            except Exception: return None
        return obj if isinstance(obj, str) and obj.strip() else None
    model = (model or attr(embedder, 'model_id') or attr(embedder, 'model_card_data', 'base_model')
             or attr(embedder, 'tokenizer', 'name_or_path')
             or f'{type(embedder).__module__}.{type(embedder).__qualname__}')
    revision = attr(embedder, 'revision') or attr(embedder, 'model_card_data', 'base_model_revision')
    return {'model': model, 'revision': revision, 'dims': dims, 'normalize': True}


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
    default=embedder is None
    if default:
        from sentence_transformers import SentenceTransformer
        embedder=SentenceTransformer(EMBED_MODEL)
    dims=int(embedder.get_sentence_embedding_dimension())
    ident=embedder_identity(embedder,dims,model=EMBED_MODEL if default else None)
    from splotdb import embedding_space_id
    space=embedding_space_id(ident['model'],dims)
    with SplotDB(db_path) as db:
        db.create_collection(COLLECTION,dims)
        key,ikey='pubmed_embedding_model','pubmed_embedding_identity'
        state=lambda k:db._conn.execute('SELECT value FROM schema_state WHERE key=?',(k,)).fetchone()
        current,stored=state(key),state(ikey)
        stored=json.loads(stored[0]) if stored else None
        if current and current[0]!=ident['model']:
            raise ValueError(f"Embedding model mismatch; stored: {current[0]}, current: {ident['model']}")
        if stored and (any(stored.get(k)!=ident[k] for k in ('model','dims','normalize'))
                       or None not in (stored.get('revision'),ident['revision']) and stored['revision']!=ident['revision']):
            raise ValueError(f'Embedding identity mismatch; refusing to mix vector spaces. stored: {stored}, current: {ident}')
        pkey='pubmed_embedding_probe';probe=embedding_probe(embedder);old_probe=state(pkey)
        if old_probe:
            old_vec=json.loads(old_probe[0]);cos=sum(a*b for a,b in zip(old_vec,probe)) if len(old_vec)==len(probe) else -1.0
            if cos<PROBE_MIN_COSINE:
                raise ValueError(f'Embedding space changed (probe cosine {cos:.4f} < {PROBE_MIN_COSINE}); refusing to mix vector spaces '
                                 f'although the model name is {ident["model"]!r}')
        with db._conn:
            if current is None:
                db._conn.execute('INSERT INTO schema_state(key,value) VALUES (?,?)',(key,ident['model']))
            if stored is None:
                db._conn.execute('INSERT INTO schema_state(key,value) VALUES (?,?)',(ikey,json.dumps(ident,sort_keys=True)))
            if old_probe is None:
                # Legacy databases adopt the probe of the first run that passes the name/revision checks.
                db._conn.execute('INSERT INTO schema_state(key,value) VALUES (?,?)',(pkey,json.dumps(probe)))
        # After the model checks: legacy collections without a recorded space adopt it; a different one is refused.
        db.create_collection(COLLECTION,dims,embedding_space=space)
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
                db.upsert(COLLECTION,doc_id,text,vec.tolist() if hasattr(vec,'tolist') else list(vec),meta,embedding_space=space)
            print(f'  Embedded {min(start+batch_size,len(to_write))}/{len(to_write)}',flush=True)
        hnsw=db.hnsw_status(COLLECTION)
        if not hnsw['fresh']:
            print('Building HNSW index...',flush=True)
            db.build_hnsw(COLLECTION)
        stats=db.stats(COLLECTION)
    return {'input_records':len(rows),'upserted':len(to_write)+metadata_updated,
            'embedded':len(to_write),'metadata_updated':metadata_updated,
            'skipped_unchanged':skipped_unchanged,'skipped_invalid':skipped_invalid,
            'indexed_documents':stats['documents'],'database':str(db_path),
            'embedding_model':ident['model'],'embedding_identity':ident,'embedding_space':space}


def inspect_db(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    uri=path.resolve().as_uri()+'?mode=ro'
    with closing(sqlite3.connect(uri,uri=True)) as db:
        row=db.execute('SELECT COUNT(*) FROM documents WHERE collection=?',(COLLECTION,)).fetchone()
        rev=db.execute('SELECT revision FROM collections WHERE name=?',(COLLECTION,)).fetchone()
        graph=db.execute('SELECT revision FROM hnsw_indexes WHERE collection=?',(COLLECTION,)).fetchone()
        marker=db.execute('SELECT value FROM schema_state WHERE key=?',('pubmed_embedding_model',)).fetchone()
        ident=db.execute('SELECT value FROM schema_state WHERE key=?',('pubmed_embedding_identity',)).fetchone()
    return {'documents':row[0] if row else 0,'hnsw_fresh':bool(rev and graph and rev[0]==graph[0]),
            'embedding_model':marker[0] if marker else None,
            'embedding_identity':json.loads(ident[0]) if ident else None,'db':str(path)}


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
