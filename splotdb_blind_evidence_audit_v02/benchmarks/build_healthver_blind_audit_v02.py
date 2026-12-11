#!/usr/bin/env python3
"""Reproducible, claim-disjoint, label-stratified blind HealthVer abstract review package.

This script creates a blinded *diagnostic* sample from an already-inspected TEST
set. This sample is NOT an independent test set, a clinical evaluation, or a
sampling design representative of all HealthVer claim-document pairs.
"""
import argparse
import csv
import hashlib
import html
import io
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

LABELS = ('REFUTE', 'SUPPORT', 'INSUFFICIENT_EVIDENCE')


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def read_provenance(path):
    path = Path(path)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            files = [n for n in z.namelist() if n.endswith('/pair_label_provenance.csv') or n == 'pair_label_provenance.csv']
            if len(files) != 1:
                raise ValueError(f'Expected exactly one pair_label_provenance.csv in {path}, found {len(files)}')
            return list(csv.DictReader(io.StringIO(z.read(files[0]).decode('utf-8-sig'))))
    return read_csv(path)


def validate(rows, provenance):
    """Strictly ensure that no upstream mismatches silently contaminate the sample."""
    if not rows or not provenance:
        raise ValueError('Both the per-pair data and provenance must be present')
    keys = [(r['claim_id'], r['doc_id']) for r in rows]
    pkeys = [(r['claim_id'], r['doc_id']) for r in provenance]
    if len(keys) != len(set(keys)) or len(pkeys) != len(set(pkeys)):
        raise ValueError('Duplicate claim_id + doc_id in source')
    if set(keys) != set(pkeys):
        raise ValueError('Source and provenance pairs differ')
    pmap = dict(zip(pkeys, provenance))
    for r in rows:
        if r['gold'] not in LABELS:
            raise ValueError(f"Unexpected label {r['gold']!r}")
        if not r.get('claim', '').strip() or not r.get('abstract', '').strip():
            raise ValueError('Missing full claim/abstract')
        p = pmap[r['claim_id'], r['doc_id']]
        if p['gold'] != r['gold']:
            raise ValueError('Gold mismatch between source/provenance')
        if p.get('source_verification') != 'YES_MATCHED_UPSTREAM_ARCHIVE':
            raise ValueError('Unverified original archive: source_verification must be YES_MATCHED_UPSTREAM_ARCHIVE')
        provenance_name = p.get('source_label_provenance')
        if r['gold'] == 'INSUFFICIENT_EVIDENCE':
            if provenance_name != 'CITED_NO_EVIDENCE_ANNOTATION':
                raise ValueError('Unexpected neutral provenance')
        elif provenance_name != 'EXPLICIT_EVIDENCE':
            raise ValueError('Unexpected explicit-evidence provenance')
    return pmap


def sample_cases(rows, n_per_label=40, seed=20261122):
    """Choose one document per claim; each label stratum has same count.

    This is an *equal-strata, claim-disjoint* diagnostic sample, not a natural
    distribution or a representative probability sample of 903 pairs.
    """
    by_label_claim = {x: defaultdict(list) for x in LABELS}
    for row in rows:
        by_label_claim[row['gold']][row['claim_id']].append(row)
    rng = random.Random(seed)
    chosen = []
    used_claims = set()
    # Select the scarcest claim stratum first; fixed order for reproducibility.
    for label in ('REFUTE', 'INSUFFICIENT_EVIDENCE', 'SUPPORT'):
        ids = sorted(by_label_claim[label])
        rng.shuffle(ids)
        available = [cid for cid in ids if cid not in used_claims]
        if len(available) < n_per_label:
            raise ValueError(f'Not enough distinct claims for {label}: {len(available)} available, {n_per_label} requested')
        for cid in available[:n_per_label]:
            docs = sorted(by_label_claim[label][cid], key=lambda r: r['doc_id'])
            row = rng.choice(docs)
            chosen.append(row)
            used_claims.add(cid)
    rng.shuffle(chosen)
    if len({r['claim_id'] for r in chosen}) != len(chosen):
        raise AssertionError('Claim overlap in selected cases')
    return chosen


def write_csv(path, fieldnames, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def make_html(case_data):
    # Only reveal case_id, claim, title, abstract. Absolutely no benchmark gold,
    # model predictions, original claim IDs or source provenance in this HTML.
    js_data = json.dumps(case_data, ensure_ascii=False).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    return '''<!doctype html><html lang="pl"><head><meta charset="utf-8"/>
<title>SplotDB — ślepa ocena abstraktów</title>
<style>body{font:16px/1.55 system-ui,Arial,sans-serif;max-width:940px;margin:30px auto;padding:0 22px;color:#20212a}
header{border-bottom:1px solid #ddd;margin-bottom:20px}h1{font-size:25px}h2{font-size:19px}
.case{border:1px solid #ddd;border-radius:8px;padding:22px;margin-bottom:16px}
.abstract{white-space:pre-wrap;background:#f7f7f7;padding:16px;border-radius:8px;line-height:1.6}
textarea{width:100%;box-sizing:border-box;min-height:90px}select,input,button{font-size:15px;padding:9px;margin:5px 5px 5px 0}
button{cursor:pointer} .muted{color:#666}.notice{padding:12px 16px;background:#f2f2f2;border-radius:6px}label{display:block;margin-top:12px}
</style></head><body><header><h1>SplotDB — ślepy audyt dowodów na poziomie abstraktu</h1>
<p class="muted">Ocena naukowa fragmentów, bez etykiet benchmarku i przewidywań modelu. Pracuj na pełnym abstrakcie.</p></header>
<div class="notice">To próbka diagnostyczna. Oceniaj relację do <strong>całego twierdzenia</strong>, a nie prawdziwość twierdzenia w świecie. Wskaż dokładny cytat będący dowodem. Jeśli abstrakt nie wystarcza, wybierz INSUFFICIENT_EVIDENCE. Jeśli nie potrafisz ustalić odpowiedzi, wybierz UNDETERMINABLE. Dwie osoby powinny pracować niezależnie.</div>
<label>Identyfikator recenzenta (np. R1 / R2): <input id="reviewer" value="R1" /></label>
<p id="progress"></p><div><button id="prev">Poprzednia</button><button id="next">Następna</button>
<button id="save">Zapisz lokalnie</button><button id="export">Eksportuj CSV</button></div>
<main id="case"></main>
<script>const CASES = '''+js_data+''';
let idx = 0; let state = {};
function currentReviewer(){return document.getElementById('reviewer').value.trim() || 'R1'}
function storageKey(){return 'splotdb_blind_v02__'+currentReviewer()}
function restore(){try{state=JSON.parse(localStorage.getItem(storageKey())||'{}')}catch(e){state={}}render()}
function csvCell(v){return '"'+String(v??'').replaceAll('"','""')+'"'}
function escapeHtml(v){return String(v??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')}
function save(){let c=CASES[idx], lab=document.getElementById('label').value, quote=document.getElementById('quote').value.trim(), notes=document.getElementById('notes').value.trim();
state[c.case_id]={label:lab,evidence_quote:quote,notes:notes};localStorage.setItem(storageKey(),JSON.stringify(state));updateProgress()}
function updateProgress(){document.getElementById('progress').textContent='Oceniono: '+CASES.filter(c=>state[c.case_id]?.label).length+' / '+CASES.length+' | Przypadek '+(idx+1)}
function render(){let c=CASES[idx], a=state[c.case_id]||{};
document.getElementById('case').innerHTML='<article class="case"><h2>Przypadek '+(idx+1)+' / '+CASES.length+' — '+escapeHtml(c.case_id)+'</h2>'+ 
'<strong>Twierdzenie</strong><p>'+escapeHtml(c.claim)+'</p><strong>Publikacja</strong><p>'+escapeHtml(c.title)+'</p><strong>Pełny abstrakt</strong><div class="abstract">'+escapeHtml(c.abstract)+'</div>'+ 
'<label>Ocena relacji do całego twierdzenia: <select id="label"><option value="">— wybierz —</option><option>SUPPORT</option><option>REFUTE</option><option>INSUFFICIENT_EVIDENCE</option><option>UNDETERMINABLE</option></select></label>'+ 
'<label>Fragment uzasadniający ocenę (cytat z abstraktu): <textarea id="quote" placeholder="Dokładny cytat lub: brak bezpośredniego fragmentu"></textarea></label>'+ 
'<label>Krótka argumentacja / wątpliwości: <textarea id="notes"></textarea></label></article>';
document.getElementById('label').value=a.label||'';document.getElementById('quote').value=a.evidence_quote||'';document.getElementById('notes').value=a.notes||'';updateProgress()}
document.getElementById('reviewer').addEventListener('change',restore);
document.getElementById('save').addEventListener('click',save);
document.getElementById('next').addEventListener('click',()=>{save();idx=Math.min(idx+1,CASES.length-1);render()});
document.getElementById('prev').addEventListener('click',()=>{save();idx=Math.max(0,idx-1);render()});
document.getElementById('export').addEventListener('click',()=>{save();let out=[['case_id','reviewer_id','label','evidence_quote','notes'].map(csvCell).join(',')];
for(let c of CASES){let a=state[c.case_id]||{};out.push([c.case_id,currentReviewer(),a.label||'',a.evidence_quote||'',a.notes||''].map(csvCell).join(','))}
let blob=new Blob(['\\ufeff'+out.join('\\r\\n')],{type:'text/csv;charset=utf-8'});let a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='splotdb_blind_'+currentReviewer()+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)});
restore();</script></body></html>'''


def run(args):
    rows = read_csv(args.per_pair)
    prov = read_provenance(args.provenance)
    pmap = validate(rows, prov)
    chosen = sample_cases(rows, args.per_label, args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    blind, private = [], []
    for i, r in enumerate(chosen, 1):
        # Opaque, deterministic within the same seed, not original claim ID.
        key = f"{args.seed}|{r['claim_id']}|{r['doc_id']}".encode('utf-8')
        case_id = f"C{i:03d}_{hashlib.sha256(key).hexdigest()[:8]}"
        blind.append({k: r[k] for k in ('claim', 'title', 'abstract')} | {'case_id': case_id})
        p = pmap[r['claim_id'], r['doc_id']]
        private.append({'case_id':case_id, 'claim_id':r['claim_id'], 'doc_id':r['doc_id'], 'gold':r['gold'], 'source_label_provenance':p['source_label_provenance'],
                        'old_selected':r['old_selected'],'new_selected':r['new_selected'],'new_uncertain':r['new_uncertain']})
    write_csv(out/'blind_pairs.csv', ('case_id','claim','title','abstract'), blind)
    write_csv(out/'case_map_PRIVATE.csv', ('case_id','claim_id','doc_id','gold','source_label_provenance','old_selected','new_selected','new_uncertain'), private)
    (out/'reviewer.html').write_text(make_html(blind), encoding='utf-8')
    manifest={'seed':args.seed, 'per_label':args.per_label,'n_cases':len(blind), 'n_distinct_claims':len(set(r['claim_id'] for r in chosen)), 'label_distribution_PRIVATE':dict(Counter(r['gold'] for r in chosen)),
              'sampling_design':'equal strata, one pair per claim, deterministic seed; diagnostic, not representative',
              'sources_verified_against_original_archive':True,
              'blind_file_sha256':hashlib.sha256((out/'blind_pairs.csv').read_bytes()).hexdigest()}
    (out/'manifest_PRIVATE.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Blind reviewer file:',out/'reviewer.html')
    print(f"Cases: {len(blind)}, distinct claims: {manifest['n_distinct_claims']}")
    print('PRIVATE: case_map_PRIVATE.csv, manifest_PRIVATE.json — never share with reviewers')


def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--per-pair', default='runs/healthver_independent_20261122_171501/per_pair.csv')
    pa.add_argument('--provenance', default='runs/healthver_provenance_audit_v01/pair_label_provenance.csv')
    pa.add_argument('--output', default='runs/healthver_blind_audit_v02')
    pa.add_argument('--per-label',type=int,default=40)
    pa.add_argument('--seed',type=int,default=20261122)
    run(pa.parse_args())
if __name__ == '__main__':main()
