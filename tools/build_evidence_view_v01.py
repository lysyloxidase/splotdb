#!/usr/bin/env python3
"""SplotDB Evidence View v0.1: offline, read-only presentation of provenance-aware results.

This is an *audit viewer*, not scientific validation and not a DB schema migration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from collections import Counter
from pathlib import Path

SOURCE_STATES = {'EXPLICIT_EVIDENCE', 'CITED_NO_EVIDENCE_ANNOTATION'}
REFERENCE_LABELS = {'SUPPORT', 'REFUTE', 'NOT_ANNOTATED'}
PREDICTIONS = {'SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE', 'UNCERTAIN'}
MODELS = ('old_selected', 'new_selected', 'new_uncertain')
REQUIRED = {
    'claim_id', 'doc_id', 'source_annotation_status', 'source_verified',
    'official_benchmark_label', 'semantic_reference_label',
    'is_semantically_judged', 'old_selected', 'new_selected', 'new_uncertain',
    'claim', 'title', 'abstract', 'selected_text', 'selected_sentence_ids',
    'p_evidence_uncalibrated', 'evidence_score_type',
}


def read_records(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f'Brak pliku wejściowego: {path}')
    with path.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f)
        missing = REQUIRED - set(r.fieldnames or [])
        if missing:
            raise ValueError(f'Brak wymaganych kolumn: {sorted(missing)}')
        data = list(r)
    if not data:
        raise ValueError('Pusty plik CSV.')
    return data


def validate_and_map(raw: list[dict[str, str]]) -> list[dict]:
    seen = set()
    output = []
    for i, r in enumerate(raw, 2):
        pair = (r['claim_id'].strip(), r['doc_id'].strip())
        if not all(pair) or pair in seen:
            raise ValueError(f'Brak lub duplikat claim_id/doc_id w wierszu {i}: {pair}')
        seen.add(pair)
        source = r['source_annotation_status'].strip()
        reference = r['semantic_reference_label'].strip()
        benchmark = r['official_benchmark_label'].strip()
        verified = r['source_verified'].strip()
        judged = r['is_semantically_judged'].strip()
        if verified != 'YES':
            raise ValueError(f'Źródło bez zweryfikowanego pochodzenia: {pair}')
        if source not in SOURCE_STATES or reference not in REFERENCE_LABELS:
            raise ValueError(f'Nieznane statusy etykiet: {pair}')
        if source == 'EXPLICIT_EVIDENCE':
            if reference not in {'SUPPORT', 'REFUTE'} or judged != 'YES' or reference != benchmark:
                raise ValueError(f'Niespójna jawna adnotacja: {pair}')
        else:
            if reference != 'NOT_ANNOTATED' or judged != 'NO' or benchmark != 'INSUFFICIENT_EVIDENCE':
                raise ValueError(f'Brak jawnej adnotacji nie może być semanticznym NEI: {pair}')
        p = {}
        for name in MODELS:
            value = r[name].strip()
            if value not in PREDICTIONS:
                raise ValueError(f'Nieznana predykcja {name}={value}: {pair}')
            p[name] = value
        try:
            score = float(r['p_evidence_uncalibrated'])
        except (ValueError, TypeError):
            raise ValueError(f'Niepoprawny score detektora: {pair}') from None
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f'Score poza zakresem [0, 1]: {pair}')
        if r['evidence_score_type'].strip() != 'UNCALIBRATED_MODEL_SCORE':
            raise ValueError(f'Nieznana semantyka score: {pair}')
        if not r['claim'].strip() or not r['abstract'].strip() or not r['selected_text'].strip():
            raise ValueError(f'Brak tekstu źródłowego: {pair}')
        review = ('EXPLICIT_REFUTE_AS_SUPPORT' if reference == 'REFUTE' and p['new_selected'] == 'SUPPORT' else
                  'UNANNOTATED_SUPPORT_PREDICTION' if reference == 'NOT_ANNOTATED' and p['new_selected'] == 'SUPPORT' else
                  'EXPLICIT_DISAGREEMENT' if source == 'EXPLICIT_EVIDENCE' and p['new_selected'] != reference else
                  'UNANNOTATED_OTHER' if source != 'EXPLICIT_EVIDENCE' else 'EXPLICIT_MATCH')
        item = {
            'claim_id': pair[0], 'doc_id': pair[1],
            'claim': r['claim'], 'title': r['title'] or '(brak tytułu)',
            'abstract': r['abstract'], 'selected_text': r['selected_text'],
            'selected_sentence_ids': r['selected_sentence_ids'],
            'source_annotation_status': source,
            'source_verified': True,
            'official_benchmark_label': benchmark,
            'semantic_reference_label': reference,
            'reference_is_judged': source == 'EXPLICIT_EVIDENCE',
            'predictions': p,
            'detector_score': score,
            'detector_score_type': 'UNCALIBRATED_MODEL_SCORE',
            'review_priority': review,
            'claim_truth_status': 'NOT_ESTABLISHED_BY_THIS_REPORT',
            'evidence_verification_status': 'ANNOTATION_ONLY_NOT_INDEPENDENTLY_VERIFIED',
        }
        output.append(item)
    return output


def summarize(items: list[dict], sha: str) -> dict:
    counts = Counter(x['source_annotation_status'] for x in items)
    return {
        'experiment': 'SplotDB Evidence View v0.1 / local audit interface',
        'total_pairs': len(items),
        'unique_claims': len(set(x['claim_id'] for x in items)),
        'explicit_source_annotations': counts['EXPLICIT_EVIDENCE'],
        'cited_without_evidence_annotation': counts['CITED_NO_EVIDENCE_ANNOTATION'],
        'unannotated_predicted_support_new_selected': sum(x['semantic_reference_label'] == 'NOT_ANNOTATED' and x['predictions']['new_selected'] == 'SUPPORT' for x in items),
        'source_csv_sha256': sha,
        'semantic_reference_is_not_model_output': True,
        'unannotated_evidence_is_not_scored_as_negative': True,
        'model_scores_are_uncalibrated': True,
        'healthver_test_has_been_previously_inspected': True,
        'note': 'Read-only audit view, not production SplotDB UI, database migration, or independent verification.',
    }


TEMPLATE = r'''<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SplotDB — dowody i pochodzenie etykiet</title>
<style>
:root{font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#e7edf5;background:#0e1420;color-scheme:dark}
*{box-sizing:border-box}body{margin:0}header{background:#131d2c;border-bottom:1px solid #314052;padding:24px max(20px,calc((100vw - 1120px)/2))}
h1{font-size:clamp(22px,4vw,32px);margin:0 0 8px}.subtitle{color:#b6c3d7;margin:0;line-height:1.6}
main{max-width:1120px;padding:24px 20px 80px;margin:auto}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:22px}
.stat{border:1px solid #344356;background:#172335;border-radius:14px;padding:14px}.stat strong{display:block;font-size:25px;margin-top:3px}.stat span{color:#b6c3d7;font-size:12px}
.controls{display:flex;gap:12px;flex-wrap:wrap;padding:15px;border:1px solid #344356;border-radius:13px;background:#172335;margin-bottom:16px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#b6c3d7;flex:1;min-width:155px}
input,select,button{background:#0e1624;border:1px solid #43546c;color:#e7edf5;border-radius:8px;padding:10px 11px;font:inherit;font-size:14px}
input:focus,select:focus,button:focus{outline:2px solid #8cc7fb;outline-offset:2px}
button{cursor:pointer}.row{display:flex;flex-wrap:wrap;align-items:center;gap:9px}.resultcount{font-size:13px;color:#b6c3d7;margin:14px 0}
article{background:#172335;border:1px solid #354359;border-radius:14px;padding:19px;margin-bottom:14px}article h2{font-size:17px;margin:13px 0;line-height:1.42}
.tag{display:inline-block;border:1px solid #546477;border-radius:16px;font-size:12px;font-weight:600;padding:4px 9px;color:#e1e9f2}
.tag.support{border-color:#27816b;color:#80e0bd}.tag.refute{border-color:#ae6464;color:#ffaba5}.tag.unknown{border-color:#a9894d;color:#f0d394}
.tag.neutral{border-color:#71809a;color:#cbd6e8}.tag.abstain{border-color:#a47ec1;color:#dfc0f7}
small,.muted{color:#b6c3d7}p{line-height:1.65}.excerpt{border-left:3px solid #5e99b4;padding:10px 15px;background:#101d2c;white-space:pre-wrap;overflow-wrap:anywhere}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}details{border-top:1px solid #354359;margin-top:13px;padding-top:12px}summary{cursor:pointer;color:#abcde1}
.warning{border:1px solid #5c5261;border-radius:10px;color:#e5d2ca;padding:13px;margin:12px 0 18px;background:#231f2b;line-height:1.6}
footer{margin-top:22px;color:#b6c3d7;font-size:13px;line-height:1.6}
@media(max-width:730px){.stats{grid-template-columns:repeat(2,1fr)}.controls{flex-direction:column}header{padding:20px}}
</style></head><body>
<header><h1>SplotDB · przegląd dowodów</h1><p class="subtitle">Lokalny audyt przewidywań i pochodzenia etykiet · HealthVer · bez ponownego uruchamiania modeli</p></header>
<main>
<div class="warning"><strong>Ograniczenie epistemiczne:</strong> predykcja SUPPORT/REFUTE nie jest zweryfikowanym faktem naukowym. „NOT_ANNOTATED” oznacza brak jawnej adnotacji, a nie brak dowodu. Score detektora nie jest skalibrowanym prawdopodobieństwem. Dane HealthVer test były już analizowane i nie są nietkniętym testem.</div>
<section class="stats" aria-label="Zestawienie"><div class="stat"><span>Pary</span><strong id="stat-total"></strong></div><div class="stat"><span>Jawne SUPPORT/REFUTE</span><strong id="stat-explicit"></strong></div><div class="stat"><span>Brak adnotacji dowodu</span><strong id="stat-unknown"></strong></div><div class="stat"><span>Unannotated → przewidywany SUPPORT</span><strong id="stat-usp"></strong></div></section>
<section class="controls" aria-label="Filtry">
<label>Model / polityka<select id="model"><option value="new_selected">Stance v0.3</option><option value="old_selected">Poprzedni Stance</option><option value="new_uncertain">Stance v0.3 + UNCERTAIN</option></select></label>
<label>Adnotacja źródłowa<select id="source"><option value="all">Wszystkie</option><option value="EXPLICIT_EVIDENCE">Jawne SUPPORT/REFUTE</option><option value="CITED_NO_EVIDENCE_ANNOTATION">Bez jawnej adnotacji</option></select></label>
<label>Przewidywanie<select id="prediction"><option value="all">Wszystkie</option><option>SUPPORT</option><option>REFUTE</option><option>INSUFFICIENT_EVIDENCE</option><option>UNCERTAIN</option></select></label>
<label>Ocena względem adnotacji<select id="match"><option value="all">Wszystkie</option><option value="disagreement">Rozbieżne (jawne etykiety)</option><option value="matched">Zgodne (jawne etykiety)</option><option value="unannotated">Nieoceniane</option></select></label>
<label>Wyszukiwanie<input id="search" placeholder="ID, twierdzenie, tytuł lub abstrakt" type="search" aria-label="Szukaj"></label>
</section>
<p class="resultcount" id="counter" aria-live="polite"></p><section id="cards"></section><div class="row"><button id="more" type="button">Pokaż kolejne 30</button></div>
<footer>To raport audytowy wygenerowany z per_pair_epistemic.csv, nie interfejs produkcyjny SplotDB i nie niezależna ocena prawdziwości twierdzeń. Plik działa lokalnie i nie wysyła danych do sieci.</footer>
</main>
<script type="application/json" id="dataset">__DATA__</script>
<script>
(()=>{
'use strict';
const payload=JSON.parse(document.getElementById('dataset').textContent),rows=payload.records,summary=payload.summary;
const $=id=>document.getElementById(id);
$('stat-total').textContent=summary.total_pairs;
$('stat-explicit').textContent=summary.explicit_source_annotations;
$('stat-unknown').textContent=summary.cited_without_evidence_annotation;
$('stat-usp').textContent=summary.unannotated_predicted_support_new_selected;
const names={SUPPORT:'SUPPORT · model potwierdza',REFUTE:'REFUTE · model przeczy',INSUFFICIENT_EVIDENCE:'INSUFFICIENT · model nie znajduje dostatecznego dowodu',UNCERTAIN:'UNCERTAIN · model wstrzymuje decyzję'};
const classFor={SUPPORT:'support',REFUTE:'refute',INSUFFICIENT_EVIDENCE:'neutral',UNCERTAIN:'abstain',NOT_ANNOTATED:'unknown'};
function el(tag,txt,cls){const e=document.createElement(tag);if(cls)e.className=cls;if(txt!==undefined&&txt!==null)e.textContent=txt;return e;}
function append(parent,...children){children.forEach(x=>parent.appendChild(x));return parent;}
function badge(txt,key){return el('span',txt,'tag '+(classFor[key]||'neutral'));}
function card(r,m){
 const prediction=r.predictions[m],ref=r.semantic_reference_label,judged=r.reference_is_judged;
 const a=el('article');
 const head=el('div',null,'row');append(head,el('span','Twierdzenie '+r.claim_id+' · Publikacja '+r.doc_id,'mono'),badge(names[prediction],prediction));
 append(a,head,el('h2',r.claim));
 append(a,el('p','Publikacja: '+r.title));
 const context=el('div',null,'row');
 append(context,badge(judged?'Jawna adnotacja benchmarku':'NOT_ANNOTATED · brak jawnej adnotacji',judged?'SUPPORT':'NOT_ANNOTATED'));
 if(judged)append(context,badge(prediction===ref?'Zgodne z adnotacją źródłową':'Rozbieżne z adnotacją źródłową',prediction===ref?'SUPPORT':'REFUTE'));
 else append(context,el('small','Nie oceniamy trafności tej pary'));
 append(a,context,el('p','Wybrane zdania (źródło modelu):','muted'),el('div',r.selected_text,'excerpt'));
 const dt=el('details');append(dt,el('summary','Pełny abstrakt · identyfikatory zdań · etykiety benchmarku · diagnostyka'));
 append(dt,el('p',r.abstract));
 append(dt,el('p','Wybrane zdania: '+r.selected_sentence_ids,'mono'));
 append(dt,el('p','Adnotacja źródłowa: '+r.source_annotation_status+' | semantyczny punkt odniesienia: '+ref+' | operacyjna etykieta benchmarku: '+r.official_benchmark_label,'mono'));
 append(dt,el('p','Predykcje — old: '+r.predictions.old_selected+'; v0.3: '+r.predictions.new_selected+'; z abstencją: '+r.predictions.new_uncertain,'mono'));
 append(dt,el('p','Nieprzeskalowany score detektora: '+Number(r.detector_score).toFixed(4)+' (NIE jest prawdopodobieństwem poprawności)','mono'));
 append(dt,el('p','Pochodzenie adnotacji zweryfikowane z archiwum źródłowym; nie oznacza to niezależnej weryfikacji naukowej.','muted'));
 append(a,dt);return a;
}
let filtered=[],limit=30;
function calc(){
 const m=$('model').value,source=$('source').value,pred=$('prediction').value,match=$('match').value,q=$('search').value.trim().toLocaleLowerCase();
 filtered=rows.filter(r=>{
  if(source!=='all'&&r.source_annotation_status!==source)return false;
  if(pred!=='all'&&r.predictions[m]!==pred)return false;
  const judged=r.reference_is_judged,correct=r.predictions[m]===r.semantic_reference_label;
  if(match==='disagreement'&&(!judged||correct))return false;
  if(match==='matched'&&(!judged||!correct))return false;
  if(match==='unannotated'&&judged)return false;
  if(q&&!([r.claim_id,r.doc_id,r.claim,r.title,r.abstract,r.selected_text].join(' ').toLocaleLowerCase().includes(q)))return false;
  return true;
 });
 limit=30;render();
}
function render(){
 const root=$('cards');root.replaceChildren();const m=$('model').value;
 for(let i=0;i<Math.min(limit,filtered.length);i++)root.appendChild(card(filtered[i],m));
 $('counter').textContent='Wyświetlono '+Math.min(limit,filtered.length)+' / '+filtered.length+' pasujących par. Wszystkie źródła: '+rows.length+'.';
 $('more').hidden=limit>=filtered.length;
}
for(const id of ['model','source','prediction','match','search'])$(id).addEventListener(id==='search'?'input':'change',calc);
$('more').addEventListener('click',()=>{limit+=30;render();});calc();
})();
</script>
</body></html>'''


def generate_html(items: list[dict], summary: dict) -> str:
    raw = json.dumps({'records': items, 'summary': summary}, ensure_ascii=False, separators=(',', ':'))
    # JSON is embedded in an HTML script tag: escape HTML metacharacters, including </script>.
    raw = raw.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    return TEMPLATE.replace('__DATA__', raw)


def run(csv_path: Path, output: Path) -> dict:
    items = validate_and_map(read_records(csv_path))
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    summary = summarize(items, digest)
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (output/'evidence_records.jsonl').open('w',encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False)+'\n')
    (output/'evidence_view.html').write_text(generate_html(items, summary), encoding='utf-8')
    return summary


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--input', type=Path, required=True, help='per_pair_epistemic.csv z Evidence Evaluation v0.3')
    a.add_argument('--output', type=Path, default=Path('runs/evidence_view_v01'))
    args = a.parse_args()
    summary = run(args.input, args.output)
    print('Evidence View v0.1 (read-only, NO scientific claim verification)')
    print(f"Pairs: {summary['total_pairs']}; explicit={summary['explicit_source_annotations']}; NOT_ANNOTATED={summary['cited_without_evidence_annotation']}")
    print(f"Unannotated predicted SUPPORT (not scored): {summary['unannotated_predicted_support_new_selected']}")
    print('Saved:', args.output)
    print('Open:', args.output / 'evidence_view.html')


if __name__=='__main__':
    main()
