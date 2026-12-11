#!/usr/bin/env python3
"""SplotDB / SciFact read-only END-TO-END research audit.

Retrieves SciFact dev claims with SplotDB HNSW+BM25 -> RRF -> MedCPT,
then (without using gold) selects sentences with fine-tuned MiniLM,
and predicts detector->stance. Evaluates *only judged* claim-document pairs;
retrieved unjudged papers are never mislabeled as negative.

Official SciFact dev was explored repeatedly; all metrics EXPLORATORY.
Not biomedical truth verification and not for clinical decisions.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sqlite3
import statistics
import time
from datetime import datetime
from pathlib import Path

from scifact_e2e_common import (UNJUDGED, gold_for_doc, positive_docs, rrf,
                                 select_sentences, rationale_hits, detection_stance,
                                 multiclass, safe_ratio)

EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
MED_MODEL = 'ncbi/MedCPT-Cross-Encoder'
DEFAULT_STANCE = 'runs/scifact_evidence_train_20261114_185020/best_model'
DEFAULT_OFFICIAL = Path('data/scifact_official/data')
DEFAULT_DB = Path('runs/scifact_index/splot.db')
COLLECTION = 'scifact'


def load_jsonl(path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, rows):
    if not rows:
        return
    fields=list(rows[0])
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def choose_device(torch, name):
    if name=='auto':
        return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    if name=='mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS not available. Use --device cpu')
    if name=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA not available')
    return name


def sync(torch, device):
    if device=='mps':
        torch.mps.synchronize()
    elif device=='cuda':
        torch.cuda.synchronize()


def cleanup_model(model, tokenizer, torch, device):
    sync(torch,device)
    del model, tokenizer
    gc.collect()
    if device=='mps':
        torch.mps.empty_cache()
    elif device=='cuda':
        torch.cuda.empty_cache()


def verify_nli(config):
    labels={int(i):str(v).lower() for i,v in config.id2label.items()}
    if labels!={0:'contradiction',1:'entailment',2:'neutral'}:
        raise ValueError(f'Unexpected NLI label order: {labels}')


def score_nli(model, tokenizer, torch, rows, device, batch, length):
    """Rows are {'premise':...,'claim':...}; ordered [contra,entail,neutral]."""
    result=[]
    with torch.inference_mode():
        for i in range(0,len(rows),batch):
            sub=rows[i:i+batch]
            inputs=tokenizer([x['premise'] for x in sub], [x['claim'] for x in sub],
                             return_tensors='pt', padding=True,
                             truncation='only_first', max_length=length)
            inputs={k:v.to(device) for k,v in inputs.items()}
            result.extend(torch.softmax(model(**inputs).logits.float(),dim=-1).cpu().tolist())
    return result


def score_med(model, tokenizer, torch, claim_text, texts, device, batch, length):
    result=[]
    with torch.inference_mode():
        for i in range(0,len(texts),batch):
            sub=texts[i:i+batch]
            features=tokenizer([claim_text]*len(sub),sub,return_tensors='pt',
                               padding=True,truncation=True,max_length=length)
            features={k:v.to(device) for k,v in features.items()}
            values=model(**features).logits.reshape(-1).float().cpu().tolist()
            result.extend(map(float,values))
    return result


def snapshot_db(source, target, expected=5183):
    """Open original SQLite in read-only mode; work on a private snapshot.

    SplotDB.__init__ performs CREATE/PRAGMA/migration checks, so never call it
    directly on the user's original DB for this experiment.
    """
    from splotdb.storage import sqlite_snapshot, readonly_connection
    sqlite_snapshot(source, target)
    with readonly_connection(target) as dst:
        row=dst.execute('SELECT count(*) FROM documents WHERE collection=?',(COLLECTION,)).fetchone()
        if not row or row[0]!=expected:
            raise RuntimeError(f'Expected SciFact {expected} documents, found {row}')


def args_parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit-claims',type=int,default=5,help='5 default, 0=all 300')
    p.add_argument('--official-data',type=Path,default=DEFAULT_OFFICIAL)
    p.add_argument('--db',type=Path,default=DEFAULT_DB)
    p.add_argument('--detector-run',type=Path,default=None,
                   help='Folder runs/scifact_detection_train_..., containing best_model')
    p.add_argument('--stance-model',default=DEFAULT_STANCE)
    p.add_argument('--pool',type=int,default=50)
    p.add_argument('--rerank-budget',type=int,default=40)
    p.add_argument('--docs-per-claim',type=int,default=3,
                   help='Classify top N reranked docs, not oracle docs')
    p.add_argument('--sentences',type=int,default=3)
    p.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--ef-search',type=int,default=128)
    p.add_argument('--threshold',type=float,default=.5,
                   help='Fixed in advance. DO NOT tune on dev labels')
    p.add_argument('--out-dir',type=Path,default=None)
    p.add_argument('--prepare-only',action='store_true',help='Verify inputs; no model loading')
    a=p.parse_args()
    if a.limit_claims<0 or not 10<=a.pool<=100 or not 10<=a.rerank_budget<=a.pool*2:
        p.error('limit-claims >=0; pool 10..100; rerank-budget 10..2*pool')
    if not 1<=a.docs_per_claim<=10 or not 1<=a.sentences<=10 or a.batch_size<1:
        p.error('docs-per-claim 1..10; sentences 1..10; batch-size>=1')
    if a.max_length<64 or a.ef_search<1 or not 0<=a.threshold<=1:
        p.error('max-length>=64, ef-search>=1, threshold 0..1')
    return a


def main():
    args=args_parser()
    dev=load_jsonl(args.official_data/'claims_dev.jsonl')
    corpus={str(x['doc_id']):x for x in load_jsonl(args.official_data/'corpus.jsonl')}
    if len(dev)!=300 or len(corpus)!=5183:
        raise RuntimeError(f'Expected official dev=300 & corpus=5183, got {len(dev)}, {len(corpus)}')
    claims=dev if args.limit_claims==0 else dev[:args.limit_claims]
    if not args.detector_run:
        found=sorted(Path('runs').glob('scifact_detection_train_*/best_model/config.json'),
                     key=lambda x:x.stat().st_mtime,reverse=True)
        if not found:
            raise FileNotFoundError('No detector checkpoint: use --detector-run runs/scifact_detection_train_...')
        args.detector_run=found[0].parent.parent
    detector=args.detector_run/'best_model'
    if not (detector/'config.json').is_file() or not (Path(args.stance_model)/'config.json').is_file():
        raise FileNotFoundError('Missing detector and/or stance model config.json')
    if not args.db.is_file():
        raise FileNotFoundError(args.db)
    print(f'SciFact dev: {len(claims)} claims, {len(corpus)} docs; source DB={args.db}',flush=True)
    print(f'Pipeline: RRF(50/50) -> MedCPT budget={args.rerank_budget} -> top {args.docs_per_claim} '
          f'-> top {args.sentences} sentences -> detector(full abstract) -> stance(selected snippet)',flush=True)
    print('NOTE: Unjudged retrieved docs are NOT counted as negative evidence.',flush=True)
    if args.prepare_only:
        print('Inputs verified; no models or DB writes executed.',flush=True)
        return

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from splotdb import SplotDB
    device=choose_device(torch,args.device)
    out=args.out_dir or Path('runs')/f'scifact_e2e_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output dir is not empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    manifest={
        'dataset':'Official SciFact dev, exploratory', 'claims':len(claims),
        'source_db':str(args.db), 'detector':str(detector), 'stance':str(args.stance_model),
        'embedding_model':EMBED_MODEL, 'rerank_model':MED_MODEL,
        'device':device, 'pool_per_branch':args.pool, 'rerank_budget':args.rerank_budget,
        'top_docs_verified':args.docs_per_claim, 'sentences_per_doc':args.sentences,
        'batch_size':args.batch_size,'max_length':args.max_length,
        'threshold_fixed':args.threshold,
        'labels_used_during_retrieval_reranking_selection_or_inference':False,
        'note':'Evaluated on repeatedly explored dev; unjudged retrieved documents excluded from label-based metrics.'}
    (out/'experiment.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    snapshot=out/'_temporary_splotdb_snapshot.db'
    try:
        print('Making safe private DB snapshot (original remains unchanged)...',flush=True)
        snapshot_db(args.db,snapshot)
        print('Loading embedding model...',flush=True)
        embedder=SentenceTransformer(EMBED_MODEL)
        queries=[c['claim'] for c in claims]
        vecs=embedder.encode(queries,batch_size=32,normalize_embeddings=True,show_progress_bar=True)
        del embedder
        gc.collect()
        print('Retrieving candidates from SplotDB...',flush=True)
        retrieval=[]
        with SplotDB(str(snapshot)) as db:
            if not db.hnsw_status(COLLECTION)['fresh']:
                raise RuntimeError('HNSW is stale in original SciFact index; cannot compare same retrieval.')
            for i,(claim,vec) in enumerate(zip(claims,vecs),1):
                start=time.perf_counter()
                vectors=db.search_approx(COLLECTION,vec.tolist(),limit=args.pool,ef_search=args.ef_search)
                keywords=db.search_keyword(COLLECTION,claim['claim'],limit=args.pool)
                candidates=rrf([x['id'] for x in vectors], [x['id'] for x in keywords])
                texts={str(x['id']):x['text'] for x in (vectors+keywords)}
                if not candidates:
                    raise RuntimeError(f'No candidates for claim {claim["id"]}')
                retrieval.append({'claim_id':int(claim['id']),'query':claim['claim'],
                                  'rrf':candidates,'texts':texts,
                                  'retrieval_ms':(time.perf_counter()-start)*1000})
                if i%10==0 or i==len(claims):
                    print(f'  retrieved {i}/{len(claims)}',flush=True)
        # Snapshot was used only for retrieval; remove it before GPU work.
        for suffix in ('','-wal','-shm'):
            p=Path(str(snapshot)+suffix)
            if p.exists(): p.unlink()

        print('Loading MedCPT reranker...',flush=True)
        med_tok=AutoTokenizer.from_pretrained(MED_MODEL)
        med=AutoModelForSequenceClassification.from_pretrained(MED_MODEL).to(device).eval()
        if med.config.num_labels!=1:
            raise RuntimeError('MedCPT should output one relevance logit')
        verified=[]
        for i,(claim,r) in enumerate(zip(claims,retrieval),1):
            budget=min(args.rerank_budget,len(r['rrf']))
            ids=r['rrf'][:budget]
            sync(torch,device)
            start=time.perf_counter()
            scores=score_med(med,med_tok,torch,claim['claim'],[r['texts'][d] for d in ids],
                             device,args.batch_size,args.max_length)
            sync(torch,device)
            ranked=[d for d,s in sorted(zip(ids,scores),key=lambda v:(-v[1],v[0]))]
            r['med_top10']=ranked[:10]
            r['med_ms']=(time.perf_counter()-start)*1000
            r['rrf_top10']=r['rrf'][:10]
            for rank,doc_id in enumerate(ranked[:args.docs_per_claim],1):
                doc=corpus.get(str(doc_id))
                if doc is None: raise RuntimeError(f'Doc {doc_id} missing from official corpus')
                abstract=doc.get('abstract') or []
                if not abstract: continue
                verified.append({'claim_id':int(claim['id']), 'claim':claim['claim'],
                                 'doc_id':str(doc_id), 'rank':rank, 'abstract_sentences':abstract,
                                 'premise':' '.join(abstract), 'gold':UNJUDGED,
                                 'retrieval_ms':r['retrieval_ms'], 'med_ms':r['med_ms']})
            if i%5==0 or i==len(claims):
                print(f'  reranked {i}/{len(claims)}',flush=True)
        cleanup_model(med,med_tok,torch,device)
        del med, med_tok
        gc.collect()
        print('Loading separate binary detector (full abstracts)...',flush=True)
        tok=AutoTokenizer.from_pretrained(str(detector))
        det=AutoModelForSequenceClassification.from_pretrained(str(detector)).to(device).eval()
        verify_nli(det.config)
        pdet=score_nli(det,tok,torch,verified,device,args.batch_size,args.max_length)
        for doc,p in zip(verified,pdet):
            doc['p_evidence']=float(p[0]+p[1])
        cleanup_model(det,tok,torch,device)
        del det, tok
        gc.collect()

        print('Loading stance model and ranking individual sentences...',flush=True)
        tok=AutoTokenizer.from_pretrained(str(args.stance_model))
        stance=AutoModelForSequenceClassification.from_pretrained(str(args.stance_model)).to(device).eval()
        verify_nli(stance.config)
        flat=[]
        positions=[]
        for i,doc in enumerate(verified):
            for idx,sentence in enumerate(doc['abstract_sentences']):
                if sentence.strip():
                    flat.append({'premise':sentence,'claim':doc['claim']})
                    positions.append((i,idx))
        sentence_probs=score_nli(stance,tok,torch,flat,device,args.batch_size,args.max_length)
        by_doc=[[] for _ in verified]
        for (i,idx),probs in zip(positions,sentence_probs):
            by_doc[i].append((idx,probs))
        for i,doc in enumerate(verified):
            candidate_probs=[v for idx,v in by_doc[i]]
            selected_local=select_sentences(candidate_probs,args.sentences)
            selected=[by_doc[i][j][0] for j in selected_local]
            doc['selected_sentence_ids']=selected
            doc['selected_text']=' '.join(doc['abstract_sentences'][j] for j in selected)
        selected_rows=[{'premise':d['selected_text'],'claim':d['claim']} for d in verified]
        selected_probs=score_nli(stance,tok,torch,selected_rows,device,args.batch_size,args.max_length)
        # Reference stance-only full-abstract predictions on EXACT SAME retrieved docs.
        full_probs=score_nli(stance,tok,torch,verified,device,args.batch_size,args.max_length)
        cleanup_model(stance,tok,torch,device)
        del stance, tok
        gc.collect()

        for doc,p,whole in zip(verified,selected_probs,full_probs):
            doc['p_refute_stance']=p[0]
            doc['p_support_stance']=p[1]
            doc['p_neutral_stance']=p[2]
            doc['pred_two_stage']=detection_stance(doc['p_evidence'],p,args.threshold)
            doc['pred_stance_selected']=('REFUTE','SUPPORT','INSUFFICIENT_EVIDENCE')[max(range(3),key=lambda k:p[k])]
            doc['pred_stance_full']=('REFUTE','SUPPORT','INSUFFICIENT_EVIDENCE')[max(range(3),key=lambda k:whole[k])]
            # Gold is attached ONLY AFTER all predictions have been created.
        by_id={int(c['id']):c for c in claims}
        for doc in verified:
            c=by_id[doc['claim_id']]
            doc['gold']=gold_for_doc(c,doc['doc_id'])
            hit=rationale_hits(c,doc['doc_id'],doc['selected_sentence_ids'])
            doc['rationale_hit_any']=None if hit is None else hit['any']
            doc['rationale_hit_complete']=None if hit is None else hit['complete']

        judged=[x for x in verified if x['gold']!=UNJUDGED]
        gold=[x['gold'] for x in judged]
        claim_rows=[]
        for c,r in zip(claims,retrieval):
            correct_docs=positive_docs(c)
            docs=[d for d in verified if d['claim_id']==int(c['id'])]
            in_rrf=set(r['rrf_top10'])&correct_docs
            in_med=set(r['med_top10'])&correct_docs
            seen=set(d['doc_id'] for d in docs)&correct_docs
            verified_hits=[d for d in docs if d['doc_id'] in correct_docs and d['pred_two_stage']==d['gold']]
            claim_rows.append({'claim_id':int(c['id']),'claim':c['claim'],
                'positive_gold_docs':len(correct_docs),
                'rrf_hit_top10':int(bool(in_rrf)), 'med_hit_top10':int(bool(in_med)),
                'rrf_recall_top10':safe_ratio(len(in_rrf),len(correct_docs)),
                'med_recall_top10':safe_ratio(len(in_med),len(correct_docs)),
                'annotated_positive_retrieved_for_verification':int(bool(seen)),
                'annotated_positive_correctly_verified':int(bool(verified_hits)),
                'retrieved_docs_verified':len(docs),'judged_docs_verified':sum(d['gold']!=UNJUDGED for d in docs),
                'rrf_top10':json.dumps(r['rrf_top10']),
                'med_top10':json.dumps(r['med_top10']),
                'retrieval_ms':round(r['retrieval_ms'],2), 'med_ms':round(r['med_ms'],2)})

        doc_rows=[]
        for d in verified:
            doc_rows.append({'claim_id':d['claim_id'],'doc_id':d['doc_id'], 'rank':d['rank'],
                'gold':d['gold'], 'pred_two_stage':d['pred_two_stage'],
                'pred_stance_selected':d['pred_stance_selected'],
                'pred_stance_full':d['pred_stance_full'],
                'p_evidence_uncalibrated':round(d['p_evidence'],6),
                'p_support_stance_uncalibrated':round(d['p_support_stance'],6),
                'p_refute_stance_uncalibrated':round(d['p_refute_stance'],6),
                'selected_sentence_ids':json.dumps(d['selected_sentence_ids']),
                'rationale_hit_any':d['rationale_hit_any'],
                'rationale_hit_complete':d['rationale_hit_complete'],
                'selected_text':d['selected_text'],
                'claim':d['claim']})
        write_csv(out/'per_claim.csv',claim_rows)
        write_csv(out/'per_doc.csv',doc_rows)
        labeled_positive_claims=[r for r in claim_rows if r['positive_gold_docs']]
        rationale_judged=[d for d in verified if d['rationale_hit_any'] is not None]
        summary={'experiment':manifest,'claims_with_gold_positive_docs':len(labeled_positive_claims),
            'verified_claim_document_pairs':len(verified),'judged_verified_pairs':len(judged),
            'unjudged_verified_pairs':len(verified)-len(judged),
            'retrieval':{
                'rrf_gold_positive_claim_hit_at10':safe_ratio(sum(r['rrf_hit_top10'] for r in labeled_positive_claims),len(labeled_positive_claims)),
                'medcpt_gold_positive_claim_hit_at10':safe_ratio(sum(r['med_hit_top10'] for r in labeled_positive_claims),len(labeled_positive_claims)),
                'rrf_gold_positive_mean_recall_at10':statistics.fmean(r['rrf_recall_top10'] for r in labeled_positive_claims) if labeled_positive_claims else None,
                'medcpt_gold_positive_mean_recall_at10':statistics.fmean(r['med_recall_top10'] for r in labeled_positive_claims) if labeled_positive_claims else None,
                'retrieval_p50_ms':statistics.median(r['retrieval_ms'] for r in retrieval),
                'medcpt_p50_ms':statistics.median(r['med_ms'] for r in retrieval)},
            'joint_annotated_positive_claim_success_at_top_docs':safe_ratio(
                sum(r['annotated_positive_correctly_verified'] for r in labeled_positive_claims),len(labeled_positive_claims)),
            'rationale_selection_on_retrieved_gold_positive_docs':{
                'n':len(rationale_judged),
                'hit_any':safe_ratio(sum(d['rationale_hit_any'] for d in rationale_judged),len(rationale_judged)),
                'hit_complete':safe_ratio(sum(d['rationale_hit_complete'] for d in rationale_judged),len(rationale_judged))},
            'judged_subset_only':{
                'two_stage':multiclass(gold,[x['pred_two_stage'] for x in judged]) if judged else None,
                'stance_selected':multiclass(gold,[x['pred_stance_selected'] for x in judged]) if judged else None,
                'stance_full':multiclass(gold,[x['pred_stance_full'] for x in judged]) if judged else None},
            'limitations':[
                'Unjudged retrieved papers are not assumed to lack evidence or be false. No 3-class accuracy is computed over them.',
                'Cited papers lacking rationale are negative ONLY for annotated evidence in the cited abstract.',
                'SciFact dev repeatedly influenced previous SplotDB decisions. Exploratory metrics, not a blind test.',
                'This is a retrieval + document ranking + sentence selection + classification pipeline; it does not establish scientific truth.',
                'Detectors trained on whole abstracts may behave differently on selected snippets. This pipeline uses full abstract detection.',
                'Model outputs are not calibrated truth probabilities.',
                'The verification metric evaluates only known annotated positive docs and may miss valid evidence not labeled in SciFact.'
            ]}
        (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print('\nEND-TO-END EXPLORATORY RESULTS',flush=True)
        print(f'Judged retrieved pairs: {len(judged)} / {len(verified)}; unjudged: {len(verified)-len(judged)}',flush=True)
        for key in ('rrf_gold_positive_claim_hit_at10','medcpt_gold_positive_claim_hit_at10'):
            print(f'  {key}: {summary["retrieval"][key]}',flush=True)
        print(f'Joint annotated claim success: {summary["joint_annotated_positive_claim_success_at_top_docs"]}',flush=True)
        for name,metric in summary['judged_subset_only'].items():
            if metric:
                print(f'  {name}: n={metric["n"]} accuracy={metric["accuracy"]:.4f} '
                      f'macro-F1={metric["macro_f1"]:.4f} false SUPPORT={metric["false_support"]}',flush=True)
        print(f'Output: {out}',flush=True)
    finally:
        for suffix in ('','-wal','-shm'):
            p=Path(str(snapshot)+suffix)
            if p.exists(): p.unlink()


if __name__=='__main__':
    main()
