#!/usr/bin/env python3
"""Read-only matched-pair comparison on frozen E2E Top-5 predictions.

Rescores THE SAME selected_text snippets with v0.3 stance. Existing detector
scores, retrieval, document order, and sentence selection remain unchanged.
The SciFact dev E2E results are exploratory, not blind test results.
"""
from __future__ import annotations
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from scifact_stance_v03_common import (
  DATA,MODEL,choose_new,device_name,eval_e2e,load_jsonl,probabilities,
  validate_head,write_csv)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--per-doc',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True,help='Best model from train_scifact_stance_v03.py')
    ap.add_argument('--claims',type=Path,default=DATA/'claims_dev.jsonl')
    ap.add_argument('--confidence-threshold',type=float,default=.8,help='Fixed a priori, NOT tuned on SciFact dev')
    ap.add_argument('--evidence-gate',type=float,default=.5)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-length',type=int,default=256)
    ap.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if not (0.5 <= args.confidence_threshold <= 1 and 0 <= args.evidence_gate <= 1):
        ap.error('Threshold outside expected bounds')
    if not (args.per_doc.is_file() and (args.model/'config.json').is_file()):
        ap.error('Missing E2E per_doc.csv or stance model/config.json')
    with args.per_doc.open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    needed={'claim_id','doc_id','gold','claim','selected_text','pred_two_stage','p_evidence_uncalibrated'}
    if not rows or needed-set(rows[0]): ap.error(f'Input CSV missing: {needed-set(rows[0]) if rows else "rows"}')
    for r in rows:
        if not r['selected_text'].strip():
            raise ValueError(f'Empty selected_text at claim {r["claim_id"]}, doc {r["doc_id"]}')
    dev_claims=load_jsonl(args.claims)
    annotated_claims={int(x['id']) for x in dev_claims if any(x.get('evidence',{}).values())}
    print(f'Frozen E2E rows={len(rows)}, annotated claims={len(annotated_claims)}',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    dev=device_name(args.device)
    model=AutoModelForSequenceClassification.from_pretrained(str(args.model)).to(dev)
    validate_head(model)
    tok=AutoTokenizer.from_pretrained(str(args.model))
    features=[{'premise':r['selected_text'],'claim':r['claim']} for r in rows]
    probs=probabilities(model,tok,features,dev,args.batch_size,args.max_length)
    outputs=[];baseline=[];forced=[];abstained=[]
    for r,pr in zip(rows,probs):
        p_det=float(r['p_evidence_uncalibrated'])
        p_refute,p_support=pr
        original=r['pred_two_stage']
        p_forced=choose_new(p_det,p_refute,p_support,threshold=.5,gate=args.evidence_gate)
        p_abstain=choose_new(p_det,p_refute,p_support,threshold=args.confidence_threshold,gate=args.evidence_gate)
        baseline.append(original);forced.append(p_forced);abstained.append(p_abstain)
        outputs.append({'claim_id':r['claim_id'],'doc_id':r['doc_id'],'rank':r.get('rank',''),
         'gold':r['gold'],'baseline':original,'new_forced':p_forced,'new_abstain':p_abstain,
         'p_evidence_existing':f'{p_det:.7f}',
         'p_refute_new_uncalibrated':f'{p_refute:.7f}',
         'p_support_new_uncalibrated':f'{p_support:.7f}',
         'claim':r['claim'],'selected_text':r['selected_text']})
    result={name:eval_e2e(rows,pred,annotated_claims) for name,pred in
         [('baseline',baseline),('new_forced',forced),('new_abstain',abstained)]}
    for name,d in result.items():
        print(f'{name}: judged SUP precision={d["support_precision_judged"]}, '
              f'REFUTE recall={d["recall_refute_judged"]}, wrong SUPPORT={d["false_support_judged"]}, '
              f'REFUTE->SUPPORT={d["refute_as_support_judged"]}, '
              f'claim success={d["success_annotated_claims"]}/{d["annotated_claims_denominator"]}, '
              f'coverage={d["coverage_judged"]:.3f}',flush=True)
    out=args.output or Path('runs')/f'scifact_stance_e2e_v03_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists(): raise FileExistsError(f'Refusing to overwrite: {out}')
    out.mkdir(parents=True)
    write_csv(out/'per_doc.csv',outputs,list(outputs[0]))
    summary={'experiment':'matched Top-5 same document/snippet re-scoring; classification component change only',
      'model':str(args.model),'input':str(args.per_doc),
      'settings':{'confidence_threshold':args.confidence_threshold,'evidence_gate':args.evidence_gate,
                  'max_length':args.max_length,'batch_size':args.batch_size},'results':result,
      'limitations':['Repeatedly explored SciFact dev: exploratory only, DO NOT optimize thresholds here.',
       'Most retrieved pairs have no judgments; support precision uses judged subset only.',
       'Unjudged is NOT false and not sufficient evidence; abstention does not imply lack of truth.',
       'Confidence is uncalibrated conditional stance probability, not biomedical certainty.',
       'Same saved candidate ranking and sentence selection; no fresh retrieval, no DB modification.',
       'Gold success is existence of at least one correct labeled document, not claim-level factual correctness.']}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Output:',out,flush=True)

if __name__=='__main__':main()
