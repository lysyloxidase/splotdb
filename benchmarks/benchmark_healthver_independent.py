#!/usr/bin/env python3
"""Freeze SciFact models; evaluate on external HealthVer test claim/ABSTRACT pairs.

No training, no database modifications, no threshold selection from HealthVer labels.
Retrieval is ORACLE-GIVEN by HealthVer, so this is NOT full SplotDB E2E.
No remote dataset Python code is executed.
"""
from __future__ import annotations

import argparse
import gc
import json
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path

from healthver_independent_common import (
    URL, choose_sentences, classification_metrics, exact_mcnemar, new_stage,
    prepare_pairs, read_healthver_archive, sha256_file, two_stage, write_csv)

OLD = 'runs/scifact_evidence_train_20261114_185020/best_model'
NEW = 'runs/scifact_stance_v03_20261122_163901/best_model'
DETECTOR = 'runs/scifact_detection_train_20261114_220614/best_model'


def select_device(req,torch):
    if req=='auto': return 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    if req=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('Apple MPS unavailable')
    if req=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    return req


def score_nli(model,tok,torch,records,device,batch_size,max_length):
    """Original model head order: CONTRADICTION, ENTAILMENT, NEUTRAL."""
    model.eval()
    result=[]
    with torch.inference_mode():
        for start in range(0,len(records),batch_size):
            batch=records[start:start+batch_size]
            encoded=tok([r['premise'] for r in batch],[r['claim'] for r in batch],
                        padding=True,truncation='only_first',max_length=max_length,return_tensors='pt')
            encoded={k:v.to(device) for k,v in encoded.items()}
            probs=torch.softmax(model(**encoded).logits.float(),dim=-1)
            result.extend(probs.cpu().tolist())
            if len(records)>100 and (start//batch_size)%50==0:
                print(f'    scored {min(start+len(batch),len(records))}/{len(records)}',flush=True)
    return result


def model_load(path,device):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok=AutoTokenizer.from_pretrained(str(path))
    mdl=AutoModelForSequenceClassification.from_pretrained(str(path)).to(device).eval()
    labels={int(k):str(v).lower() for k,v in mdl.config.id2label.items()}
    if labels != {0:'contradiction',1:'entailment',2:'neutral'}:
        raise ValueError(f'Unexpected NLI mapping for {path}: {labels}')
    return mdl,tok


def model_free(model,tok,torch,device):
    del model,tok
    gc.collect()
    if device=='mps': torch.mps.empty_cache()
    if device=='cuda': torch.cuda.empty_cache()


def fetch_archive(path,url=URL):
    if path.exists(): return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.partial')
    if temp.exists(): temp.unlink()
    print('Downloading original HealthVer via MultiVerS public archive...',flush=True)
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'SplotDB-independent-benchmark/0.1'}),timeout=120) as r, open(temp,'wb') as f:
            while True:
                c=r.read(1024*1024)
                if not c: break
                f.write(c)
        temp.rename(path)
    except Exception as exc:
        if temp.exists(): temp.unlink()
        raise RuntimeError(f'HealthVer download failed: {exc}. Manually obtain original archive from {url} and use --archive PATH.') from exc


def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,default=Path('data/healthver_independent/data.tar.gz'))
    ap.add_argument('--old-model',type=Path,default=Path(OLD))
    ap.add_argument('--new-model',type=Path,default=Path(NEW))
    ap.add_argument('--detector',type=Path,default=Path(DETECTOR))
    ap.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-length',type=int,default=256)
    ap.add_argument('--evidence-gate',type=float,default=.5)
    ap.add_argument('--confidence',type=float,default=.8)
    ap.add_argument('--sentences',type=int,default=3)
    ap.add_argument('--prepare-only',action='store_true',help='Download/parse metadata; no model execution or gold performance report')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.batch_size<1 or args.max_length<64 or args.sentences<1:
        ap.error('batch-size>=1, max-length>=64, sentences>=1')
    if not (0<=args.evidence_gate<=1 and .5<=args.confidence<=1):
        ap.error('thresholds outside valid range')
    fetch_archive(args.archive)
    claims, corpus=read_healthver_archive(args.archive,'test')
    docs, gold=prepare_pairs(claims,corpus)
    print(f'HealthVer external test: {len(claims)} claims, {len(docs)} known claim-abstract pairs; corpus={len(corpus)} docs',flush=True)
    print('Gold labels are strictly excluded from selection and inference.',flush=True)
    if args.prepare_only:
        print('PREPARE ONLY. No model loaded, no predictions, no test metrics.',flush=True)
        return
    for path in [args.old_model,args.new_model,args.detector]:
        if not (path/'config.json').is_file():
            raise FileNotFoundError(f'Missing local checkpoint: {path}')
    out=args.output or Path('runs')/f'healthver_independent_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists(): raise FileExistsError(f'Output already exists: {out}')
    out.mkdir(parents=True)
    import torch
    device=select_device(args.device,torch)
    print('Frozen older stance: selecting sentences and predicting...',flush=True)
    old,tok=model_load(args.old_model,device)
    sent_records=[];positions=[]
    for i,d in enumerate(docs):
        for j,txt in enumerate(d['sentences']):
            if txt.strip():
                sent_records.append({'premise':txt,'claim':d['claim']})
                positions.append((i,j))
    sent_probs=score_nli(old,tok,torch,sent_records,device,args.batch_size,args.max_length)
    by_doc=[[] for _ in docs]
    for (i,j),p in zip(positions,sent_probs): by_doc[i].append((j,p))
    for i,d in enumerate(docs):
        chosen=choose_sentences([p for _,p in by_doc[i]],args.sentences)
        ids=sorted(by_doc[i][j][0] for j in chosen)
        d['selected_ids']=ids
        d['selected_text']=' '.join(d['sentences'][j] for j in ids)
    snippets=[{'premise':d['selected_text'],'claim':d['claim']} for d in docs]
    abstracts=[{'premise':d['abstract'],'claim':d['claim']} for d in docs]
    old_selected=score_nli(old,tok,torch,snippets,device,args.batch_size,args.max_length)
    old_full=score_nli(old,tok,torch,abstracts,device,args.batch_size,args.max_length)
    model_free(old,tok,torch,device);del old,tok

    print('Frozen detector: scoring full abstracts...',flush=True)
    det,tok=model_load(args.detector,device)
    det_probs=score_nli(det,tok,torch,abstracts,device,args.batch_size,args.max_length)
    p_evidence=[p[0]+p[1] for p in det_probs]
    model_free(det,tok,torch,device);del det,tok

    print('New stance v0.3: scoring the SAME snippets and abstracts...',flush=True)
    new,tok=model_load(args.new_model,device)
    new_selected=score_nli(new,tok,torch,snippets,device,args.batch_size,args.max_length)
    new_full=score_nli(new,tok,torch,abstracts,device,args.batch_size,args.max_length)
    model_free(new,tok,torch,device);del new,tok
    # v0.3 was trained using a TWO-label cross-entropy on the first two NLI
    # logits; the third neutral logit was NOT calibrated for v0.3 inference.
    # Renormalize first two scores to match its training/evaluation procedure.
    def to_cond(p):
        denom=p[0]+p[1]
        if denom<=0: raise RuntimeError('Zero conditional stance mass')
        return (p[0]/denom,p[1]/denom)
    preds={
      'old_selected':[two_stage(pe,st,args.evidence_gate) for pe,st in zip(p_evidence,old_selected)],
      'new_selected':[new_stage(pe,to_cond(p),args.evidence_gate,.5) for pe,p in zip(p_evidence,new_selected)],
      'new_selected_uncertain':[new_stage(pe,to_cond(p),args.evidence_gate,args.confidence) for pe,p in zip(p_evidence,new_selected)],
      'old_full':[two_stage(pe,st,args.evidence_gate) for pe,st in zip(p_evidence,old_full)],
      'new_full':[new_stage(pe,to_cond(p),args.evidence_gate,.5) for pe,p in zip(p_evidence,new_full)],
    }
    metrics={k:classification_metrics(gold,v) for k,v in preds.items()}
    paired={
        'old_vs_new_selected': exact_mcnemar(gold,preds['old_selected'],preds['new_selected']),
        'old_vs_new_full': exact_mcnemar(gold,preds['old_full'],preds['new_full'])}
    per_pair=[]
    for i,d in enumerate(docs):
        ps=to_cond(new_selected[i]);pf=to_cond(new_full[i])
        per_pair.append({'claim_id':d['claim_id'],'doc_id':d['doc_id'],'gold':gold[i],
          'old_selected':preds['old_selected'][i],'new_selected':preds['new_selected'][i],
          'new_uncertain':preds['new_selected_uncertain'][i],
          'old_full':preds['old_full'][i],'new_full':preds['new_full'][i],
          'p_evidence_uncalibrated':f'{p_evidence[i]:.7f}',
          'p_support_new_conditional':f'{ps[1]:.7f}',
          'p_refute_new_conditional':f'{ps[0]:.7f}',
          'p_support_new_full_conditional':f'{pf[1]:.7f}',
          'p_support_old_3way':f'{old_selected[i][1]:.7f}',
          'p_refute_old_3way':f'{old_selected[i][0]:.7f}',
          'selected_sentence_ids':json.dumps(d['selected_ids']),
          'claim':d['claim'],'title':d['title'],'selected_text':d['selected_text'],'abstract':d['abstract']})
    write_csv(out/'per_pair.csv',per_pair)
    manifest={'benchmark':'HealthVer MultiVerS (external; given claim+abstract; no retrieval)',
       'split':'test','pairs':len(docs),'unique_claim_ids':len(set(d['claim_id'] for d in docs)),
       'archive_path':str(args.archive),'archive_sha256':sha256_file(args.archive),
       'checkpoints':{'old':str(args.old_model),'new':str(args.new_model),'detector':str(args.detector)},
       'checkpoint_hashes':{
          name: sha256_file(path/'model.safetensors') if (path/'model.safetensors').exists() else None
          for name,path in [('old',args.old_model),('new',args.new_model),('detector',args.detector)]},
       'device':device,'max_length':args.max_length,'batch_size':args.batch_size,
       'sentences':args.sentences,'evidence_gate_fixed':args.evidence_gate,'confidence_fixed':args.confidence,
       'results':metrics,'paired_tests':paired,
       'limitations':[
         'Claim/abstract pairs are GIVEN; this does NOT test SplotDB retrieval or end-to-end open-corpus verification.',
         'HealthVer NEI means cited abstract with no annotated evidence, NOT biomedical falsity.',
         'Scores are not calibrated truth probabilities.',
         'The confidence threshold was fixed beforehand; do not tune it on test results.',
         'All evaluated pairs come from HealthVer test, external to SciFact; possible source-document overlaps are not ruled out.',
         'Model selection and selection rule were influenced by repeated SciFact exploration.',
         'HealthVer is primarily public-health/COVID oriented; generalizability beyond this scope remains unknown.',
         'License: HealthVer cc-by-nc-2.0; comply with its terms before reuse.']}
    (out/'summary.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nFROZEN EXTERNAL TEST — HEALTHVER (CLAIM+ABSTRACT, NO RETRIEVAL)',flush=True)
    for key in ('old_selected','new_selected','new_selected_uncertain','old_full','new_full'):
        m=metrics[key]
        print(f'  {key}: n={m["n"]} acc={m["accuracy_all_with_uncertain_counted_wrong"]:.4f} macro-F1={m["macro_f1_all_with_uncertain_counted_wrong"]:.4f} '
              f'SUPPORT precision={m["support_precision"]} REFUTE recall={m["refute_recall"]} '
              f'REFUTE->SUPPORT={m["refute_as_support"]} coverage={m["coverage"]:.3f}',flush=True)
    print('  McNemar selected:',paired['old_vs_new_selected'],flush=True)
    print('Saved to',out,flush=True)

if __name__=='__main__': run()
