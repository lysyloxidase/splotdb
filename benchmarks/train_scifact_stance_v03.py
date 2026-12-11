#!/usr/bin/env python3
"""Fine-tune SciFact SUPPORT/REFUTE using gold rationale groups (research-only).

Strict claim-grouped train/validation/internal-test splits; test is evaluated
ONLY AFTER best checkpoint is frozen on validation. No SciFact dev fitting.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from scifact_stance_v03_common import (
    DATA,MODEL,LABELS,binary_metrics,device_name,load_jsonl,make_gold_rationales,
    probabilities,split_examples,three_way_claim_split,validate_head,write_csv)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir',type=Path,default=DATA)
    ap.add_argument('--model',default=MODEL)
    ap.add_argument('--epochs',type=int,default=3)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-length',type=int,default=256)
    ap.add_argument('--learning-rate',type=float,default=2e-5)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--device',choices=['auto','mps','cpu','cuda'],default='auto')
    ap.add_argument('--limit-claims',type=int,default=0,help='Smoke test only')
    ap.add_argument('--dry-run',action='store_true')
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.max_length<64 or args.limit_claims<0:
        ap.error('Invalid training parameters')
    train_path=args.data_dir/'claims_train.jsonl'; corpus_path=args.data_dir/'corpus.jsonl'
    claims=load_jsonl(train_path)
    if args.limit_claims: claims=claims[:args.limit_claims]
    corpus=load_jsonl(corpus_path)
    ex,audit=make_gold_rationales(claims,corpus)
    splits=three_way_claim_split([x['id'] for x in claims],seed=args.seed)
    items=split_examples(ex,splits)
    for name in ('train','validation','test'):
        print(f'{name}: all_claim_ids={len(splits[name])}, examples={len(items[name])}, '
              f'labels={dict(Counter(x["gold"] for x in items[name]))}',flush=True)
        if not items[name] or len(set(x['gold'] for x in items[name]))<2:
            raise SystemExit('Empty/missing label in partition; choose another seed or use full train set')
    print('Gold rationale audit:',json.dumps(audit,sort_keys=True),flush=True)
    print('Only SciFact train used; dev/test untouched.',flush=True)
    if args.dry_run:
        print('DRY-RUN: no model load or writes. Example:', {k:v for k,v in ex[0].items() if k!='premise'})
        print('rationale:',ex[0]['premise'][:300]);return

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    random.seed(args.seed);torch.manual_seed(args.seed)
    dev=device_name(args.device)
    print(f'Loading {args.model} on {dev}',flush=True)
    tokenizer=AutoTokenizer.from_pretrained(args.model)
    model=AutoModelForSequenceClassification.from_pretrained(args.model)
    validate_head(model);model.to(dev)
    out=args.output or Path('runs')/f'scifact_stance_v03_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists(): raise FileExistsError(f'Refusing to overwrite: {out}')
    out.mkdir(parents=True)
    ids={name:sorted(v) for name,v in splits.items()}
    (out/'splits.json').write_text(json.dumps(ids,indent=2),encoding='utf-8')

    def metrics_for(rows):
        probs=probabilities(model,tokenizer,rows,dev,args.batch_size,args.max_length)
        pred=[LABELS[0] if p[0]>p[1] else LABELS[1] for p in probs]
        scores=binary_metrics([x['gold'] for x in rows],pred)
        return scores,probs,pred

    baseline_val,_,_=metrics_for(items['validation'])
    print(f'Zero-shot (validation): macro-F1={baseline_val["macro_f1"]:.4f}',flush=True)

    def collate(batch):
        tensors=tokenizer([r['premise'] for r in batch],[r['claim'] for r in batch],
            max_length=args.max_length,padding=True,truncation='only_first',return_tensors='pt')
        tensors['labels']=torch.tensor([r['label_id'] for r in batch],dtype=torch.long)
        return tensors

    loader=DataLoader(items['train'],batch_size=args.batch_size,shuffle=True,collate_fn=collate,
                      generator=torch.Generator().manual_seed(args.seed))
    optim=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=.01)
    best=-1.;best_epoch=None;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();total=0.;count=0
        for i,batch in enumerate(loader,1):
            labels=batch.pop('labels').to(dev)
            inputs={k:v.to(dev) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            # Keep original NLI contradiction/entailment head; do not use neutral logit.
            logits=model(**inputs).logits.float()[:,:2]
            loss=torch.nn.functional.cross_entropy(logits,labels)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=loss.item()*len(labels);count+=len(labels)
            if i%25==0:print(f'  epoch {epoch}: {i}/{len(loader)} batches',flush=True)
        score,probs,pred=metrics_for(items['validation'])
        history.append({'epoch':epoch,'loss':total/count,'validation':score})
        print(f'Epoch {epoch}: loss={total/count:.4f}, validation macro-F1={score["macro_f1"]:.4f}, '
              f'REFUTE recall={score["recall"]["REFUTE"]:.4f}, REFUTE->SUPPORT={score["refute_as_support"]}',flush=True)
        if score['macro_f1']>best:
            best=score['macro_f1'];best_epoch=epoch
            path=out/'best_model';model.save_pretrained(path,safe_serialization=True)
            tokenizer.save_pretrained(path)
            print('  Saved best checkpoint',flush=True)

    print('Best checkpoint fixed using VALIDATION. Starting one-time internal TEST...',flush=True)
    import gc
    del model, optim, loader
    gc.collect()
    if dev=='mps':torch.mps.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(str(out/'best_model')).to(dev)
    validate_head(model)
    test_metrics,test_probs,test_pred=metrics_for(items['test'])
    write_csv(out/'internal_test.csv',[
        {'claim_id':r['claim_id'],'doc_id':r['doc_id'],'sentence_ids':json.dumps(r['sentence_ids']),
        'gold':r['gold'],'predicted':p,'p_refute_uncalibrated':f'{prob[0]:.8f}',
        'p_support_uncalibrated':f'{prob[1]:.8f}','claim':r['claim'],'rationale':r['premise']}
        for r,prob,p in zip(items['test'],test_probs,test_pred)],
        ['claim_id','doc_id','sentence_ids','gold','predicted','p_refute_uncalibrated','p_support_uncalibrated','claim','rationale'])
    summary={'scope':'rationale-only conditional stance SUPPORT/REFUTE','model':args.model,
      'args':{k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()},
      'audit':audit,'splits':{k:{'all_claims':len(v),'rationale_groups':len(items[k]),
        'label_counts':dict(Counter(r['gold'] for r in items[k]))} for k,v in splits.items()},
      'data_sha256':{'claims_train':file_hash(train_path),'corpus':file_hash(corpus_path)},
      'checkpoint':str(out/'best_model'),'best_epoch':best_epoch,
      'zero_shot_validation':baseline_val,'validation_history':history,'internal_test':test_metrics,
      'caveats':['Internal test is only held out from THIS training; repeated project-wide experiments may influence design.',
      'The input is GOLD evidence rationale, not automatically selected sentences.',
      'Zero-shot probabilities are NOT calibrated; labels are conditional on evidence being present.',
      'SciFact dev is not used for model choice, training or checkpoint selection.',
      'This model does not establish biomedical truth, and lacks a NO_EVIDENCE class.']}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'INTERNAL TEST: n={test_metrics["n"]}, accuracy={test_metrics["accuracy"]:.4f}, '
          f'macro-F1={test_metrics["macro_f1"]:.4f}, REFUTE recall={test_metrics["recall"]["REFUTE"]:.4f}, '
          f'REFUTE->SUPPORT={test_metrics["refute_as_support"]}',flush=True)
    print(f'Output: {out}',flush=True)

if __name__=='__main__':main()
