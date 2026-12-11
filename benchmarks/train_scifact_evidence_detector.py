#!/usr/bin/env python3
"""Train a separate BINARY evidence detector on official SciFact training claims.

Only claim-cited-abstract pairs, no unrelated/hard-negative external articles.
Evidence detection = annotated rationale exists for cited abstract; does not
establish that a claim is globally supported/refuted by the literature.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from scifact_detection_common import (
    BASE_MODEL, DEFAULT_DATA_DIR, binary_logits_from_nli,
    binary_metrics, binary_scores_from_nli_probs, load_nli, make_abstract_pairs,
    pick_device, predict_probabilities, read_jsonl, split_by_claim,
)


def write_csv(path, rows, p_values):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['claim_id','doc_id','gold','source','p_evidence_uncalibrated','pred_evidence','claim'])
        for row,p in zip(rows,p_values):
            writer.writerow([row['claim_id'],row['doc_id'],row['gold'],row['source'],
                             f'{p:.8f}', int(p >= 0.5),row['claim']])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument('--model', default=BASE_MODEL, help='Pretrained 3-logit NLI checkpoint; do not use the stance fine-tuned checkpoint to start for split integrity')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--learning-rate', type=float, default=2e-5)
    ap.add_argument('--val-fraction', type=float, default=0.20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=('auto','mps','cpu','cuda'), default='auto')
    ap.add_argument('--limit-claims', type=int, default=0, help='Only for smoke test; 0 = all 809')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--output', type=Path, default=None)
    args = ap.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 64 or args.limit_claims < 0:
        ap.error('epochs/batch-size positive, max-length>=64, limit-claims>=0')
    if args.model == 'runs/scifact_evidence_train_20261114_185020/best_model':
        ap.error('Do not initialize detector from stance fine-tuned model: it was selected on the same holdout.')

    all_claims = read_jsonl(args.data_dir/'claims_train.jsonl')
    if args.limit_claims: all_claims = all_claims[:args.limit_claims]
    pairs,audit = make_abstract_pairs(all_claims, read_jsonl(args.data_dir/'corpus.jsonl'))
    train,holdout,holdout_ids = split_by_claim(pairs,args.val_fraction,args.seed)
    if any(not any(r['binary_gold'] == label for r in group) for group in (train,holdout) for label in (0,1)):
        ap.error('Train/holdout split must contain both classes; increase --limit-claims')
    print(f'SciFact claims={len(all_claims)}; pairs={len(pairs)}; audit={json.dumps(audit,ensure_ascii=False)}')
    for name,group in [('train',train),('holdout',holdout)]:
        print(f'{name}: claims={len({r["claim_id"] for r in group})}; pairs={len(group)}; '
              f'EVIDENCE={sum(r["binary_gold"] for r in group)}; NO_EVIDENCE={sum(not r["binary_gold"] for r in group)}')
    if args.dry_run:
        print('DRY RUN. No training, model download or database writes.')
        return

    import torch
    from torch.utils.data import DataLoader
    seed=args.seed
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device=pick_device(args.device)
    print(f'Loading initial NLI model: {args.model}; device={device}',flush=True)
    model,tokenizer=load_nli(args.model,device)
    output = args.output or Path('runs')/f'scifact_detection_train_{datetime.now():%Y%m%d_%H%M%S}'
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory not empty: {output}')
    output.mkdir(parents=True,exist_ok=True)
    (output/'split.json').write_text(json.dumps({
        'seed': seed, 'val_fraction': args.val_fraction,
        'train_claim_ids': sorted({r['claim_id'] for r in train}),
        'holdout_claim_ids': holdout_ids,
        'comment': 'Split matches earlier SplotDB stance trainer seed=42, val-fraction=0.20 when using all 809 claims.'
    },indent=2),encoding='utf-8')

    def check(group):
        p = binary_scores_from_nli_probs(predict_probabilities(model,tokenizer,group,device,args.batch_size,args.max_length))
        m = binary_metrics([r['binary_gold'] for r in group],[int(x>=0.5) for x in p])
        return m,p

    baseline,ps=check(holdout)
    print(f'BASELINE holdout: accuracy={baseline["accuracy"]:.4f}; macro-F1={baseline["macro_f1"]:.4f}; '
          f'sensitivity={baseline["recall_evidence"]:.4f}; specificity={baseline["specificity_no_evidence"]:.4f}',flush=True)
    write_csv(output/'holdout_baseline.csv',holdout,ps)

    def collate(batch):
        enc=tokenizer([r['premise'] for r in batch],[r['claim'] for r in batch],
                      truncation='only_first',padding=True,max_length=args.max_length,return_tensors='pt')
        enc['labels']=torch.tensor([r['binary_gold'] for r in batch],dtype=torch.long)
        return enc
    gen=torch.Generator().manual_seed(seed)
    loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,collate_fn=collate,generator=gen)
    optim=torch.optim.AdamW(model.parameters(),lr=args.learning_rate,weight_decay=0.01)
    best=-math.inf; best_epoch=None; history=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        total_loss,total_n=0.0,0
        for step,batch in enumerate(loader,1):
            gold=batch.pop('labels').to(device)
            x={k:v.to(device) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            nli_logits=model(**x).logits.float()
            binary_logits=binary_logits_from_nli(nli_logits)
            loss=torch.nn.functional.cross_entropy(binary_logits,gold)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optim.step()
            total_loss+=loss.item()*gold.size(0)
            total_n+=gold.size(0)
            if step%25==0: print(f'  Epoch {epoch}/{args.epochs}: {step}/{len(loader)} batches',flush=True)
        val,p=check(holdout)
        loss_avg=total_loss/total_n
        history.append({'epoch':epoch,'train_loss':loss_avg,'holdout':val})
        print(f'Epoch {epoch}: train_loss={loss_avg:.4f}; holdout accuracy={val["accuracy"]:.4f}; '
              f'macro-F1={val["macro_f1"]:.4f}; sensitivity={val["recall_evidence"]:.4f}; '
              f'specificity={val["specificity_no_evidence"]:.4f}; FP={val["confusion"]["fp"]}; FN={val["confusion"]["fn"]}',flush=True)
        if val['macro_f1'] > best:
            best=val['macro_f1']; best_epoch=epoch
            checkpoint=output/'best_model'
            model.save_pretrained(checkpoint,safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            write_csv(output/'holdout_best.csv',holdout,p)
            print('  Saved best binary-detector checkpoint',flush=True)
    report={
        'training_task':'Binary detection of SciFact annotated evidence in cited abstracts',
        'labels':{'0':'NO_ANNOTATED_EVIDENCE','1':'ANNOTATED_EVIDENCE'},
        'probability_definition':'p_evidence=p_contradiction+p_entailment; NLI head was optimized with binary cross-entropy',
        'base_model':args.model,'checkpoint':str(output/'best_model'),
        'input_length':args.max_length,'batch_size':args.batch_size,'seed':seed,'val_fraction':args.val_fraction,
        'claims':len(all_claims),'audit':audit,'train_pairs':len(train),'holdout_pairs':len(holdout),
        'train_claims':len({r['claim_id'] for r in train}),'holdout_claims':len(holdout_ids),
        'baseline':baseline,'history':history,'best_epoch':best_epoch,'best_holdout_macro_f1':best,
        'limitations':[
            'A cited document with no annotated rationale is treated as a dataset-specific negative, not a globally false claim.',
            'The same internal holdout selects the best checkpoint; reported performance is optimistically biased.',
            'SciFact dev was examined in previous experiments; it is not a fresh blind test.',
            'The model works on gold known claim-document pairs, not automatically retrieved publications.',
            'Scores are uncalibrated and cannot be interpreted as clinical certainty.',
        ]
    }
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'FINISHED: {output}; best_epoch={best_epoch}; baseline_macroF1={baseline["macro_f1"]:.4f}; '
          f'best_macroF1={best:.4f}',flush=True)
    print('Next: evaluate same holdout with two-stage script; results exploratory only.',flush=True)


if __name__=='__main__': main()
