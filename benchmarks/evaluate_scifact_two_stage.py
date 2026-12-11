#!/usr/bin/env python3
"""Compare SplotDB two-stage detector -> stance with original 3-way stance head.

Uses known SciFact citation pairs (not end-to-end retrieval). Gold labels are
used only for evaluation; all predictions are produced without seeing gold.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from scifact_detection_common import (
    DEFAULT_DATA_DIR, DEFAULT_STANCE_MODEL, binary_metrics, binary_scores_from_nli_probs,
    fuse_two_stage, load_nli, make_abstract_pairs, multiclass_metrics,
    pick_device, predict_probabilities, read_jsonl, stance_argmax,
)


def run():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',type=Path,required=True,help='Folder produced by train_scifact_evidence_detector.py')
    ap.add_argument('--data-dir',type=Path,default=DEFAULT_DATA_DIR)
    ap.add_argument('--stance-model',default=DEFAULT_STANCE_MODEL)
    ap.add_argument('--split',choices=('holdout','dev'),default='holdout')
    ap.add_argument('--device',choices=('auto','mps','cpu','cuda'),default='auto')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-length',type=int,default=256)
    ap.add_argument('--threshold',type=float,default=0.5,help='Fixed a priori; do not tune on dev')
    ap.add_argument('--output',type=Path,default=None)
    args=ap.parse_args()
    if not 0<=args.threshold<=1 or args.batch_size<=0 or args.max_length<64:
        ap.error('Threshold must lie in [0,1], batch-size>=1 and max-length>=64')
    detector_path=args.run_dir/'best_model'
    if not (detector_path/'config.json').is_file():
        ap.error(f'Detector missing: {detector_path}/config.json')
    split_data_path=args.run_dir/'split.json'
    if args.split=='holdout':
        if not split_data_path.is_file(): ap.error(f'Missing {split_data_path}')
        split_data=json.loads(split_data_path.read_text(encoding='utf-8'))
        ids=set(map(int,split_data['holdout_claim_ids']))
        claims=[r for r in read_jsonl(args.data_dir/'claims_train.jsonl') if int(r['id']) in ids]
        if len(claims)!=len(ids): raise ValueError('Mismatch between holdout claims and current SciFact training file')
    else:
        claims=read_jsonl(args.data_dir/'claims_dev.jsonl')
    records,audit=make_abstract_pairs(claims,read_jsonl(args.data_dir/'corpus.jsonl'))
    if not records: raise ValueError('No valid evaluation pairs')
    print(f'Split={args.split}; claims={len(claims)}; known pairs={len(records)}; audit={audit}',flush=True)
    print('Loading separate binary detector ...',flush=True)
    dev=pick_device(args.device)
    detector,det_tok=load_nli(detector_path,dev)
    det_probs=predict_probabilities(detector,det_tok,records,dev,args.batch_size,args.max_length)
    p_evidence=binary_scores_from_nli_probs(det_probs)
    # Free model before loading stance; important on Macs with limited unified RAM.
    del detector,det_tok
    import gc
    gc.collect()
    if dev=='mps':
        import torch
        torch.mps.empty_cache()
    print('Loading existing SUPPORT/REFUTE stance checkpoint ...',flush=True)
    stance,stance_tok=load_nli(args.stance_model,dev)
    stance_probs=predict_probabilities(stance,stance_tok,records,dev,args.batch_size,args.max_length)
    del stance,stance_tok
    gc.collect()

    gold=[r['gold'] for r in records]
    gold_bin=[r['binary_gold'] for r in records]
    pred_bin=[int(p>=args.threshold) for p in p_evidence]
    pred_threeway=[stance_argmax(*p) for p in stance_probs]
    pred_combined=[fuse_two_stage(e,s[1],s[0],args.threshold) for e,s in zip(p_evidence,stance_probs)]
    detector_metrics=binary_metrics(gold_bin,pred_bin)
    original_metrics=multiclass_metrics(gold,pred_threeway)
    combined_metrics=multiclass_metrics(gold,pred_combined)
    print(f'DETECTOR: accuracy={detector_metrics["accuracy"]:.4f}; macro-F1={detector_metrics["macro_f1"]:.4f}; '
          f'sensitivity={detector_metrics["recall_evidence"]:.4f}; specificity={detector_metrics["specificity_no_evidence"]:.4f}',flush=True)
    print(f'STANCE-ONLY: accuracy={original_metrics["accuracy"]:.4f}; macro-F1={original_metrics["macro_f1"]:.4f}; '
          f'false_support={original_metrics["false_support_total"]}',flush=True)
    print(f'TWO-STAGE: accuracy={combined_metrics["accuracy"]:.4f}; macro-F1={combined_metrics["macro_f1"]:.4f}; '
          f'false_support={combined_metrics["false_support_total"]}',flush=True)
    for label in ('SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE'):
        print(f'  {label}: stance_only F1={original_metrics["per_class"][label]["f1"]:.4f}; '
              f'two_stage F1={combined_metrics["per_class"][label]["f1"]:.4f}',flush=True)

    out=args.output or Path('runs')/f'scifact_two_stage_{args.split}_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Output directory not empty: {out}')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'per_pair.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['claim_id','doc_id','gold','source','p_evidence_uncalibrated','p_support_stance','p_refute_stance',
                    'p_neutral_stance','prediction_stance_only','prediction_two_stage','correct_stance_only','correct_two_stage','claim'])
        for row,p_det,p_s,orig,combined in zip(records,p_evidence,stance_probs,pred_threeway,pred_combined):
            w.writerow([row['claim_id'],row['doc_id'],row['gold'],row['source'],f'{p_det:.8f}',
                        f'{p_s[1]:.8f}',f'{p_s[0]:.8f}',f'{p_s[2]:.8f}',orig,combined,
                        int(orig==row['gold']),int(combined==row['gold']),row['claim']])
    summary={
        'split':args.split,'claims':len(claims),'known_pairs':len(records),'audit':audit,
        'detector':str(detector_path),'stance_model':str(args.stance_model),
        'threshold':args.threshold,'max_length':args.max_length,'batch_size':args.batch_size,
        'binary_detector':detector_metrics,'stance_only':original_metrics,'two_stage':combined_metrics,
        'macrof1_change_two_stage_minus_stance_only':combined_metrics['macro_f1']-original_metrics['macro_f1'],
        'limitations':[
            'Predictions use known cited claim-document pairs, not retrieved unknown documents.',
            'The detector is trained on cited-abstract annotation status, not global truth.',
            'The earlier stance model was selected using the same internal holdout; combined holdout results are not independent.',
            'SciFact dev has been repeatedly explored in prior SplotDB iterations.',
            'Uncalibrated model outputs must not be presented as certainty of biomedical truth.',
        ]
    }
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Saved to: {out}',flush=True)


if __name__=='__main__': run()
