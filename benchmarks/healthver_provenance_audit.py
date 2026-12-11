#!/usr/bin/env python3
"""HealthVer gold-label PROVENANCE diagnostic, without retraining or relabeling.

MultiVerS/HealthVer benchmark's published HF builder assigns NEI for a cited
abstract lacking explicit SUPPORT/REFUTE evidence annotation. This tool retains
those original benchmark labels, annotates provenance, and produces stratified
metrics. Its outputs are exploratory; do not tune on HealthVer test labels.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

LABELS = {'SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE'}
PRED_FIELDS = ('old_selected', 'new_selected', 'new_uncertain')


def normalize(raw):
    value = str(raw).strip().upper()
    return {
        'SUPPORTS':'SUPPORT','SUPPORT':'SUPPORT',
        'REFUTES':'REFUTE','REFUTE':'REFUTE','CONTRADICT':'REFUTE',
        'NEI':'INSUFFICIENT_EVIDENCE','INSUFFICIENT_EVIDENCE':'INSUFFICIENT_EVIDENCE',
    }.get(value, value)


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    if not rows: return
    with open(path, 'w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()), extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)


def validate_predictions(rows):
    if not rows: raise ValueError('Empty prediction CSV')
    required = {'claim_id','doc_id','gold','p_evidence_uncalibrated',*PRED_FIELDS}
    for i, row in enumerate(rows):
        missing = required.difference(row)
        if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
        if normalize(row['gold']) not in LABELS:
            raise ValueError(f'Invalid gold at row {i}: {row["gold"]}')
        for field in PRED_FIELDS:
            if normalize(row[field]) not in LABELS | {'UNCERTAIN'}:
                raise ValueError(f'Invalid predicted {field} at row {i}')
        p = float(row['p_evidence_uncalibrated'])
        if not 0 <= p <= 1: raise ValueError('Out-of-range detector score')
    keys = [(str(r['claim_id']), str(r['doc_id'])) for r in rows]
    if len(keys) != len(set(keys)): raise ValueError('Duplicate claim-document pairs')


def load_archive_source_labels(archive):
    """Read native claims_test JSONL only; no third-party code execution.

    Returns map[(claim_id, doc_id)] = (benchmark_gold, provenance).
    """
    with tarfile.open(archive, 'r:gz') as tf:
        candidates = [m for m in tf.getmembers() if m.isfile() and
                      m.name.lstrip('./').endswith('data/healthver/claims_test.jsonl')]
        if len(candidates) != 1: raise ValueError('Exactly one HealthVer claims_test.jsonl expected')
        fp = tf.extractfile(candidates[0])
        if fp is None: raise ValueError('Cannot read claims_test.jsonl')
        claims = [json.loads(line) for line in fp if line.strip()]
    result = {}
    for claim in claims:
        cid = str(claim['id'])
        annotations = claim.get('evidence') or {}
        for doc in claim['doc_ids']:
            did = str(doc)
            key = (cid, did)
            if key in result: raise ValueError('Duplicate pair in source')
            if did in annotations or doc in annotations:
                groups = annotations.get(did, annotations.get(doc))
                if not isinstance(groups, list) or not groups:
                    raise ValueError(f'Invalid evidence groups for {key}')
                verdicts = {normalize(g['label']) for g in groups}
                if len(verdicts) != 1 or not verdicts.issubset({'SUPPORT','REFUTE'}):
                    raise ValueError(f'Ambiguous evidence labels for {key}: {verdicts}')
                result[key] = (verdicts.pop(), 'EXPLICIT_EVIDENCE')
            else:
                result[key] = ('INSUFFICIENT_EVIDENCE', 'CITED_NO_EVIDENCE_ANNOTATION')
    if not result: raise ValueError('No examples in archive')
    return result


def annotate_provenance(rows, source=None):
    """If archive absent, inferred provenance is marked as NOT VERIFIED.

    This inference is justified only for outputs produced by the bundled
    MultiVerS/HealthVer benchmark parser with the original default NEI rule.
    """
    keyed = {(str(r['claim_id']),str(r['doc_id'])):r for r in rows}
    if source is not None and set(keyed) != set(source):
        only_csv = len(set(keyed)-set(source)); only_source = len(set(source)-set(keyed))
        raise ValueError(f'Source and predictions disagree in pair identities: {only_csv} CSV-only, {only_source} source-only')
    result=[]
    for key,row in keyed.items():
        gold=normalize(row['gold'])
        if source is None:
            provenance = ('EXPLICIT_EVIDENCE' if gold in ('SUPPORT','REFUTE')
                          else 'CITED_NO_EVIDENCE_ANNOTATION')
            verified = 'NO_INFERRED_FROM_BENCHMARK_PARSER'
        else:
            source_gold,provenance=source[key]
            if source_gold != gold:
                raise ValueError(f'Gold mismatch at {key}: {gold} vs source {source_gold}')
            verified='YES_MATCHED_UPSTREAM_ARCHIVE'
        result.append({**row, 'gold':gold, 'source_label_provenance':provenance,
                       'source_verification':verified})
    return result


def metrics(rows, field):
    """Compute descriptive metrics. NULL denotes an unavailable denominator."""
    n=len(rows)
    if not n: return {'n':0}
    support=[r for r in rows if normalize(r['gold'])=='SUPPORT']
    refute=[r for r in rows if normalize(r['gold'])=='REFUTE']
    neutral=[r for r in rows if normalize(r['gold'])=='INSUFFICIENT_EVIDENCE']
    accepted=[r for r in rows if normalize(r[field])!='UNCERTAIN']
    predicted_support=[r for r in rows if normalize(r[field])=='SUPPORT']
    TP=sum(normalize(r['gold'])=='SUPPORT' for r in predicted_support)
    detector_pos=[r for r in rows if float(r['p_evidence_uncalibrated'])>=0.5]
    return {
        'n':n,
        'gold_counts':dict(Counter(normalize(r['gold']) for r in rows)),
        'accuracy_all':sum(normalize(r['gold'])==normalize(r[field]) for r in rows)/n,
        'coverage':len(accepted)/n,
        'support_precision_on_subset':TP/len(predicted_support) if predicted_support else None,
        'support_recall':sum(normalize(r[field])=='SUPPORT' for r in support)/len(support) if support else None,
        'refute_recall':sum(normalize(r[field])=='REFUTE' for r in refute)/len(refute) if refute else None,
        'refute_as_support_count':sum(normalize(r[field])=='SUPPORT' for r in refute),
        'refute_as_support_rate':sum(normalize(r[field])=='SUPPORT' for r in refute)/len(refute) if refute else None,
        'cited_unannotated_pred_support_count':sum(normalize(r[field])=='SUPPORT' for r in neutral),
        'cited_unannotated_pred_refute_count':sum(normalize(r[field])=='REFUTE' for r in neutral),
        'detector_accepted':len(detector_pos),
        'detector_accepted_fraction':len(detector_pos)/n,
        'conditional_stance_accuracy_given_detector_acceptance':(
            sum(normalize(r['gold'])==normalize(r[field]) for r in detector_pos)/len(detector_pos)
            if detector_pos else None),
        'uncertain_count':n-len(accepted),
    }


def cluster_bootstrap_delta(rows, old_field, new_field, metric, n_boot=2000, seed=42):
    """Claim-cluster bootstrap CI for differences; diagnostic, not a new blind test."""
    clusters=defaultdict(list)
    for row in rows:clusters[str(row['claim_id'])].append(row)
    ids=sorted(clusters)
    rng=random.Random(seed)
    differences=[]
    old=metrics(rows,old_field)[metric];new=metrics(rows,new_field)[metric]
    for _ in range(n_boot):
        sample=[row for cid in (rng.choice(ids) for _ in ids) for row in clusters[cid]]
        a=metrics(sample,old_field)[metric];b=metrics(sample,new_field)[metric]
        if a is not None and b is not None: differences.append(b-a)
    differences.sort()
    return {'old':old,'new':new, 'delta_new_minus_old':new-old,
            'claim_cluster_bootstrap_95pct_interval':[
                differences[int(.025*(len(differences)-1))],
                differences[int(.975*(len(differences)-1))]] if differences else None,
            'bootstrap_iterations_valid':len(differences), 'unique_claims':len(ids)}


def generate_review_queue(data, manual_rows):
    by_key={(str(row['claim_id']), str(row['doc_id'])):row for row in data}
    result=[]
    for review in manual_rows:
        key=str(review['claim_id']),str(review['doc_id'])
        if key not in by_key:raise ValueError(f'Review pair not found in prediction data: {key}')
        row=by_key[key]
        label=normalize(review.get('human_label',''))
        note=review.get('review_notes','')
        result.append({'claim_id':key[0],'doc_id':key[1],
                       'benchmark_gold':row['gold'],
                       'gold_provenance':row['source_label_provenance'],
                       'reviewer_AI_label':label,
                       'disagreement':label != row['gold'],
                       'AI_only_not_gold':True,
                       'needs_human_adjudication':True,
                       'reviewer_AI_notes':note,
                       'old_selected':row['old_selected'],
                       'new_selected':row['new_selected'],
                       'claim':row.get('claim',''),
                       'title':row.get('title',''),
                       'abstract':row.get('abstract','')})
    return result


def run(args):
    rows=read_csv(args.per_pair);validate_predictions(rows)
    archive=Path(args.archive) if args.archive else None
    source=load_archive_source_labels(archive) if archive and archive.exists() else None
    if archive and not archive.exists():
        print(f'WARNING: source archive not found at {archive}. Source provenance inferred from original parser; NOT verified.')
    annotated=annotate_provenance(rows,source)
    p=[r for r in annotated if r['source_label_provenance']=='EXPLICIT_EVIDENCE']
    n=[r for r in annotated if r['source_label_provenance']=='CITED_NO_EVIDENCE_ANNOTATION']
    report={'benchmark':'HealthVer MultiVerS abstract-pair diagnostics',
            'source_data_verified_with_original_tarball':source is not None,
            'n_pairs':len(rows),'n_explicit_support_refute':len(p),'n_cited_unannotated_NEI':len(n),
            'warning':'NEI follows upstream MultiVerS convention, but does not independently establish biomedical absence of evidence.',
            'description':'Exploratory reanalysis of previously inspected test set. No tuning, training or relabeling.',
            'metrics':{group:{field:metrics(group_rows,field) for field in PRED_FIELDS}
                       for group,group_rows in [('all_903_original_benchmark',annotated),
                                                ('explicit_support_refute_only',p),
                                                ('cited_no_evidence_annotation_only',n)]},
            'claim_cluster_bootstrap_on_explicit_positives':{
                'refute_recall':cluster_bootstrap_delta(p,'old_selected','new_selected','refute_recall',args.bootstrap,args.seed),
                'refute_as_support_rate':cluster_bootstrap_delta(p,'old_selected','new_selected','refute_as_support_rate',args.bootstrap,args.seed),
                'accuracy_all':cluster_bootstrap_delta(p,'old_selected','new_selected','accuracy_all',args.bootstrap,args.seed)}}
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    write_csv(output/'pair_label_provenance.csv',[
        {k:r[k] for k in ('claim_id','doc_id','gold','source_label_provenance','source_verification',
                           'old_selected','new_selected','new_uncertain','p_evidence_uncalibrated')}
        for r in annotated])
    if args.review:
        queue=generate_review_queue(annotated,read_csv(args.review))
        write_csv(output/'manual_adjudication_queue.csv',queue)
        report['n_preliminary_AI_review_pairs']=len(queue)
        (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(f'HealthVer: {len(rows)} total, {len(p)} explicitly annotated SUPPORT/REFUTE, {len(n)} cited without explicit evidence')
    print('Source verification:', 'VERIFIED against original tarball' if source is not None else 'NOT VERIFIED (parser-inferred)')
    for key in ('old_selected','new_selected'):
        e=report['metrics']['explicit_support_refute_only'][key]
        print(f'{key}: detector accepted {e["detector_accepted"]}/{len(p)}, '
              f'accuracy explicit-positive={e["accuracy_all"]:.4f}, REFUTE recall={e["refute_recall"]:.4f}, '
              f'REFUTE->SUPPORT={e["refute_as_support_count"]}')
    print('Saved:',output)


def cli():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-pair',required=True,type=Path)
    parser.add_argument('--archive',type=Path,default=Path('data/healthver_independent/data.tar.gz'))
    parser.add_argument('--review',type=Path,default=None)
    parser.add_argument('--output',type=Path,default=Path('runs')/f'healthver_provenance_{datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")}')
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args()
    if args.bootstrap<100:parser.error('--bootstrap must be at least 100')
    run(args)

if __name__=='__main__':cli()
