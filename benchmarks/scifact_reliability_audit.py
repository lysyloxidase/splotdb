#!/usr/bin/env python3
"""Offline SplotDB reliability audit with FIXED selective decision profiles.

No model training or inference. Does not change SQLite, checkpoints, or original
benchmark files. No thresholds are optimized from SciFact dev gold labels.
Gold labels are used for evaluation and queue ordering AFTER prediction only.

Run: python benchmarks/scifact_reliability_audit.py \\
 --per-doc runs/scifact_e2e_20261122_154716/per_doc.csv \\
 --per-claim runs/scifact_e2e_20261122_154716/per_claim.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

SUPPORT = 'SUPPORT'
REFUTE = 'REFUTE'
NEI = 'INSUFFICIENT_EVIDENCE'
UNCERTAIN = 'UNCERTAIN'
UNJUDGED = 'UNJUDGED'
GOLD = frozenset((SUPPORT, REFUTE, NEI, UNJUDGED))


@dataclass(frozen=True)
class Profile:
    name: str
    min_evidence: float
    max_no_evidence: float
    min_support_conditional: float
    min_refute_conditional: float
    min_raw_support: float
    min_raw_refute: float


# Pre-specified illustrative risk policies, NOT selected on SciFact dev.
PROFILES = (
    Profile('baseline', .50, .50, .50, .50, 0, 0),
    Profile('cautious', .75, .10, .75, .65, .60, .50),
    Profile('strict', .90, .05, .90, .80, .75, .60),
)


def cast_score(row: dict, field: str) -> float:
    try:
        x = float(row[field])
    except (KeyError, TypeError, ValueError) as ex:
        raise ValueError(f'Invalid {field} in claim {row.get("claim_id")}, doc {row.get("doc_id")}') from ex
    if not math.isfinite(x) or x < 0 or x > 1:
        raise ValueError(f'Out of range {field}={x!r} in claim {row.get("claim_id")}')
    return x


def decision(row: dict, profile: Profile) -> str:
    """Pure, gold-blind classification. Outputs are not calibrated probabilities."""
    ev = cast_score(row, 'p_evidence_uncalibrated')
    sup = cast_score(row, 'p_support_stance_uncalibrated')
    ref = cast_score(row, 'p_refute_stance_uncalibrated')
    if ev < profile.max_no_evidence:
        return NEI
    if ev < profile.min_evidence:
        return UNCERTAIN
    denom = sup + ref
    if denom <= 0:
        return UNCERTAIN
    ps = sup / denom
    pr = ref / denom
    # In baseline, replicate existing tie-breaker: SUPPORT wins when p_s == p_r.
    if ps >= profile.min_support_conditional and sup >= profile.min_raw_support:
        return SUPPORT
    if pr >= profile.min_refute_conditional and ref >= profile.min_raw_refute:
        return REFUTE
    return UNCERTAIN


def read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'File not found: {path}')
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f'Empty CSV: {path}')
    required = {'claim_id', 'doc_id', 'gold', 'pred_two_stage',
                'p_evidence_uncalibrated', 'p_support_stance_uncalibrated',
                'p_refute_stance_uncalibrated'}
    if required - set(rows[0]):
        raise ValueError(f'Missing columns: {sorted(required-set(rows[0]))}')
    keys = set()
    for r in rows:
        if r['gold'] not in GOLD:
            raise ValueError(f'Unknown gold label {r["gold"]!r}')
        key = (r['claim_id'], r['doc_id'])
        if key in keys:
            raise ValueError(f'Duplicate claim-document pair: {key}')
        keys.add(key)
        for k in ('p_evidence_uncalibrated', 'p_support_stance_uncalibrated', 'p_refute_stance_uncalibrated'):
            cast_score(r, k)
    return rows


def ratio(a: int, b: int) -> float | None:
    return a/b if b else None


def summary_of(rows: list[dict], preds: list[str], gold_claim_ids: set[str] | None = None) -> dict:
    if len(rows) != len(preds):
        raise ValueError('Mismatched lengths')
    allowed = {SUPPORT, REFUTE, NEI, UNCERTAIN}
    if any(x not in allowed for x in preds):
        raise ValueError('Invalid output label')
    judged = [(r['gold'], p) for r, p in zip(rows, preds) if r['gold'] != UNJUDGED]
    jn = len(judged)
    c = Counter(preds)
    cntgold = Counter(g for g, p in judged)
    judged_decisions = [(g, p) for g, p in judged if p in (SUPPORT, REFUTE)]
    supp_pred = [(g, p) for g, p in judged if p == SUPPORT]
    ref_pred = [(g, p) for g, p in judged if p == REFUTE]
    false_support = sum(g != SUPPORT for g, p in supp_pred)
    rs = sum(g == REFUTE for g, p in supp_pred)
    false_refute = sum(g != REFUTE for g, p in ref_pred)
    byclaim: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r, p in zip(rows, preds):
        byclaim[r['claim_id']].append((r['gold'], p))
    conflicted = sum({SUPPORT, REFUTE} <= {p for g, p in vals} for vals in byclaim.values())
    if gold_claim_ids is None:
        gold_claim_ids = {claim_id for claim_id, vals in byclaim.items() if any(g in (SUPPORT, REFUTE) for g, _ in vals)}
        scope = 'observed_only__not_comparable_to_full_claim_success'
    else:
        scope = 'all_claims_with_annotated_positive_doc_from_per_claim_csv'
    succ = sum(any(g in (SUPPORT, REFUTE) and g == p for g, p in byclaim.get(cid, [])) for cid in gold_claim_ids)
    return {
        'total_pairs':len(rows), 'judged_pairs':jn, 'unjudged_pairs':len(rows)-jn,
        'predicted_counts':{k:c[k] for k in (SUPPORT, REFUTE, NEI, UNCERTAIN)},
        'judged_decisive_coverage':ratio(len(judged_decisions),jn),
        'decisive_accuracy_among_judged_decisions':ratio(sum(g == p for g, p in judged_decisions),len(judged_decisions)),
        'support_precision_judged':ratio(len(supp_pred)-false_support,len(supp_pred)),
        'support_recall_judged':ratio(sum(g == SUPPORT and p == SUPPORT for g,p in judged),cntgold[SUPPORT]),
        'refute_precision_judged':ratio(len(ref_pred)-false_refute,len(ref_pred)),
        'refute_recall_judged':ratio(sum(g == REFUTE and p == REFUTE for g,p in judged),cntgold[REFUTE]),
        'wrong_support_on_judged':false_support,
        'refute_mislabeled_support':rs,
        'wrong_refute_on_judged':false_refute,
        'unjudged_support_predictions__UNKNOWN_CORRECTNESS':sum(r['gold']==UNJUDGED and p==SUPPORT for r,p in zip(rows,preds)),
        'unjudged_refute_predictions__UNKNOWN_CORRECTNESS':sum(r['gold']==UNJUDGED and p==REFUTE for r,p in zip(rows,preds)),
        'claims_with_both_support_and_refute_predictions':conflicted,
        'annotated_claims_scope':scope,
        'annotated_positive_claims_denominator':len(gold_claim_ids),
        'annotated_positive_claim_success_count':succ,
        'annotated_positive_claim_success_rate':ratio(succ,len(gold_claim_ids)),
        'gold_distribution_judged':{k:cntgold[k] for k in (SUPPORT, REFUTE, NEI)},
    }


def priority(row: dict, base: str, cautious: str) -> str | None:
    g = row['gold']
    if g == REFUTE and base == SUPPORT:
        return 'P0: known REFUTE predicted SUPPORT'
    if g == NEI and base == SUPPORT:
        return 'P1: cited abstract without annotated evidence predicted SUPPORT'
    if g == UNJUDGED and (base == SUPPORT or cautious == SUPPORT):
        return 'P2: UNJUDGED SUPPORT (unknown truth; manual annotation needed)'
    if g == SUPPORT and base != SUPPORT:
        return 'P3: labeled SUPPORT missed'
    return None


def save_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    if not rows:
        return
    if fields is None:
        fields = list(rows[0])
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def claim_scope(path: Path) -> set[str]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or 'positive_gold_docs' not in rows[0] or 'claim_id' not in rows[0]:
        raise ValueError('Invalid per_claim.csv; need claim_id and positive_gold_docs')
    return {r['claim_id'] for r in rows if int(r['positive_gold_docs']) > 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--per-doc', type=Path, required=True, help='E2E Top-5 per_doc.csv (read-only)')
    parser.add_argument('--per-claim', type=Path, default=None, help='Optional per_claim.csv for stable 188-claim denominator')
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    rows = read_rows(args.per_doc)
    scope = claim_scope(args.per_claim) if args.per_claim else None
    predicted = {p.name: [decision(r,p) for r in rows] for p in PROFILES}
    mismatch = sum(a != b['pred_two_stage'] for a,b in zip(predicted['baseline'],rows))
    # Rounding p-values to 6 decimal places in the original CSV can lead to borderline mismatch.
    if mismatch:
        raise RuntimeError(f'Baseline mismatch in {mismatch} rows. Check model/policy and CSV before interpreting results.')

    out = args.out or Path('runs')/f'scifact_reliability_{datetime.now():%Y%m%d_%H%M%S}'
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    metrics = {p.name: summary_of(rows, predicted[p.name], scope) for p in PROFILES}
    detail = []
    review = []
    for i, r in enumerate(rows):
        changes = {name:predicted[name][i] for name in predicted}
        output = dict(r)
        output.update({f'prediction_{name}':pred for name,pred in changes.items()})
        detail.append(output)
        prio = priority(r, changes['baseline'],changes['cautious'])
        if prio is not None:
            review.append({'review_priority':prio,**output,'manual_gold_label':'',
                           'manual_evidence_sentence_ids':'','manual_reviewer_notes':''})
    order = {'P0':0,'P1':1,'P2':2,'P3':3}
    review.sort(key=lambda r:(order.get(r['review_priority'][:2],9), int(r['claim_id']), int(r.get('rank') or 0)))
    save_csv(out/'per_doc_policy_comparison.csv',detail)
    save_csv(out/'manual_review_queue.csv',review)
    table=[]
    for p in PROFILES:
        m=metrics[p.name]
        table.append({'profile':p.name,
                      'judged_decisive_coverage':m['judged_decisive_coverage'],
                      'judged_decisive_accuracy':m['decisive_accuracy_among_judged_decisions'],
                      'support_precision_judged':m['support_precision_judged'],
                      'refute_recall_judged':m['refute_recall_judged'],
                      'wrong_support_on_judged':m['wrong_support_on_judged'],
                      'refute_mislabeled_support':m['refute_mislabeled_support'],
                      'unjudged_support_UNKNOWN':m['unjudged_support_predictions__UNKNOWN_CORRECTNESS'],
                      'uncertain_count_all':m['predicted_counts'][UNCERTAIN],
                      'annotated_claim_success_rate':m['annotated_positive_claim_success_rate']})
    save_csv(out/'risk_coverage.csv',table)
    meta={
        'task':'RESEARCH ONLY: selective decision policies on SplotDB SciFact E2E outputs',
        'source_per_doc':str(args.per_doc), 'source_per_claim':str(args.per_claim) if args.per_claim else None,
        'profiles_fixed_before_evaluation':{p.name:asdict(p) for p in PROFILES},
        'baseline_reproduced_exactly': mismatch==0,
        'metrics':metrics,
        'limitations':[
            'SciFact dev was used repeatedly in developing the pipeline; all reported metrics are exploratory.',
            'Fixed thresholds are heuristics, not calibrated probabilities and not guarantees of precision.',
            'Judged pairs are a nonrandom subset of retrieved documents. Selective precision does not generalize to UNJUDGED pairs.',
            'UNJUDGED is NOT a negative label; manual review is required for safety analysis.',
            'INSUFFICIENT_EVIDENCE means no annotated evidence in a particular cited abstract, not global absence of evidence.',
            'UNCERTAIN explicitly abstains; cannot be counted as a correct negative decision.',
            'Policies are document-level. Conflicting results for a claim must not be automatically resolved by taking any SUPPORT.',
            'Changing thresholds here does not measure the effect of retraining, reranking or using more retrieved documents.',
        ]}
    (out/'summary.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Input: {len(rows)} pairs ({sum(r["gold"] != UNJUDGED for r in rows)} judged; '
          f'{sum(r["gold"] == UNJUDGED for r in rows)} unjudged)')
    print('Fixed policy comparison (exploratory, NOT validation):')
    for item in table:
        print(f'  {item["profile"]:<9} coverage={item["judged_decisive_coverage"]:.3f} '
              f'support_precision={item["support_precision_judged"]} '
              f'refute_recall={item["refute_recall_judged"]} '
              f'wrong_SUPPORT={item["wrong_support_on_judged"]} '
              f'REFUTE_as_SUPPORT={item["refute_mislabeled_support"]} '
              f'UNCERTAIN={item["uncertain_count_all"]} '
              f'claim_success={item["annotated_claim_success_rate"]}')
    print(f'Manual review queue: {len(review)} rows')
    print(f'Saved to: {out}')
    print('IMPORTANT: Unknown truth for unjudged publications. Never automatically assert biomedical truth.')


if __name__=='__main__':
    main()
