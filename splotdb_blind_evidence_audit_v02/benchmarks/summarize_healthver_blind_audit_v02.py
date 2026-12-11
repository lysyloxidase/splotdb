#!/usr/bin/env python3
"""Summarize two blind human reviews; reveal model/gold scores only after adjudication.

Caution: HealthVer TEST has already been inspected; neither this sample nor
post-review comparisons qualify as a fresh independent test.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = {'SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE', 'UNDETERMINABLE'}


def csv_read(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def csv_write(path, fields, rows, *, exclusive=False):
    with open(path, 'x' if exclusive else 'w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def labels_from_review(path, case_ids):
    out={}
    for r in csv_read(path):
        cid=r.get('case_id','').strip()
        if not cid or cid not in case_ids:
            raise ValueError(f'Unknown/missing case_id {cid!r} in {path}')
        if cid in out:raise ValueError(f'Duplicate case_id {cid!r} in {path}')
        label=r.get('label','').strip().upper()
        if label and label not in LABELS:
            raise ValueError(f'Unexpected reviewer label {label!r}')
        out[cid]={'label':label, 'quote':r.get('evidence_quote','').strip(), 'notes':r.get('notes','').strip()}
    return out


def cohen_kappa(values):
    if not values:return None
    total=len(values)
    observed=sum(a==b for a,b in values)/total
    ac=Counter(a for a,b in values);bc=Counter(b for a,b in values)
    expected=sum(ac[x]*bc[x] for x in LABELS)/(total**2)
    return (observed-expected)/(1-expected) if expected < 1 else None


def summarize_blind(blind,r1,r2):
    rows=[]; both=[]
    for c in blind:
        cid=c['case_id'];a=r1.get(cid,{});b=r2.get(cid,{})
        la=a.get('label','');lb=b.get('label','')
        status='AGREE' if la and lb and la==lb else ('DISAGREE' if la and lb else 'INCOMPLETE')
        if la and lb:both.append((la,lb))
        rows.append({'case_id':cid,'reviewer1_label':la,'reviewer2_label':lb,'status':status,'reviewer1_quote':a.get('quote',''), 'reviewer2_quote':b.get('quote',''), 'reviewer1_notes':a.get('notes',''), 'reviewer2_notes':b.get('notes',''), 'claim':c['claim'], 'title':c['title'],'abstract':c['abstract']})
    report={'total_cases':len(blind),'reviewer1_completed':sum(bool(r1.get(c['case_id'],{}).get('label')) for c in blind),
            'reviewer2_completed':sum(bool(r2.get(c['case_id'],{}).get('label')) for c in blind),
            'both_completed':len(both), 'agreement_count':sum(x==y for x,y in both), 'disagreement_count':sum(x!=y for x,y in both),
            'agreement_rate':sum(x==y for x,y in both)/len(both) if both else None, 'cohen_kappa':cohen_kappa(both)}
    return rows,report


def metrics(golds, preds):
    if len(golds)!=len(preds):raise ValueError('Mismatch labels')
    n=len(golds)
    c=Counter(zip(golds,preds))
    refute=sum(x=='REFUTE' for x in golds)
    n_support_pred=sum(x=='SUPPORT' for x in preds)
    tp_support=c['SUPPORT','SUPPORT']
    return {'n':n,'accuracy':sum(a==b for a,b in zip(golds,preds))/n if n else None,
            'refute_recall':c['REFUTE','REFUTE']/refute if refute else None,
            'support_precision':tp_support/n_support_pred if n_support_pred else None,
            'refute_as_support':c['REFUTE','SUPPORT'], 'false_support':n_support_pred-tp_support,
            'confusion':{g:{p:c[g,p] for p in ('SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE','UNCERTAIN')} for g in ('SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',default='runs/healthver_blind_audit_v02')
    p.add_argument('--reviewer1',required=True)
    p.add_argument('--reviewer2',required=True)
    p.add_argument('--adjudication',help='CSV with case_id,final_label (only needed for differences)')
    p.add_argument('--reveal',action='store_true', help='Reveals model and benchmark labels ONLY when all cases reviewed and differences resolved')
    args=p.parse_args()
    root=Path(args.run_dir)
    blind=csv_read(root/'blind_pairs.csv')
    cases={c['case_id'] for c in blind}
    if len(cases)!=len(blind):raise ValueError('Duplicate IDs in blind data')
    r1=labels_from_review(args.reviewer1,cases);r2=labels_from_review(args.reviewer2,cases)
    combined,report=summarize_blind(blind,r1,r2)
    csv_write(root/'reviewer_agreement.csv', list(combined[0]),combined)
    need=[r for r in combined if r['status']=='DISAGREE']
    # This file may already contain the adjudicator's work, including when it
    # is also supplied via --adjudication. Never erase it on a second run.
    try:
        csv_write(root/'adjudication_template.csv', ['case_id','reviewer1_label','reviewer2_label','final_label','adjudicator_notes','claim','title','abstract'],
                  [dict(r,final_label='',adjudicator_notes='') for r in need], exclusive=True)
    except FileExistsError:
        print('Preserving existing adjudication template:', root/'adjudication_template.csv')
    (root/'agreement_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Blind reviewer agreement:',json.dumps(report,ensure_ascii=False))
    print('Disagreements to adjudicate:',root/'adjudication_template.csv')
    if not args.reveal:
        print('Model and gold labels remain hidden; re-run with --reveal after adjudication.')
        return
    if report['both_completed']!=len(blind):
        raise ValueError('Cannot reveal until both reviewers have completed all cases')
    final={r['case_id']:r['reviewer1_label'] for r in combined if r['status']=='AGREE'}
    adjud={}
    if args.adjudication:
        for r in csv_read(args.adjudication):
            cid=r.get('case_id','').strip()
            if cid in adjud:raise ValueError('Duplicate adjudication case_id')
            if cid not in cases:raise ValueError('Unknown adjudication case_id')
            lab=r.get('final_label','').strip().upper()
            if lab and lab not in LABELS:raise ValueError('Invalid adjudication label')
            adjud[cid]=lab
    for r in need:
        cid=r['case_id']
        if not adjud.get(cid):raise ValueError(f'Cannot reveal: missing adjudication for {cid}')
        final[cid]=adjud[cid]
    if len(final)!=len(blind):raise AssertionError('Missing final labels')
    private=csv_read(root/'case_map_PRIVATE.csv')
    lookup={r['case_id']:r for r in private}
    if len(lookup)!=len(private) or set(lookup)!=cases:raise ValueError('PRIVATE mapping does not match blind cases or has duplicate IDs')
    scored=[]
    for c in blind:
        row=lookup[c['case_id']];lab=final[c['case_id']]
        scored.append({'case_id':c['case_id'],'adjudicated_label':lab,'benchmark_gold':row['gold'],'provenance':row['source_label_provenance'],
                       'old_selected':row['old_selected'],'new_selected':row['new_selected'],'new_uncertain':row['new_uncertain']})
    csv_write(root/'scored_post_adjudication_PRIVATE.csv',list(scored[0]),scored)
    resolved=[r for r in scored if r['adjudicated_label']!='UNDETERMINABLE']
    golds=[r['adjudicated_label'] for r in resolved]
    scores={k:metrics(golds,[r[k] for r in resolved]) for k in ['old_selected','new_selected','new_uncertain']}
    scores['benchmark_vs_adjudicated']=metrics(golds,[r['benchmark_gold'] for r in resolved])
    out={'note':'TARGETED equal-stratum diagnostic sample; HealthVer TEST already inspected. NOT independent generalization or representative accuracy.',
         'n_resolved':len(resolved),'n_undeterminable':len(scored)-len(resolved),'metrics_on_adjudicated_abstract_only':scores}
    (root/'post_adjudication_scores_PRIVATE.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
