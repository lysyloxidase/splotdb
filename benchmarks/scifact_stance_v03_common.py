"""SciFact rationale-only evidence stance helpers. No dev/test fitting, no DB writes."""
from __future__ import annotations
import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

LABELS = ('REFUTE', 'SUPPORT')   # ORIGINAL NLI model logits 0/1
MODEL = 'cross-encoder/nli-MiniLM2-L6-H768'
DATA = Path('data/scifact_official/data')


def load_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}')
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def make_gold_rationales(claims, corpus):
    """Only explicitly annotated valid SUPPORT/CONTRADICT evidence groups.

    Preserve sentences in original source order; avoid claim/doc label conflicts.
    Each evidence *group* is a unit, including multiple necessary sentences.
    """
    by_doc = {str(row['doc_id']): row for row in corpus}
    examples = []
    audit = Counter()
    for claim in claims:
        claim_id = int(claim['id'])
        text = str(claim.get('claim', '')).strip()
        if not text:
            audit['missing_claim_text'] += 1
            continue
        evidence = claim.get('evidence') or {}
        if not isinstance(evidence, dict):
            audit['invalid_evidence_object'] += 1
            continue
        for raw_doc, groups in evidence.items():
            docid = str(raw_doc)
            paper = by_doc.get(docid)
            if paper is None:
                audit['missing_document'] += 1
                continue
            sentences = paper.get('abstract', [])
            if not isinstance(sentences, list) or not all(isinstance(x, str) for x in sentences):
                audit['invalid_abstract'] += 1
                continue
            if not isinstance(groups, list) or not groups:
                audit['invalid_annotation_groups'] += 1
                continue
            labels = {g.get('label') for g in groups if isinstance(g, dict)}
            if len(labels) != 1 or not labels.issubset({'SUPPORT','CONTRADICT'}):
                audit['conflicting_or_unknown_labels'] += 1
                continue
            label = 'REFUTE' if 'CONTRADICT' in labels else 'SUPPORT'
            seen = set()
            for group in groups:
                if not isinstance(group, dict):
                    audit['invalid_group'] += 1
                    continue
                ids = group.get('sentences')
                if not isinstance(ids, list) or not ids or any(
                    not isinstance(i,int) or isinstance(i,bool) or i < 0 or i >= len(sentences)
                    for i in ids
                ):
                    audit['invalid_sentence_ids'] += 1
                    continue
                ordered = tuple(sorted(set(ids)))
                premise = ' '.join(sentences[i].strip() for i in ordered).strip()
                if not premise:
                    audit['empty_rationale'] += 1
                    continue
                if ordered in seen:
                    audit['duplicate_rationale'] += 1
                    continue
                seen.add(ordered)
                examples.append({'claim_id':claim_id, 'doc_id':docid,
                    'claim':text, 'premise':premise, 'sentence_ids':list(ordered),
                    'gold':label, 'label_id':LABELS.index(label)})
                audit[f'examples_{label}'] += 1
    audit['examples'] = len(examples)
    audit['claims_with_evidence'] = len({x['claim_id'] for x in examples})
    return examples, dict(audit)


def three_way_claim_split(claim_ids, seed=42, val_fraction=.15, test_fraction=.20):
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction+test_fraction < 1):
        raise ValueError('Invalid fractions')
    ids = sorted(set(int(x) for x in claim_ids))
    if len(ids) < 30:
        raise ValueError('Need at least 30 claims to make robust partitions')
    random.Random(seed).shuffle(ids)
    n_test = round(len(ids)*test_fraction)
    n_val = round(len(ids)*val_fraction)
    test_ids = set(ids[:n_test]); val_ids = set(ids[n_test:n_test+n_val]); train_ids = set(ids[n_test+n_val:])
    assert train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)
    return {'train':train_ids, 'validation':val_ids, 'test':test_ids}


def split_examples(rows, split):
    result = {key:[] for key in split}
    for row in rows:
        for key, ids in split.items():
            if row['claim_id'] in ids:
                result[key].append(row)
                break
    return result


def binary_metrics(gold, pred):
    if not gold or len(gold) != len(pred): raise ValueError('Empty or mismatched labels')
    if set(gold+pred).difference(LABELS): raise ValueError('Unexpected stance label')
    cm = {g:{p:0 for p in LABELS} for g in LABELS}
    for g,p in zip(gold,pred):cm[g][p]+=1
    f1={};recall={}
    for label in LABELS:
        tp=cm[label][label]
        fp=sum(cm[g][label] for g in LABELS if g!=label)
        fn=sum(cm[label][p] for p in LABELS if p!=label)
        f1[label]=2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.
        recall[label]=tp/(tp+fn) if tp+fn else 0.
    return {'n':len(gold),'accuracy':sum(g==p for g,p in zip(gold,pred))/len(gold),
      'macro_f1':sum(f1.values())/2,'f1':f1,'recall':recall,'confusion':cm,
      'refute_as_support':cm['REFUTE']['SUPPORT']}


def validate_head(model):
    labels = {int(k):str(v).lower() for k,v in model.config.id2label.items()}
    if labels != {0:'contradiction',1:'entailment',2:'neutral'}:
        raise ValueError(f'Expected original NLI output mapping, got {labels}')


def device_name(request):
    import torch
    if request=='auto':return 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    if request=='mps' and not torch.backends.mps.is_available(): raise RuntimeError('MPS unavailable')
    if request=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    return request


def probabilities(model, tok, rows, device, batch_size=8, max_length=256):
    """Conditional stance output: softmax over ORIGINAL contradiction/entailment logits only."""
    import torch
    model.eval(); out=[]
    with torch.inference_mode():
        for start in range(0,len(rows),batch_size):
            batch=rows[start:start+batch_size]
            tokens=tok([x['premise'] for x in batch],[x['claim'] for x in batch],
                       padding=True,truncation='only_first',max_length=max_length,return_tensors='pt')
            tokens={key:value.to(device) for key,value in tokens.items()}
            logits=model(**tokens).logits.float()[:,:2]
            out.extend(torch.softmax(logits,dim=-1).cpu().tolist())
    return out


def write_csv(path, rows, cols):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(rows)


def choose_new(p_evidence,p_refute,p_support,threshold=.80,gate=.50):
    """Existing full-abstract evidence gate; new rationale stance; optional abstention.

    INSUFFICIENT is local lack of *detected* annotated evidence, not global scientific truth.
    """
    values = (p_evidence, p_refute, p_support, threshold, gate)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in values):
        raise ValueError('Probabilities and thresholds must be finite values in [0,1]')
    if not math.isclose(p_refute + p_support, 1.0, abs_tol=1e-5):
        raise ValueError('Conditional stance probabilities must sum to one')
    if p_evidence < gate: return 'INSUFFICIENT_EVIDENCE'
    if max(p_refute,p_support)<threshold: return 'UNCERTAIN'
    return 'REFUTE' if p_refute>p_support else 'SUPPORT'


def eval_e2e(rows,predicted,all_annotated_claim_ids):
    if len(rows) != len(predicted):
        raise ValueError('Rows and predictions must have matching counts')
    gold_labels = {'SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE', 'UNJUDGED'}
    if any(row['gold'] not in gold_labels for row in rows):
        raise ValueError('Invalid gold label')
    if any(p not in (gold_labels - {'UNJUDGED'}) | {'UNCERTAIN'} for p in predicted):
        raise ValueError('Invalid prediction label')
    judged=[(row,p) for row,p in zip(rows,predicted) if row['gold'] in ('SUPPORT','REFUTE','INSUFFICIENT_EVIDENCE')]
    j=len(judged)
    predicted_support=sum(p=='SUPPORT' for row,p in judged)
    true_support=sum(p=='SUPPORT' and row['gold']=='SUPPORT' for row,p in judged)
    gold_refute=sum(row['gold']=='REFUTE' for row,p in judged)
    hit_refute=sum(row['gold']=='REFUTE' and p=='REFUTE' for row,p in judged)
    positives={int(r['claim_id']) for r in rows if r['gold'] in ('SUPPORT','REFUTE')}
    success_ids={int(r['claim_id']) for r,p in judged if r['gold'] in ('SUPPORT','REFUTE') and p==r['gold']}
    return {
        'judged_pairs':j,'unjudged_pairs':len(rows)-j,
        'coverage_judged':sum(p!='UNCERTAIN' for r,p in judged)/j if j else None,
        'uncertain_judged':sum(p=='UNCERTAIN' for r,p in judged),
        'uncertain_unjudged':sum(p=='UNCERTAIN' for r,p in zip(rows,predicted) if r['gold']=='UNJUDGED'),
        'support_precision_judged':true_support/predicted_support if predicted_support else None,
        'false_support_judged':predicted_support-true_support,
        'refute_as_support_judged':sum(r['gold']=='REFUTE' and p=='SUPPORT' for r,p in judged),
        'recall_refute_judged':hit_refute/gold_refute if gold_refute else None,
        'judged_positive_in_topk_claims':len(positives),
        'success_annotated_claims':len(success_ids & all_annotated_claim_ids),
        'annotated_claims_denominator':len(all_annotated_claim_ids),
        'claim_success_rate':len(success_ids & all_annotated_claim_ids)/len(all_annotated_claim_ids) if all_annotated_claim_ids else None,
        'unjudged_support_predictions':sum(r['gold']=='UNJUDGED' and p=='SUPPORT' for r,p in zip(rows,predicted)),
    }
