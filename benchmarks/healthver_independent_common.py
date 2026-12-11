"""Pure helpers for a frozen, external HealthVer claim/abstract evaluation.

This is *not* retrieval evaluation; an abstract is supplied by HealthVer.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import tarfile
from collections import Counter
from pathlib import Path

LABELS = ('SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE')
URL = 'https://scifact.s3.us-west-2.amazonaws.com/longchecker/latest/data.tar.gz'


def normalize_label(value):
    value = str(value).strip().upper()
    mapping = {'SUPPORT': 'SUPPORT', 'SUPPORTS': 'SUPPORT',
               'REFUTE': 'REFUTE', 'REFUTES': 'REFUTE', 'CONTRADICT': 'REFUTE',
               'NEI': 'INSUFFICIENT_EVIDENCE', 'INSUFFICIENT_EVIDENCE': 'INSUFFICIENT_EVIDENCE'}
    if value not in mapping:
        raise ValueError(f'Unexpected HealthVer label {value!r}')
    return mapping[value]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk: break
            h.update(chunk)
    return h.hexdigest()


def read_healthver_archive(archive, split='test'):
    """Load corpus + test claims from upstream MultiVerS tarball WITHOUT extracting files.

    Expected source structure is from dwadden/healthver_entailment builder.
    No Python scripts from the dataset repository are executed.
    """
    expected = {'corpus': 'data/healthver/corpus.jsonl',
                'claims': f'data/healthver/claims_{split}.jsonl'}
    loaded = {}
    with tarfile.open(archive, 'r:gz') as tar:
        members = {m.name.lstrip('./'): m for m in tar.getmembers() if m.isfile()}
        for kind, suffix in expected.items():
            choices = [m for name, m in members.items() if name == suffix or name.endswith('/' + suffix)]
            if len(choices) != 1:
                raise ValueError(f'Expected exactly one archive member ending in {suffix}; found {len(choices)}')
            source = tar.extractfile(choices[0])
            if source is None: raise ValueError(f'Cannot read {suffix}')
            with source:
                loaded[kind] = [json.loads(line) for line in source if line.strip()]
    return loaded['claims'], loaded['corpus']


def prepare_pairs(claims, corpus):
    """Construct known/cited HealthVer pairs with strict annotation validation.

    Preserve source labels; cited but not annotated is LOCAL NEI, not universal falsity.
    Do not use resulting gold labels for model inference, sentence selection or thresholds.
    """
    docs = {str(d['doc_id']): d for d in corpus}
    if len(docs) != len(corpus): raise ValueError('Duplicate doc_id in corpus')
    rows, gold = [], []
    pairs_seen = set()
    for claim in claims:
        cid = str(claim['id'])
        text = str(claim['claim']).strip()
        if not text: raise ValueError(f'Blank claim {cid}')
        anns = claim.get('evidence') or {}
        if not isinstance(anns, dict): raise ValueError(f'Invalid evidence for {cid}')
        label_by_doc = {}
        for key, annotation_groups in anns.items():
            if not isinstance(annotation_groups, list) or not annotation_groups:
                raise ValueError(f'Empty evidence annotation {cid}/{key}')
            labelset = {normalize_label(group['label']) for group in annotation_groups}
            if len(labelset) != 1 or 'INSUFFICIENT_EVIDENCE' in labelset:
                raise ValueError(f'Conflicting or invalid gold evidence: {cid}/{key}: {labelset}')
            label_by_doc[str(key)] = labelset.pop()
        cited = [str(x) for x in (claim.get('doc_ids') or [])]
        if len(cited) != len(set(cited)): raise ValueError(f'Duplicate cited doc for {cid}')
        if not set(label_by_doc).issubset(cited):
            raise ValueError(f'Gold doc not cited for claim {cid}')
        for did in cited:
            if (cid, did) in pairs_seen: raise ValueError(f'Duplicate pair {cid}/{did}')
            pairs_seen.add((cid, did))
            paper = docs.get(did)
            if paper is None: raise ValueError(f'Missing HealthVer doc {did}')
            sents = paper['abstract']
            if not isinstance(sents, list) or not all(isinstance(s, str) for s in sents):
                raise ValueError(f'Invalid abstract {did}')
            sents = [s.strip() for s in sents]
            if not any(sents): raise ValueError(f'Empty abstract {did}')
            rows.append({'claim_id':cid, 'doc_id':did, 'claim':text,
                         'title':str(paper.get('title','')), 'sentences':sents,
                         'abstract': ' '.join(s for s in sents if s)})
            gold.append(label_by_doc.get(did,'INSUFFICIENT_EVIDENCE'))
    if not rows: raise ValueError('No pairs in HealthVer set')
    return rows, gold


def choose_sentences(nli_probs, limit=3):
    """Frozen SciFact old model selection rule: contradiction+entailment, ties by index.

    nli_probs contains one [contradiction, entailment, neutral] triplet per sentence.
    """
    if limit < 1 or not nli_probs: raise ValueError('No sentences or invalid limit')
    idx = sorted(range(len(nli_probs)), key=lambda j: (-(nli_probs[j][0] + nli_probs[j][1]), j))[:limit]
    return sorted(idx)


def two_stage(det_prob, nli_probs, gate=.5):
    if det_prob < gate: return 'INSUFFICIENT_EVIDENCE'
    return 'SUPPORT' if nli_probs[1] >= nli_probs[0] else 'REFUTE'


def new_stage(det_prob, conditional_probs, gate=.5, confidence=.5):
    if det_prob < gate: return 'INSUFFICIENT_EVIDENCE'
    if max(conditional_probs) < confidence: return 'UNCERTAIN'
    return 'SUPPORT' if conditional_probs[1] >= conditional_probs[0] else 'REFUTE'


def classification_metrics(gold, predicted):
    if len(gold) != len(predicted) or not gold: raise ValueError('Gold/predicted mismatch')
    if set(gold).difference(LABELS): raise ValueError('Invalid gold labels')
    if set(predicted).difference(set(LABELS) | {'UNCERTAIN'}):
        raise ValueError('Invalid predictions')
    counts = {g: {p:0 for p in (*LABELS, 'UNCERTAIN')} for g in LABELS}
    for g,p in zip(gold,predicted): counts[g][p]+=1
    n=len(gold)
    coverage=sum(p!='UNCERTAIN' for p in predicted)/n
    # For F1, UNCERTAIN counts as missed true class, never as a correct prediction.
    f1={}; recall={}
    for label in LABELS:
        tp=counts[label][label]
        fp=sum(counts[g][label] for g in LABELS if g!=label)
        fn=sum(counts[label][p] for p in counts[label] if p!=label)
        f1[label] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0
        recall[label] = tp / sum(counts[label].values()) if sum(counts[label].values()) else None
    supp_tp = counts['SUPPORT']['SUPPORT']
    supp_fp = sum(counts[g]['SUPPORT'] for g in LABELS if g!='SUPPORT')
    accepted = [g == p for g,p in zip(gold,predicted) if p!='UNCERTAIN']
    return {'n':n,'counts_gold':dict(Counter(gold)),
            'accuracy_all_with_uncertain_counted_wrong':sum(g==p for g,p in zip(gold,predicted))/n,
            'macro_f1_all_with_uncertain_counted_wrong':sum(f1.values())/3,
            'f1':f1,'recall':recall,'confusion':counts,
            'coverage':coverage, 'accuracy_accepted':sum(accepted)/len(accepted) if accepted else None,
            'support_precision':supp_tp/(supp_tp+supp_fp) if supp_tp+supp_fp else None,
            'false_support':supp_fp,
            'refute_as_support':counts['REFUTE']['SUPPORT'],
            'refute_recall':recall['REFUTE']}


def exact_mcnemar(gold,a,b):
    """Exact two-sided binomial McNemar for paired accuracy, no scipy required."""
    if len(gold)!=len(a) or len(gold)!=len(b): raise ValueError('Size mismatch')
    a_only = sum(x==g and y!=g for g,x,y in zip(gold,a,b))
    b_only = sum(x!=g and y==g for g,x,y in zip(gold,a,b))
    n=a_only+b_only
    p = 1.0 if n==0 else min(1., 2*sum(math.comb(n,k) for k in range(min(a_only,b_only)+1))/(2**n))
    return {'old_correct_new_wrong':a_only,'old_wrong_new_correct':b_only,'discordant':n,'p_exact_two_sided':p}


def write_csv(path,rows):
    if not rows: return
    with open(path,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),extrasaction='ignore')
        w.writeheader();w.writerows(rows)
