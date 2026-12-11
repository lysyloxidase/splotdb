"""Pure helpers for read-only SciFact end-to-end retrieval/verification audit.

No unlabeled retrieved papers are assumed to be negative evidence.
"""
from __future__ import annotations

from collections import defaultdict

LABELS = ('SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE')
UNJUDGED = 'UNJUDGED'


def rrf(vector_ids, bm25_ids, k=60):
    scores = defaultdict(float)
    for ids in (vector_ids, bm25_ids):
        for rank, doc in enumerate(ids, 1):
            scores[str(doc)] += 0.5 / (k + rank)
    return sorted(scores, key=lambda x: (-scores[x], x))


def select_sentences(scores, k=3):
    """NLI scores are [contradiction, entailment, neutral]."""
    if k < 1:
        raise ValueError('k must be positive')
    indices = sorted(range(len(scores)), key=lambda i: (-(scores[i][0] + scores[i][1]), i))[:k]
    return sorted(indices)


def gold_for_doc(claim, doc_id):
    """Gold only for explicit evidence annotations or cited-without-evidence papers."""
    doc_id = str(doc_id)
    evidence = {str(k): v for k, v in (claim.get('evidence') or {}).items()}
    if doc_id in evidence:
        signs = {item['label'] for item in evidence[doc_id] if item.get('label') in ('SUPPORT','CONTRADICT')}
        if len(signs) == 1:
            return 'SUPPORT' if signs == {'SUPPORT'} else 'REFUTE'
        return UNJUDGED  # abstain from ambiguous annotations
    if doc_id in {str(x) for x in (claim.get('cited_doc_ids') or [])}:
        return 'INSUFFICIENT_EVIDENCE'
    return UNJUDGED


def positive_docs(claim):
    return {str(k) for k,v in (claim.get('evidence') or {}).items()
            if v and len({a.get('label') for a in v}) == 1 and
            {a.get('label') for a in v} <= {'SUPPORT','CONTRADICT'}}


def rationale_hits(claim, doc_id, selected):
    """Return flags for annotated alternative rationale groups; None if no gold."""
    ann = {str(k):v for k,v in (claim.get('evidence') or {}).items()}.get(str(doc_id), [])
    groups = [set(a.get('sentences', [])) for a in ann if a.get('sentences')]
    if not groups:
        return None
    chosen = set(selected)
    return {'any': any(bool(chosen & g) for g in groups),
            'complete': any(g <= chosen for g in groups)}


def detection_stance(p_detector, stance_probs, threshold=.5):
    if not 0 <= p_detector <= 1 or not 0 <= threshold <= 1:
        raise ValueError('Probabilities and threshold must be in [0,1]')
    if p_detector < threshold:
        return 'INSUFFICIENT_EVIDENCE'
    return 'SUPPORT' if stance_probs[1] >= stance_probs[0] else 'REFUTE'


def safe_ratio(a, b):
    return a / b if b else None


def multiclass(gold, predicted):
    """Evaluate explicitly annotated/cited known pairs only."""
    if len(gold) != len(predicted):
        raise ValueError('Mismatched counts')
    conf = {g:{p:0 for p in LABELS} for g in LABELS}
    for g,p in zip(gold, predicted):
        if g not in LABELS or p not in LABELS:
            raise ValueError(f'Cannot evaluate unlabeled pair: {g}, {p}')
        conf[g][p] += 1
    f1={}
    for cl in LABELS:
        tp=conf[cl][cl]
        fp=sum(conf[g][cl] for g in LABELS if g!=cl)
        fn=sum(conf[cl][p] for p in LABELS if p!=cl)
        f1[cl]=safe_ratio(2*tp,2*tp+fp+fn) or 0.0
    return {'n':len(gold), 'accuracy':safe_ratio(sum(g==p for g,p in zip(gold,predicted)),len(gold)),
            'macro_f1':sum(f1.values())/3, 'f1':f1,
            'false_support':sum(conf[g]['SUPPORT'] for g in LABELS if g!='SUPPORT'),
            'refute_as_support':conf['REFUTE']['SUPPORT'], 'confusion':conf}
