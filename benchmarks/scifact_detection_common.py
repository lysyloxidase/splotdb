"""Shared, research-only SciFact evidence detection and two-stage evaluation helpers.

SciFact NEI means *a cited abstract without an annotated rationale*.
It does not mean that the biomedical claim is false or unsupported globally.
No retrieval or sentence selection is performed by this module.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

LABELS = ('SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE')
BINARY_LABELS = ('NO_ANNOTATED_EVIDENCE', 'ANNOTATED_EVIDENCE')
DEFAULT_DATA_DIR = Path('data/scifact_official/data')
DEFAULT_STANCE_MODEL = 'runs/scifact_evidence_train_20261114_185020/best_model'
BASE_MODEL = 'cross-encoder/nli-MiniLM2-L6-H768'


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing SciFact file: {path}')
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def make_abstract_pairs(claims: list[dict], corpus_rows: list[dict]) -> tuple[list[dict], dict]:
    """Build one pair per cited/annotated document, with strict evidence handling."""
    corpus = {str(r['doc_id']): r for r in corpus_rows}
    pairs = []
    issues = Counter()
    for claim in claims:
        claim_id = int(claim['id'])
        text = str(claim.get('claim', '')).strip()
        if not text:
            issues['blank_claim'] += 1
            continue
        ann = claim.get('evidence') or {}
        if not isinstance(ann, dict):
            raise ValueError(f'Bad evidence structure for claim {claim_id}')
        citations = {str(x) for x in (claim.get('cited_doc_ids') or [])}
        ann_by_str = {str(k): v for k, v in ann.items()}
        for doc_id in sorted(citations | set(ann_by_str)):
            doc = corpus.get(doc_id)
            if doc is None:
                issues['missing_doc'] += 1
                continue
            sentences = doc.get('abstract') or []
            if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
                issues['bad_abstract'] += 1
                continue
            abstract = ' '.join(s.strip() for s in sentences if s.strip()).strip()
            if not abstract:
                issues['empty_abstract'] += 1
                continue
            if doc_id in ann_by_str:
                annotations = ann_by_str[doc_id]
                if not isinstance(annotations, list) or not annotations:
                    issues['empty_annotation_not_nej'] += 1
                    continue
                signs = set()
                valid = True
                for a in annotations:
                    if not isinstance(a, dict) or a.get('label') not in {'SUPPORT', 'CONTRADICT'}:
                        valid = False
                        break
                    indices = a.get('sentences')
                    if not isinstance(indices, list) or not indices or any(
                        not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(sentences)
                        for i in indices
                    ):
                        valid = False
                        break
                    signs.add(a['label'])
                if not valid or len(signs) != 1:
                    issues['invalid_or_conflicting_evidence'] += 1
                    continue
                gold = 'SUPPORT' if 'SUPPORT' in signs else 'REFUTE'
                source = 'annotated_evidence'
            else:
                if doc_id not in citations:
                    issues['noncited_no_annotation'] += 1
                    continue
                gold = 'INSUFFICIENT_EVIDENCE'
                source = 'cited_without_evidence_annotation'
            pairs.append({
                'claim_id': claim_id, 'doc_id': doc_id,
                'claim': text, 'premise': abstract, 'gold': gold,
                'binary_gold': 0 if gold == 'INSUFFICIENT_EVIDENCE' else 1,
                'source': source,
            })
    issues['pairs_total'] = len(pairs)
    issues.update({f'gold_{k}': v for k, v in Counter(r['gold'] for r in pairs).items()})
    issues['claims_with_pairs'] = len({r['claim_id'] for r in pairs})
    return pairs, dict(issues)


def split_by_claim(rows: list[dict], val_fraction: float = 0.20, seed: int = 42):
    """Match earlier trainer: shuffled sorted IDs, first round(n*val_fraction) held out."""
    if not (0 < val_fraction < 1):
        raise ValueError('val_fraction must be between 0 and 1')
    ids = sorted({r['claim_id'] for r in rows})
    if len(ids) < 10:
        raise ValueError('At least ten claim IDs are required')
    random.Random(seed).shuffle(ids)
    count = max(1, min(len(ids) - 1, round(len(ids) * val_fraction)))
    holdout_ids = set(ids[:count])
    tr = [r for r in rows if r['claim_id'] not in holdout_ids]
    val = [r for r in rows if r['claim_id'] in holdout_ids]
    assert not {r['claim_id'] for r in tr} & {r['claim_id'] for r in val}
    return tr, val, sorted(holdout_ids)


def binary_metrics(gold: list[int], predicted: list[int]) -> dict:
    if len(gold) != len(predicted) or not gold:
        raise ValueError('Unequal or empty lists')
    tp = sum(g == 1 and p == 1 for g, p in zip(gold, predicted))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, predicted))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, predicted))
    tn = sum(g == 0 and p == 0 for g, p in zip(gold, predicted))
    n = len(gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1_positive = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    f1_negative = 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0
    return {
        'n': n, 'accuracy': (tp + tn)/n, 'precision_evidence': precision,
        'recall_evidence': recall, 'specificity_no_evidence': specificity,
        'false_positive_rate': 1 - specificity,
        'f1_evidence': f1_positive, 'f1_no_evidence': f1_negative,
        'macro_f1': (f1_positive + f1_negative)/2,
        'confusion': {'tp':tp, 'fn':fn, 'fp':fp, 'tn':tn},
    }


def multiclass_metrics(gold: list[str], predicted: list[str]) -> dict:
    if len(gold) != len(predicted) or not gold:
        raise ValueError('Unequal or empty lists')
    conf = {g: {p: 0 for p in LABELS} for g in LABELS}
    for g, p in zip(gold, predicted):
        if g not in LABELS or p not in LABELS:
            raise ValueError(f'Invalid gold/prediction: {g}/{p}')
        conf[g][p] += 1
    per_label = {}
    for label in LABELS:
        tp = conf[label][label]
        fp = sum(conf[g][label] for g in LABELS if g != label)
        fn = sum(conf[label][p] for p in LABELS if p != label)
        per_label[label] = {
            'support': sum(conf[label].values()),
            'precision': tp/(tp+fp) if tp+fp else 0.0,
            'recall': tp/(tp+fn) if tp+fn else 0.0,
            'f1': 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0,
        }
    return {
        'n': len(gold),
        'accuracy': sum(g==p for g,p in zip(gold, predicted))/len(gold),
        'macro_f1': sum(x['f1'] for x in per_label.values())/3,
        'per_class': per_label,
        'confusion': conf,
        'false_support_total': sum(conf[g]['SUPPORT'] for g in LABELS if g != 'SUPPORT'),
        'refute_as_support': conf['REFUTE']['SUPPORT'],
        'refute_as_neutral': conf['REFUTE']['INSUFFICIENT_EVIDENCE'],
    }


def validate_nli_mapping(config):
    mapping = {int(k): str(v).lower() for k,v in config.id2label.items()}
    if mapping != {0: 'contradiction', 1: 'entailment', 2: 'neutral'}:
        raise ValueError(f'Unexpected NLI model output order: {mapping}')


def binary_logits_from_nli(logits):
    """Return [neutral, evidence] logits, without throwing away NLI pretrained head.

    p(evidence) = p(contradiction) + p(entailment) from same 3-way softmax.
    Imported torch only when called; module can be unit-tested without transformer downloads.
    """
    import torch
    return torch.stack((logits[:,2], torch.logsumexp(logits[:,:2], dim=1)),dim=1)


def fuse_two_stage(p_evidence: float, p_support: float, p_refute: float,
                   threshold: float = 0.5) -> str:
    if not 0 <= p_evidence <= 1 or not 0 <= threshold <= 1:
        raise ValueError('Probability/threshold outside [0,1]')
    if p_evidence < threshold:
        return 'INSUFFICIENT_EVIDENCE'
    return 'SUPPORT' if p_support >= p_refute else 'REFUTE'


def stance_argmax(p_contradiction: float, p_entailment: float, p_neutral: float) -> str:
    scores = {'REFUTE': p_contradiction, 'SUPPORT': p_entailment, 'INSUFFICIENT_EVIDENCE': p_neutral}
    return max(scores, key=scores.get)


def pick_device(device: str) -> str:
    import torch
    if device == 'auto':
        return 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable; select --device cpu')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    return device


def load_nli(name, device):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(str(name))
    model = AutoModelForSequenceClassification.from_pretrained(str(name))
    validate_nli_mapping(model.config)
    model.to(device)
    return model, tokenizer


def predict_probabilities(model, tokenizer, records, device: str, batch_size: int, max_length: int):
    """Return [p_contradiction,p_entailment,p_neutral] per pair, same order as past script."""
    import torch
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start+batch_size]
            inputs = tokenizer([r['premise'] for r in batch], [r['claim'] for r in batch],
                               max_length=max_length, padding=True, truncation='only_first',
                               return_tensors='pt')
            inputs = {k:v.to(device) for k,v in inputs.items()}
            logits = model(**inputs).logits.float()
            probabilities.extend(torch.softmax(logits,dim=-1).cpu().tolist())
    return probabilities


def binary_scores_from_nli_probs(probs: list[list[float]]) -> list[float]:
    return [float(p[0] + p[1]) for p in probs]
