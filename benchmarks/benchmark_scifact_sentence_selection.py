#!/usr/bin/env python3
"""SplotDB Evidence Sentence Selection v0.1: diagnostic known-pair experiment.

Uses an existing fine-tuned NLI model without any training or changing databases.
Evaluates sentence retrieval against official SciFact rationale indices, then
classification on automatically selected sentences vs full abstracts and gold
rationales. Claim-document pairs are supplied from SciFact annotations: this is
NOT end-to-end retrieval or scientific claim verification.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from benchmark_scifact_evidence import (  # bundled with earlier SplotDB v0.1 package
    DATA, LABELS, PRED, classification_metrics, prepare_pairs, read_corpus, read_jsonl,
)

DEFAULT_MODEL = 'runs/scifact_evidence_train_20261114_185020/best_model'


def parse_gold_groups(s: str) -> list[set[int]]:
    """SciFact example: '2,3;5' denotes two valid rationale groups."""
    groups = []
    for chunk in str(s or '').split(';'):
        if chunk.strip():
            groups.append({int(x) for x in chunk.split(',') if x.strip()})
    return [x for x in groups if x]


def select_sentence_indices(probabilities: list[dict[str, float]], k: int) -> list[int]:
    """Rank by P(SUPPORT)+P(REFUTE); return original reading order.

    Scores are *uncalibrated* NLI outputs and are NOT probabilities of truth.
    """
    if k < 1:
        raise ValueError('k must be >= 1')
    ranked = sorted(range(len(probabilities)), key=lambda i: (- (
        probabilities[i]['SUPPORT'] + probabilities[i]['REFUTE']), i))
    return sorted(ranked[:k])


def rationale_hits(indices: list[int], groups: list[set[int]]) -> dict[str, bool]:
    selected = set(indices)
    return {
        'any': bool(groups) and any(bool(selected & gold) for gold in groups),
        'full': bool(groups) and any(gold <= selected for gold in groups),
    }


def detection_metrics(rows: list[dict]) -> dict:
    pos = {'SUPPORT', 'REFUTE'}
    tp = sum(r['gold'] in pos and r['predicted'] in pos for r in rows)
    fn = sum(r['gold'] in pos and r['predicted'] not in pos for r in rows)
    fp = sum(r['gold'] not in pos and r['predicted'] in pos for r in rows)
    tn = sum(r['gold'] not in pos and r['predicted'] not in pos for r in rows)
    return {
        'tp': tp, 'fn': fn, 'fp': fp, 'tn': tn,
        'sensitivity': tp / (tp + fn) if tp + fn else 0,
        'specificity': tn / (tn + fp) if tn + fp else 0,
        'precision': tp / (tp + fp) if tp + fp else 0,
        'accuracy': (tp + tn) / len(rows) if rows else 0,
    }


def conditional_stance_metrics(rows: list[dict]) -> dict:
    """Oracle gold-positive subset, force stance for analysis ONLY."""
    positives = [r for r in rows if r['gold'] in {'SUPPORT', 'REFUTE'}]
    matrix = {g: {p: 0 for p in ('SUPPORT', 'REFUTE')} for g in ('SUPPORT', 'REFUTE')}
    for r in positives:
        p = 'SUPPORT' if r['p_support'] >= r['p_refute'] else 'REFUTE'
        matrix[r['gold']][p] += 1
    f1s = []
    for c in ('SUPPORT', 'REFUTE'):
        tp = matrix[c][c]
        fp = sum(matrix[g][c] for g in matrix if g != c)
        fn = sum(matrix[c][p] for p in matrix[c] if p != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0)
    return {
        'n': len(positives),
        'accuracy': sum(matrix[x][x] for x in matrix) / len(positives) if positives else 0,
        'macro_f1': sum(f1s) / 2,
        'confusion': matrix,
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


class NLIScorer:
    def __init__(self, name: str, device: str, batch_size: int, max_length: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = ('mps' if torch.backends.mps.is_available() else 'cpu') if device == 'auto' else device
        if self.device == 'mps' and not torch.backends.mps.is_available():
            raise RuntimeError('Apple MPS unavailable; use --device cpu')
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.device).eval()
        self.label_map = {int(i): PRED.get(str(s).lower()) for i, s in self.model.config.id2label.items()}
        if set(self.label_map.values()) != set(LABELS):
            raise RuntimeError(f'Unexpected class mapping: {self.model.config.id2label}')
        print(f'Model: {name} | device: {self.device} | batch: {batch_size} | length: {max_length}', flush=True)

    def score(self, premises: list[str], hypotheses: list[str]) -> list[dict[str, float]]:
        if len(premises) != len(hypotheses):
            raise ValueError('premises and hypotheses must have equal length')
        out = []
        for start in range(0, len(premises), self.batch_size):
            end = min(start + self.batch_size, len(premises))
            features = self.tokenizer(
                premises[start:end], hypotheses[start:end],
                padding=True, truncation='only_first', max_length=self.max_length,
                return_tensors='pt',
            )
            features = {name: t.to(self.device) for name, t in features.items()}
            with self.torch.inference_mode():
                probs = self.torch.softmax(self.model(**features).logits, dim=-1).detach().cpu().tolist()
            for scores in probs:
                out.append({label: float(scores[idx]) for idx, label in self.label_map.items()})
            if end % 250 < self.batch_size or end == len(premises):
                print(f'  scored {end}/{len(premises)}', flush=True)
        return out


def annotated_gold_text(pair: dict, sentences: list[str]) -> str:
    groups = parse_gold_groups(pair['evidence_sentence_ids'])
    if not groups:
        return ''
    # Only a diagnostic oracle. The first rationale group is chosen without
    # inspecting model predictions. Multiple groups are valid alternatives.
    group = groups[0]
    if not group <= set(range(len(sentences))):
        raise ValueError(f'Invalid gold rationale sentence index for {pair["claim_id"]}/{pair["doc_id"]}')
    return ' '.join(sentences[i] for i in sorted(group))


def evaluate(name: str, pairs: list[dict], scores: list[dict[str, float]]) -> tuple[dict, list[dict]]:
    if len(scores) != len(pairs):
        raise ValueError('scores do not match pairs')
    rows = []
    for pair, prob in zip(pairs, scores):
        pred = max(prob, key=prob.get)
        rows.append({
            'claim_id': pair['claim_id'], 'doc_id': pair['doc_id'],
            'gold': pair['gold'], 'predicted': pred,
            'p_support': round(prob['SUPPORT'], 7),
            'p_refute': round(prob['REFUTE'], 7),
            'p_insufficient': round(prob['INSUFFICIENT_EVIDENCE'], 7),
        })
    metrics = classification_metrics([r['gold'] for r in rows], [r['predicted'] for r in rows])
    result = {
        'n': len(rows), 'accuracy': metrics['accuracy'],
        'macro_f1': metrics['macro_f1_on_present_classes'],
        'per_class': metrics['per_class'],
        'confusion': metrics['confusion'],
        'evidence_detection': detection_metrics(rows),
        'conditional_stance_on_gold_positive_pairs': conditional_stance_metrics(rows),
    }
    print(f'{name}: n={len(rows)}, 3-class accuracy={result["accuracy"]:.4f}, '
          f'macro-F1={result["macro_f1"]:.4f}; '
          f'evidence sensitivity={result["evidence_detection"]["sensitivity"]:.4f}; '
          f'conditional stance accuracy={result["conditional_stance_on_gold_positive_pairs"]["accuracy"]:.4f}', flush=True)
    return result, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-dir', type=Path, default=DATA)
    ap.add_argument('--split', choices=('dev', 'train'), default='dev')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--limit-claims', type=int, default=15, help='0 = all; default 15 for safety')
    ap.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    ap.add_argument('--max-length', type=int, default=256)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--prepare-only', action='store_true', help='Check data without model inference')
    args = ap.parse_args()
    if args.limit_claims < 0 or args.batch_size < 1 or args.max_length < 64:
        ap.error('--limit-claims >= 0, --batch-size >= 1, --max-length >= 64')

    corpus = read_corpus(args.data_dir / 'corpus.jsonl')
    claims = list(read_jsonl(args.data_dir / f'claims_{args.split}.jsonl'))
    if args.limit_claims:
        claims = claims[:args.limit_claims]
    pairs, skipped = prepare_pairs(claims, corpus, 'abstract')
    if not pairs:
        raise RuntimeError('No valid claim-document pairs to evaluate')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    outdir = Path('runs') / f'scifact_sentence_selection_{stamp}'
    outdir.mkdir(parents=True, exist_ok=True)
    print(f'SciFact {args.split}: {len(claims)} claims, {len(pairs)} known claim-document pairs; skipped={skipped}', flush=True)
    print(f'Output: {outdir}', flush=True)
    docs = [corpus[p['doc_id']]['abstract'] for p in pairs]
    flat_premises = []
    flat_hypotheses = []
    flat_coordinates = []
    for i, (pair, doc) in enumerate(zip(pairs, docs)):
        for sentence_i, sentence in enumerate(doc):
            flat_premises.append(sentence)
            flat_hypotheses.append(pair['claim'])
            flat_coordinates.append((i, sentence_i))
    manifest = {
        'split': args.split, 'claim_count': len(claims), 'known_pair_count': len(pairs),
        'positive_pairs': sum(p['gold'] != 'INSUFFICIENT_EVIDENCE' for p in pairs),
        'neutral_cited_pairs': sum(p['gold'] == 'INSUFFICIENT_EVIDENCE' for p in pairs),
        'scored_sentence_pairs': len(flat_premises), 'skipped': skipped,
        'model': args.model, 'max_length': args.max_length, 'batch_size': args.batch_size,
        'dev_labels_reused_for_exploratory_evaluation': args.split == 'dev',
        'gold_used_only_for_evaluation_and_oracle': True,
        'tasks': {},
    }
    if args.prepare_only:
        (outdir / 'summary.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Prepared {len(flat_premises)} claim-sentence candidate pairs. No model was loaded.', flush=True)
        return
    scorer = NLIScorer(args.model, args.device, args.batch_size, args.max_length)
    print('Scoring every sentence independently...', flush=True)
    probs_flat = scorer.score(flat_premises, flat_hypotheses)
    by_doc: list[list[dict[str, float]]] = [[] for _ in pairs]
    for (pair_index, sentence_i), prob in zip(flat_coordinates, probs_flat):
        assert len(by_doc[pair_index]) == sentence_i
        by_doc[pair_index].append(prob)

    print('Scoring full abstracts...', flush=True)
    full_text = [' '.join(doc) for doc in docs]
    manifest['tasks']['full_abstract'], rows_full = evaluate(
        'full abstract', pairs, scorer.score(full_text, [p['claim'] for p in pairs]))
    save_csv(outdir / 'full_abstract_predictions.csv', rows_full)

    selected_by_k = {}
    for k in (1, 3):
        selected = [select_sentence_indices(prob, k) for prob in by_doc]
        selected_by_k[k] = selected
        subset_text = [' '.join(d[j] for j in idxs) for d, idxs in zip(docs, selected)]
        print(f'Scoring selected top-{k} sentence snippets...', flush=True)
        manifest['tasks'][f'top_{k}'], rows = evaluate(
            f'top {k}', pairs, scorer.score(subset_text, [p['claim'] for p in pairs]))
        save_csv(outdir / f'top_{k}_predictions.csv', rows)
        hits = [rationale_hits(idxs, parse_gold_groups(p['evidence_sentence_ids']))
                for p, idxs in zip(pairs, selected) if p['gold'] != 'INSUFFICIENT_EVIDENCE']
        manifest['tasks'][f'top_{k}']['sentence_selection'] = {
            'evaluated_gold_positive_documents': len(hits),
            'hit_any_rationale_sentence': sum(h['any'] for h in hits) / len(hits) if hits else 0,
            'hit_complete_one_rationale_group': sum(h['full'] for h in hits) / len(hits) if hits else 0,
        }
        print(f'  Selection hit@{k} any={manifest["tasks"][f"top_{k}"]["sentence_selection"]["hit_any_rationale_sentence"]:.4f}; '
              f'complete={manifest["tasks"][f"top_{k}"]["sentence_selection"]["hit_complete_one_rationale_group"]:.4f}', flush=True)
        for row, idxs in zip(rows, selected):
            row['selected_sentence_ids'] = ','.join(str(i) for i in idxs)
        save_csv(outdir / f'top_{k}_with_sentence_ids.csv', rows)

    positive_pairs = []
    gold_premises = []
    for pair, sentences in zip(pairs, docs):
        gold_text = annotated_gold_text(pair, sentences)
        if gold_text:
            positive_pairs.append(pair)
            gold_premises.append(gold_text)
    print('Scoring gold rationale (oracle upper-reference, gold positive documents only)...', flush=True)
    manifest['tasks']['gold_rationale_oracle'], rows_gold = evaluate(
        'gold rationale oracle', positive_pairs,
        scorer.score(gold_premises, [p['claim'] for p in positive_pairs]))
    save_csv(outdir / 'gold_rationale_oracle_predictions.csv', rows_gold)

    audit_rows = []
    for i, pair in enumerate(pairs):
        gold_groups = parse_gold_groups(pair['evidence_sentence_ids'])
        audit_rows.append({
            'claim_id': pair['claim_id'], 'doc_id': pair['doc_id'], 'gold': pair['gold'],
            'gold_sentence_groups': pair['evidence_sentence_ids'],
            'selected_top1': ','.join(map(str, selected_by_k[1][i])),
            'selected_top3': ','.join(map(str, selected_by_k[3][i])),
            'top1_any_hit': int(rationale_hits(selected_by_k[1][i], gold_groups)['any']) if gold_groups else '',
            'top3_any_hit': int(rationale_hits(selected_by_k[3][i], gold_groups)['any']) if gold_groups else '',
            'top3_complete_hit': int(rationale_hits(selected_by_k[3][i], gold_groups)['full']) if gold_groups else '',
            'n_sentences': len(docs[i]),
        })
    save_csv(outdir / 'sentence_selection_audit.csv', audit_rows)
    (outdir / 'summary.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'RESULTS: {outdir}', flush=True)


if __name__ == '__main__':
    main()
