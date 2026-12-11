#!/usr/bin/env python3
"""SplotDB Evidence Verification v0.1 (research-only, read-only).

Zero-shot NLI evaluation on original SciFact train/dev annotations.
Does not touch SplotDB's SQLite database or train on SciFact dev labels.

Two clearly different settings:
  abstract: known claim-document pairs; positives = annotated evidence documents,
            NEI = *cited* documents with no annotated evidence.
  rationale: oracle evidence snippets; SUPPORT/REFUTE only (no NEI).

These tests are not end-to-end fact checking: retrieval/evidence sentence
identification are GIVEN by the dataset. Predictions are NOT verified facts.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

DATA = Path('data/scifact_official/data')
MODEL_NAME = 'cross-encoder/nli-MiniLM2-L6-H768'
GOLD = {'SUPPORT': 'SUPPORT', 'CONTRADICT': 'REFUTE'}
PRED = {'entailment': 'SUPPORT', 'contradiction': 'REFUTE', 'neutral': 'INSUFFICIENT_EVIDENCE'}
LABELS = ('SUPPORT', 'REFUTE', 'INSUFFICIENT_EVIDENCE')


def read_jsonl(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run the SciFact download/unpack step.')
    with path.open(encoding='utf-8') as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as ex:
                    raise ValueError(f'Bad JSON: {path}:{line_no}') from ex


def read_corpus(path: Path) -> dict[str, dict[str, Any]]:
    corpus = {}
    for row in read_jsonl(path):
        doc_id = str(row['doc_id'])
        abstract = row.get('abstract', [])
        if not isinstance(abstract, list) or not all(isinstance(s, str) for s in abstract):
            raise ValueError(f'Expected sentence list in corpus document {doc_id}')
        if doc_id in corpus:
            raise ValueError(f'Duplicate corpus document {doc_id}')
        corpus[doc_id] = row
    return corpus


def prepare_pairs(claims: list[dict], corpus: dict, mode: str):
    """Return pairs and audit counts; avoid hallucinating negative labels.

    NLI premise -> document abstract or gold evidence sentences.
    NLI hypothesis -> claim.
    """
    rows = []
    skipped = Counter()
    for claim in claims:
        claim_id = str(claim['id'])
        hypothesis = claim.get('claim', '')
        if not hypothesis:
            skipped['blank_claim'] += 1
            continue
        evidence = claim.get('evidence') or {}
        if not isinstance(evidence, dict):
            raise ValueError(f'Invalid evidence in claim {claim_id}')
        doc_ids = set(map(str, claim.get('cited_doc_ids') or []))
        for evidence_id in evidence:
            doc_ids.add(str(evidence_id))
        for doc_id in sorted(doc_ids):
            doc = corpus.get(doc_id)
            if doc is None:
                skipped['missing_document'] += 1
                continue
            title = doc.get('title', '')
            abstract = doc['abstract']
            rationales = evidence.get(doc_id) or []
            valid = []
            for reason in rationales:
                label = GOLD.get(str(reason.get('label', '')).upper())
                if label is None:
                    skipped['unknown_gold_label'] += 1
                    continue
                indices = reason.get('sentences', [])
                if not indices or any(not isinstance(i, int) or i < 0 or i >= len(abstract) for i in indices):
                    skipped['invalid_sentence_indices'] += 1
                    continue
                valid.append((label, list(dict.fromkeys(indices))))

            if mode == 'rationale':
                for j, (label, indices) in enumerate(valid):
                    rows.append({
                        'claim_id': claim_id, 'doc_id': doc_id, 'rationale_id': j,
                        'claim': hypothesis, 'premise': ' '.join(abstract[i] for i in indices),
                        'gold': label, 'evidence_sentence_ids': ','.join(map(str, indices)),
                        'title': title, 'source': 'gold_rationale',
                    })
                continue

            labels_for_doc = {label for label, _ in valid}
            if len(labels_for_doc) > 1:
                skipped['conflicting_gold_labels'] += 1
                continue
            if labels_for_doc:
                gold = next(iter(labels_for_doc))
                source = 'annotated_evidence'
            elif doc_id in set(map(str, evidence)):
                # Evidence annotation present, but invalid/empty: don't call it NEI.
                skipped['unusable_evidence'] += 1
                continue
            else:
                # Only specifically cited, unannotated documents (not arbitrary distractors).
                gold = 'INSUFFICIENT_EVIDENCE'
                source = 'cited_without_evidence_annotation'
            if not abstract:
                skipped['empty_abstract'] += 1
                continue
            rows.append({
                'claim_id': claim_id, 'doc_id': doc_id, 'rationale_id': '',
                'claim': hypothesis, 'premise': ' '.join(abstract), 'gold': gold,
                'evidence_sentence_ids': ';'.join(
                    ','.join(map(str, idxs)) for _, idxs in valid
                ),
                'title': title, 'source': source,
            })
    return rows, dict(skipped)


def classification_metrics(gold: list[str], pred: list[str]):
    n = len(gold)
    confusion = {a: {b: 0 for b in LABELS} for a in LABELS}
    for a, b in zip(gold, pred):
        confusion[a][b] += 1
    per_class = {}
    for label in LABELS:
        tp = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[r][label] for r in LABELS)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {'support': support, 'precision': precision, 'recall': recall, 'f1': f1}
    available = [k for k in LABELS if per_class[k]['support']]
    return {
        'n': n,
        'accuracy': sum(a == b for a, b in zip(gold, pred)) / n if n else 0,
        'macro_f1_on_present_classes': sum(per_class[k]['f1'] for k in available) / len(available) if available else 0,
        'per_class': per_class, 'confusion': confusion,
    }


def save_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_model(rows, model_name, device, max_length, batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Loading NLI model: {model_name} | device={device}', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
    label_map = {int(i): PRED.get(str(s).lower()) for i, s in model.config.id2label.items()}
    if set(label_map.values()) != set(LABELS):
        raise RuntimeError(f'Unexpected model label mapping: {model.config.id2label}')
    output = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        encoded = tokenizer(
            [r['premise'] for r in batch],
            [r['claim'] for r in batch],
            padding=True,
            truncation='only_first',  # preserve whole hypothesis where possible
            max_length=max_length,
            return_tensors='pt',
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.inference_mode():
            probs = torch.softmax(model(**encoded).logits, dim=-1).detach().cpu().tolist()
        for row, scores in zip(batch, probs):
            best = max(range(len(scores)), key=lambda i: scores[i])
            outcome = dict(row)
            outcome.update({'predicted': label_map[best], 'confidence_uncalibrated': round(scores[best], 6)})
            for index, label in label_map.items():
                outcome[f'p_{label.lower()}'] = round(scores[index], 6)
            outcome['correct'] = int(row['gold'] == outcome['predicted'])
            # Avoid storing entire abstracts twice in the output CSV.
            outcome.pop('premise')
            output.append(outcome)
        if (start + len(batch)) % 100 < batch_size or (start + len(batch)) == len(rows):
            print(f'  scored {start + len(batch)}/{len(rows)} pairs', flush=True)
    return output, device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--split', choices=('dev', 'train'), default='dev')
    parser.add_argument('--limit-claims', type=int, default=0, help='0 = all claims')
    parser.add_argument('--mode', choices=('abstract', 'rationale', 'both'), default='both')
    parser.add_argument('--model', default=MODEL_NAME)
    parser.add_argument('--device', choices=('auto', 'mps', 'cpu'), default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=384)
    parser.add_argument('--prepare-only', action='store_true', help='Validate and export pairs; do not download a model')
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_length < 64 or args.limit_claims < 0:
        parser.error('batch-size >= 1, max-length >= 64, limit-claims >= 0 are required')
    corpus = read_corpus(args.data_dir / 'corpus.jsonl')
    claims = list(read_jsonl(args.data_dir / f'claims_{args.split}.jsonl'))
    if args.limit_claims:
        claims = claims[:args.limit_claims]
    print(f'Official SciFact: {len(corpus)} abstracts; {len(claims)} claims in {args.split}', flush=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    output_dir = Path('runs') / f'scifact_verification_{stamp}'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json = {'split': args.split, 'claim_count': len(claims), 'corpus_count': len(corpus),
                   'model': args.model, 'max_length': args.max_length, 'batch_size': args.batch_size,
                   'prepare_only': args.prepare_only, 'evaluations': {}}
    for mode in ('abstract', 'rationale') if args.mode == 'both' else (args.mode,):
        pairs, skipped = prepare_pairs(claims, corpus, mode)
        print(f'{mode}: {len(pairs)} pairs | skipped={skipped}', flush=True)
        output_json['evaluations'][mode] = {'pairs': len(pairs), 'skipped': skipped, 'labels': dict(Counter(p['gold'] for p in pairs))}
        if not pairs:
            continue
        save_csv(output_dir / f'{mode}_pairs.csv', [{k: v for k, v in p.items() if k != 'premise'} for p in pairs])
        if args.prepare_only:
            continue
        output, actual_device = run_model(pairs, args.model, args.device, args.max_length, args.batch_size)
        metrics = classification_metrics([r['gold'] for r in output], [r['predicted'] for r in output])
        output_json['evaluations'][mode].update({'metrics': metrics, 'device': actual_device})
        save_csv(output_dir / f'{mode}_predictions.csv', output)
        print(f'{mode}: accuracy={metrics["accuracy"]:.4f}; macro-F1={metrics["macro_f1_on_present_classes"]:.4f}', flush=True)
        for label, scores in metrics['per_class'].items():
            if scores['support']:
                print(f'  {label}: n={scores["support"]}, F1={scores["f1"]:.4f}', flush=True)
    (output_dir / 'summary.json').write_text(json.dumps(output_json, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Wyniki zapisano w: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
