#!/usr/bin/env python3
"""Fine-tune an NLI cross-encoder for SciFact claim/abstract stance.

Training labels come only from SciFact cited abstracts:
- SUPPPORT/REFUTE where a cited or annotated abstract has gold evidence;
- INSUFFICIENT_EVIDENCE where a cited abstract has no annotated evidence.

The last label is dataset-specific: it does *not* prove a lack of evidence
in other articles or in full text. No Dev/test data is used for training,
checkpoint selection, or early stopping.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

LABELS = ("REFUTE", "SUPPORT", "INSUFFICIENT_EVIDENCE")
BASE_MODEL = "cross-encoder/nli-MiniLM2-L6-H768"


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def make_examples(claims: list[dict], corpus_rows: list[dict]) -> tuple[list[dict], dict]:
    corpus = {str(row["doc_id"]): row for row in corpus_rows}
    result = []
    statistics = Counter()
    seen = set()

    for claim in claims:
        claim_id = int(claim["id"])
        claim_text = claim.get("claim", "").strip()
        if not claim_text:
            statistics["empty_claim"] += 1
            continue
        annotated = claim.get("evidence") or {}
        citations = {str(x) for x in claim.get("cited_doc_ids", [])}
        doc_ids = sorted(citations | set(map(str, annotated)))
        if not annotated:
            statistics["claims_without_gold_evidence"] += 1
        if not doc_ids:
            statistics["claims_without_cited_docs"] += 1
        for doc_id in doc_ids:
            paper = corpus.get(doc_id)
            if not paper:
                statistics["missing_corpus_doc"] += 1
                continue
            sentences = paper.get("abstract") or []
            if not isinstance(sentences, list):
                statistics["nonlist_abstract"] += 1
                continue
            premise = " ".join(s.strip() for s in sentences if isinstance(s, str) and s.strip())
            if not premise:
                statistics["empty_abstract"] += 1
                continue

            evidence_items = annotated.get(doc_id) or annotated.get(int(doc_id), [])
            if evidence_items:
                signs = {item.get("label", "") for item in evidence_items}
                if len(signs) != 1 or signs - {"SUPPORT", "CONTRADICT"}:
                    statistics["conflicting_or_unknown_evidence"] += 1
                    continue
                label = "SUPPORT" if "SUPPORT" in signs else "REFUTE"
                source = "annotated_evidence"
            else:
                # Cited but not annotated as containing evidence in its abstract.
                label = "INSUFFICIENT_EVIDENCE"
                source = "cited_no_annotated_evidence"
            k = (claim_id, doc_id)
            if k in seen:
                statistics["duplicate_pair"] += 1
                continue
            seen.add(k)
            result.append({
                "claim_id": claim_id, "doc_id": doc_id,
                "hypothesis": claim_text, "premise": premise,
                "label": label, "label_id": LABELS.index(label),
                "source": source,
            })
            statistics[f"examples_{label}"] += 1
    statistics["examples_total"] = len(result)
    statistics["claims_with_examples"] = len({x["claim_id"] for x in result})
    return result, dict(statistics)


def split_by_claim(examples: list[dict], val_fraction: float, seed: int):
    if not 0 < val_fraction < 1:
        raise ValueError("--val-fraction must be strictly between 0 and 1")
    ids = sorted({x["claim_id"] for x in examples})
    if len(ids) < 10:
        raise ValueError("At least 10 distinct claims are required for grouped validation")
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, min(len(ids) - 1, round(len(ids) * val_fraction)))
    val_ids = set(ids[:n_val])
    train = [x for x in examples if x["claim_id"] not in val_ids]
    val = [x for x in examples if x["claim_id"] in val_ids]
    assert not ({x["claim_id"] for x in train} & {x["claim_id"] for x in val})
    return train, val


def metrics(gold: list[int], pred: list[int]) -> dict:
    if not gold or len(gold) != len(pred):
        raise ValueError("gold/pred lengths differ or no examples")
    cm = [[0] * len(LABELS) for _ in LABELS]
    for g, p in zip(gold, pred):
        cm[g][p] += 1
    per = {}
    for i, label in enumerate(LABELS):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(len(LABELS)) if j != i)
        fn = sum(cm[i][j] for j in range(len(LABELS)) if j != i)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per[label] = {"n": sum(cm[i]), "precision": precision, "recall": recall, "f1": f1}
    return {
        "accuracy": sum(cm[i][i] for i in range(len(LABELS))) / len(gold),
        "macro_f1": sum(per[label]["f1"] for label in LABELS) / len(LABELS),
        "confusion": {LABELS[i]: {LABELS[j]: cm[i][j] for j in range(len(LABELS))} for i in range(len(LABELS))},
        "per_class": per,
        "predicted": dict(Counter(LABELS[p] for p in pred)),
    }


def print_metrics(name: str, m: dict):
    print(f"{name}: accuracy={m['accuracy']:.4f} macro-F1={m['macro_f1']:.4f}")
    for label in LABELS:
        sub = m["per_class"][label]
        print(f"  {label}: n={sub['n']} F1={sub['f1']:.4f} recall={sub['recall']:.4f}")
    print("  predicted:", m["predicted"])


def evaluate(model, tokenizer, records: list[dict], device, max_length: int, batch_size: int):
    import torch
    model.eval()
    predictions, confidences = [], []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            enc = tokenizer(
                [r["premise"] for r in batch], [r["hypothesis"] for r in batch],
                max_length=max_length, truncation=True, padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=1).cpu()
            p = probs.argmax(dim=1).tolist()
            predictions.extend(p)
            confidences.extend(probs.max(dim=1).values.tolist())
    return metrics([r["label_id"] for r in records], predictions), predictions, confidences


def save_predictions(path: Path, records: list[dict], predictions: list[int], confidences: list[float]):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_id", "doc_id", "gold", "predicted", "confidence_uncalibrated", "source", "claim"])
        for r, p, c in zip(records, predictions, confidences):
            w.writerow([r["claim_id"], r["doc_id"], r["label"], LABELS[p], f"{c:.6f}", r["source"], r["hypothesis"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", default="data/scifact_official/data/claims_train.jsonl")
    parser.add_argument("--corpus", default="data/scifact_official/data/corpus.jsonl")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--dry-run", action="store_true", help="Inspect dataset; no model downloads/training")
    parser.add_argument("--limit-claims", type=int, default=0, help="Quick smoke test only; 0 = all")
    parser.add_argument("--output", default="", help="New result directory; default timestamped under runs/")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_length < 32 or args.limit_claims < 0:
        parser.error("epochs and batch-size must be positive, max-length>=32, limit-claims>=0")

    claims = load_jsonl(Path(args.claims))
    corpus = load_jsonl(Path(args.corpus))
    if args.limit_claims:
        claims = claims[:args.limit_claims]
    records, audit = make_examples(claims, corpus)
    if not records:
        raise SystemExit("No usable pairs found; inspect paths and SciFact evidence format")
    train, val = split_by_claim(records, args.val_fraction, args.seed)
    print(f"Claims loaded={len(claims)}; corpus abstracts={len(corpus)}")
    print("Data audit:", json.dumps(audit, ensure_ascii=False, sort_keys=True))
    for name, part in (("train", train), ("holdout", val)):
        count = Counter(x["label"] for x in part)
        print(f"{name}: claims={len({x['claim_id'] for x in part})}; pairs={len(part)}; by_label={dict(count)}")
    if any(not any(x["label"] == label for x in part) for part in (train, val) for label in LABELS):
        print("WARNING: One split lacks a label; check split/seed before drawing conclusions")
    if args.dry_run:
        print("DRY RUN: Training has not started. First example:")
        first = records[0]
        print({k: v for k, v in first.items() if k not in {"premise"}})
        print("premise_preview:", first["premise"][:250])
        return

    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    dev = args.device
    if dev == "auto":
        dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print(f"Loading model={args.model} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)

    # Map SciFact labels onto the ORIGINAL NLI output head without reinitializing it.
    # The referenced model uses contradiction=0, entailment=1, neutral=2.
    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    expected = {0: "contradiction", 1: "entailment", 2: "neutral"}
    if id2label != expected:
        raise ValueError(f"Model's NLI output mapping differs from expected: {id2label}")
    model.to(device)

    out = Path(args.output) if args.output else Path("runs") / f"scifact_evidence_train_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    baseline, base_preds, base_conf = evaluate(model, tokenizer, val, device, args.max_length, args.batch_size)
    print_metrics("Pretrained baseline (holdout)", baseline)
    save_predictions(out / "holdout_baseline.csv", val, base_preds, base_conf)

    def collate(batch):
        t = tokenizer(
            [r["premise"] for r in batch], [r["hypothesis"] for r in batch],
            max_length=args.max_length, truncation=True, padding=True, return_tensors="pt",
        )
        t["labels"] = torch.tensor([r["label_id"] for r in batch], dtype=torch.long)
        return t

    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=gen)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    best = -math.inf
    best_epoch = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, num_pairs = 0.0, 0
        for step, batch in enumerate(loader, start=1):
            labels = batch.pop("labels").to(device)
            tokens = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(**tokens).logits.float()
            loss = torch.nn.functional.cross_entropy(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.item()) * labels.size(0)
            num_pairs += labels.size(0)
            if step % 25 == 0:
                print(f"  Epoch {epoch}/{args.epochs}: {step}/{len(loader)} batches")

        evaluation, pred, conf = evaluate(model, tokenizer, val, device, args.max_length, args.batch_size)
        train_loss = loss_sum / max(1, num_pairs)
        history.append({"epoch": epoch, "train_loss": train_loss, "holdout": evaluation})
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}")
        print_metrics("  Holdout", evaluation)
        if evaluation["macro_f1"] > best:
            best = evaluation["macro_f1"]
            best_epoch = epoch
            checkpoint = out / "best_model"
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            save_predictions(out / "holdout_best.csv", val, pred, conf)
            print("  Saved best checkpoint")

    report = {
        "scope": "SciFact cited-abstract three-way labels; neutral = cited/no annotated evidence",
        "caveats": [
            "The official SciFact dev/test split is not used for training or checkpoint selection.",
            "Internal holdout is used for model selection; its best-epoch score is optimistically biased.",
            "No calibrated probabilities or end-to-end document retrieval/verification are measured.",
            "A missing annotation does not prove a claim globally has insufficient evidence.",
        ],
        "model": args.model, "device": str(device),
        "settings": vars(args), "audit": audit,
        "train_claims": len({x["claim_id"] for x in train}),
        "holdout_claims": len({x["claim_id"] for x in val}),
        "train_pairs": len(train), "holdout_pairs": len(val),
        "train_label_count": dict(Counter(x["label"] for x in train)),
        "holdout_label_count": dict(Counter(x["label"] for x in val)),
        "baseline": baseline, "best_epoch": best_epoch,
        "best_holdout_macro_f1": best, "history": history,
        "best_model_path": str(out / "best_model"),
    }
    (out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {out}")
    print(f"BEST epoch={best_epoch}; baseline macro-F1={baseline['macro_f1']:.4f}; tuned macro-F1={best:.4f}")
    print("Important: only an internal grouped holdout; do not interpret as independent test performance.")


if __name__ == "__main__":
    main()
