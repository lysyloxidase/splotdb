#!/usr/bin/env python3
"""Aggregate blinded human review of a targeted HealthVer sample.

Research only. No model calls, no database writes. This is NOT an unbiased
estimate of HealthVer test performance: all 60 pairs were error-stratified.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path

LABELS = {"SUPPORT", "REFUTE", "INSUFFICIENT_EVIDENCE", "UNDETERMINABLE"}
SUFFICIENCY = {"yes", "no", "unclear"}


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def make_key(row):
    return f"{row['claim_id']}::{row['doc_id']}"


def aggregate(source_rows: list[dict], annotations: list[dict]):
    source = {}
    for r in source_rows:
        k = make_key(r)
        if k in source:
            raise ValueError(f"Duplicate source pair: {k}")
        source[k] = r
    manual = {}
    for r in annotations:
        k = r.get("row_key", "").strip() or make_key(r)
        if k not in source:
            raise ValueError(f"Unknown review pair: {k}")
        if k in manual:
            raise ValueError(f"Duplicate annotation: {k}")
        label = r.get("human_label", "").strip()
        suff = r.get("evidence_sufficient", "").strip()
        if label and label not in LABELS:
            raise ValueError(f"Unknown label for {k}: {label!r}")
        if suff and suff not in SUFFICIENCY:
            raise ValueError(f"Unknown sufficiency for {k}: {suff!r}")
        manual[k] = r

    joined, groups = [], defaultdict(list)
    for k, s in source.items():
        a = manual.get(k, {})
        label, suff = a.get("human_label", "").strip(), a.get("evidence_sufficient", "").strip()
        done = bool(label and suff)
        r = {
            "row_key": k,
            "review_group": s["review_group"],
            "claim_id": s["claim_id"],
            "doc_id": s["doc_id"],
            "gold": s["gold"],
            "stage_error": s["stage_error"],
            "old_selected": s["old_selected"],
            "new_selected": s["new_selected"],
            "reviewer_id": a.get("reviewer_id", ""),
            "human_label": label,
            "evidence_sufficient": suff,
            "annotation_questionable": a.get("annotation_questionable", ""),
            "error_type": a.get("error_type", ""),
            "review_notes": a.get("review_notes", ""),
            "reviewed_at_utc": a.get("reviewed_at_utc", ""),
            "completed": "yes" if done else "no",
            "label_agrees_with_gold": (
                "yes" if label == s["gold"] else "no"
            ) if done and label != "UNDETERMINABLE" else "",
        }
        joined.append(r)
        groups[r["review_group"]].append(r)

    def summarize(rows):
        complete = [r for r in rows if r["completed"] == "yes"]
        resolved = [r for r in complete if r["human_label"] != "UNDETERMINABLE"]
        agreement = sum(r["label_agrees_with_gold"] == "yes" for r in resolved)
        return {
            "total": len(rows),
            "completed": len(complete),
            "reviewer_labels": dict(Counter(r["human_label"] for r in complete)),
            "gold_labels_in_reviewed": dict(Counter(r["gold"] for r in complete)),
            "sufficiency_in_reviewed": dict(Counter(r["evidence_sufficient"] for r in complete)),
            "annotation_questionable_yes": sum(r["annotation_questionable"] == "yes" for r in complete),
            "resolved_labels": len(resolved),
            "label_matches_gold": agreement,
            "label_disagrees_gold": len(resolved) - agreement,
            "label_concordance_among_resolved": round(agreement / len(resolved), 4) if resolved else None,
        }

    summary = {
        "purpose": "Diagnosis of deliberately error-stratified HealthVer cases; not test accuracy or detector sensitivity",
        "overall": summarize(joined),
        "by_review_group": {k: summarize(v) for k, v in sorted(groups.items())},
        "warnings": [
            "Human labels are for the claim versus the supplied abstract, not global biomedical truth.",
            "The 60 cases are targeted, nonrandom, and may share claims/documents; do not extrapolate rates to all 903 pairs.",
            "HealthVer test has already been used diagnostically; do not train/tune on these results and report re-evaluation on the same test as independent.",
            "A single reviewer's judgment is not expert consensus. Disputed cases require second review and adjudication.",
        ],
    }
    return summary, joined


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, required=True, help="Exported CSV from the offline review form")
    p.add_argument("--source", type=Path, default=Path("data/healthver_manual_review_60.csv"))
    p.add_argument("--output-dir", type=Path, default=None)
    args = p.parse_args()
    if not args.annotations.is_file() or not args.source.is_file():
        p.error("CSV file not found. Check --annotations and --source paths.")
    summary, joined = aggregate(read_csv(args.source), read_csv(args.annotations))
    out = args.output_dir or Path("runs") / ("healthver_manual_review_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "review_joined.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(joined[0].keys()))
        writer.writeheader()
        writer.writerows(joined)
    stats = summary["overall"]
    print(f"Reviewed {stats['completed']}/{stats['total']} pairs; resolved={stats['resolved_labels']}")
    print("Human labels:", stats["reviewer_labels"])
    print("Agreement with HealthVer (diagnostic only):", stats["label_concordance_among_resolved"])
    for k,v in summary["by_review_group"].items():
        print(f"  {k}: {v['completed']}/{v['total']} reviewed; questionable={v['annotation_questionable_yes']}; match={v['label_matches_gold']}, mismatch={v['label_disagrees_gold']}")
    print("Output:", out)
    print("Warning: targeted error sample. Do not interpret proportions as overall performance.")


if __name__ == "__main__":
    main()
