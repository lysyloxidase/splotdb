#!/usr/bin/env python3
"""Evidence Evaluation v0.3: provenance-aware, read-only HealthVer analysis.

Separates (1) official benchmark protocol, (2) explicitly annotated evidence,
and (3) cited documents with no annotated evidence. Model abstention is separate
from insufficient evidence; two AI passes are diagnostics, not ground truth.

No models are loaded. No checkpoint or original input is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

EXPLICIT_LABELS = {"SUPPORT", "REFUTE"}
BENCHMARK_LABELS = EXPLICIT_LABELS | {"INSUFFICIENT_EVIDENCE"}
PRED_LABELS = BENCHMARK_LABELS | {"UNCERTAIN"}
PROVENANCES = {"EXPLICIT_EVIDENCE", "CITED_NO_EVIDENCE_ANNOTATION"}
POLICIES = ("old_selected", "new_selected", "new_uncertain")


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def key(row: dict) -> tuple[str, str]:
    return str(row.get("claim_id", "")).strip(), str(row.get("doc_id", "")).strip()


def index_unique(rows: list[dict], name: str) -> dict[tuple[str, str], dict]:
    result = {}
    for row in rows:
        pair = key(row)
        if not all(pair):
            raise ValueError(f"Missing claim_id/doc_id in {name}: {pair}")
        if pair in result:
            raise ValueError(f"Duplicate claim-doc pair in {name}: {pair}")
        result[pair] = row
    return result


def validate_inputs(pairs: list[dict], provenance: list[dict], source_summary: dict) -> list[dict]:
    """Strict provenance verification; no silent label repairs."""
    if source_summary.get("source_data_verified_with_original_tarball") is not True:
        raise ValueError("Source provenance summary MUST confirm original tarball verification")
    pidx = index_unique(pairs, "per_pair")
    vidx = index_unique(provenance, "provenance")
    if pidx.keys() != vidx.keys():
        missing = sorted(set(pidx) - set(vidx))[:3]
        extra = sorted(set(vidx) - set(pidx))[:3]
        raise ValueError(f"Provenance key mismatch (missing={missing}, extra={extra})")
    if source_summary.get("n_pairs") != len(pairs):
        raise ValueError("Source provenance summary count does not match per_pair CSV")

    output = []
    for identifier, pair in pidx.items():
        src = vidx[identifier]
        label = pair.get("gold", "").strip()
        source = src.get("source_label_provenance", "").strip()
        if label not in BENCHMARK_LABELS or label != src.get("gold", "").strip():
            raise ValueError(f"Gold label mismatch or unknown label: {identifier}")
        if source not in PROVENANCES or src.get("source_verification", "").strip() != "YES_MATCHED_UPSTREAM_ARCHIVE":
            raise ValueError(f"Unverified source provenance: {identifier}")
        if source == "EXPLICIT_EVIDENCE" and label not in EXPLICIT_LABELS:
            raise ValueError(f"Explicit evidence must be SUPPORT/REFUTE: {identifier}")
        if source == "CITED_NO_EVIDENCE_ANNOTATION" and label != "INSUFFICIENT_EVIDENCE":
            raise ValueError(f"Protocol NEI expected for no-annotation citation: {identifier}")
        for policy in POLICIES:
            if pair.get(policy, "").strip() not in PRED_LABELS:
                raise ValueError(f"Invalid {policy}: {identifier} {pair.get(policy)!r}")
        score = pair.get("p_evidence_uncalibrated", "")
        try:
            value = float(score)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid evidence score for {identifier}: {score!r}") from None
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Evidence score outside [0,1]: {identifier}")

        # Do not substitute a missing evidence annotation with true neutral gold.
        row = dict(pair)
        row["source_annotation_status"] = source
        row["source_verified"] = "YES"
        row["official_benchmark_label"] = label
        row["semantic_reference_label"] = label if source == "EXPLICIT_EVIDENCE" else "NOT_ANNOTATED"
        row["is_semantically_judged"] = "YES" if source == "EXPLICIT_EVIDENCE" else "NO"
        row["evidence_score_type"] = "UNCALIBRATED_MODEL_SCORE"
        output.append(row)

    if sum(r["is_semantically_judged"] == "YES" for r in output) != source_summary.get("n_explicit_support_refute"):
        raise ValueError("Explicit evidence count conflicts with verified source summary")
    if sum(r["is_semantically_judged"] == "NO" for r in output) != source_summary.get("n_cited_unannotated_NEI"):
        raise ValueError("Cited-unannotated count conflicts with verified source summary")
    return output


def safe_div(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def score_official(rows: list[dict], policy: str) -> dict:
    """Original 3-way protocol, intentionally retaining operational NEI as benchmark."""
    n = len(rows)
    decided = [r for r in rows if r[policy] != "UNCERTAIN"]
    correct = sum(r[policy] == r["official_benchmark_label"] for r in rows)
    correct_decided = sum(r[policy] == r["official_benchmark_label"] for r in decided)
    return {
        "n": n,
        "prediction_distribution": dict(sorted(Counter(r[policy] for r in rows).items())),
        "official_protocol_accuracy_with_uncertain_counted_incorrect": safe_div(correct, n),
        "official_protocol_correct": correct,
        "decided_coverage_including_insufficient_as_decision": safe_div(len(decided), n),
        "official_protocol_accuracy_among_decided": safe_div(correct_decided, len(decided)),
        "warning": "Operational NEI from cited-without-evidence-annotation, NOT verified absence of biomedical evidence",
    }


def score_explicit(rows: list[dict], policy: str) -> dict:
    """Evaluate only documents explicitly labeled SUPPORT/REFUTE by source."""
    positive = [r for r in rows if r["is_semantically_judged"] == "YES"]
    n = len(positive)
    correct = sum(r[policy] == r["semantic_reference_label"] for r in positive)
    decided = [r for r in positive if r[policy] in EXPLICIT_LABELS]
    correct_decided = sum(r[policy] == r["semantic_reference_label"] for r in decided)
    supports = [r for r in positive if r[policy] == "SUPPORT"]
    refute_gold = [r for r in positive if r["semantic_reference_label"] == "REFUTE"]
    support_gold = [r for r in positive if r["semantic_reference_label"] == "SUPPORT"]
    detector_rejected = sum(float(r["p_evidence_uncalibrated"]) < 0.5 for r in positive)
    counts = Counter(r[policy] for r in positive)
    return {
        "n_explicit_annotated_pairs": n,
        "gold_support": len(support_gold),
        "gold_refute": len(refute_gold),
        "all_explicit_accuracy_insufficient_and_uncertain_counted_incorrect": safe_div(correct, n),
        "correct_explicit_pairs": correct,
        "stance_coverage_on_explicit_pairs": safe_div(len(decided), n),
        "stance_accuracy_among_support_refute_decisions": safe_div(correct_decided, len(decided)),
        "support_precision_WITHIN_EXPLICIT_POSITIVE_SUBSET_only": safe_div(sum(r["semantic_reference_label"] == "SUPPORT" for r in supports), len(supports)),
        "support_recall": safe_div(sum(r[policy] == "SUPPORT" for r in support_gold), len(support_gold)),
        "refute_recall": safe_div(sum(r[policy] == "REFUTE" for r in refute_gold), len(refute_gold)),
        "refute_as_support_count": sum(r[policy] == "SUPPORT" for r in refute_gold),
        "refute_as_support_fraction_of_gold_refute": safe_div(sum(r[policy] == "SUPPORT" for r in refute_gold), len(refute_gold)),
        "detector_score_below_0_5_on_explicit_pairs": detector_rejected,
        "detector_score_below_0_5_fraction": safe_div(detector_rejected, n),
        "prediction_distribution": dict(sorted(counts.items())),
        "warning": "These are explicitly annotated source labels; they do not independently verify whole-abstract scientific entailment",
    }


def score_unannotated(rows: list[dict], policy: str) -> dict:
    unknown = [r for r in rows if r["is_semantically_judged"] == "NO"]
    return {
        "n_cited_without_explicit_evidence_annotation": len(unknown),
        "prediction_distribution_without_correctness_judgment": dict(sorted(Counter(r[policy] for r in unknown).items())),
        "pred_support_unverified": sum(r[policy] == "SUPPORT" for r in unknown),
        "pred_refute_unverified": sum(r[policy] == "REFUTE" for r in unknown),
        "note": "NOT_ANNOTATED is not a negative reference label. No TP/FP/TN/FN are computed for this subset.",
    }


def paired_comparison(rows: list[dict], earlier: str = "old_selected", later: str = "new_selected") -> dict:
    explicit = [r for r in rows if r["is_semantically_judged"] == "YES"]
    improved = [r for r in explicit if r[earlier] != r["semantic_reference_label"] and r[later] == r["semantic_reference_label"]]
    degraded = [r for r in explicit if r[earlier] == r["semantic_reference_label"] and r[later] != r["semantic_reference_label"]]
    changed = [r for r in explicit if r[earlier] != r[later]]
    return {
        "compared_policies": [earlier, later],
        "n_paired_explicit_pairs": len(explicit),
        "improved_pairs": len(improved),
        "degraded_pairs": len(degraded),
        "net_improvement": len(improved) - len(degraded),
        "changed_predictions_on_explicit_pairs": len(changed),
        "note": "Descriptive paired counts; repeated claims and prior test exposure preclude an independent generalization claim.",
    }


def build_review_queue(rows: list[dict]) -> list[dict]:
    """Prioritize distinct problems; NEVER call unannotated docs false positives."""
    review = []
    for row in rows:
        gold = row["semantic_reference_label"]
        old, new = row["old_selected"], row["new_selected"]
        if gold == "REFUTE" and new == "SUPPORT":
            reason = "P0_EXPLICIT_REFUTE_PREDICTED_SUPPORT"
        elif gold == "SUPPORT" and new == "REFUTE":
            reason = "P1_EXPLICIT_SUPPORT_PREDICTED_REFUTE"
        elif gold in EXPLICIT_LABELS and new == "INSUFFICIENT_EVIDENCE":
            reason = "P2_EXPLICIT_EVIDENCE_REJECTED"
        elif gold == "NOT_ANNOTATED" and new in EXPLICIT_LABELS:
            reason = "P3_UNANNOTATED_MODEL_PREDICTION_NOT_AN_ERROR"
        elif gold in EXPLICIT_LABELS and old != new:
            reason = "P4_CHANGED_EXPLICIT_PREDICTION"
        else:
            continue
        review.append({
            "review_priority": reason,
            "claim_id": row["claim_id"], "doc_id": row["doc_id"],
            "source_annotation_status": row["source_annotation_status"],
            "semantic_reference_label": gold,
            "old_selected": old, "new_selected": new, "new_uncertain": row["new_uncertain"],
            "p_evidence_uncalibrated": row["p_evidence_uncalibrated"],
            "claim": row.get("claim", ""), "title": row.get("title", ""),
            "abstract": row.get("abstract", ""),
        })
    review.sort(key=lambda r: (r["review_priority"], r["claim_id"], r["doc_id"]))
    return review


def attach_ai_diagnostics(rows: list[dict], case_map: list[dict], ai_reviews: list[dict]) -> tuple[list[dict], dict]:
    """AI labels are joined for *diagnostics only*, never used in performance scores."""
    pairidx = index_unique(rows, "analysis rows")
    mapped = {}
    for item in case_map:
        cid = item.get("case_id", "").strip()
        if not cid or cid in mapped:
            raise ValueError(f"Missing or duplicate case ID in case-map: {cid}")
        identifier = key(item)
        if identifier not in pairidx:
            raise ValueError(f"AI case maps to absent source pair: {cid} -> {identifier}")
        mapped[cid] = identifier
    joined = []
    seen = set()
    for assessment in ai_reviews:
        cid = assessment.get("case_id", "").strip()
        if cid in seen or cid not in mapped:
            raise ValueError(f"Duplicate or unknown AI case ID {cid!r}")
        seen.add(cid)
        src = pairidx[mapped[cid]]
        row = {
            "case_id": cid, "claim_id": src["claim_id"], "doc_id": src["doc_id"],
            "source_annotation_status": src["source_annotation_status"],
            "benchmark_operational_label": src["official_benchmark_label"],
            "semantic_reference_label": src["semantic_reference_label"],
            "old_selected": src["old_selected"], "new_selected": src["new_selected"],
            "AI_01_label_NOT_GOLD": assessment.get("AI_01_label", ""),
            "AI_02_label_NOT_GOLD": assessment.get("AI_02_label", ""),
            "AI_agreement": str(assessment.get("AI_01_label", "") == assessment.get("AI_02_label", "")),
            "review_note": "Same-model AI diagnostic judgments. Not reference truth; no performance claims.",
        }
        joined.append(row)
    return joined, {
        "n_ai_diagnostic_pairs": len(joined),
        "n_same_model_passes_agree": sum(x["AI_agreement"] == "True" for x in joined),
        "warning": "Two assessments from the same AI are not two independent expert raters. AI labels do not replace source benchmark gold.",
    }


def run(args: argparse.Namespace) -> dict:
    pairs = read_csv(args.per_pair)
    provenance = read_csv(args.provenance)
    with open(args.source_summary, encoding="utf-8") as file:
        source_summary = json.load(file)
    rows = validate_inputs(pairs, provenance, source_summary)
    source_counts = dict(sorted(Counter(r["source_annotation_status"] for r in rows).items()))
    print("Verified HealthVer pairs:", len(rows), "|", source_counts)
    print("Distinct claim IDs:", len({r["claim_id"] for r in rows}))
    if args.prepare_only:
        print("PREPARE ONLY: source-verified inputs, no output files written")
        return {}

    metrics = {
        "experiment": "SplotDB Evidence Evaluation v0.3 / provenance-aware diagnostics",
        "source_verified_with_original_tarball": True,
        "training_or_tuning_performed": False,
        "test_set_status": "PREVIOUSLY_INSPECTED_HEALTHVER_TEST_NOT_FRESH",
        "total_pairs": len(rows),
        "source_annotation_counts": source_counts,
        "n_unique_claims": len({r["claim_id"] for r in rows}),
        "official_benchmark_protocol": {},
        "explicit_support_refute_subset": {},
        "cited_without_evidence_annotation_subset": {},
        "paired_old_vs_new": paired_comparison(rows),
        "caveats": [
            "Original HealthVer MultiVerS operational NEI must remain available for literature benchmark comparison.",
            "Cited without explicit evidence annotation is NOT proven insufficient evidence in the abstract.",
            "Only explicitly annotated SUPPORT/REFUTE pairs are semantically scored here.",
            "Model UNCERTAIN means abstention; it is distinct from INSUFFICIENT_EVIDENCE and NOT_ANNOTATED.",
            "HealthVer TEST has been analyzed repeatedly; outcomes are diagnostics, not an untouched independent test.",
            "AI reviews are same-model diagnostic labels, not independent expert ground truth.",
            "Model scores are uncalibrated; do not interpret as probability of correctness.",
        ],
    }
    for policy in POLICIES:
        metrics["official_benchmark_protocol"][policy] = score_official(rows, policy)
        metrics["explicit_support_refute_subset"][policy] = score_explicit(rows, policy)
        metrics["cited_without_evidence_annotation_subset"][policy] = score_unannotated(rows, policy)
        positive = metrics["explicit_support_refute_subset"][policy]
        unknown = metrics["cited_without_evidence_annotation_subset"][policy]
        print(f"{policy:12s} | explicit_accuracy={positive['all_explicit_accuracy_insufficient_and_uncertain_counted_incorrect']:.4f}"
              f" | refute_recall={positive['refute_recall']:.4f}"
              f" | refute_as_support={positive['refute_as_support_count']}"
              f" | unannotated_pred_SUPPORT={unknown['pred_support_unverified']} (NOT scored)")

    if bool(args.case_map) != bool(args.ai_review):
        raise ValueError("Use --case-map and --ai-review together, or neither")

    # Check optional inputs before writing any reports.
    if args.case_map:
        joined, diagnostic = attach_ai_diagnostics(rows, read_csv(args.case_map), read_csv(args.ai_review))
    else:
        joined, diagnostic = None, None

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    columns = ["claim_id", "doc_id", "source_annotation_status", "source_verified",
               "official_benchmark_label", "semantic_reference_label", "is_semantically_judged",
               "old_selected", "new_selected", "new_uncertain", "p_evidence_uncalibrated",
               "evidence_score_type", "claim", "title", "abstract", "selected_text", "selected_sentence_ids"]
    write_csv(output / "per_pair_epistemic.csv", columns, rows)
    queue = build_review_queue(rows)
    queue_cols = ["review_priority", "claim_id", "doc_id", "source_annotation_status", "semantic_reference_label",
                  "old_selected", "new_selected", "new_uncertain", "p_evidence_uncalibrated", "claim", "title", "abstract"]
    write_csv(output / "manual_review_queue.csv", queue_cols, queue)
    metrics["review_queue_counts"] = dict(sorted(Counter(r["review_priority"] for r in queue).items()))

    if joined is not None:
        write_csv(output / "same_model_AI_diagnostics_NOT_GOLD.csv", list(joined[0]) if joined else ["case_id"], joined)
        metrics["ai_review_diagnostic_NOT_GOLD"] = diagnostic

    (output / "summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    report = [
        "# SplotDB Evidence Evaluation v0.3",
        "", "**Dataset:** previously inspected HealthVer TEST; read-only, no training, no tuning.",
        f"**Verified pairs:** {len(rows)}; explicit SUPPORT/REFUTE: {source_counts.get('EXPLICIT_EVIDENCE', 0)};"
        f" cited without evidence annotation: {source_counts.get('CITED_NO_EVIDENCE_ANNOTATION', 0)}.",
        "", "| Evaluation | Old | New v0.3 |", "|---|---:|---:|",
    ]
    for title, section, metric in [
        ("Official operational accuracy (all pairs)", "official_benchmark_protocol", "official_protocol_accuracy_with_uncertain_counted_incorrect"),
        ("Accuracy, explicit evidence only", "explicit_support_refute_subset", "all_explicit_accuracy_insufficient_and_uncertain_counted_incorrect"),
        ("REFUTE recall, explicit evidence only", "explicit_support_refute_subset", "refute_recall"),
        ("REFUTE predicted SUPPORT, number", "explicit_support_refute_subset", "refute_as_support_count"),
        ("Predicted SUPPORT on unannotated docs (NOT FP)", "cited_without_evidence_annotation_subset", "pred_support_unverified"),
    ]:
        lhs = metrics[section]["old_selected"][metric]
        rhs = metrics[section]["new_selected"][metric]
        if isinstance(lhs, float):
            lhs, rhs = f"{lhs:.4f}", f"{rhs:.4f}"
        report.append(f"| {title} | {lhs} | {rhs} |")
    report += [
        "", "## Interpretation",
        "", "The same pair may receive an operational benchmark NEI label solely because the citing document lacks an annotated rationale. That does not independently establish that its abstract contains no evidence.",
        "", "`semantic_reference_label=NOT_ANNOTATED` is an unknown reference, NOT a model output.",
        "`model output=INSUFFICIENT_EVIDENCE` is a substantive inference from a model.",
        "`model output=UNCERTAIN` is abstention; neither a reference label nor absence of evidence.",
        "", "The 120 repeated same-model AI reviews, when provided, appear only in a separate diagnostic file; they never replace benchmark labels or enter accuracy calculations.",
        "", "No new independent generalization claim can be made from this already-inspected test set.",
    ]
    (output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("Saved:", output)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Provenance-aware evidence evaluation, no training or DB writes")
    parser.add_argument("--per-pair", required=True, type=Path, help="HealthVer independent per_pair.csv")
    parser.add_argument("--provenance", required=True, type=Path, help="VERIFIED pair_label_provenance.csv")
    parser.add_argument("--source-summary", required=True, type=Path, help="VERIFIED provenance summary.json")
    parser.add_argument("--output", type=Path, default=Path("runs/evidence_evaluation_v03"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--case-map", type=Path, help="Optional blind sample case_map_PRIVATE.csv, only for diagnostics")
    parser.add_argument("--ai-review", type=Path, help="Optional paired_AI_reviews_120.csv, NOT gold")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
