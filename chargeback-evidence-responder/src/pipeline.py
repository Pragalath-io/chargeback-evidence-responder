"""
End-to-end pipeline: classify -> match evidence -> draft or escalate -> report.

Run with:  python src/pipeline.py
"""

import json
from pathlib import Path

from classifier import ChargebackClassifier
from evidence_matcher import EvidenceMatcher
from rebuttal_agent import generate_rebuttal
from metrics import compute_classification_metrics, compute_pipeline_summary
from ontology import ONTOLOGY

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def load_data():
    cases = json.loads((DATA_DIR / "chargeback_cases.json").read_text())
    evidence_store = json.loads((DATA_DIR / "merchant_evidence.json").read_text())
    return cases, evidence_store


def run_pipeline():
    cases, evidence_store = load_data()
    classifier = ChargebackClassifier()
    matcher = EvidenceMatcher(evidence_store)

    labels = list(ONTOLOGY.keys())
    y_true, y_pred = [], []
    rebuttal_results = []
    case_logs = []

    for case in cases:
        clf_result = classifier.classify(case["case_id"], case["dispute_text"])
        match_result = matcher.match(case["case_id"], case["order_id"], clf_result.predicted_code)

        rebuttal = generate_rebuttal(
            case_id=case["case_id"],
            dispute_text=case["dispute_text"],
            predicted_code=clf_result.predicted_code,
            is_low_confidence=clf_result.is_low_confidence,
            found_evidence=match_result.found_evidence,
            missing_evidence=match_result.missing_evidence,
            completeness=match_result.completeness,
            linkage_ok=match_result.linkage_ok,
        )

        y_true.append(case["true_reason_code"])
        y_pred.append(clf_result.predicted_code)
        rebuttal_results.append(rebuttal)

        case_logs.append({
            "case_id": case["case_id"],
            "dispute_text": case["dispute_text"],
            "true_reason_code": case["true_reason_code"],
            "predicted_reason_code": clf_result.predicted_code,
            "classifier_confidence": clf_result.confidence,
            "runner_up": clf_result.runner_up_code,
            "is_low_confidence": clf_result.is_low_confidence,
            "evidence_completeness": match_result.completeness,
            "missing_evidence": match_result.missing_evidence,
            "linkage_ok": match_result.linkage_ok,
            "status": rebuttal.status,
            "win_probability": rebuttal.win_probability,
            "escalation_reason": rebuttal.escalation_reason,
            "draft_text": rebuttal.draft_text,
            "audit_trail": rebuttal.audit_trail,
        })

    clf_metrics = compute_classification_metrics(y_true, y_pred, labels)
    summary = compute_pipeline_summary(rebuttal_results, y_true, y_pred)

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "case_level_log.json").write_text(json.dumps(case_logs, indent=2))
    (REPORTS_DIR / "classification_metrics.json").write_text(json.dumps(clf_metrics, indent=2))
    (REPORTS_DIR / "pipeline_summary.json").write_text(json.dumps(summary, indent=2))

    print_report(clf_metrics, summary, case_logs)


def print_report(clf_metrics, summary, case_logs):
    print("=" * 72)
    print("CLASSIFICATION METRICS (held-out synthetic batch)")
    print("=" * 72)
    print(f"{'Reason code':22s} {'Precision':>10s} {'Recall':>8s} {'F1':>6s} {'Support':>8s}")
    for label, m in clf_metrics["per_class"].items():
        print(f"{label:22s} {m['precision']:>10.3f} {m['recall']:>8.3f} {m['f1']:>6.3f} {m['support']:>8d}")
    print(f"\nMacro precision: {clf_metrics['macro_precision']}   "
          f"Macro recall: {clf_metrics['macro_recall']}")

    print("\n" + "=" * 72)
    print("PIPELINE / AGENT SUMMARY")
    print("=" * 72)
    print(f"Total cases:              {summary['total_cases']}")
    print(f"Auto-drafted:             {summary['drafted']}")
    print(f"Escalated to human:       {summary['escalated']}")
    print(f"  breakdown:              {summary['escalation_breakdown']}")
    print(f"False-positive drafts:    {summary['false_positive_drafts']} "
          f"({summary['false_positive_rate_of_drafts']*100:.1f}% of drafts)")
    print(f"Estimated ops cost:       {summary['estimated_ops_cost_minutes']} analyst-minutes")

    print("\n" + "=" * 72)
    print("SAMPLE EXCEPTION CASES (for the pitch's 'what broke' section)")
    print("=" * 72)
    exceptions = [c for c in case_logs if c["status"] != "DRAFTED"][:3]
    for c in exceptions:
        print(f"- {c['case_id']}: {c['status']} -- {c['escalation_reason']}")

    fps = [c for c in case_logs if c["status"] == "DRAFTED" and c["true_reason_code"] != c["predicted_reason_code"]][:3]
    print("\nMisclassified-but-drafted cases (the honest false positives):")
    for c in fps:
        print(f"- {c['case_id']}: true={c['true_reason_code']} predicted={c['predicted_reason_code']} "
              f"(confidence={c['classifier_confidence']}, runner_up={c['runner_up']})")

    print(f"\nFull logs written to reports/case_level_log.json, "
          f"reports/classification_metrics.json, reports/pipeline_summary.json")


if __name__ == "__main__":
    run_pipeline()
