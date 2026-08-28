"""
Honest metrics reporting.

Per the buildathon bar: "Honest metrics including false-positive cost."
A false positive here = the agent auto-drafted a rebuttal for the WRONG
reason code. That's not a harmless miss -- it means the merchant submits
a rebuttal citing evidence for a dispute type the customer didn't
actually raise, which (a) wastes ops review time and (b) can weaken the
merchant's credibility with the issuer on future disputes. We assign an
explicit cost to that and report it, rather than only reporting accuracy.
"""

from collections import defaultdict

from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

# Estimated ops cost (in analyst-minutes) of a wrongly-drafted rebuttal
# reaching human review vs. a correctly-escalated one.
COST_FALSE_POSITIVE_MINUTES = 12   # time to catch + redo a wrong draft
COST_ESCALATION_MINUTES = 4        # time for a human to handle a clean escalation


def compute_classification_metrics(y_true: list, y_pred: list, labels: list) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for i, label in enumerate(labels):
        per_class[label] = {
            "precision": round(float(precision[i]), 3),
            "recall": round(float(recall[i]), 3),
            "f1": round(float(f1[i]), 3),
            "support": int(support[i]),
        }

    return {
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
        "macro_precision": round(float(precision.mean()), 3),
        "macro_recall": round(float(recall.mean()), 3),
    }


def compute_pipeline_summary(rebuttal_results: list, y_true: list, y_pred: list) -> dict:
    status_counts = defaultdict(int)
    for r in rebuttal_results:
        status_counts[r.status] += 1

    n = len(rebuttal_results)
    n_drafted = status_counts["DRAFTED"]
    n_escalated = n - n_drafted

    # False positives among DRAFTED cases only: cases where the agent
    # actually produced a draft (didn't stop itself) but on the wrong
    # reason code.
    false_positives = sum(
        1 for r, t, p in zip(rebuttal_results, y_true, y_pred)
        if r.status == "DRAFTED" and t != p
    )
    true_positives_drafted = n_drafted - false_positives

    est_cost_minutes = (false_positives * COST_FALSE_POSITIVE_MINUTES
                         + n_escalated * COST_ESCALATION_MINUTES)

    return {
        "total_cases": n,
        "drafted": n_drafted,
        "escalated": n_escalated,
        "escalation_breakdown": dict(status_counts),
        "false_positive_drafts": false_positives,
        "correct_drafts": true_positives_drafted,
        "false_positive_rate_of_drafts": round(false_positives / n_drafted, 3) if n_drafted else 0.0,
        "estimated_ops_cost_minutes": est_cost_minutes,
        "note": (
            "estimated_ops_cost_minutes assumes a false-positive draft costs "
            f"{COST_FALSE_POSITIVE_MINUTES} analyst-minutes to catch and redo, and a clean "
            f"escalation costs {COST_ESCALATION_MINUTES} minutes to review manually. "
            "Calibrate these against real ops data before trusting the absolute number -- "
            "the point is the tradeoff shape, not the exact figure."
        ),
    }
