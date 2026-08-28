import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from classifier import ChargebackClassifier
from evidence_matcher import EvidenceMatcher
from rebuttal_agent import generate_rebuttal
from ontology import ONTOLOGY


def test_classifier_gets_unambiguous_cases_right():
    clf = ChargebackClassifier()
    r = clf.classify("t1", "I was charged twice for the same order, please refund the duplicate charge.")
    assert r.predicted_code == "DUPLICATE"


def test_evidence_matcher_flags_linkage_failure():
    store = {"c1": {"order_id_on_record": "ORD-XXXX", "available_evidence": [], "evidence_payload": {}}}
    matcher = EvidenceMatcher(store)
    result = matcher.match("c1", "ORD-9999", "FRAUD")
    assert result.linkage_ok is False
    assert result.completeness == 0.0


def test_evidence_matcher_completeness_math():
    code = "DUPLICATE"
    required = list(ONTOLOGY[code].required_evidence)
    store = {"c1": {"order_id_on_record": "ORD-1", "available_evidence": required[:1], "evidence_payload": {}}}
    matcher = EvidenceMatcher(store)
    result = matcher.match("c1", "ORD-1", code)
    assert result.linkage_ok is True
    assert len(result.missing_evidence) == len(required) - 1


def test_rebuttal_agent_escalates_on_low_confidence():
    result = generate_rebuttal(
        case_id="c1", dispute_text="ambiguous text", predicted_code="FRAUD",
        is_low_confidence=True, found_evidence=[], missing_evidence=[],
        completeness=1.0, linkage_ok=True,
    )
    assert result.status == "ESCALATED_LOW_CONFIDENCE"
    assert result.draft_text is None


def test_rebuttal_agent_escalates_on_incomplete_evidence():
    result = generate_rebuttal(
        case_id="c1", dispute_text="text", predicted_code="DUPLICATE",
        is_low_confidence=False, found_evidence=[], missing_evidence=["transaction_ledger"],
        completeness=0.3, linkage_ok=True,
    )
    assert result.status == "ESCALATED_INCOMPLETE_EVIDENCE"


def test_rebuttal_agent_drafts_when_clean():
    required = list(ONTOLOGY["DUPLICATE"].required_evidence)
    result = generate_rebuttal(
        case_id="c1", dispute_text="charged twice", predicted_code="DUPLICATE",
        is_low_confidence=False, found_evidence=required, missing_evidence=[],
        completeness=1.0, linkage_ok=True,
    )
    assert result.status == "DRAFTED"
    assert result.draft_text is not None
    assert result.win_probability is not None
    assert len(result.audit_trail) >= 2


def test_rebuttal_agent_never_auto_submits():
    """Regression guard: the agent must never claim submission, only drafting."""
    required = list(ONTOLOGY["DUPLICATE"].required_evidence)
    result = generate_rebuttal(
        case_id="c1", dispute_text="charged twice", predicted_code="DUPLICATE",
        is_low_confidence=False, found_evidence=required, missing_evidence=[],
        completeness=1.0, linkage_ok=True,
    )
    assert "submitted" not in result.draft_text.lower() or "not submitted" in result.draft_text.lower()
