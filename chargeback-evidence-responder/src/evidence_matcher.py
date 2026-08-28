"""
Evidence matcher.

Given a predicted reason code and a case's order_id, retrieves ONLY the
evidence types the ontology says are admissible for that reason code
(pulling irrelevant evidence is a scored failure mode, not a free win),
and reports exactly what's missing rather than silently proceeding.
"""

from dataclasses import dataclass, field

from ontology import ONTOLOGY


@dataclass
class EvidenceMatchResult:
    case_id: str
    order_id_lookup: str
    linkage_ok: bool
    required_evidence: list
    found_evidence: list
    missing_evidence: list
    completeness: float  # found / required


class EvidenceMatcher:
    def __init__(self, evidence_store: dict):
        self.evidence_store = evidence_store

    def match(self, case_id: str, order_id: str, predicted_code: str) -> EvidenceMatchResult:
        record = self.evidence_store.get(case_id)
        required = list(ONTOLOGY[predicted_code].required_evidence)

        if record is None:
            return EvidenceMatchResult(
                case_id=case_id, order_id_lookup=order_id, linkage_ok=False,
                required_evidence=required, found_evidence=[], missing_evidence=required,
                completeness=0.0,
            )

        linkage_ok = record["order_id_on_record"] == order_id
        available = set(record["available_evidence"]) if linkage_ok else set()

        found = [e for e in required if e in available]
        missing = [e for e in required if e not in available]
        completeness = len(found) / len(required) if required else 0.0

        return EvidenceMatchResult(
            case_id=case_id, order_id_lookup=order_id, linkage_ok=linkage_ok,
            required_evidence=required, found_evidence=found, missing_evidence=missing,
            completeness=round(completeness, 3),
        )
