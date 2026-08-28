"""
Rebuttal agent.

Strictly defense-only, as the AI Risk Manager track requires: this agent
only ever assembles and drafts a response to a dispute already raised by
a customer. It never initiates a chargeback, never contacts a customer
unprompted, and never auto-submits anything -- every output is a DRAFT
routed to a human reviewer, logged with an audit trail.

Stopping rules (auto-escalate to human review instead of drafting):
  R1. Classification confidence is low (top-2 reason codes too close)
  R2. Evidence completeness below MIN_EVIDENCE_COMPLETENESS
  R3. Evidence linkage failed (order_id mismatch between dispute and
      merchant records) -- drafting off mismatched evidence is worse
      than not drafting at all

If an ANTHROPIC_API_KEY is set in the environment, drafts are generated
by an LLM call. Otherwise falls back to a deterministic template so the
pipeline is fully runnable offline / in CI without a key.
"""

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone

from ontology import ONTOLOGY

MIN_EVIDENCE_COMPLETENESS = 0.75


@dataclass
class RebuttalResult:
    case_id: str
    status: str  # "DRAFTED" | "ESCALATED_LOW_CONFIDENCE" | "ESCALATED_INCOMPLETE_EVIDENCE" | "ESCALATED_LINKAGE_FAILURE"
    win_probability: float | None
    draft_text: str | None
    escalation_reason: str | None
    audit_trail: list = field(default_factory=list)


def _log(trail: list, msg: str):
    trail.append(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {msg}")


def _llm_draft(dispute_text: str, reason_code: str, found_evidence: list) -> str:
    """Real LLM path -- only runs if ANTHROPIC_API_KEY is present."""
    import anthropic

    client = anthropic.Anthropic()
    label = ONTOLOGY[reason_code].label
    prompt = (
        f"You are drafting a chargeback rebuttal letter on behalf of a merchant.\n"
        f"Dispute reason: {label}\n"
        f"Customer's stated complaint: \"{dispute_text}\"\n"
        f"Evidence on file supporting the merchant's case: {', '.join(found_evidence)}\n\n"
        f"Write a concise, factual, non-inflammatory rebuttal (120-180 words) citing the "
        f"evidence by name. This is a DRAFT for human review before submission -- do not "
        f"claim it has already been submitted."
    )
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def _template_draft(dispute_text: str, reason_code: str, found_evidence: list) -> str:
    """Deterministic fallback so the pipeline runs without an API key."""
    label = ONTOLOGY[reason_code].label
    evidence_list = "; ".join(e.replace("_", " ") for e in found_evidence)
    return (
        f"[DRAFT -- pending human review, not submitted]\n"
        f"Re: Dispute classified as '{label}'.\n"
        f"Customer statement on file: \"{dispute_text.strip()}\"\n"
        f"We contest this dispute on the basis of the following evidence: {evidence_list}. "
        f"This evidence directly addresses the stated reason for the dispute and is attached "
        f"in full for review. We request the chargeback be reversed in light of this record."
    )


def _estimate_win_probability(reason_code: str, completeness: float, is_low_confidence: bool) -> float:
    prior = ONTOLOGY[reason_code].base_win_prior
    # Evidence completeness scales the prior; low classifier confidence
    # (even if it passed the stopping-rule threshold) shaves a penalty.
    adjusted = prior * completeness
    if is_low_confidence:
        adjusted *= 0.85
    return round(min(adjusted, 0.97), 3)


def generate_rebuttal(case_id: str, dispute_text: str, predicted_code: str,
                       is_low_confidence: bool, found_evidence: list,
                       missing_evidence: list, completeness: float,
                       linkage_ok: bool) -> RebuttalResult:
    trail = []
    _log(trail, f"case={case_id} predicted_code={predicted_code} "
                 f"completeness={completeness} linkage_ok={linkage_ok} "
                 f"low_confidence={is_low_confidence}")

    if not linkage_ok:
        _log(trail, "STOP: evidence linkage failure (order_id mismatch) -> escalate to human")
        return RebuttalResult(case_id, "ESCALATED_LINKAGE_FAILURE", None, None,
                               "Order ID on evidence record does not match dispute record.",
                               trail)

    if is_low_confidence:
        _log(trail, "STOP: classification confidence too low -> escalate to human")
        return RebuttalResult(case_id, "ESCALATED_LOW_CONFIDENCE", None, None,
                               "Top-2 predicted reason codes were too close to auto-draft safely.",
                               trail)

    if completeness < MIN_EVIDENCE_COMPLETENESS:
        _log(trail, f"STOP: evidence completeness {completeness} < {MIN_EVIDENCE_COMPLETENESS} "
                     f"-> escalate to human. missing={missing_evidence}")
        return RebuttalResult(case_id, "ESCALATED_INCOMPLETE_EVIDENCE", None, None,
                               f"Missing required evidence: {', '.join(missing_evidence)}.",
                               trail)

    use_llm = bool(os.environ.get("ANTHROPIC_API_KEY"))
    _log(trail, f"drafting via {'LLM (anthropic)' if use_llm else 'deterministic template fallback'}")
    draft = (_llm_draft(dispute_text, predicted_code, found_evidence) if use_llm
             else _template_draft(dispute_text, predicted_code, found_evidence))

    win_prob = _estimate_win_probability(predicted_code, completeness, is_low_confidence)
    _log(trail, f"drafted. win_probability={win_prob} -> routed to human reviewer queue")

    return RebuttalResult(case_id, "DRAFTED", win_prob, draft, None, trail)
