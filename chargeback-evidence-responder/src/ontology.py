"""
Chargeback reason-code ontology.

This plays the same role the ICD-10/SNOMED-CT ontology played in the
clinical-text-categorization project: a structured domain taxonomy that
disambiguates what pure TF-IDF term-similarity gets wrong, and tells the
downstream agent exactly which evidence artifacts are admissible for a
rebuttal.

Reason codes loosely follow the public Visa/Mastercard chargeback
taxonomy, collapsed into 6 buckets that are realistic for an Indian
e-commerce/subscription merchant on Razorpay.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ReasonCode:
    code: str
    label: str
    # Seed vocabulary used to bias the TF-IDF classifier toward this
    # bucket when raw term overlap is ambiguous (e.g. "not received"
    # could be fraud OR non-delivery).
    seed_terms: tuple
    # Evidence types that are actually admissible for a rebuttal on
    # this reason code. The evidence matcher is only allowed to pull
    # from this list — pulling irrelevant evidence is itself a failure
    # mode we score against.
    required_evidence: tuple
    # Base win-probability prior if ALL required evidence is present
    # and clean. Calibrated from public issuer dispute-resolution
    # stats; adjust with your own data if you have real numbers.
    base_win_prior: float


ONTOLOGY: dict[str, ReasonCode] = {
    "FRAUD": ReasonCode(
        code="FRAUD",
        label="Fraudulent transaction (cardholder claims unauthorized use)",
        seed_terms=(
            "unauthorized", "did not authorize", "someone used my card",
            "never made this purchase", "fraud", "stolen card", "i did not",
        ),
        required_evidence=("avs_cvv_match", "device_fingerprint", "ip_geolocation",
                            "3ds_auth_log", "prior_purchase_history"),
        base_win_prior=0.35,
    ),
    "NOT_AS_DESCRIBED": ReasonCode(
        code="NOT_AS_DESCRIBED",
        label="Product/service not as described",
        seed_terms=(
            "not as described", "different from photo", "wrong item",
            "defective", "damaged", "poor quality", "not what i ordered",
        ),
        required_evidence=("product_listing_snapshot", "delivery_photo",
                            "return_policy_ack", "support_ticket_thread"),
        base_win_prior=0.45,
    ),
    "NON_DELIVERY": ReasonCode(
        code="NON_DELIVERY",
        label="Item/service not received",
        seed_terms=(
            "not received", "never arrived", "no delivery", "where is my order",
            "did not get", "no show", "never delivered",
        ),
        required_evidence=("courier_pod", "tracking_log", "delivery_photo",
                            "customer_delivery_confirmation"),
        base_win_prior=0.55,
    ),
    "DUPLICATE": ReasonCode(
        code="DUPLICATE",
        label="Duplicate processing / charged twice",
        seed_terms=(
            "charged twice", "duplicate charge", "billed again",
            "double charge", "two charges", "charged multiple times",
        ),
        required_evidence=("transaction_ledger", "idempotency_key_log"),
        base_win_prior=0.80,
    ),
    "SUBSCRIPTION_CANCEL": ReasonCode(
        code="SUBSCRIPTION_CANCEL",
        label="Recurring charge after cancellation",
        seed_terms=(
            "cancelled my subscription", "still being charged", "auto renewal",
            "did not renew", "cancelled but charged", "unsubscribed",
        ),
        required_evidence=("cancellation_request_log", "mandate_status",
                            "renewal_notice_sent"),
        base_win_prior=0.40,
    ),
    "CREDIT_NOT_PROCESSED": ReasonCode(
        code="CREDIT_NOT_PROCESSED",
        label="Refund promised but not received",
        seed_terms=(
            "refund not received", "promised refund", "still waiting for refund",
            "return accepted but no refund", "refund pending too long",
        ),
        required_evidence=("refund_processing_log", "return_receipt",
                            "support_ticket_thread"),
        base_win_prior=0.30,
    ),
}

ALL_EVIDENCE_TYPES = sorted({e for rc in ONTOLOGY.values() for e in rc.required_evidence})
