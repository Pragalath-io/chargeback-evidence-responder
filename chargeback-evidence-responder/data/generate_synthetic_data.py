"""
Generates a synthetic batch of chargeback disputes + the merchant-side
evidence records they'd need to be matched against.

Deliberately injects noise so the classifier and matcher have real
failure modes to report honestly, per the buildathon bar
("one cherry-picked match proves nothing"):
  - ~12% of dispute texts are ambiguous across two reason codes
  - ~15% of cases are missing 1+ required evidence artifacts
  - ~5% of evidence records have a merchant_id / order_id mismatch (typo noise)
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from ontology import ONTOLOGY, ALL_EVIDENCE_TYPES  # noqa: E402

random.seed(42)

N_CASES = 220

CUSTOMER_TEMPLATES = {
    "FRAUD": [
        "I did not authorize this transaction, someone used my card without permission.",
        "This is fraud, I never made this purchase on {merchant}.",
        "Unauthorized charge on my statement, please investigate immediately, I did not buy anything.",
        "My card was stolen and used for this order, I want a refund now.",
    ],
    "NOT_AS_DESCRIBED": [
        "The product I received is completely different from photo shown, poor quality, wrong item.",
        "Item arrived defective and damaged, not as described on the listing at all.",
        "This is not what I ordered, the material is different from description.",
    ],
    "NON_DELIVERY": [
        "I never received my order, it's been 3 weeks, where is my order?",
        "Item was never delivered, tracking shows nothing, no delivery attempted.",
        "Did not get the product, courier says delivered but I got nothing.",
    ],
    "DUPLICATE": [
        "I was charged twice for the same order, please refund the duplicate charge.",
        "Billed again for an order I already paid for, double charge on my card.",
        "Two charges for one purchase, this is clearly a duplicate transaction.",
    ],
    "SUBSCRIPTION_CANCEL": [
        "I cancelled my subscription last month but I'm still being charged every month.",
        "Auto renewal charged me even though I unsubscribed weeks ago.",
        "Cancelled but charged again, this recurring payment needs to stop.",
    ],
    "CREDIT_NOT_PROCESSED": [
        "I returned this item and was promised a refund, still waiting for refund after 2 weeks.",
        "Refund not received even though return was accepted by the merchant.",
        "Still waiting for refund on a return that was picked up 10 days ago.",
    ],
}

# Ambiguous texts that plausibly straddle two reason codes -- these are
# the hard cases the honest exception report should surface.
AMBIGUOUS_TEMPLATES = [
    ("NON_DELIVERY", "FRAUD", "I never got this order and I don't even remember placing it, feels like fraud."),
    ("NOT_AS_DESCRIBED", "CREDIT_NOT_PROCESSED", "Product was damaged so I returned it, still no refund and no response."),
    ("DUPLICATE", "CREDIT_NOT_PROCESSED", "Charged twice, got a refund for one but the other refund never came."),
    ("SUBSCRIPTION_CANCEL", "FRAUD", "I don't recognize this recurring charge at all, thought I cancelled months ago."),
]

MERCHANTS = ["Nova Mart", "QuickCart", "StreamFlix Lite", "UrbanThreads", "FreshBasket"]


def make_case(case_id: int) -> dict:
    is_ambiguous = random.random() < 0.12
    if is_ambiguous:
        true_code, confusable_code, text = random.choice(AMBIGUOUS_TEMPLATES)
        text = text
    else:
        true_code = random.choice(list(ONTOLOGY.keys()))
        text = random.choice(CUSTOMER_TEMPLATES[true_code])
        confusable_code = None

    merchant = random.choice(MERCHANTS)
    text = text.replace("{merchant}", merchant)
    order_id = f"ORD-{10000 + case_id}"

    return {
        "case_id": f"CB-{1000 + case_id}",
        "order_id": order_id,
        "merchant": merchant,
        "dispute_text": text,
        "true_reason_code": true_code,   # ground truth, held out from the model
        "confusable_with": confusable_code,
        "amount_inr": round(random.uniform(299, 14999), 2),
    }


def make_evidence_records(cases: list[dict]) -> dict:
    """
    For each case, generate the evidence artifacts a merchant's systems
    would actually hold, deliberately dropping some so the matcher has
    to report exceptions honestly rather than always finding a full set.
    """
    evidence_store = {}
    for case in cases:
        rc = ONTOLOGY[case["true_reason_code"]]
        available = list(rc.required_evidence)

        # 15% of cases: merchant is missing 1-2 required artifacts
        if random.random() < 0.15 and len(available) > 1:
            n_drop = random.choice([1, 2] if len(available) > 2 else [1])
            for _ in range(n_drop):
                available.remove(random.choice(available))

        # 5% of cases: order_id on the evidence record has a typo/mismatch
        order_id = case["order_id"]
        if random.random() < 0.05:
            order_id = order_id.replace("ORD-", "ORD-X")  # simulates a linkage failure

        evidence_store[case["case_id"]] = {
            "order_id_on_record": order_id,
            "available_evidence": available,
            "evidence_payload": {
                e: f"synthetic_{e}_blob_for_{case['case_id']}" for e in available
            },
        }
    return evidence_store


def main():
    out_dir = Path(__file__).resolve().parent
    cases = [make_case(i) for i in range(N_CASES)]
    evidence = make_evidence_records(cases)

    (out_dir / "chargeback_cases.json").write_text(json.dumps(cases, indent=2))
    (out_dir / "merchant_evidence.json").write_text(json.dumps(evidence, indent=2))

    print(f"Generated {len(cases)} synthetic chargeback cases -> chargeback_cases.json")
    print(f"Generated evidence records for {len(evidence)} cases -> merchant_evidence.json")
    print(f"Reason code distribution:")
    from collections import Counter
    dist = Counter(c["true_reason_code"] for c in cases)
    for code, n in dist.most_common():
        print(f"  {code:22s} {n:4d}")


if __name__ == "__main__":
    main()
