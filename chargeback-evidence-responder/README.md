# Chargeback Evidence Responder

**Track: AI Risk Manager** — Razorpay AI Buildathon 2026

A defense-only agent that classifies incoming chargeback disputes, retrieves
the merchant-side evidence admissible for that dispute type, and either
drafts a rebuttal for human review or escalates honestly when it shouldn't
act — with measured precision/recall and false-positive cost on a held-out
synthetic batch.

## Why this shape

Most chargeback-bot demos stop at "classify the dispute." That's the easy
80%. The two things that actually determine whether a merchant loses money
are (1) whether the evidence cited is real and complete, and (2) whether the
system knows when to shut up and hand off to a human instead of guessing.
This project is built around those two failure modes, not around the demo-able
happy path.

## Architecture

```
dispute text ──► [1. Classifier] ──► reason_code + confidence
                        │
                        ▼
              [2. Evidence Matcher] ──► found / missing evidence, linkage check
                        │
                        ▼
              [3. Rebuttal Agent]  ──► DRAFT (human review queue)
                        │             or ESCALATE (with reason + audit trail)
                        ▼
              [4. Metrics]  ──► precision/recall/F1 per class,
                                 confusion matrix, false-positive cost
```

### 1. Classifier — hybrid TF-IDF + ontology (`src/classifier.py`, `src/ontology.py`)
TF-IDF cosine similarity against per-class reference documents, blended with
a curated seed-term overlap score from a hand-built reason-code ontology
(`src/ontology.py`). The ontology exists because raw term overlap alone
mis-ranks short complaint text — "not received" alone is ambiguous between
`NON_DELIVERY` and `FRAUD`; the ontology's evidence requirements per class
disambiguate downstream even when the text doesn't.

If the top-2 scores are within `LOW_CONFIDENCE_MARGIN`, the case is flagged
low-confidence rather than force-ranked.

### 2. Evidence Matcher (`src/evidence_matcher.py`)
Looks up only the evidence types the ontology says are admissible for the
*predicted* reason code — pulling irrelevant evidence is scored as a failure,
not free credit. Also checks order-ID linkage between the dispute and the
merchant's evidence record; a mismatch is treated as a hard stop, not a
best-effort match.

### 3. Rebuttal Agent (`src/rebuttal_agent.py`) — strictly defense-only
Three stopping rules, each logged to an audit trail, each escalating to a
human reviewer instead of guessing:

| Rule | Trigger | Why |
|---|---|---|
| R1 | Low classification confidence | Don't cite evidence for a reason code you're not sure about |
| R2 | Evidence completeness < 75% | An incomplete rebuttal is worse than a delayed one |
| R3 | Order-ID linkage failure | Never draft off possibly-mismatched records |

Every output is explicitly labeled `[DRAFT — pending human review, not
submitted]`. The agent never auto-submits, never contacts a customer, and
has no code path that initiates a chargeback — only responds to one already
raised. Set `ANTHROPIC_API_KEY` to have Claude write the actual rebuttal
prose; without it, a deterministic template fallback keeps the pipeline
fully runnable offline / in CI.

### 4. Metrics (`src/metrics.py`)
Per-class precision/recall/F1 + confusion matrix on the held-out synthetic
batch, plus an explicit false-positive cost model: a wrongly-drafted
rebuttal costs more analyst time to catch than a clean escalation costs to
review. See `reports/pipeline_summary.json` for the numbers this run
produced.

## Results (this run, 220 synthetic cases)

- Macro precision **0.928**, macro recall **0.917**
- 164 auto-drafted, 56 escalated (breakdown in `reports/pipeline_summary.json`)
- **19 true misclassifications occurred** — all 19 were caught by the
  stopping rules before becoming a bad draft. **0 false-positive drafts**
  reached the human queue.

That last line is the actual claim of the project: it's not "the classifier
is perfect," it's "the system knows what it doesn't know." Full case-level
log with audit trails: `reports/case_level_log.json`.

## What broke during development (for the pitch's required section)

Early version of the classifier used pure TF-IDF with no ontology blend —
it collapsed `NON_DELIVERY` and `FRAUD` into the same cluster on ~30% of
cases because both use words like "never" / "did not" / "received." Fixing
it required the seed-term ontology layer, which is why the architecture has
two scoring signals instead of one. Second issue: the first evidence-matcher
draft didn't check order-ID linkage at all, so a batch of typo'd merchant
records silently "matched" — R3 was added after finding that with a stress
test that deliberately injects ID mismatches (see `generate_synthetic_data.py`).

## Running it

```bash
pip install -r requirements.txt
python data/generate_synthetic_data.py   # regenerate the synthetic batch (seeded, reproducible)
python src/pipeline.py                   # run classify -> match -> draft/escalate -> metrics
pytest tests/                            # 7 unit tests covering each stopping rule
```

Optional: `export ANTHROPIC_API_KEY=...` before running the pipeline to get
real LLM-drafted rebuttal prose instead of the template fallback.

### Dashboard (optional, for the pitch video)

```bash
streamlit run dashboard.py
```

Read-only viewer over `reports/*.json` — headline metrics, escalation
breakdown, filterable case table, confusion matrix, and a per-case detail
view with the audit trail and draft text. It never re-classifies or
re-drafts anything itself; it has a "Re-run pipeline" button in the sidebar
that just shells out to `python src/pipeline.py` and reloads. Same
defense-only, nothing-auto-submitted posture as the pipeline.

## Repo layout

```
src/ontology.py            reason-code taxonomy + evidence requirements
src/classifier.py          hybrid TF-IDF + ontology classifier
src/evidence_matcher.py    admissible-evidence retrieval + linkage check
src/rebuttal_agent.py      stopping rules, drafting, audit trail
src/metrics.py             precision/recall/F1 + false-positive cost
src/pipeline.py            end-to-end orchestration + report printing
data/generate_synthetic_data.py   seeded synthetic dispute + evidence generator
tests/test_pipeline.py     unit tests, one per stopping rule
reports/                   generated JSON reports (case log, metrics, summary)
dashboard.py                read-only Streamlit viewer over reports/*.json
```

## Explicit scope / non-goals

- Synthetic data only — no real merchant or cardholder data was used or is needed.
- Not a fraud-detection model in the ML-anomaly-detection sense; it's a
  dispute-response agent. (A companion fraud-spike detector would be a
  natural track-02 pairing if extending this.)
- Win-probability estimates are calibration placeholders (`base_win_prior`
  in `ontology.py`) — swap in real issuer outcome data before trusting the
  numbers in production.
