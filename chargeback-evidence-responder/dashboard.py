"""
Chargeback Evidence Responder — read-only dashboard.

This is a VIEWER, not a re-implementation. It reads the JSON reports
already produced by `python src/pipeline.py` (case_level_log.json,
classification_metrics.json, pipeline_summary.json) and renders them.
It never re-runs the classifier, matcher, or rebuttal agent, and it
never submits or sends anything — same defense-only, human-in-the-loop
posture as the pipeline itself.

Run:
    streamlit run dashboard.py

If reports/ is empty or stale, click "Re-run pipeline" in the sidebar,
or just run `python src/pipeline.py` yourself first.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = ROOT / "reports"
CASE_LOG_PATH = REPORTS_DIR / "case_level_log.json"
CLF_METRICS_PATH = REPORTS_DIR / "classification_metrics.json"
SUMMARY_PATH = REPORTS_DIR / "pipeline_summary.json"

st.set_page_config(
    page_title="Chargeback Evidence Responder",
    page_icon="🛡️",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_reports(_cache_key: float):
    """_cache_key is the reports dir's mtime, so Streamlit's cache busts
    automatically whenever the pipeline is re-run."""
    case_log = json.loads(CASE_LOG_PATH.read_text())
    clf_metrics = json.loads(CLF_METRICS_PATH.read_text())
    summary = json.loads(SUMMARY_PATH.read_text())
    return case_log, clf_metrics, summary


def reports_exist() -> bool:
    return CASE_LOG_PATH.exists() and CLF_METRICS_PATH.exists() and SUMMARY_PATH.exists()


def reports_mtime() -> float:
    if not reports_exist():
        return 0.0
    return max(p.stat().st_mtime for p in (CASE_LOG_PATH, CLF_METRICS_PATH, SUMMARY_PATH))


def run_pipeline():
    with st.spinner("Running pipeline (classify → match → draft/escalate → metrics)..."):
        result = subprocess.run(
            [sys.executable, str(ROOT / "src" / "pipeline.py")],
            cwd=str(ROOT), capture_output=True, text=True,
        )
    if result.returncode != 0:
        st.error("Pipeline run failed:")
        st.code(result.stderr or result.stdout)
    else:
        st.success("Pipeline run complete.")
        st.cache_data.clear()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🛡️ Chargeback Evidence Responder")
st.sidebar.caption("AI Risk Manager track — defense-only, human-in-the-loop")

if st.sidebar.button("🔁 Re-run pipeline", use_container_width=True):
    run_pipeline()

st.sidebar.markdown("---")

if not reports_exist():
    st.warning(
        "No reports found yet. Run `python src/pipeline.py` first, "
        "or click **Re-run pipeline** in the sidebar."
    )
    st.stop()

case_log, clf_metrics, summary = load_reports(reports_mtime())
df = pd.DataFrame(case_log)

st.sidebar.markdown("### Filters")
status_options = sorted(df["status"].unique())
selected_statuses = st.sidebar.multiselect("Status", status_options, default=status_options)

code_options = sorted(df["predicted_reason_code"].unique())
selected_codes = st.sidebar.multiselect("Predicted reason code", code_options, default=code_options)

show_misclassified_only = st.sidebar.checkbox("Show only misclassified cases", value=False)

filtered = df[df["status"].isin(selected_statuses) & df["predicted_reason_code"].isin(selected_codes)]
if show_misclassified_only:
    filtered = filtered[filtered["true_reason_code"] != filtered["predicted_reason_code"]]

st.sidebar.markdown("---")
st.sidebar.caption(f"{len(filtered)} of {len(df)} cases match current filters")


# ---------------------------------------------------------------------------
# Header + headline metrics
# ---------------------------------------------------------------------------

st.title("Chargeback Evidence Responder")
st.caption(
    "Classifies chargeback disputes, matches admissible merchant evidence, "
    "and either drafts a rebuttal for human review or escalates honestly — "
    "never auto-submits."
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total cases", summary["total_cases"])
m2.metric("Auto-drafted", summary["drafted"])
m3.metric("Escalated", summary["escalated"])
m4.metric(
    "False-positive drafts",
    summary["false_positive_drafts"],
    help="Cases where the agent drafted a rebuttal for the WRONG reason code. "
         "This is the number that matters most — a low draft count with zero "
         "false positives beats a high draft count with sloppy ones.",
)
m5.metric("Macro precision / recall", f"{clf_metrics['macro_precision']} / {clf_metrics['macro_recall']}")

st.info(
    f"**{summary['false_positive_drafts']} false-positive drafts** reached the human queue "
    f"out of {summary['drafted']} auto-drafted rebuttals "
    f"({summary['false_positive_rate_of_drafts']*100:.1f}%). "
    f"Estimated ops cost this batch: **{summary['estimated_ops_cost_minutes']} analyst-minutes**."
)

st.markdown("---")


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_overview, tab_cases, tab_metrics, tab_case_detail = st.tabs(
    ["📊 Overview", "📋 Case Explorer", "🎯 Classification Metrics", "🔍 Case Detail"]
)

# --- Overview -----------------------------------------------------------
with tab_overview:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Escalation breakdown")
        breakdown_df = pd.DataFrame(
            list(summary["escalation_breakdown"].items()), columns=["Status", "Count"]
        )
        st.bar_chart(breakdown_df.set_index("Status"))

    with col2:
        st.subheader("Reason code distribution (predicted)")
        dist_df = filtered["predicted_reason_code"].value_counts().rename_axis("Reason code").reset_index(name="Count")
        st.bar_chart(dist_df.set_index("Reason code"))

    st.subheader("Cost model note")
    st.caption(summary["note"])

# --- Case Explorer --------------------------------------------------------
with tab_cases:
    st.subheader(f"Cases ({len(filtered)} shown)")
    display_cols = [
        "case_id", "true_reason_code", "predicted_reason_code",
        "classifier_confidence", "is_low_confidence", "evidence_completeness",
        "linkage_ok", "status", "win_probability",
    ]
    st.dataframe(
        filtered[display_cols].sort_values("case_id").reset_index(drop=True),
        use_container_width=True,
        height=420,
    )
    st.download_button(
        "Download filtered cases as CSV",
        filtered[display_cols].to_csv(index=False),
        file_name="filtered_cases.csv",
        mime="text/csv",
    )

# --- Classification Metrics ------------------------------------------------
with tab_metrics:
    st.subheader("Per-class precision / recall / F1")
    per_class_df = pd.DataFrame(clf_metrics["per_class"]).T
    per_class_df.index.name = "Reason code"
    st.dataframe(per_class_df, use_container_width=True)
    st.bar_chart(per_class_df[["precision", "recall", "f1"]])

    st.subheader("Confusion matrix")
    cm_df = pd.DataFrame(
        clf_metrics["confusion_matrix"],
        index=[f"true: {l}" for l in clf_metrics["labels"]],
        columns=[f"pred: {l}" for l in clf_metrics["labels"]],
    )
    st.dataframe(cm_df, use_container_width=True)

# --- Case Detail ------------------------------------------------------------
with tab_case_detail:
    st.subheader("Inspect a single case (audit trail + draft/escalation)")
    case_ids = filtered["case_id"].tolist()
    if not case_ids:
        st.warning("No cases match the current filters.")
    else:
        selected_id = st.selectbox("Case ID", case_ids)
        case = next(c for c in case_log if c["case_id"] == selected_id)

        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("**Dispute text**")
            st.text(case["dispute_text"])

            st.markdown("**Classification**")
            st.write(
                f"True: `{case['true_reason_code']}` &nbsp;→&nbsp; "
                f"Predicted: `{case['predicted_reason_code']}` "
                f"(confidence {case['classifier_confidence']}, "
                f"runner-up `{case['runner_up']}`)"
            )
            if case["true_reason_code"] != case["predicted_reason_code"]:
                st.error("⚠️ This case was misclassified.")

            st.markdown("**Evidence**")
            st.write(f"Completeness: {case['evidence_completeness']*100:.0f}% · Linkage OK: {case['linkage_ok']}")
            if case["missing_evidence"]:
                st.write("Missing:", ", ".join(case["missing_evidence"]))

            st.markdown("**Outcome**")
            status_color = {"DRAFTED": "green"}.get(case["status"], "orange")
            st.markdown(f":{status_color}[**{case['status']}**]")
            if case["escalation_reason"]:
                st.write(case["escalation_reason"])
            if case["draft_text"]:
                st.text_area("Draft (pending human review)", case["draft_text"], height=180)
            if case["win_probability"] is not None:
                st.metric("Estimated win probability", f"{case['win_probability']*100:.1f}%")

        with c2:
            st.markdown("**Audit trail**")
            for line in case["audit_trail"]:
                st.text(line)

st.markdown("---")
st.caption(
    "This dashboard is read-only over reports/*.json — it never re-classifies, "
    "re-drafts, or submits anything on its own. Re-run the pipeline via the "
    "sidebar or `python src/pipeline.py` to refresh the underlying data."
)
