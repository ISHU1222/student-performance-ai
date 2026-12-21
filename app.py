from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

from src import __version__ as APP_VERSION
from src.data_contract import FEATURE_COLUMNS, SCHEMA_VERSION, compute_psi, validate_contract
from src.inference import score_batch, score_single
from src.train import log_run_to_sqlite, train_and_evaluate

try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

import matplotlib.pyplot as plt

DB_PATH = Path("artifacts/runs.db")
RUBRIC_PATH = Path("rubric_config.json")

FEATURE_UI = {
    "hours_studied": ("Daily Study Hours", "hrs/day", 0.0, 12.0, 0.5, 6.5),
    "attendance_pct": ("Attendance Rate", "%", 0.0, 100.0, 1.0, 84.0),
    "previous_score": ("Previous Assessment Score", "%", 0.0, 100.0, 1.0, 72.0),
    "sleep_hours": ("Average Sleep Duration", "hrs/day", 3.0, 10.0, 0.5, 7.2),
    "practice_papers": ("Mock Assessments Completed", "count", 0.0, 15.0, 1.0, 5.0),
}


def load_rubric() -> Dict[str, Any]:
    if RUBRIC_PATH.exists():
        return json.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    return {
        "tiers": [
            {"min": 85.0, "label": "Distinction (A+)"},
            {"min": 70.0, "label": "Proficient (A)"},
            {"min": 55.0, "label": "Developing (B)"},
            {"min": 0.0, "label": "At Risk (C)"},
        ]
    }


def classify_tier(score: float, rubric: Dict[str, Any]) -> str:
    for tier in rubric["tiers"]:
        if score >= float(tier["min"]):
            return str(tier["label"])
    return str(rubric["tiers"][-1]["label"])


def main() -> None:
    st.set_page_config(page_title="Student Performance Intelligence Platform", layout="wide")
    rubric = load_rubric()

    st.title("Student Performance Intelligence Platform")
    st.caption(f"Build v{APP_VERSION} | Contract Schema v{SCHEMA_VERSION} | Synthetic baseline unless institutional CSV is uploaded")

    with st.sidebar:
        st.header("Governance & Data")
        uploaded = st.file_uploader("Upload Cohort CSV", type=["csv"])
        try:
            raw_df = pd.read_csv(uploaded) if uploaded else pd.read_csv("student_performance.csv")
            contract = validate_contract(raw_df, require_target=True)
        except Exception as exc:
            st.error(f"Contract check failed: {exc}")
            st.stop()

        bundle = train_and_evaluate(contract.dataframe, contract.dataset_hash, seed=42)
        run_key = f"{bundle.dataset_hash}:{bundle.best_model_name}"
        if st.session_state.get("logged_run_key") != run_key:
            log_run_to_sqlite(DB_PATH, bundle, contract.audit["valid_rows"], APP_VERSION)
            st.session_state["logged_run_key"] = run_key

        st.caption(f"Estimator: {bundle.best_model_name}")
        st.caption(f"Hash: {bundle.dataset_hash[:12]}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimator", bundle.best_model_name, f"CV R2: {bundle.metrics['cv_r2']:.4f}")
    m2.metric("Holdout R2", f"{bundle.metrics['test_r2']:.4f}")
    m3.metric("Holdout MAE", f"{bundle.metrics['test_mae']:.2f} pts")
    m4.metric("Conformal Q90", f"+/- {bundle.conformal_q90:.2f} pts")

    t1, t2, t3, t4 = st.tabs(["Forecasting", "Batch Scoring", "Drift Audit", "Model Governance"])

    with t1:
        left, right = st.columns(2, gap="large")
        sample: Dict[str, float] = {}
        with left:
            for col in FEATURE_COLUMNS:
                label, unit, lo, hi, step, default = FEATURE_UI[col]
                sample[col] = float(st.slider(f"{label} ({unit})", lo, hi, default, step, key=col))

        with right:
            res = score_single(bundle, sample)
            tier = classify_tier(res.score, rubric)
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Score", f"{res.score:.1f} / 100")
            c2.metric("Conformal Band", f"{res.lower_bound:.1f} - {res.upper_bound:.1f}")
            c3.metric("Tier", tier)

            if res.abstain:
                st.warning(f"Low-confidence abstention: multiple features outside P2-P98 ({', '.join(res.ood_features)}).")
            elif res.ood_features:
                st.info(f"Out-of-distribution notice on: {', '.join(res.ood_features)}.")

        grid = np.linspace(0.5, 12.0, 24)
        rows = [dict(sample, hours_studied=float(h)) for h in grid]
        curve_df = score_batch(bundle, pd.DataFrame(rows))
        if HAS_PLOTLY:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=grid, y=curve_df["conformal_high"], mode="lines", line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=grid, y=curve_df["conformal_low"], mode="lines", fill="tonexty", name="Conformal Band"))
            fig.add_trace(go.Scatter(x=grid, y=curve_df["predicted_score"], mode="lines+markers", name="Predicted Score"))
            fig.update_layout(xaxis_title="Daily Study Hours", yaxis_title="Final Score", height=340)
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig, ax = plt.subplots(figsize=(8, 3.2))
            ax.plot(grid, curve_df["predicted_score"], marker="o")
            ax.fill_between(grid, curve_df["conformal_low"], curve_df["conformal_high"], alpha=0.2)
            st.pyplot(fig)

    with t2:
        batch_file = st.file_uploader("Upload Batch CSV", type=["csv"], key="batch")
        if batch_file is not None:
            bdf = pd.read_csv(batch_file)
            missing = [c for c in FEATURE_COLUMNS if c not in bdf.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                scored = score_batch(bundle, bdf)
                scored["tier"] = [classify_tier(v, rubric) for v in scored["predicted_score"]]
                st.dataframe(scored, use_container_width=True)
                buf = io.StringIO()
                scored.to_csv(buf, index=False)
                st.download_button("Download Scored CSV", buf.getvalue().encode("utf-8"), "scored_cohort.csv", "text/csv")

    with t3:
        drift_file = st.file_uploader("Upload Production Cohort for PSI Check", type=["csv"], key="drift")
        if drift_file is not None:
            ddf = pd.read_csv(drift_file)
            missing = [c for c in FEATURE_COLUMNS if c not in ddf.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                psi_rows = [
                    {
                        "Feature": col,
                        "PSI": round(compute_psi(contract.dataframe[col].to_numpy(), ddf[col].to_numpy()), 4),
                    }
                    for col in FEATURE_COLUMNS
                ]
                st.dataframe(pd.DataFrame(psi_rows), use_container_width=True, hide_index=True)

        fi = bundle.importance_df
        if HAS_PLOTLY:
            st.plotly_chart(px.bar(fi, x="importance_mae", y="feature", orientation="h"), use_container_width=True)

    with t4:
        st.subheader("Estimator Leaderboard")
        st.dataframe(bundle.leaderboard, use_container_width=True, hide_index=True)
        st.subheader("Subgroup Slice Diagnostics")
        st.dataframe(bundle.slice_metrics_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()