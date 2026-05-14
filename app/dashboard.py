"""
Credit Risk Intelligence Dashboard
===================================
Run from project root:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_bundle, score_batch, simulate_policy, _risk_band  # noqa: E402

try:
    from src.report import generate_report  # noqa: E402
except ImportError:
    generate_report = None

# ── Constants ─────────────────────────────────────────────────────────────────
CSV_PATH = PROJECT_ROOT / "data" / "accepted_2007_to_2018Q4.csv"

LOAD_COLS: set[str] = {
    "loan_status", "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "purpose", "annual_inc", "dti", "delinq_2yrs",
    "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util",
    "total_acc", "emp_length", "home_ownership", "earliest_cr_line",
    "fico_range_low", "fico_range_high", "last_pymnt_amnt",
    "tot_cur_bal", "total_rev_hi_lim",
}

# Sensible defaults for lower-signal fields (used in Loan Scorer)
FIELD_DEFAULTS: dict = {
    "funded_amnt":     12_000,
    "installment":     390.0,
    "delinq_2yrs":     0,
    "inq_last_6mths":  1,
    "open_acc":        10,
    "pub_rec":         0,
    "revol_bal":       12_000,
    "revol_util":      "45.0%",
    "total_acc":       22,
    "earliest_cr_line":"Jan-2010",
    "last_pymnt_amnt": 390.0,
    "tot_cur_bal":     50_000,
    "total_rev_hi_lim":30_000,
}

# Top features from SHAP analysis (Section 14 of notebook)
TOP_FEATURES = [
    ("home_ownership",   "Categorical"),
    ("last_pymnt_amnt",  "Numeric"),
    ("grade",            "Categorical"),
    ("sub_grade",        "Categorical"),
    ("inq_last_6mths",   "Numeric"),
    ("emp_length",       "Numeric"),
    ("fico_avg",         "Engineered"),
    ("high_rate_flag",   "Engineered"),
]

BAND_COLOR = {"Low": "green", "Medium": "orange", "High": "red", "Very High": "darkred"}

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model artifact…")
def get_bundle() -> dict:
    return load_bundle()


@st.cache_data(show_spinner="Loading & scoring data sample…")
def get_scored_sample(n: int = 5_000) -> tuple[pd.DataFrame, np.ndarray]:
    """Read a sample from the CSV, filter to resolved outcomes, score."""
    if not CSV_PATH.exists():
        return pd.DataFrame(), np.array([])

    df = pd.read_csv(
        CSV_PATH,
        nrows=80_000,
        usecols=lambda c: c in LOAD_COLS,
        low_memory=False,
    )
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    df = df.sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)

    bundle = get_bundle()
    proba = score_batch(df, bundle)
    return df, proba


# ── Sidebar ───────────────────────────────────────────────────────────────────
bundle = get_bundle()

with st.sidebar:
    st.title("💳 Credit Risk")
    st.caption("Lending Club · XGBoost · 2007–2018")
    st.divider()

    st.subheader("🎚 Policy Controls")
    threshold = st.slider(
        "Approval threshold",
        min_value=0.05, max_value=0.80, step=0.01,
        value=float(bundle["threshold"]),
        help="Applicants with predicted default probability below this value are approved.",
    )

    st.subheader("💰 Business Parameters")
    margin = st.number_input(
        "Interest margin (non-default)", min_value=0.01, max_value=0.50,
        value=float(bundle["business_assumptions"]["MARGIN"]), step=0.01,
        format="%.2f",
    )
    lgd = st.number_input(
        "Loss given default", min_value=0.01, max_value=1.00,
        value=float(bundle["business_assumptions"]["LGD"]), step=0.01,
        format="%.2f",
    )

    st.divider()
    st.caption(f"Model: **{bundle['best_model_name']}**")
    st.caption(f"Features: **{len(bundle['feature_columns'])}**")
    st.caption(f"Artifact threshold: **{bundle['threshold']:.2f}**")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("💳 Credit Risk Intelligence Dashboard")
st.markdown(
    "_End-to-end loan default prediction · XGBoost trained on 1.3M Lending Club applications (2007–2018)_"
)
st.divider()

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_perf, tab_policy, tab_scorer, tab_automation = st.tabs([
     "📊 Model Performance",
     "🎯 Policy Simulator",
     "🔍 Loan Scorer",
    "⚙️ Automation Hub",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_perf:
    m = bundle["metrics"]

    st.subheader("Model Quality Metrics")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC-AUC",          f"{m['roc_auc']:.4f}",  help="Area under the ROC curve")
    c2.metric("PR-AUC",           f"{m['pr_auc']:.4f}",   help="Average precision (imbalanced-class metric)")
    c3.metric("F1 Score",         f"{m['f1']:.4f}",       help="At optimal threshold")
    c4.metric("Precision",        f"{m['precision']:.4f}")
    c5.metric("Recall",           f"{m['recall']:.4f}")

    st.divider()
    col_l, col_r = st.columns([1, 1])

    with col_l:
        st.subheader("Policy Snapshot (Live Sample)")
        df_perf, proba_perf = get_scored_sample()
        if len(df_perf) == 0:
            st.info("Policy snapshot unavailable until the dataset is present.")
        else:
            y_perf = (df_perf["loan_status"] == "Charged Off").astype(int).values
            loan_perf = df_perf["loan_amnt"].fillna(df_perf["loan_amnt"].median()).values
            policy_perf = simulate_policy(proba_perf, y_perf, loan_perf, margin=margin, lgd=lgd)

            focus_thresholds = [0.10, float(bundle["threshold"]), 0.30]
            rows = []
            for t in focus_thresholds:
                idx = (policy_perf["threshold"] - t).abs().idxmin()
                r = policy_perf.loc[idx]
                rows.append({
                    "Threshold": f"{r['threshold']:.2f}",
                    "Approval Rate": f"{r['approval_rate']:.1%}",
                    "Bad Rate": "—" if np.isnan(r["approved_bad_rate"]) else f"{r['approved_bad_rate']:.1%}",
                    "Profit/Loan": "—" if np.isnan(r["profit_per_loan"]) else f"${r['profit_per_loan']:,.0f}",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            st.subheader("Baseline vs. Model")
            baseline_profit = np.where(y_perf == 0, margin * loan_perf, -lgd * loan_perf)
            idx_sel = (policy_perf["threshold"] - float(bundle["threshold"])).abs().idxmin()
            r_sel = policy_perf.loc[idx_sel]
            comparison = pd.DataFrame([
                {
                    "Strategy": "No model (approve all)",
                    "Approval Rate": "100.0%",
                    "Bad Rate": f"{y_perf.mean():.1%}",
                    "Profit/Loan": f"${float(np.mean(baseline_profit)):,.0f}",
                },
                {
                    "Strategy": f"Model (threshold {r_sel['threshold']:.2f})",
                    "Approval Rate": f"{r_sel['approval_rate']:.1%}",
                    "Bad Rate": "—" if np.isnan(r_sel["approved_bad_rate"]) else f"{r_sel['approved_bad_rate']:.1%}",
                    "Profit/Loan": "—" if np.isnan(r_sel["profit_per_loan"]) else f"${r_sel['profit_per_loan']:,.0f}",
                },
            ])
            st.dataframe(comparison, use_container_width=True, hide_index=True)

    with col_r:
        st.subheader("Top Feature Drivers (SHAP)")
        feat_df = pd.DataFrame(TOP_FEATURES, columns=["Feature", "Type"])
        feat_df.index = feat_df.index + 1
        st.dataframe(feat_df, use_container_width=True)

        st.subheader("Full Metrics")
        metrics_df = pd.Series(m).round(4).rename("Value").to_frame()
        st.dataframe(metrics_df, use_container_width=True)

    st.divider()
    st.subheader("Engineered Features")
    st.markdown("""
| Feature | Formula | Business meaning |
|---|---|---|
| `monthly_debt_burden` | installment / (annual_inc/12 + 1) | Monthly payment as share of income |
| `util_bal_ratio` | revol_util / (revol_bal + 1) | Revolving credit stress |
| `loan_to_income` | loan_amnt / (annual_inc + 1) | Loan size relative to income |
| `open_acc_ratio` | open_acc / (total_acc + 1) | Active credit line share |
| `high_rate_flag` | int_rate > 20 | Binary high-risk pricing flag |
| `poor_fico_flag` | fico_avg < 660 | Sub-prime credit quality flag |
""")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — POLICY SIMULATOR
# ═══════════════════════════════════════════════════════════════════════════════
with tab_policy:
    st.subheader("Dynamic Policy Frontier")
    st.caption("Computed on a 5,000-row random sample from the dataset — uses true loan outcomes.")

    df_sample, proba = get_scored_sample()

    if len(df_sample) == 0:
        st.warning(f"Dataset not found at `{CSV_PATH}`. Place the CSV and rerun.")
    else:
        y_true     = (df_sample["loan_status"] == "Charged Off").astype(int).values
        loan_amnt  = df_sample["loan_amnt"].fillna(df_sample["loan_amnt"].median()).values

        policy_df = simulate_policy(proba, y_true, loan_amnt, margin=margin, lgd=lgd)

        # ── Key stats at selected threshold ─────────────────────────────────
        nearest_idx = (policy_df["threshold"] - threshold).abs().idxmin()
        row = policy_df.loc[nearest_idx]

        st.subheader(f"At selected threshold: {threshold:.2f}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Approval Rate",    f"{row['approval_rate']:.1%}")
        k2.metric("Bad Rate",         f"{row['approved_bad_rate']:.1%}" if not np.isnan(row['approved_bad_rate']) else "N/A")
        k3.metric("Avg Profit/Loan",  f"${row['profit_per_loan']:,.0f}" if not np.isnan(row['profit_per_loan']) else "N/A")
        k4.metric("Total Profit",     f"${row['total_profit']:,.0f}")

        st.divider()

        # ── Policy frontier chart ────────────────────────────────────────────
        chart_df = policy_df.dropna(subset=["profit_per_loan"])
        current_approval = float(row["approval_rate"])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=chart_df["approval_rate"],
            y=chart_df["profit_per_loan"],
            mode="lines+markers",
            name="Policy frontier",
            line=dict(color="#4C78A8", width=3),
            marker=dict(size=8),
            hovertemplate=(
                "Approval Rate: %{x:.1%}<br>"
                "Profit/Loan: $%{y:,.0f}<br>"
                "Threshold: %{customdata:.2f}<extra></extra>"
            ),
            customdata=chart_df["threshold"],
        ))
        # Marker for selected threshold
        fig.add_vline(
            x=current_approval,
            line_dash="dash",
            line_color="#E45756",
            annotation_text=f"Selected ({threshold:.2f})",
            annotation_position="top right",
        )
        fig.update_layout(
            title="Approval Rate vs. Average Profit per Approved Loan",
            xaxis_title="Approval Rate",
            yaxis_title="Avg Profit per Approved Loan ($)",
            xaxis_tickformat=".0%",
            yaxis_tickprefix="$",
            yaxis_tickformat=",.0f",
            height=420,
            margin=dict(l=40, r=40, t=60, b=40),
            plot_bgcolor="#f9f9f9",
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Threshold breakdown table ────────────────────────────────────────
        st.subheader("Full Threshold Breakdown")

        display_df = policy_df.copy()
        display_df["approval_rate"]     = display_df["approval_rate"].map("{:.1%}".format)
        display_df["approved_bad_rate"] = display_df["approved_bad_rate"].map(
            lambda x: f"{x:.1%}" if not np.isnan(x) else "—"
        )
        display_df["profit_per_loan"] = display_df["profit_per_loan"].map(
            lambda x: f"${x:,.0f}" if not np.isnan(x) else "—"
        )
        display_df["total_profit"] = display_df["total_profit"].map("${:,.0f}".format)
        display_df.columns = ["Threshold", "Approval Rate", "Bad Rate", "Profit/Loan", "Total Profit"]

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # ── Risk score distribution ──────────────────────────────────────────
        st.divider()
        st.subheader("Risk Score Distribution")
        col_hist_l, col_hist_r = st.columns(2)

        with col_hist_l:
            fig_hist = go.Figure()
            for label, color in [("Fully Paid", "#4C78A8"), ("Charged Off", "#E45756")]:
                mask = df_sample["loan_status"] == label
                fig_hist.add_trace(go.Histogram(
                    x=proba[mask], nbinsx=40, name=label,
                    opacity=0.65, marker={"color": color},
                    histnorm="probability density",
                ))
            fig_hist.add_vline(x=threshold, line_dash="dash", line_color="black",
                               annotation_text=f"Threshold {threshold:.2f}")
            fig_hist.update_layout(
                title="Predicted PD by True Loan Status",
                xaxis_title="Default Probability",
                yaxis_title="Density",
                barmode="overlay",
                height=360,
                margin=dict(l=40, r=20, t=50, b=40),
                plot_bgcolor="#f9f9f9",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_hist_r:
            # Bad rate by predicted risk band
            bands = pd.cut(
                proba,
                bins=[0, 0.10, 0.20, 0.40, 1.0],
                labels=["Low\n(<10%)", "Medium\n(10-20%)", "High\n(20-40%)", "Very High\n(>40%)"],
            )
            band_stats = pd.DataFrame({"band": bands, "default": y_true}).groupby("band", observed=True)["default"].mean()
            fig_band = px.bar(
                x=band_stats.index.astype(str),
                y=band_stats.values,
                color=band_stats.index.astype(str),
                color_discrete_sequence=["#54A24B", "#F58518", "#E45756", "#9B0000"],
                labels={"x": "Risk Band", "y": "Actual Default Rate"},
                title="Actual Default Rate by Predicted Risk Band",
            )
            fig_band.update_layout(
                yaxis_tickformat=".0%", showlegend=False, height=360,
                margin=dict(l=40, r=20, t=50, b=40), plot_bgcolor="#f9f9f9",
            )
            st.plotly_chart(fig_band, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — LOAN SCORER
# ═══════════════════════════════════════════════════════════════════════════════
with tab_scorer:
    st.subheader("Score an Individual Loan Application")
    st.caption("Fill in the applicant details below. All other fields use dataset median defaults.")

    with st.form("loan_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**📋 Loan Details**")
            loan_amnt_in  = st.number_input("Loan Amount ($)",   min_value=500,   max_value=40_000, value=12_000, step=500)
            term_in       = st.selectbox("Term", ["36 months", "60 months"])
            int_rate_in   = st.number_input("Interest Rate (%)", min_value=5.0,   max_value=31.0,   value=13.5,   step=0.25)
            purpose_in    = st.selectbox("Purpose", [
                "debt_consolidation", "credit_card", "home_improvement",
                "other", "major_purchase", "small_business", "car",
                "medical", "moving", "vacation", "house", "wedding",
                "renewable_energy", "educational",
            ])

        with col2:
            st.markdown("**👤 Borrower Profile**")
            annual_inc_in = st.number_input("Annual Income ($)", min_value=10_000, max_value=500_000, value=65_000, step=1_000)
            dti_in        = st.number_input("Debt-to-Income (DTI)", min_value=0.0, max_value=60.0, value=18.0, step=0.5)
            emp_length_in = st.selectbox("Employment Length", [
                "< 1 year", "1 year", "2 years", "3 years", "4 years",
                "5 years", "6 years", "7 years", "8 years", "9 years", "10+ years",
            ], index=5)
            home_ownership_in = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN"])

        with col3:
            st.markdown("**📈 Credit History**")
            fico_low_in  = st.number_input("FICO Low",  min_value=580, max_value=850, value=675, step=5)
            fico_high_in = st.number_input("FICO High", min_value=580, max_value=855, value=679, step=5)
            grade_in     = st.selectbox("Grade",     ["A", "B", "C", "D", "E", "F", "G"])
            sub_grade_in = st.selectbox("Sub-grade", [
                f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)
            ], index=12)  # C3

        submitted = st.form_submit_button("🔍 Score Application", use_container_width=True)

    if submitted:
        row = {
            "loan_amnt":        loan_amnt_in,
            "funded_amnt":      loan_amnt_in,
            "term":             term_in,
            "int_rate":         f"{int_rate_in}%",
            "installment":      round(loan_amnt_in * (int_rate_in / 1200) /
                                      (1 - (1 + int_rate_in / 1200) **
                                       (-int(term_in.split()[0]))), 2),
            "grade":            grade_in,
            "sub_grade":        sub_grade_in,
            "purpose":          purpose_in,
            "annual_inc":       annual_inc_in,
            "dti":              dti_in,
            "emp_length":       emp_length_in,
            "home_ownership":   home_ownership_in,
            "fico_range_low":   fico_low_in,
            "fico_range_high":  fico_high_in,
            **FIELD_DEFAULTS,
        }


        from src.predict import score_single as _score_single
        prob, decision, band = _score_single(row, bundle)

        st.divider()
        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.metric("Default Probability", f"{prob:.1%}")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 28}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": BAND_COLOR.get(band, "gray")},
                    "steps": [
                        {"range": [0, 10],  "color": "#d4edda"},
                        {"range": [10, 20], "color": "#fff3cd"},
                        {"range": [20, 40], "color": "#ffd5d5"},
                        {"range": [40, 100],"color": "#f5c6cb"},
                    ],
                    "threshold": {
                        "line": {"color": "black", "width": 3},
                        "thickness": 0.75,
                        "value": threshold * 100,
                    },
                },
                title={"text": "Risk Score"},
            ))
            gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(gauge, use_container_width=True)

        with res_col2:
            st.markdown(f"### Decision")
            if decision == "Approve":
                st.success(f"✅ **APPROVE**\nPD {prob:.1%} < threshold {threshold:.2f}")
            else:
                st.error(f"❌ **DECLINE**\nPD {prob:.1%} ≥ threshold {threshold:.2f}")
            st.markdown(f"**Risk Band:** :{BAND_COLOR.get(band,'gray')}[{band}]")

        with res_col3:
            st.markdown("### Application Summary")
            summary = {
                "Loan Amount":    f"${loan_amnt_in:,}",
                "Term":           term_in,
                "Interest Rate":  f"{int_rate_in}%",
                "Grade":          grade_in,
                "FICO Range":     f"{fico_low_in}–{fico_high_in}",
                "Annual Income":  f"${annual_inc_in:,}",
                "DTI":            f"{dti_in}%",
                "Home Ownership": home_ownership_in,
            }
            st.table(pd.Series(summary).rename("Value"))

        st.divider()
        st.markdown(
            f"> **Interpretation:** The model estimates a **{prob:.1%}** probability of default "
            f"for this application. The current approval policy uses a threshold of **{threshold:.2f}**, "
            f"meaning applications below that probability are approved. "
            f"This applicant falls in the **{band}** risk band "
            f"({'below' if prob < threshold else 'above'} the threshold)."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — AUTOMATION HUB
# ═══════════════════════════════════════════════════════════════════════════════
with tab_automation:
    st.subheader("Batch Decision Automation")
    st.caption("Upload CSV files, run the saved model, and export scored decisions.")

    upload = st.file_uploader(
        "Upload applicant CSV",
        type=["csv"],
        help="Include raw applicant columns used by the model. Missing fields are imputed where possible.",
    )

    col_run, col_report = st.columns([1, 1])
    with col_run:
        run_batch = st.button("Run Batch Scoring", use_container_width=True)
    with col_report:
        include_html_report = st.toggle(
            "Generate HTML report",
            value=False,
            help="Creates a shareable portfolio report using src.report when available.",
        )

    if upload is not None and run_batch:
        try:
            df_in = pd.read_csv(upload, low_memory=False)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            st.stop()

        if df_in.empty:
            st.warning("Uploaded CSV is empty.")
            st.stop()

        with st.spinner("Scoring uploaded applicants..."):
            proba = score_batch(df_in, bundle)
            scored_df = df_in.copy()
            scored_df["pd_score"] = proba.round(4)
            scored_df["decision"] = np.where(proba < threshold, "Approve", "Decline")
            scored_df["risk_band"] = [_risk_band(float(p)) for p in proba]

        st.success("Batch scoring complete.")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Applicants", f"{len(scored_df):,}")
        k2.metric("Approval Rate", f"{scored_df['decision'].eq('Approve').mean():.1%}")
        k3.metric("Mean PD", f"{scored_df['pd_score'].mean():.4f}")
        k4.metric("Threshold Used", f"{threshold:.2f}")

        st.subheader("Batch Analytics")
        approved_mask = scored_df["decision"].eq("Approve")
        approved_count = int(approved_mask.sum())
        high_risk_share = scored_df["risk_band"].isin(["High", "Very High"]).mean()

        loan_for_calc = (
            scored_df["loan_amnt"].fillna(scored_df["loan_amnt"].median()).astype(float)
            if "loan_amnt" in scored_df.columns
            else pd.Series(np.full(len(scored_df), 15_000.0), index=scored_df.index)
        )
        expected_profit_vec = (
            (1.0 - scored_df["pd_score"]) * margin * loan_for_calc
            - scored_df["pd_score"] * lgd * loan_for_calc
        )
        expected_loss_vec = scored_df["pd_score"] * lgd * loan_for_calc

        expected_total_profit = float(expected_profit_vec[approved_mask].sum())
        expected_total_loss = float(expected_loss_vec[approved_mask].sum())
        expected_profit_per_approved = (
            expected_total_profit / approved_count if approved_count else np.nan
        )

        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("Median PD", f"{scored_df['pd_score'].median():.4f}")
        a2.metric("High/Very High Risk", f"{high_risk_share:.1%}")
        a3.metric("Approved Loans", f"{approved_count:,}")
        a4.metric("Expected Profit (Approved)", f"${expected_total_profit:,.0f}")
        a5.metric(
            "Expected Profit / Approved",
            "N/A" if np.isnan(expected_profit_per_approved) else f"${expected_profit_per_approved:,.0f}",
        )

        ch_l, ch_r = st.columns(2)
        with ch_l:
            fig_pd = go.Figure()
            fig_pd.add_trace(go.Histogram(
                x=scored_df["pd_score"],
                nbinsx=40,
                marker={"color": "#4C78A8"},
                opacity=0.8,
                name="PD score",
            ))
            fig_pd.add_vline(
                x=threshold,
                line_dash="dash",
                line_color="black",
                annotation_text=f"Threshold {threshold:.2f}",
            )
            fig_pd.update_layout(
                title="PD Score Distribution",
                xaxis_title="Predicted Default Probability",
                yaxis_title="Count",
                plot_bgcolor="#f9f9f9",
                height=340,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_pd, use_container_width=True)

        with ch_r:
            decision_counts = scored_df["decision"].value_counts().reindex(["Approve", "Decline"], fill_value=0)
            fig_decision = go.Figure(go.Pie(
                labels=decision_counts.index,
                values=decision_counts.values,
                hole=0.45,
                marker={"colors": ["#54A24B", "#E45756"]},
                textinfo="label+percent",
            ))
            fig_decision.update_layout(
                title="Decision Mix",
                height=340,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_decision, use_container_width=True)

        ch2_l, ch2_r = st.columns(2)
        with ch2_l:
            band_order = ["Low", "Medium", "High", "Very High"]
            band_counts = scored_df["risk_band"].value_counts().reindex(band_order, fill_value=0)
            fig_bands = go.Figure(go.Bar(
                x=band_counts.index,
                y=band_counts.values,
                marker={"color": ["#54A24B", "#F58518", "#E45756", "#9B0000"]},
                text=band_counts.values,
                textposition="outside",
            ))
            fig_bands.update_layout(
                title="Applicants by Risk Band",
                xaxis_title="Risk Band",
                yaxis_title="Count",
                plot_bgcolor="#f9f9f9",
                height=340,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_bands, use_container_width=True)

        with ch2_r:
            if "grade" in scored_df.columns:
                grade_pd = (
                    scored_df.groupby("grade", observed=True)["pd_score"]
                    .mean()
                    .sort_index()
                    .reset_index(name="mean_pd")
                )
                fig_grade = px.bar(
                    grade_pd,
                    x="grade",
                    y="mean_pd",
                    color="mean_pd",
                    color_continuous_scale=["#54A24B", "#F58518", "#E45756"],
                    labels={"grade": "Grade", "mean_pd": "Mean PD"},
                    title="Mean PD by Grade",
                )
                fig_grade.update_layout(
                    plot_bgcolor="#f9f9f9",
                    height=340,
                    margin=dict(l=40, r=20, t=50, b=40),
                )
                st.plotly_chart(fig_grade, use_container_width=True)
            else:
                st.info("Grade column not present in this upload; skipping grade analytics.")

        st.subheader("Highest-Risk Cohorts")
        cohort_keys = [c for c in ["grade", "purpose"] if c in scored_df.columns]
        if cohort_keys:
            cohort_df = (
                scored_df.groupby(cohort_keys, observed=True)
                .agg(
                    applicants=("pd_score", "size"),
                    mean_pd=("pd_score", "mean"),
                    approval_rate=("decision", lambda s: s.eq("Approve").mean()),
                )
                .reset_index()
                .sort_values(["mean_pd", "applicants"], ascending=[False, False])
                .head(10)
            )
            cohort_df["mean_pd"] = cohort_df["mean_pd"].map(lambda v: f"{v:.2%}")
            cohort_df["approval_rate"] = cohort_df["approval_rate"].map(lambda v: f"{v:.1%}")
            st.dataframe(cohort_df, use_container_width=True, hide_index=True)
        else:
            st.info("No cohort fields (`grade`, `purpose`) found in this upload.")

        with st.expander("Expected Loss Details"):
            st.write(
                f"Expected loss on approved loans: **${expected_total_loss:,.0f}** "
                f"(using LGD={lgd:.0%} and applicant-level predicted default probabilities)."
            )

        preview_cols = [
            c for c in [
                "loan_amnt", "grade", "sub_grade", "int_rate", "annual_inc", "dti",
                "pd_score", "decision", "risk_band",
            ] if c in scored_df.columns
        ]
        st.dataframe(scored_df[preview_cols].head(100), use_container_width=True)

        csv_payload = scored_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scored CSV",
            data=csv_payload,
            file_name="scored_applicants.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if include_html_report:
            if generate_report is None:
                st.warning("HTML report module unavailable. Ensure src/report.py exists.")
            else:
                try:
                    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
                        report_path = Path(tmp.name)

                    generate_report(
                        scored_df=scored_df,
                        bundle=bundle,
                        threshold=float(threshold),
                        output_path=report_path,
                    )
                    report_bytes = report_path.read_bytes()
                    report_path.unlink(missing_ok=True)

                    st.download_button(
                        label="Download HTML Portfolio Report",
                        data=report_bytes,
                        file_name="portfolio_report.html",
                        mime="text/html",
                        use_container_width=True,
                    )
                except Exception as exc:
                    st.error(f"Report generation failed: {exc}")

    st.divider()
    st.markdown(
        """
**Automation notes**
- Uses the trained bundle in `artifacts/credit_risk_model_bundle.joblib`.
- Keeps notebook focused on EDA/training while this app handles decision workflows.
- The same threshold slider applies to single scoring and batch scoring.
"""
    )
