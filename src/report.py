"""
Automated Portfolio Report Generator
=====================================
Generates a self-contained HTML report after a batch scoring run.

Usage (standalone CLI)
----------------------
    python -m src.report --scores decisions.csv --output report.html

Usage (from code)
-----------------
    from src.report import generate_report
    generate_report(scored_df, bundle, threshold=0.20, output_path="report.html")
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent

# ── Colour palette (consistent with notebook + dashboard) ─────────────────────
_BLUE   = "#4C78A8"
_RED    = "#E45756"
_GREEN  = "#54A24B"
_ORANGE = "#F58518"
_PURPLE = "#B279A2"

BAND_COLOURS = {
    "Low":       _GREEN,
    "Medium":    _ORANGE,
    "High":      _RED,
    "Very High": "#9B0000",
}


# ── Core report builder ───────────────────────────────────────────────────────
def generate_report(
    scored_df: pd.DataFrame,
    bundle: dict,
    threshold: float | None = None,
    output_path: str | Path | None = None,
    margin: float | None = None,
    lgd: float | None = None,
) -> Path:
    """
    Generate a self-contained HTML portfolio report.

    Parameters
    ----------
    scored_df   : DataFrame that already contains ``pd_score``, ``decision``,
                  ``risk_band`` columns (as written by the batch CLI).
    bundle      : artifact dict from ``load_bundle()``.
    threshold   : approval threshold used; falls back to ``bundle["threshold"]``.
    output_path : where to write the HTML file.  Defaults to
                  ``artifacts/portfolio_report_<timestamp>.html``.
    margin      : interest margin assumption; falls back to bundle value.
    lgd         : loss-given-default assumption; falls back to bundle value.

    Returns
    -------
    Path of the written HTML file.
    """
    try:
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots
        import plotly.io as pio
    except ImportError:
        raise ImportError("plotly is required for report generation.  Run: pip install plotly")

    threshold = threshold if threshold is not None else bundle["threshold"]
    margin    = margin    if margin    is not None else bundle["business_assumptions"]["MARGIN"]
    lgd       = lgd       if lgd       is not None else bundle["business_assumptions"]["LGD"]

    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = PROJECT_ROOT / "artifacts" / f"portfolio_report_{ts}.html"
    output_path = Path(output_path)

    # ── Guard: make sure scoring columns exist ─────────────────────────────
    required = {"pd_score", "decision", "risk_band"}
    if not required.issubset(scored_df.columns):
        raise ValueError(
            f"scored_df must contain columns {required}.  "
            "Run src.predict batch CLI first."
        )

    n_total   = len(scored_df)
    n_approve = (scored_df["decision"] == "Approve").sum()
    n_decline = (scored_df["decision"] == "Decline").sum()
    mean_pd   = scored_df["pd_score"].mean()

    # Profit projection (if loan_amnt available)
    has_loan  = "loan_amnt" in scored_df.columns
    proj_profit: float | None = None
    if has_loan:
        approved_mask = scored_df["decision"] == "Approve"
        has_outcome   = "loan_status" in scored_df.columns
        if has_outcome:
            y_true = (scored_df["loan_status"] == "Charged Off").astype(int)
            amts   = scored_df["loan_amnt"].fillna(scored_df["loan_amnt"].median())
            profit_vec  = np.where(y_true == 0, margin * amts, -lgd * amts)
            proj_profit = float(profit_vec[approved_mask].sum())
        else:
            # Estimate: treat PD score as expected default rate per loan
            amts = scored_df.loc[approved_mask, "loan_amnt"].fillna(15_000)
            pd_s = scored_df.loc[approved_mask, "pd_score"]
            exp_profit = ((1 - pd_s) * margin * amts - pd_s * lgd * amts).sum()
            proj_profit = float(exp_profit)

    # ── Figure 1: Risk score distribution ────────────────────────────────────
    fig_hist = go.Figure()
    if "loan_status" in scored_df.columns:
        for label, colour in [("Fully Paid", _BLUE), ("Charged Off", _RED)]:
            mask = scored_df["loan_status"] == label
            fig_hist.add_trace(go.Histogram(
                x=scored_df.loc[mask, "pd_score"],
                nbinsx=50, name=label,
                opacity=0.65, marker_color=colour,
                histnorm="probability density",
            ))
        fig_hist.update_layout(barmode="overlay")
    else:
        fig_hist.add_trace(go.Histogram(
            x=scored_df["pd_score"],
            nbinsx=50, marker_color=_BLUE, opacity=0.8,
            histnorm="probability density", name="All applicants",
        ))
    fig_hist.add_vline(
        x=threshold, line_dash="dash", line_color="black",
        annotation_text=f"Threshold {threshold:.2f}",
        annotation_position="top right",
    )
    fig_hist.update_layout(
        title="Risk Score Distribution",
        xaxis_title="Default Probability (PD Score)",
        yaxis_title="Density",
        height=360, template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
    )

    # ── Figure 2: Approve / Decline pie ───────────────────────────────────────
    fig_pie = go.Figure(go.Pie(
        labels=["Approve", "Decline"],
        values=[n_approve, n_decline],
        marker_colors=[_GREEN, _RED],
        hole=0.45,
        textinfo="label+percent",
    ))
    fig_pie.update_layout(
        title="Decision Breakdown",
        height=360, template="plotly_white",
        margin=dict(l=20, r=20, t=50, b=20),
    )

    # ── Figure 3: Risk band bar chart ─────────────────────────────────────────
    band_order  = ["Low", "Medium", "High", "Very High"]
    band_counts = scored_df["risk_band"].value_counts().reindex(band_order, fill_value=0)
    fig_bands = go.Figure(go.Bar(
        x=band_counts.index.tolist(),
        y=band_counts.values,
        marker_color=[BAND_COLOURS[b] for b in band_counts.index],
        text=band_counts.values,
        textposition="outside",
    ))
    fig_bands.update_layout(
        title="Applicants by Risk Band",
        xaxis_title="Risk Band",
        yaxis_title="Count",
        height=360, template="plotly_white",
        margin=dict(l=40, r=40, t=50, b=40),
    )

    # ── Figure 4: Grade default rate (if grade available) ─────────────────────
    fig_grade_html = ""
    if "grade" in scored_df.columns:
        grade_mean_pd = (
            scored_df.groupby("grade")["pd_score"]
            .mean()
            .sort_index()
            .reset_index()
        )
        fig_grade = px.bar(
            grade_mean_pd, x="grade", y="pd_score",
            color="pd_score",
            color_continuous_scale=["#54A24B", "#F58518", "#E45756"],
            labels={"pd_score": "Mean PD Score", "grade": "Grade"},
            title="Mean PD Score by Grade",
            height=360,
        )
        fig_grade.update_layout(
            template="plotly_white",
            margin=dict(l=40, r=40, t=50, b=40),
        )
        fig_grade_html = pio.to_html(fig_grade, full_html=False, include_plotlyjs=False)

    # ── Convert figures to HTML fragments ─────────────────────────────────────
    hist_html  = pio.to_html(fig_hist,  full_html=False, include_plotlyjs=False)
    pie_html   = pio.to_html(fig_pie,   full_html=False, include_plotlyjs=False)
    bands_html = pio.to_html(fig_bands, full_html=False, include_plotlyjs=False)

    # ── Profit row ─────────────────────────────────────────────────────────────
    profit_row = ""
    if proj_profit is not None:
        colour = _GREEN if proj_profit >= 0 else _RED
        profit_row = f"""
        <div class="kpi-card">
            <div class="kpi-label">Projected Portfolio Profit</div>
            <div class="kpi-value" style="color:{colour};">${proj_profit:,.0f}</div>
            <div class="kpi-sub">margin={margin:.0%}, LGD={lgd:.0%}</div>
        </div>"""

    # ── Scored sample table (first 20 rows) ───────────────────────────────────
    display_cols = [c for c in [
        "loan_amnt", "grade", "int_rate", "annual_inc", "dti",
        "pd_score", "decision", "risk_band",
    ] if c in scored_df.columns]
    sample_html = (
        scored_df[display_cols]
        .head(20)
        .to_html(index=False, classes="data-table", border=0, justify="left")
    )

    # ── Assemble full HTML ────────────────────────────────────────────────────
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    model_name   = bundle.get("best_model_name", "Unknown")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Credit Risk Portfolio Report</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
          background: #f4f6f9; color: #1a1a2e; padding: 0; }}
  header {{ background: #1a1a2e; color: white; padding: 28px 40px; }}
  header h1 {{ font-size: 1.8rem; font-weight: 700; margin-bottom: 4px; }}
  header p  {{ font-size: 0.9rem; opacity: 0.7; }}
  .content  {{ max-width: 1300px; margin: 0 auto; padding: 32px 24px; }}
  .section  {{ margin-bottom: 40px; }}
  .section h2 {{ font-size: 1.1rem; font-weight: 600; letter-spacing: 0.05em;
                 text-transform: uppercase; color: #555; border-bottom: 2px solid #e0e0e0;
                 padding-bottom: 8px; margin-bottom: 20px; }}
  .kpi-row  {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 32px; }}
  .kpi-card {{ background: white; border-radius: 10px; padding: 20px 24px;
               flex: 1; min-width: 160px; box-shadow: 0 1px 4px rgba(0,0,0,.07); }}
  .kpi-label {{ font-size: 0.78rem; color: #888; text-transform: uppercase;
                letter-spacing: 0.06em; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 1.9rem; font-weight: 700; color: #1a1a2e; line-height: 1; }}
  .kpi-sub   {{ font-size: 0.75rem; color: #aaa; margin-top: 4px; }}
  .chart-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
  .chart-card {{ background: white; border-radius: 10px; padding: 12px;
                 box-shadow: 0 1px 4px rgba(0,0,0,.07); overflow: hidden; }}
  .chart-full {{ background: white; border-radius: 10px; padding: 12px;
                 box-shadow: 0 1px 4px rgba(0,0,0,.07); overflow: hidden; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.84rem; }}
  .data-table th {{ background: #1a1a2e; color: white; padding: 10px 12px;
                    text-align: left; font-weight: 500; }}
  .data-table td {{ padding: 8px 12px; border-bottom: 1px solid #eee; }}
  .data-table tr:hover td {{ background: #f0f4ff; }}
  .meta-bar {{ background: white; border-radius: 10px; padding: 14px 20px;
               font-size: 0.82rem; color: #666; box-shadow: 0 1px 4px rgba(0,0,0,.07);
               display: flex; gap: 24px; flex-wrap: wrap; margin-bottom: 32px; }}
  .meta-bar span b {{ color: #1a1a2e; }}
  @media (max-width: 800px) {{ .chart-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<header>
  <h1>💳 Credit Risk Portfolio Report</h1>
  <p>Automated decision summary &mdash; {generated_at}</p>
</header>

<div class="content">

  <!-- Meta bar -->
  <div class="meta-bar">
    <span>Model: <b>{model_name}</b></span>
    <span>Threshold: <b>{threshold:.3f}</b></span>
    <span>Margin: <b>{margin:.0%}</b></span>
    <span>LGD: <b>{lgd:.0%}</b></span>
    <span>Generated: <b>{generated_at}</b></span>
  </div>

  <!-- KPI row -->
  <div class="section">
    <h2>Portfolio Summary</h2>
    <div class="kpi-row">
      <div class="kpi-card">
        <div class="kpi-label">Total Applicants</div>
        <div class="kpi-value">{n_total:,}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Approved</div>
        <div class="kpi-value" style="color:{_GREEN};">{n_approve:,}</div>
        <div class="kpi-sub">{n_approve/n_total:.1%} approval rate</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Declined</div>
        <div class="kpi-value" style="color:{_RED};">{n_decline:,}</div>
        <div class="kpi-sub">{n_decline/n_total:.1%} decline rate</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Mean PD Score</div>
        <div class="kpi-value">{mean_pd:.3f}</div>
        <div class="kpi-sub">portfolio avg default probability</div>
      </div>
      {profit_row}
    </div>
  </div>

  <!-- Charts row 1 -->
  <div class="section">
    <h2>Risk Score Analysis</h2>
    <div class="chart-full">{hist_html}</div>
  </div>

  <div class="section">
    <div class="chart-grid">
      <div class="chart-card">{pie_html}</div>
      <div class="chart-card">{bands_html}</div>
    </div>
  </div>

  {"<div class='section'><h2>Default Risk by Grade</h2><div class='chart-full'>" + fig_grade_html + "</div></div>" if fig_grade_html else ""}

  <!-- Sample table -->
  <div class="section">
    <h2>Sample Decisions (first 20 rows)</h2>
    <div style="background:white; border-radius:10px; padding:16px; box-shadow:0 1px 4px rgba(0,0,0,.07); overflow-x:auto;">
      {sample_html}
    </div>
  </div>

</div>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


# ── Standalone CLI ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        prog="src.report",
        description="Generate an HTML portfolio report from a scored CSV.",
    )
    parser.add_argument("--scores",    "-s", required=True, help="Path to scored CSV (output of src.predict batch CLI).")
    parser.add_argument("--output",    "-o", default=None,  help="Output HTML path. Defaults to <scores>_report.html.")
    parser.add_argument("--threshold", "-t", type=float, default=None)
    parser.add_argument("--bundle",    "-b", default=None)
    args = parser.parse_args()

    scores_path = Path(args.scores)
    out_path    = Path(args.output) if args.output else scores_path.with_name(
        scores_path.stem + "_report.html"
    )

    try:
        from src.predict import load_bundle
    except ImportError:
        sys.path.insert(0, str(PROJECT_ROOT))
        from src.predict import load_bundle

    bundle = load_bundle(args.bundle)
    df     = pd.read_csv(scores_path, low_memory=False)

    result = generate_report(df, bundle, threshold=args.threshold, output_path=out_path)
    print(f"Report written → {result}")

