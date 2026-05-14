"""
Reusable prediction pipeline for credit risk scoring.

Mirrors the exact preprocessing from notebooks/credit_risk_modeling.ipynb
(Sections 4–5) so that scores produced here are identical to those computed
during training.

Quick usage
-----------
    from src.predict import load_bundle, score_batch, score_single

    bundle = load_bundle()

    # Score a DataFrame of raw loan CSV rows
    proba = score_batch(df_raw, bundle)          # np.ndarray, shape (n,)

    # Score one application dict
    prob, decision, band = score_single(row, bundle)
    # → (0.147, 'Approve', 'Medium')
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).parent.parent
ARTIFACT_PATH = PROJECT_ROOT / "artifacts" / "credit_risk_model_bundle.joblib"

# Columns required from the raw CSV (subset loaded at training time)
RAW_COLUMNS: set[str] = {
    "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
    "grade", "sub_grade", "purpose",
    "annual_inc", "dti", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "emp_length", "home_ownership",
    "earliest_cr_line", "fico_range_low", "fico_range_high",
    "last_pymnt_amnt", "tot_cur_bal", "total_rev_hi_lim",
}

# Features added in Section 4 (not present in raw data)
_ENGINEERED: frozenset[str] = frozenset({
    "monthly_debt_burden", "util_bal_ratio", "loan_to_income",
    "open_acc_ratio", "high_rate_flag", "poor_fico_flag",
})

# ── Module-level bundle singleton ─────────────────────────────────────────────
_BUNDLE: dict | None = None


def load_bundle(path: str | Path | None = None) -> dict:
    """Load (and cache) the joblib artifact bundle.

    Parameters
    ----------
    path : optional override; defaults to ``artifacts/credit_risk_model_bundle.joblib``
    """
    global _BUNDLE
    if _BUNDLE is None or path is not None:
        import joblib
        _BUNDLE = joblib.load(Path(path) if path else ARTIFACT_PATH)
    return _BUNDLE


# ── Raw-column parsing helpers ─────────────────────────────────────────────────
def _parse_emp_length(x) -> float:
    """Replicate the notebook's ``parse_emp_length`` exactly."""
    if pd.isna(x):
        return np.nan
    x = str(x)
    if "< 1" in x:
        return 0.0
    if "10+" in x:
        return 10.0
    digits = "".join(ch for ch in x if ch.isdigit())
    return float(digits) if digits else np.nan


# ── Core preprocessing pipeline ───────────────────────────────────────────────
def preprocess(df: pd.DataFrame, bundle: dict) -> np.ndarray:
    """Transform raw-column DataFrame → scaled feature matrix (n_samples × 30).

    Steps mirror notebook Sections 4–5:
      1.  Parse term / int_rate / revol_util / emp_length
      2.  Derive credit_age_years from earliest_cr_line
      3.  Average FICO range → fico_avg
      4.  Label-encode categoricals (grade, sub_grade, purpose, home_ownership)
      5.  Median-impute 24 base features (num_imputer)
      6.  Add 6 engineered features
      7.  RobustScale (scaler)
      8.  Second median-impute (pre_smote_imputer)
    """
    df = df.copy()

    # ── 1. term: extract digits ──────────────────────────────────────────────
    if "term" in df.columns:
        df["term"] = (
            df["term"].astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(float)
        )

    # ── 2. Strip % from percentage columns ──────────────────────────────────
    for col in ("int_rate", "revol_util"):
        if col in df.columns:
            # Always coerce percent-like strings (works for object and pandas string dtypes).
            df[col] = pd.to_numeric(
                df[col].astype(str).str.replace("%", "", regex=False),
                errors="coerce",
            )

    # ── 3. Employment length ─────────────────────────────────────────────────
    if "emp_length" in df.columns:
        df["emp_length"] = df["emp_length"].apply(_parse_emp_length)

    # ── 4. Credit age ────────────────────────────────────────────────────────
    if "earliest_cr_line" in df.columns:
        df["earliest_cr_line"] = pd.to_datetime(
            df["earliest_cr_line"], format="%b-%Y", errors="coerce"
        )
        df["credit_age_years"] = (
            (pd.Timestamp("2018-12-31") - df["earliest_cr_line"]).dt.days / 365
        )
        df = df.drop(columns=["earliest_cr_line"])

    # ── 5. FICO average ──────────────────────────────────────────────────────
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
        df = df.drop(columns=["fico_range_low", "fico_range_high"])

    # ── 6. Label-encode categoricals ────────────────────────────────────────
    for col, enc in bundle["label_encoders"].items():
        if col not in df.columns:
            df[col] = "Unknown"
        known = set(enc.classes_)
        fallback = "Unknown" if "Unknown" in known else enc.classes_[0]
        df[col] = (
            df[col].fillna("Unknown")
            .astype(str)
            .apply(lambda v: v if v in known else fallback)
        )
        df[col] = enc.transform(df[col])

    # ── 7. Select base features → impute ────────────────────────────────────
    base_cols = [c for c in bundle["feature_columns"] if c not in _ENGINEERED]
    for col in base_cols:
        if col not in df.columns:
            df[col] = np.nan

    X_base = df[base_cols].copy()
    X_imp = pd.DataFrame(
        bundle["num_imputer"].transform(X_base),
        columns=base_cols,
        index=df.index,
    )

    # ── 8. Feature engineering (identical to notebook Section 4) ────────────
    X_fe = X_imp.copy()
    X_fe["monthly_debt_burden"] = X_fe["installment"] / (X_fe["annual_inc"] / 12 + 1)
    X_fe["util_bal_ratio"]      = X_fe["revol_util"]  / (X_fe["revol_bal"]   + 1)
    X_fe["loan_to_income"]      = X_fe["loan_amnt"]   / (X_fe["annual_inc"]  + 1)
    X_fe["open_acc_ratio"]      = X_fe["open_acc"]    / (X_fe["total_acc"]   + 1)
    X_fe["high_rate_flag"]      = (X_fe["int_rate"] > 20).astype(int)
    X_fe["poor_fico_flag"]      = (
        (X_fe["fico_avg"] < 660).astype(int) if "fico_avg" in X_fe.columns else 0
    )

    # ── 9. Reorder to training feature order ────────────────────────────────
    X_fe = X_fe[bundle["feature_columns"]]

    # ── 10. Scale + second impute ────────────────────────────────────────────
    X_scaled = bundle["scaler"].transform(X_fe)
    X_scaled = bundle["pre_smote_imputer"].transform(X_scaled)

    return X_scaled


# ── Public scoring API ─────────────────────────────────────────────────────────
def score_batch(df: pd.DataFrame, bundle: dict | None = None) -> np.ndarray:
    """Return default-probability vector for a raw-column DataFrame.

    Parameters
    ----------
    df     : DataFrame with raw Lending Club columns (see ``RAW_COLUMNS``)
    bundle : artifact dict; if None, loads from default path

    Returns
    -------
    np.ndarray of shape (n_samples,) — values in [0, 1]
    """
    if bundle is None:
        bundle = load_bundle()
    return bundle["model"].predict_proba(preprocess(df, bundle))[:, 1]


def _risk_band(prob: float) -> str:
    if prob < 0.10:
        return "Low"
    if prob < 0.20:
        return "Medium"
    if prob < 0.40:
        return "High"
    return "Very High"


def score_single(
    row: dict,
    bundle: dict | None = None,
) -> tuple[float, str, str]:
    """Score one loan application.

    Parameters
    ----------
    row    : dict with raw Lending Club field names as keys
    bundle : artifact dict; if None, loads from default path

    Returns
    -------
    (probability, decision, risk_band)
      probability : float in [0, 1] — estimated default probability
      decision    : "Approve" or "Decline" (based on stored threshold)
      risk_band   : "Low" | "Medium" | "High" | "Very High"
    """
    if bundle is None:
        bundle = load_bundle()
    df = pd.DataFrame([row])
    prob = float(score_batch(df, bundle)[0])
    decision = "Approve" if prob < bundle["threshold"] else "Decline"
    return prob, decision, _risk_band(prob)


def simulate_policy(
    proba: np.ndarray,
    y_true: np.ndarray,
    loan_amnt: np.ndarray,
    margin: float = 0.12,
    lgd: float = 0.60,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute approval-policy metrics across a range of thresholds.

    Parameters
    ----------
    proba      : predicted default probabilities
    y_true     : true binary labels (1 = default)
    loan_amnt  : loan amounts for each observation
    margin     : interest margin earned on non-defaults (fraction)
    lgd        : loss given default (fraction of loan amount)
    thresholds : array of thresholds to test; defaults to 0.05–0.80 step 0.05

    Returns
    -------
    DataFrame with columns: threshold, approval_rate, approved_bad_rate,
    profit_per_loan, total_profit
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.81, 0.05)

    profit_vec = np.where(y_true == 0, margin * loan_amnt, -lgd * loan_amnt)
    rows = []
    for t in thresholds:
        approved = proba < t
        n = approved.sum()
        if n == 0:
            rows.append(dict(threshold=t, approval_rate=0.0,
                             approved_bad_rate=np.nan, profit_per_loan=np.nan,
                             total_profit=0.0))
            continue
        rows.append(dict(
            threshold=round(float(t), 2),
            approval_rate=round(float(approved.mean()), 4),
            approved_bad_rate=round(float(y_true[approved].mean()), 4),
            profit_per_loan=round(float(profit_vec[approved].mean()), 2),
            total_profit=round(float(profit_vec[approved].sum()), 2),
        ))
    return pd.DataFrame(rows)


# ── Batch scoring CLI ─────────────────────────────────────────────────────────
def run_batch_cli(argv: list[str] | None = None) -> None:
    """
    Score a CSV of loan applications and write decisions to an output file.

    Usage
    -----
        python -m src.predict --input applicants.csv --output decisions.csv
        python -m src.predict --input applicants.csv --threshold 0.25 --report
    """
    import argparse
    from datetime import datetime

    parser = argparse.ArgumentParser(
        prog="src.predict",
        description="Score a batch of loan applications using the trained credit risk model.",
    )
    parser.add_argument("--input",     "-i", required=True, help="Path to input CSV of raw applicant data.")
    parser.add_argument("--output",    "-o", default=None,  help="Path for scored output CSV. Defaults to <input>_scored.csv.")
    parser.add_argument("--threshold", "-t", type=float, default=None, help="Override the model's stored approval threshold.")
    parser.add_argument("--nrows",     "-n", type=int, default=None, help="Only score the first N rows (useful for testing).")
    parser.add_argument("--report",    "-r", action="store_true", help="Auto-generate an HTML portfolio report after scoring.")
    parser.add_argument("--bundle",    "-b", default=None, help="Path to a non-default model bundle (.joblib).")
    args = parser.parse_args(argv)

    input_path  = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(
        input_path.stem + "_scored.csv"
    )

    if not input_path.exists():
        print(f"[ERROR] Input file not found: {input_path}")
        sys.exit(1)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading model bundle...")
    bundle = load_bundle(args.bundle)
    threshold = args.threshold if args.threshold is not None else bundle["threshold"]
    print(f"  model        : {bundle['best_model_name']}")
    print(f"  threshold    : {threshold:.3f}")
    print(f"  features     : {len(bundle['feature_columns'])}")

    # ── Load & score data ─────────────────────────────────────────────────────
    print(f"\nLoading '{input_path.name}'...")
    df = pd.read_csv(input_path, nrows=args.nrows, low_memory=False)
    print(f"  rows loaded  : {len(df):,}")

    print("Scoring applicants...")
    proba = score_batch(df, bundle)

    # ── Append decision columns ───────────────────────────────────────────────
    df["pd_score"]  = proba.round(4)
    df["decision"]  = np.where(proba < threshold, "Approve", "Decline")
    df["risk_band"] = [_risk_band(p) for p in proba]

    # ── Summary stats ─────────────────────────────────────────────────────────
    n_approve  = (df["decision"] == "Approve").sum()
    n_decline  = (df["decision"] == "Decline").sum()
    mean_pd    = proba.mean()
    band_counts = df["risk_band"].value_counts().to_dict()

    print(f"\n── Batch Scoring Summary ──────────────────────────────")
    print(f"  total applicants : {len(df):,}")
    print(f"  approved         : {n_approve:,}  ({n_approve/len(df):.1%})")
    print(f"  declined         : {n_decline:,}  ({n_decline/len(df):.1%})")
    print(f"  mean PD score    : {mean_pd:.4f}")
    print(f"  risk bands       : {band_counts}")
    print(f"────────────────────────────────────────────────────────")

    # ── Write output CSV ──────────────────────────────────────────────────────
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nScored file saved → {output_path}")

    # ── Optional HTML report ──────────────────────────────────────────────────
    if args.report:
        import importlib, sys as _sys
        _sys.path.insert(0, str(Path(__file__).parent.parent))
        generate_report = importlib.import_module("src.report").generate_report

        report_path = output_path.with_suffix(".html")
        generate_report(df, bundle, threshold=threshold, output_path=report_path)
        print(f"Report saved      → {report_path}")

    print(f"\nDone. ({datetime.now().strftime('%H:%M:%S')})")


if __name__ == "__main__":
    run_batch_cli()

