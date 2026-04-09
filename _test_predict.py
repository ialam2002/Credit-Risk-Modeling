import sys
sys.path.insert(0, r"C:\Users\Iftekhar Alam\PycharmProjects\CreditRiskModelliing")
from src.predict import load_bundle, score_single, simulate_policy
import numpy as np

bundle = load_bundle()
print("bundle keys:", list(bundle.keys()))
print("threshold:", bundle["threshold"])
print("features:", len(bundle["feature_columns"]))
print("model:", bundle["best_model_name"])

# Test score_single with a sample row
sample_row = {
    "loan_amnt": 12000, "funded_amnt": 12000,
    "term": "36 months", "int_rate": "13.5%", "installment": 400.0,
    "grade": "C", "sub_grade": "C3", "purpose": "debt_consolidation",
    "annual_inc": 65000, "dti": 18.0, "emp_length": "5 years",
    "home_ownership": "RENT", "fico_range_low": 675, "fico_range_high": 679,
    "earliest_cr_line": "Jan-2010", "delinq_2yrs": 0, "inq_last_6mths": 1,
    "open_acc": 10, "pub_rec": 0, "revol_bal": 12000, "revol_util": "45.0%",
    "total_acc": 22, "last_pymnt_amnt": 400, "tot_cur_bal": 50000,
    "total_rev_hi_lim": 30000,
}
prob, decision, band = score_single(sample_row, bundle)
print(f"score_single -> prob={prob:.4f}, decision={decision}, band={band}")

# Test simulate_policy
proba  = np.array([0.05, 0.12, 0.25, 0.35, 0.08, 0.18])
y_true = np.array([0, 0, 1, 1, 0, 0])
amts   = np.array([10000]*6, dtype=float)
pdf = simulate_policy(proba, y_true, amts)
print("simulate_policy shape:", pdf.shape)
print("ALL TESTS PASSED")

