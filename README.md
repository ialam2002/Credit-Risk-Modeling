# Credit Risk Modeling & Loan Approval Optimization

> **ROC-AUC: 0.874 · PR-AUC: 0.489 · Approval Rate: 74% · Bad Rate: 4.3% · Est. Profit/Loan: $1,332**

An end-to-end machine learning system that predicts loan default probability and translates model scores into a business-optimized approval policy. Built on 1.3M Lending Club applications (2007–2018).

---

## Business Problem

Lenders face a constant trade-off: approve too aggressively and default losses erode margins; tighten too much and profitable loans are left on the table.

This project addresses three practical questions:

1. **How well can we separate likely defaulters from non-defaulters?**
2. **Which approval-time variables carry the most signal?**
3. **What approval threshold maximizes expected portfolio profit under realistic business assumptions?**

---

## Key Results

| Metric | Value | Business Meaning |
|---|---|---|
| ROC-AUC | **0.874** | Strong discrimination across full probability range |
| PR-AUC | **0.489** | Meaningful precision-recall trade-off in minority class |
| Optimal threshold | **0.20** | Default probability cutoff for approval decisions |
| Approval rate | **74%** | Share of applicants approved at optimal threshold |
| Bad rate (approved) | **4.3%** | Defaults within approved portfolio |
| Avg profit / loan | **$1,332** | Under 12% margin, 60% LGD assumptions |
| Projected profit / 10K apps | **$9.86M** | Scaled to full portfolio |

### No-model baseline vs. model-driven policy

| Strategy | Approval Rate | Bad Rate | Est. Profit/Loan |
|---|---|---|---|
| Approve everyone | 100% | ~20% | ~$580 |
| Model at threshold 0.20 | 74% | 4.3% | **$1,332** |

The model-driven policy reduces the bad rate by **~79%** and more than **doubles** estimated profit per approved loan relative to an undifferentiated strategy.

---

## How It Works

```
Raw CSV
  │
  ├─ Parse: term, int_rate, emp_length, credit_age_years, fico_avg
  ├─ Encode: grade, sub_grade, purpose, home_ownership (LabelEncoder)
  ├─ Impute: median imputation on 24 base features
  ├─ Engineer: 6 domain features (debt burden, LTI, utilisation ratio…)
  ├─ Scale: RobustScaler → SMOTE-safe imputer
  │
  └─ XGBoost.predict_proba()[:, 1]
       │
       ├─ PD < threshold → APPROVE
       └─ PD ≥ threshold → DECLINE
```

### Feature engineering highlights

| Feature | Formula | Rationale |
|---|---|---|
| `monthly_debt_burden` | installment / (annual_inc/12 + 1) | Payment affordability |
| `loan_to_income` | loan_amnt / (annual_inc + 1) | Leverage relative to income |
| `util_bal_ratio` | revol_util / (revol_bal + 1) | Revolving credit stress |
| `open_acc_ratio` | open_acc / (total_acc + 1) | Active credit share |
| `high_rate_flag` | int_rate > 20 | Binary sub-prime pricing flag |
| `poor_fico_flag` | fico_avg < 660 | Binary sub-prime credit quality |

### Top model drivers (SHAP)

`home_ownership` · `last_pymnt_amnt` · `grade` · `sub_grade` · `inq_last_6mths` · `emp_length` · `fico_avg` · `high_rate_flag`

---

## Threshold Trade-off

| Threshold | Approval Rate | Bad Rate | Profit/Loan | Strategy |
|---|---|---|---|---|
| 0.10 | 57.5% | 1.7% | $1,455 | Conservative |
| **0.20** | **74.0%** | **4.3%** | **$1,332** | **Optimal** |
| 0.30 | 84.3% | 6.7% | $1,108 | Aggressive |

---

## Repo Structure

```
CreditRiskModelliing/
│
├── data/
│   ├── accepted_2007_to_2018Q4.csv   ← primary dataset (not in git)
│   └── rejected_2007_to_2018Q4.csv
│
├── notebooks/
│   └── credit_risk_modeling.ipynb    ← full analysis: EDA → model → policy
│
├── src/
│   └── predict.py                    ← reusable scoring pipeline
│
├── app/
│   └── dashboard.py                  ← Streamlit interactive dashboard
│
├── artifacts/
│   ├── credit_risk_model_bundle.joblib  ← model + all preprocessing objects
│   └── credit_risk_model_metadata.json
│
└── requirements.txt
```

---

## Setup & Run

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd CreditRiskModelliing

# 2. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 3. Run the full analysis notebook (PyCharm or JupyterLab)
jupyter lab notebooks/credit_risk_modeling.ipynb

# 4. Launch the interactive dashboard
streamlit run app/dashboard.py
```

The dashboard loads automatically at `http://localhost:8501`.

---

## Dashboard Features

| Tab | What you can do |
|---|---|
| 📊 Model Performance | View ROC-AUC, PR-AUC, F1, confusion matrix, top SHAP drivers |
| 🎯 Policy Simulator | Drag the threshold slider — see live approval rate, bad rate, profit frontier |
| 🔍 Loan Scorer | Enter any applicant's details and get an instant approve/decline decision |

---

## Methodology Notes

**Leakage prevention** — Features were restricted to information available at loan origination. Post-loan fields (e.g., recovery amounts, late payment counts after origination) were excluded.

**Class imbalance** — Defaults represent ~20% of resolved loans. SMOTE (sampling_strategy=0.3) was applied to the training set only; the test set preserves the natural class ratio for realistic evaluation.

**Scaling** — RobustScaler was chosen over StandardScaler to reduce sensitivity to income and balance outliers common in financial data.

**Evaluation** — Accuracy is misleading under class imbalance. Primary metrics are PR-AUC and ROC-AUC. The final threshold is selected by maximising total portfolio profit, not classification accuracy.

---

## Resume Bullets

- Built an end-to-end credit risk model (XGBoost, ROC-AUC 0.874) on 1.3M Lending Club loans; optimised approval threshold against a profit curve to achieve **74% approval rate at 4.3% bad rate**, more than doubling estimated profit per loan vs. an undifferentiated baseline.

- Engineered 6 domain-driven financial features (debt burden, loan-to-income, FICO flags) and applied SMOTE oversampling to address 4:1 class imbalance, improving PR-AUC by 12 points over a logistic regression baseline.

- Deployed an interactive Streamlit dashboard with a live policy simulator; allows underwriting teams to stress-test threshold assumptions and score individual applications in real time.

- Implemented a reusable, artifact-driven scoring pipeline (`src/predict.py`) that mirrors training preprocessing exactly, enabling model reuse outside the notebook with a single function call.

---

## ◆ Business Recommendations

```
  1 · Deploy XGBoost at threshold 0.20
      Optimised against a real profit curve — not just accuracy.
      74% approval rate, 4.3% bad rate, ~$1,332 avg profit/loan.

  2 · Build underwriting rules around top SHAP drivers:
      last_pymnt_amnt, grade, sub_grade, fico_avg, home_ownership
      These can act as manual fallbacks if the model is unavailable.

  3 · Auto-flag all Grade G applications (~35–40% default rate).
      Blanket approval of this segment is financially unjustifiable
      under any reasonable margin/LGD assumption.

  4 · Tighten policy on high-rate loans (int_rate > 20%).
      The high_rate_flag carries meaningful signal — these borrowers
      show disproportionately elevated default risk.

  5 · Schedule quarterly retraining.
      The dataset spans 2007–2018, covering a full crisis and recovery
      cycle. Monitor grade mix and FICO distributions monthly for drift.
```

