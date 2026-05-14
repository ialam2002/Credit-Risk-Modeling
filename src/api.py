"""
Credit Risk Scoring REST API
=============================
Serves the trained model as a lightweight HTTP endpoint so any external
system (CRM, origination platform, spreadsheet macro) can request a
real-time decision without touching Python directly.

Start the server
----------------
    # from project root
    uvicorn src.api:app --reload --port 8000

Endpoints
---------
    GET  /health            → model metadata + status
    POST /score             → score a single application (JSON in, JSON out)
    POST /score-batch       → score a CSV upload, download scored CSV
    GET  /threshold         → return current approval threshold
    PUT  /threshold/{value} → override threshold for this session

Example single-score request
-----------------------------
    curl -X POST http://localhost:8000/score \\
      -H "Content-Type: application/json" \\
      -d '{
        "loan_amnt": 12000, "term": "36 months", "int_rate": "13.5%",
        "grade": "C", "sub_grade": "C3", "purpose": "debt_consolidation",
        "annual_inc": 65000, "dti": 18.0, "emp_length": "5 years",
        "home_ownership": "RENT", "fico_range_low": 675, "fico_range_high": 679
      }'
"""

from __future__ import annotations

import io
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ── FastAPI imports ────────────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException, UploadFile, File, Query
    from fastapi.responses import StreamingResponse, JSONResponse
    from pydantic import BaseModel, Field
except ImportError:
    raise ImportError(
        "fastapi and uvicorn are required.  Run:  pip install fastapi uvicorn"
    )

# ── Internal imports ───────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_bundle, score_batch, score_single, _risk_band  # noqa: E402

# ── App + startup ──────────────────────────────────────────────────────────────
from contextlib import asynccontextmanager  # noqa: E402

# Load once at startup — all requests share the same bundle in memory
_bundle: dict = {}
_session_threshold: float | None = None  # may be overridden via PUT /threshold


@asynccontextmanager
async def _lifespan(application: "FastAPI"):  # noqa: F821
    global _bundle
    _bundle = load_bundle()
    print(
        f"[api] Model loaded: {_bundle['best_model_name']} | "
        f"threshold={_bundle['threshold']:.3f} | "
        f"features={len(_bundle['feature_columns'])}"
    )
    yield  # server is live here
    # nothing to clean up


app = FastAPI(
    title="Credit Risk Scoring API",
    description=(
        "Automated loan decisioning powered by an XGBoost model trained on "
        "1.3M Lending Club applications (2007–2018).  "
        "Returns default probability, approval decision, and risk band."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=_lifespan,
)


def _active_threshold() -> float:
    return _session_threshold if _session_threshold is not None else _bundle["threshold"]


# ── Pydantic schemas ───────────────────────────────────────────────────────────
class LoanApplication(BaseModel):
    """Raw Lending Club fields for one applicant.  Only the most important
    fields are required; everything else defaults to None (imputed by the
    preprocessing pipeline)."""

    # Required
    loan_amnt:       float = Field(..., gt=0,  description="Requested loan amount ($)")
    annual_inc:      float = Field(..., gt=0,  description="Annual income ($)")
    dti:             float = Field(..., ge=0,  description="Debt-to-income ratio")

    # Strongly recommended
    term:            str   | None = Field(None, description="'36 months' or '60 months'")
    int_rate:        Any         = Field(None, description="Interest rate, e.g. 13.5 or '13.5%'")
    grade:           str   | None = Field(None, description="A–G")
    sub_grade:       str   | None = Field(None, description="A1–G5")
    purpose:         str   | None = Field(None)
    home_ownership:  str   | None = Field(None, description="RENT | MORTGAGE | OWN")
    emp_length:      Any         = Field(None, description="'5 years' or numeric 0–10")
    fico_range_low:  float | None = Field(None, ge=300, le=850)
    fico_range_high: float | None = Field(None, ge=300, le=855)

    # Optional enrichment
    funded_amnt:     float | None = None
    installment:     float | None = None
    delinq_2yrs:     float | None = None
    inq_last_6mths:  float | None = None
    open_acc:        float | None = None
    pub_rec:         float | None = None
    revol_bal:       float | None = None
    revol_util:      Any         = None
    total_acc:       float | None = None
    earliest_cr_line: str | None = None
    last_pymnt_amnt: float | None = None
    tot_cur_bal:     float | None = None
    total_rev_hi_lim: float | None = None

    class Config:
        extra = "allow"   # pass through any extra fields for future-proofing


class ScoreResponse(BaseModel):
    pd_score:    float = Field(..., description="Estimated default probability [0, 1]")
    decision:    str   = Field(..., description="'Approve' or 'Decline'")
    risk_band:   str   = Field(..., description="Low | Medium | High | Very High")
    threshold:   float = Field(..., description="Approval threshold used")
    scored_at:   str   = Field(..., description="UTC timestamp")


class HealthResponse(BaseModel):
    status:        str
    model:         str
    threshold:     float
    feature_count: int
    scored_at:     str


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Utility"])
def health_check():
    """Confirm the API is up and show model metadata."""
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return HealthResponse(
        status="ok",
        model=_bundle["best_model_name"],
        threshold=_active_threshold(),
        feature_count=len(_bundle["feature_columns"]),
        scored_at=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/score", response_model=ScoreResponse, tags=["Scoring"])
def score_application(application: LoanApplication):
    """
    Score a single loan application.

    Send the applicant's details as JSON; receive back the default probability,
    an Approve/Decline decision, and a risk band classification.
    """
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    row = application.model_dump(exclude_none=False)

    try:
        prob, decision, band = score_single(row, _bundle)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Scoring failed: {exc}")

    # Re-apply session threshold if overridden
    t = _active_threshold()
    if t != _bundle["threshold"]:
        decision = "Approve" if prob < t else "Decline"

    return ScoreResponse(
        pd_score=round(prob, 4),
        decision=decision,
        risk_band=band,
        threshold=t,
        scored_at=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/score-batch", tags=["Scoring"])
async def score_batch_upload(
    file: UploadFile = File(..., description="CSV of raw applicant data"),
    threshold: float | None = Query(
        default=None,
        description="Override approval threshold for this request only.",
    ),
    include_report: bool = Query(
        default=False,
        description="If true, return an HTML report instead of CSV.",
    ),
):
    """
    Score a batch of loan applications from an uploaded CSV.

    Returns a CSV with three extra columns appended:
    ``pd_score``, ``decision``, ``risk_band``.

    Set ``include_report=true`` to get a self-contained HTML portfolio report
    instead.
    """
    if not _bundle:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    # ── Read uploaded file ───────────────────────────────────────────────────
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents), low_memory=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")

    # ── Score ─────────────────────────────────────────────────────────────────
    try:
        proba = score_batch(df, _bundle)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Scoring failed: {exc}")

    t = threshold if threshold is not None else _active_threshold()

    df["pd_score"]  = proba.round(4)
    df["decision"]  = np.where(proba < t, "Approve", "Decline")
    df["risk_band"] = [_risk_band(p) for p in proba]

    # ── HTML report path ──────────────────────────────────────────────────────
    if include_report:
        try:
            from src.report import generate_report
            import tempfile, os

            with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
                tmp_path = Path(tmp.name)

            generate_report(df, _bundle, threshold=t, output_path=tmp_path)
            html_bytes = tmp_path.read_bytes()
            os.unlink(tmp_path)

            stem = Path(file.filename).stem if file.filename else "batch"
            return StreamingResponse(
                io.BytesIO(html_bytes),
                media_type="text/html",
                headers={"Content-Disposition": f'attachment; filename="{stem}_report.html"'},
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}")

    # ── Return scored CSV ─────────────────────────────────────────────────────
    output_buf = io.StringIO()
    df.to_csv(output_buf, index=False)
    output_buf.seek(0)

    stem = Path(file.filename).stem if file.filename else "batch"
    return StreamingResponse(
        io.StringIO(output_buf.getvalue()),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{stem}_scored.csv"'},
    )


@app.get("/threshold", tags=["Utility"])
def get_threshold():
    """Return the currently active approval threshold."""
    return {
        "threshold":         _active_threshold(),
        "bundle_default":    _bundle.get("threshold"),
        "session_override":  _session_threshold,
    }


@app.put("/threshold/{value}", tags=["Utility"])
def set_threshold(value: float):
    """
    Override the approval threshold for this server session.

    The change affects all subsequent ``/score`` and ``/score-batch`` calls
    until the server is restarted or this endpoint is called again.
    Useful for A/B testing different cutoffs without redeploying.
    """
    global _session_threshold
    if not 0 < value < 1:
        raise HTTPException(status_code=400, detail="Threshold must be between 0 and 1.")
    old = _active_threshold()
    _session_threshold = value
    return {
        "previous_threshold": old,
        "new_threshold":      value,
        "updated_at":         datetime.now(timezone.utc).isoformat(),
    }


# ── Local dev runner ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)

