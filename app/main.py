"""
main.py — FastAPI server for the Medicare provider fraud model.

Endpoints:
    GET  /health   - liveness + whether the model artifacts loaded OK
    POST /predict  - takes raw claims + beneficiary data for one provider,
                     returns a fraud probability and Fraud/Legitimate label
"""

import json
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from schemas import PredictRequest, PredictResponse, HealthResponse
from feature_engineering import (
    aggregate_claims,
    engineer_features,
    select_and_clean_features,
    FEATURE_NAMES,
)

MODELS_DIR = Path(__file__).parent / "models"

app = FastAPI(
    title="Medicare Provider Fraud Detection API",
    description="Predicts whether a healthcare provider is likely committing Medicare fraud, based on their claims history.",
    version="1.0.0",
)

# ── Load model artifacts once, at startup ──────────────────────────────────
model = None
scaler = None
decision_threshold = 0.5
quantile_thresholds = {}
feature_medians = {}
_load_error = None

try:
    with open(MODELS_DIR / "model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(MODELS_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(MODELS_DIR / "threshold.json") as f:
        threshold_data = json.load(f)
        decision_threshold = threshold_data["decision_threshold"]
    with open(MODELS_DIR / "feature_thresholds.json") as f:
        quantile_thresholds = json.load(f)
    with open(MODELS_DIR / "feature_medians.json") as f:
        feature_medians = json.load(f)
except Exception as e:  # noqa: BLE001 - we want /health to report any load failure
    _load_error = str(e)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if _load_error is None else f"error: {_load_error}",
        model_loaded=model is not None,
    )


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {_load_error}")

    if not request.inpatient_claims and not request.outpatient_claims:
        raise HTTPException(status_code=400, detail="Provide at least one inpatient or outpatient claim.")

    # Build raw dataframes and stamp every claim/beneficiary with the provider id,
    # since aggregate_claims() groups by the 'Provider' column.
    def claims_to_df(claims):
        rows = [c.model_dump() for c in claims]
        for r in rows:
            r["Provider"] = request.provider_id
        return pd.DataFrame(rows)

    inpatient_df = claims_to_df(request.inpatient_claims)
    outpatient_df = claims_to_df(request.outpatient_claims)
    beneficiary_df = pd.DataFrame([b.model_dump() for b in request.beneficiaries])

    # Ensure empty claim lists still have the columns aggregate_claims() expects
    required_cols = ["ClaimID", "BeneID", "InscClaimAmtReimbursed", "DeductibleAmtPaid",
                      "AttendingPhysician", "OperatingPhysician", "ClaimStartDt", "Provider"]
    for df in (inpatient_df, outpatient_df):
        for col in required_cols:
            if col not in df.columns:
                df[col] = pd.Series(dtype="object")

    try:
        provider_df = aggregate_claims(inpatient_df, outpatient_df, beneficiary_df)
        if provider_df.empty:
            raise HTTPException(status_code=400, detail="No provider row could be built from the given claims/beneficiaries.")

        provider_df = engineer_features(provider_df, quantile_thresholds=quantile_thresholds)
        X = select_and_clean_features(provider_df, FEATURE_NAMES, fill_medians=feature_medians)
        X_scaled = scaler.transform(X)

        probability = float(model.predict_proba(X_scaled)[:, 1][0])
        label = "Fraud" if probability >= decision_threshold else "Legitimate"

        return PredictResponse(
            provider_id=request.provider_id,
            fraud_probability=round(probability, 4),
            prediction=label,
            threshold_used=decision_threshold,
        )
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Failed to score provider: {e}")