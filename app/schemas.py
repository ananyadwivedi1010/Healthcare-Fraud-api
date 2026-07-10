"""
schemas.py — input/output JSON shape for the /predict endpoint.

The API accepts RAW claim + beneficiary records for a single provider
(the same shape as one provider's slice of the original CSVs), and does
the aggregation + feature engineering itself. This mirrors how a real
caller (e.g. a claims system) would actually have the data — nobody
upstream is going to hand you the 33 pre-engineered model features.
"""

from datetime import date
from typing import List, Optional
from pydantic import BaseModel, Field


class Claim(BaseModel):
    ClaimID: str
    BeneID: str
    InscClaimAmtReimbursed: float
    DeductibleAmtPaid: float = 0.0
    AttendingPhysician: Optional[str] = None
    OperatingPhysician: Optional[str] = None
    ClaimStartDt: date


class Beneficiary(BaseModel):
    BeneID: str
    DOB: date
    DOD: Optional[date] = None
    ChronicCond_Alzheimer: int = 0
    ChronicCond_Diabetes: int = 0
    ChronicCond_Heartfailure: int = 0
    ChronicCond_KidneyDisease: int = 0
    ChronicCond_Cancer: int = 0
    ChronicCond_Depression: int = 0


class PredictRequest(BaseModel):
    provider_id: str = Field(..., description="Provider identifier")
    inpatient_claims: List[Claim] = Field(default_factory=list)
    outpatient_claims: List[Claim] = Field(default_factory=list)
    beneficiaries: List[Beneficiary] = Field(
        ..., description="Beneficiary records for every BeneID referenced in the claims above"
    )


class PredictResponse(BaseModel):
    provider_id: str
    fraud_probability: float
    prediction: str  # "Fraud" | "Legitimate"
    threshold_used: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool