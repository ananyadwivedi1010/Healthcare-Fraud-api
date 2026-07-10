"""
feature_engineering.py

Turns raw claim + beneficiary records into the 33 provider-level features
the model was trained on. Same logic is used by:
  - train/train_model.py   (training, computes + saves quantile thresholds)
  - app/main.py             (inference, loads + applies saved thresholds)

Keeping this logic in one shared module guarantees training and serving
can never drift apart.
"""

import pandas as pd
import numpy as np

# Order matters — must exactly match the column order the model was trained on.
BASE_FEATURE_COLUMNS = [
    "total_claims", "inpatient_claims", "outpatient_claims",
    "total_reimbursed", "avg_claim_amt", "max_claim_amt", "std_claim_amt",
    "total_deductible", "avg_deductible",
    "unique_patients", "avg_patient_age", "deceased_patients",
    "unique_physicians", "unique_op_physicians",
    "alzheimer_count", "diabetes_count", "heartfailure_count",
    "kidney_count", "cancer_count", "depression_count",
]

ENGINEERED_FEATURE_COLUMNS = [
    "claims_per_patient", "reimbursed_per_claim", "reimbursed_per_patient",
    "deductible_ratio", "inpat_outpat_ratio", "physician_per_patient",
    "deceased_billed_flag", "high_claim_flag", "high_claims_per_patient",
    "many_physicians_flag", "chronic_condition_score", "claim_variability",
    "deceased_patient_ratio",
]

FEATURE_NAMES = BASE_FEATURE_COLUMNS + ENGINEERED_FEATURE_COLUMNS  # 33 total

# Names of the engineered features that in the original notebook were built
# from a quantile of the CURRENT batch (provider_df['x'].quantile(0.90)).
# That only makes sense on a full training/test set — for a single provider
# at inference time a quantile of one row is meaningless. So these thresholds
# are computed ONCE at training time and reused at inference time.
QUANTILE_DEPENDENT_FLAGS = {
    "high_claim_flag": ("avg_claim_amt", 0.90),
    "high_claims_per_patient": ("claims_per_patient", 0.90),
    "many_physicians_flag": ("unique_physicians", 0.90),
}


def aggregate_claims(inpatient_df: pd.DataFrame,
                      outpatient_df: pd.DataFrame,
                      beneficiary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Reproduces notebook STEP 2 / STEP 11: stack inpatient + outpatient claims,
    merge in beneficiary info, aggregate to one row per provider.

    inpatient_df / outpatient_df must contain (at least):
        ClaimID, BeneID, Provider, InscClaimAmtReimbursed, DeductibleAmtPaid,
        AttendingPhysician, OperatingPhysician, ClaimStartDt
    beneficiary_df must contain:
        BeneID, DOB, DOD,
        ChronicCond_Alzheimer, ChronicCond_Diabetes, ChronicCond_Heartfailure,
        ChronicCond_KidneyDisease, ChronicCond_Cancer, ChronicCond_Depression
    """
    inpatient_df = inpatient_df.copy()
    outpatient_df = outpatient_df.copy()

    inpatient_df["ClaimType"] = "Inpatient"
    outpatient_df["ClaimType"] = "Outpatient"

    all_claims = pd.concat([inpatient_df, outpatient_df], ignore_index=True)
    all_claims = all_claims.merge(beneficiary_df, on="BeneID", how="left")

    all_claims["DOB"] = pd.to_datetime(all_claims["DOB"])
    all_claims["ClaimStartDt"] = pd.to_datetime(all_claims["ClaimStartDt"])
    all_claims["patient_age"] = (
        (all_claims["ClaimStartDt"] - all_claims["DOB"]).dt.days / 365.25
    )

    provider_df = all_claims.groupby("Provider").agg(
        total_claims=("ClaimID", "count"),
        inpatient_claims=("ClaimType", lambda x: (x == "Inpatient").sum()),
        outpatient_claims=("ClaimType", lambda x: (x == "Outpatient").sum()),

        total_reimbursed=("InscClaimAmtReimbursed", "sum"),
        avg_claim_amt=("InscClaimAmtReimbursed", "mean"),
        max_claim_amt=("InscClaimAmtReimbursed", "max"),
        std_claim_amt=("InscClaimAmtReimbursed", "std"),
        total_deductible=("DeductibleAmtPaid", "sum"),
        avg_deductible=("DeductibleAmtPaid", "mean"),

        unique_patients=("BeneID", "nunique"),
        avg_patient_age=("patient_age", "mean"),
        deceased_patients=("DOD", lambda x: x.notna().sum()),

        unique_physicians=("AttendingPhysician", "nunique"),
        unique_op_physicians=("OperatingPhysician", "nunique"),

        alzheimer_count=("ChronicCond_Alzheimer", "sum"),
        diabetes_count=("ChronicCond_Diabetes", "sum"),
        heartfailure_count=("ChronicCond_Heartfailure", "sum"),
        kidney_count=("ChronicCond_KidneyDisease", "sum"),
        cancer_count=("ChronicCond_Cancer", "sum"),
        depression_count=("ChronicCond_Depression", "sum"),
    ).reset_index()

    return provider_df


def engineer_features(provider_df: pd.DataFrame, quantile_thresholds: dict = None):
    """
    Reproduces notebook STEP 3 / STEP 12: adds the 13 engineered features
    on top of the aggregated base columns.

    Mode 1 - TRAINING (quantile_thresholds=None):
        Computes the 0.90 quantile thresholds from this data, uses them,
        and returns (df, thresholds) so the caller can save `thresholds`
        for later use at inference time.

    Mode 2 - INFERENCE (quantile_thresholds=<dict>):
        Uses the fixed thresholds passed in (loaded from
        models/feature_thresholds.json) instead of recomputing them.
        Returns just the df.
    """
    df = provider_df.copy()
    training_mode = quantile_thresholds is None
    thresholds = dict(quantile_thresholds) if quantile_thresholds else {}

    # Ratio features
    df["claims_per_patient"] = df["total_claims"] / (df["unique_patients"] + 1)
    df["reimbursed_per_claim"] = df["total_reimbursed"] / (df["total_claims"] + 1)
    df["reimbursed_per_patient"] = df["total_reimbursed"] / (df["unique_patients"] + 1)
    df["deductible_ratio"] = df["total_deductible"] / (df["total_reimbursed"] + 1)
    df["inpat_outpat_ratio"] = df["inpatient_claims"] / (df["outpatient_claims"] + 1)
    df["physician_per_patient"] = df["unique_physicians"] / (df["unique_patients"] + 1)

    # Risk flags (quantile-based ones use frozen training thresholds at inference)
    df["deceased_billed_flag"] = (df["deceased_patients"] > 0).astype(int)

    for flag_name, (source_col, q) in QUANTILE_DEPENDENT_FLAGS.items():
        if training_mode:
            thresholds[flag_name] = float(df[source_col].quantile(q))
        df[flag_name] = (df[source_col] > thresholds[flag_name]).astype(int)

    # Composite features
    df["chronic_condition_score"] = (
        df["alzheimer_count"] + df["diabetes_count"] + df["heartfailure_count"]
        + df["kidney_count"] + df["cancer_count"] + df["depression_count"]
    )
    df["claim_variability"] = df["std_claim_amt"] / (df["avg_claim_amt"] + 1)
    df["deceased_patient_ratio"] = df["deceased_patients"] / (df["unique_patients"] + 1)

    if training_mode:
        return df, thresholds
    return df


def select_and_clean_features(df: pd.DataFrame, feature_names=FEATURE_NAMES,
                               fill_medians: dict = None):
    """
    Selects the model's feature columns in the correct order and fills
    missing values.

    Mode 1 - TRAINING (fill_medians=None):
        Computes medians from this data, fills with them, and returns
        (X, medians) so the caller can save `medians` for inference.

    Mode 2 - INFERENCE (fill_medians=<dict>):
        Fills missing values using the saved training medians (so a
        single-row request doesn't compute a meaningless median of itself).
        Returns just X.
    """
    X = df[feature_names].copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    training_mode = fill_medians is None
    if training_mode:
        medians = X.median().to_dict()
    else:
        medians = fill_medians

    for col in feature_names:
        X[col] = X[col].fillna(medians.get(col, 0.0))

    if training_mode:
        return X, medians
    return X