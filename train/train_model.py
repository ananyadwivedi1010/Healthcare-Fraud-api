"""
train/train_model.py

Reproduces the notebook pipeline end-to-end and saves everything the API
needs into app/models/:
    model.pkl                - best model (by validation F1)
    scaler.pkl               - fitted StandardScaler
    threshold.json           - optimal decision threshold
    feature_thresholds.json  - frozen quantile thresholds for the risk flags
    feature_medians.json     - frozen medians for missing-value fill
    feature_names.json       - ordered list of the 33 model features

Run from the project root:
    python train/train_model.py

Expects these 8 files in data/:
    train_labels.csv, train_beneficiary.csv, train_inpatient.csv, train_outpatient.csv
    test_labels.csv,  test_beneficiary.csv,  test_inpatient.csv,  test_outpatient.csv
"""

import json
import os
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Import the shared feature engineering module from app/
ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR / "app"))
from feature_engineering import (  # noqa: E402
    aggregate_claims, engineer_features, select_and_clean_features, FEATURE_NAMES,
)

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "app" / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(name):
    return pd.read_csv(DATA_DIR / name)


def main():
    print("Loading data...")
    train_labels = load_csv("train_labels.csv")
    train_beneficiary = load_csv("train_beneficiary.csv")
    train_inpatient = load_csv("train_inpatient.csv")
    train_outpatient = load_csv("train_outpatient.csv")

    print("Aggregating claims to provider level...")
    provider_df = aggregate_claims(train_inpatient, train_outpatient, train_beneficiary)
    provider_df = provider_df.merge(train_labels, on="Provider", how="left")
    provider_df["PotentialFraud"] = provider_df["PotentialFraud"].map({"Yes": 1, "No": 0})
    provider_df.dropna(subset=["PotentialFraud"], inplace=True)

    print("Engineering features (freezing quantile thresholds)...")
    provider_df, quantile_thresholds = engineer_features(provider_df, quantile_thresholds=None)

    X, feature_medians = select_and_clean_features(provider_df, FEATURE_NAMES, fill_medians=None)
    y = provider_df["PotentialFraud"]

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Scaling...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    print("Balancing with SMOTE...")
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train_scaled, y_train)

    print("Training models...")
    base_models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced", n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, eval_metric="logloss"),
    }
    stacking_model = StackingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
            ("xgb", XGBClassifier(n_estimators=100, random_state=42, eval_metric="logloss")),
        ],
        final_estimator=LogisticRegression(),
        cv=5,
    )

    trained_models = {}
    for name, m in base_models.items():
        print(f"  training {name}...")
        m.fit(X_train_bal, y_train_bal)
        trained_models[name] = m

    print("  training Stacking Classifier...")
    stacking_model.fit(X_train_bal, y_train_bal)
    trained_models["Stacking Classifier"] = stacking_model

    print("Evaluating on validation set...")
    results = []
    for name, m in trained_models.items():
        y_pred = m.predict(X_val_scaled)
        y_proba = m.predict_proba(X_val_scaled)[:, 1]
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, y_pred),
            "Precision": precision_score(y_val, y_pred),
            "Recall": recall_score(y_val, y_pred),
            "F1": f1_score(y_val, y_pred),
            "ROC AUC": roc_auc_score(y_val, y_proba),
        })
    results_df = pd.DataFrame(results).sort_values("F1", ascending=False).reset_index(drop=True)
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    print(f"Best model: {best_model_name}")

    print("Optimizing decision threshold...")
    y_proba = best_model.predict_proba(X_val_scaled)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_threshold = float(thresholds[f1_scores.argmax()])
    print(f"Optimal threshold: {best_threshold:.4f}")

    print("Saving artifacts to app/models/ ...")
    with open(MODELS_DIR / "model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open(MODELS_DIR / "scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(MODELS_DIR / "threshold.json", "w") as f:
        json.dump({"decision_threshold": best_threshold, "best_model": best_model_name}, f, indent=2)
    with open(MODELS_DIR / "feature_thresholds.json", "w") as f:
        json.dump(quantile_thresholds, f, indent=2)
    with open(MODELS_DIR / "feature_medians.json", "w") as f:
        json.dump(feature_medians, f, indent=2)
    with open(MODELS_DIR / "feature_names.json", "w") as f:
        json.dump(FEATURE_NAMES, f, indent=2)

    print("Done. app/ is ready to build and deploy.")


if __name__ == "__main__":
    main()