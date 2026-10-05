"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/model_engine.py
Description: Model training (LR, RF, XGBoost), Stratified 5-Fold CV, Recall-prioritized metrics, and SHAP serialization.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    recall_score, precision_score, f1_score, roc_auc_score,
    brier_score_loss, confusion_matrix, roc_curve, precision_recall_curve
)
import shap

from data_pipeline import run_pipeline, NUMERIC_FEATURES, ENGINEERED_FEATURES

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts", "models")
EXPLAINERS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts", "explainers")
METRICS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts", "metrics")


def get_model_zoo():
    """Initializes the candidate model suite."""
    models = {
        "Logistic_Regression": LogisticRegression(
            C=0.8, penalty='l2', solver='lbfgs', max_iter=1000, random_state=42
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=150, max_depth=5, min_samples_split=4,
            class_weight='balanced', random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.06,
            subsample=0.85, colsample_bytree=0.85,
            scale_pos_weight=1.1, eval_metric='logloss', random_state=42
        )
    }
    return models


def evaluate_with_cv(models, X, y, n_splits=5):
    """
    Performs 5-Fold Stratified Cross-Validation on each model.
    Prioritizes Recall while reporting Precision, F1, ROC-AUC, and Brier Calibration Score.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_summary = {}

    for name, model in models.items():
        recalls, precisions, f1s, aucs, briers = [], [], [], [], []
        
        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)
            y_prob = model.predict_proba(X_val)[:, 1]
            
            recalls.append(recall_score(y_val, y_pred))
            precisions.append(precision_score(y_val, y_pred))
            f1s.append(f1_score(y_val, y_pred))
            aucs.append(roc_auc_score(y_val, y_prob))
            briers.append(brier_score_loss(y_val, y_prob))
            
        cv_summary[name] = {
            "mean_recall": float(np.mean(recalls)),
            "std_recall": float(np.std(recalls)),
            "mean_precision": float(np.mean(precisions)),
            "std_precision": float(np.std(precisions)),
            "mean_f1": float(np.mean(f1s)),
            "std_f1": float(np.std(f1s)),
            "mean_roc_auc": float(np.mean(aucs)),
            "std_roc_auc": float(np.std(aucs)),
            "mean_brier_score": float(np.mean(briers))
        }
        
    return cv_summary


def train_and_serialize_models():
    """Trains final models on training partition, evaluates on holdout, and serializes."""
    X_train, X_test, y_train, y_test, scaler = run_pipeline(save_artifacts=True)
    
    # Scale continuous columns for train and test
    cols_to_scale = NUMERIC_FEATURES + ENGINEERED_FEATURES
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[cols_to_scale] = scaler.transform(X_train[cols_to_scale])
    X_test_scaled[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    models = get_model_zoo()
    
    # 1. 5-Fold Stratified CV
    print("Executing 5-Fold Stratified Cross-Validation...")
    cv_results = evaluate_with_cv(models, X_train_scaled, y_train, n_splits=5)
    
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(EXPLAINERS_DIR, exist_ok=True)
    
    test_evaluations = {}
    fitted_models = {}
    
    # 2. Fit on full training set and evaluate on test set
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        fitted_models[name] = model
        
        # Test predictions
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # ROC and PR curves
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_prob)
        
        test_evaluations[name] = {
            "cv_metrics": cv_results[name],
            "test_recall": float(recall_score(y_test, y_pred)),
            "test_precision": float(precision_score(y_test, y_pred)),
            "test_f1": float(f1_score(y_test, y_pred)),
            "test_roc_auc": float(roc_auc_score(y_test, y_prob)),
            "test_brier": float(brier_score_loss(y_test, y_prob)),
            "confusion_matrix": cm,
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr_curve": {"precision": precision_curve.tolist(), "recall": recall_curve.tolist()}
        }
        
        # Serialize model
        model_path = os.path.join(MODELS_DIR, f"{name.lower()}.joblib")
        joblib.dump(model, model_path)
        print(f"Serialized {name} to {model_path} (Test AUC: {test_evaluations[name]['test_roc_auc']:.3f}, Recall: {test_evaluations[name]['test_recall']:.3f})")

    # 3. Determine Champion Model (Primary: ROC-AUC & Recall)
    champion_name = max(test_evaluations, key=lambda k: test_evaluations[k]["test_roc_auc"])
    champion_model = fitted_models[champion_name]
    joblib.dump(champion_model, os.path.join(MODELS_DIR, "champion_model.joblib"))
    print(f"\nChampion Model Selected: {champion_name}")

    # 4. Fit and Serialize SHAP Explainer for Champion
    print("Fitting SHAP TreeExplainer...")
    if champion_name in ["Random_Forest", "XGBoost"]:
        explainer = shap.TreeExplainer(champion_model)
    else:
        explainer = shap.LinearExplainer(champion_model, X_train_scaled)
        
    joblib.dump(explainer, os.path.join(EXPLAINERS_DIR, "shap_explainer.joblib"))
    
    # Save combined benchmark metrics
    final_payload = {
        "champion_model": champion_name,
        "models": test_evaluations,
        "feature_names": list(X_train.columns)
    }
    with open(os.path.join(METRICS_DIR, "benchmark_results.json"), "w") as f:
        json.dump(final_payload, f, indent=2)
        
    print(f"Benchmark metrics saved to {os.path.join(METRICS_DIR, 'benchmark_results.json')}")
    return fitted_models, test_evaluations


if __name__ == '__main__':
    train_and_serialize_models()
