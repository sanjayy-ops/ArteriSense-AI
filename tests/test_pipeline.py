"""
ArteriSense AI: Automated Test Suite - Data Pipeline & Model Inferences
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np
import joblib

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from data_pipeline import load_and_clean_data
from cost_utility_solver import optimize_clinical_threshold, compute_decision_curve_analysis
from ecg_synthesizer import generate_synthetic_ecg_lead_ii
from fairness_auditor import audit_demographic_fairness


def test_data_pipeline_cleaning():
    raw_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "heart.csv")
    assert os.path.exists(raw_path), "Raw heart.csv must exist"
    
    df = load_and_clean_data(raw_path)
    assert len(df) == 303, f"Expected 303 patients, got {len(df)}"
    assert set(df['target'].unique()).issubset({0, 1}), "Target must be binary 0 or 1"
    assert df['trestbps'].min() > 0, "No biological zeroes allowed in blood pressure"
    assert df['chol'].min() > 0, "No biological zeroes allowed in cholesterol"
    assert 'rpp' in df.columns, "Rate-Pressure Product feature must be engineered"
    assert 'duke_proxy' in df.columns, "Duke Treadmill Score Proxy feature must be engineered"


def test_champion_model_inference():
    model_path = os.path.join(os.path.dirname(__file__), "..", "artifacts", "models", "champion_model.joblib")
    assert os.path.exists(model_path), "Champion model must exist"
    
    model = joblib.load(model_path)
    
    sample_dict = {
        'age': 55, 'sex': 1, 'cp': 2, 'trestbps': 130, 'chol': 240, 'fbs': 0,
        'restecg': 0, 'thalach': 150, 'exang': 0, 'oldpeak': 1.0, 'slope': 1,
        'ca': 0, 'thal': 2, 'rpp': 195.0, 'duke_proxy': 5.0, 'chol_age_ratio': 240.0 / 55.0
    }
    sample_pt = pd.DataFrame([sample_dict])[list(model.feature_names_in_)]
    
    prob = model.predict_proba(sample_pt)[0, 1]
    assert 0.0 <= prob <= 1.0, f"Probability must be bounded [0, 1], got {prob}"


def test_asymmetric_cost_utility_solver():
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.9, 0.7, 0.1, 0.2, 0.4, 0.3, 0.8, 0.05])
    
    opt_tau, min_cost, curve = optimize_clinical_threshold(y_true, y_prob, cost_fn=20, cost_fp=1)
    assert 0.05 <= opt_tau <= 0.60, f"Optimal threshold should be conservative, got {opt_tau}"
    
    dca_df = compute_decision_curve_analysis(y_true, y_prob)
    assert 'model_net_benefit' in dca_df.columns
    assert len(dca_df) == 91


def test_ecg_synthesizer_morphology():
    time_pts, voltage = generate_synthetic_ecg_lead_ii(thalach=150, oldpeak=2.0, slope=2, n_cycles=2)
    assert len(time_pts) == len(voltage)
    assert len(voltage) > 100
    # Downsloping depression should produce negative voltage in ST region
    assert np.min(voltage) < -0.15


def test_fairness_auditor():
    df_fake = pd.DataFrame({
        'sex': [1, 1, 1, 1, 0, 0, 0, 0],
        'age': [45, 55, 68, 52, 48, 62, 70, 50],
        'trestbps': [120, 130, 140, 150, 110, 135, 145, 125],
        'chol': [200, 220, 240, 260, 190, 230, 250, 210]
    })
    y_true = np.array([1, 0, 1, 1, 0, 1, 1, 0])
    y_pred = np.array([1, 0, 1, 1, 0, 1, 0, 0])
    y_prob = np.array([0.8, 0.2, 0.7, 0.9, 0.3, 0.65, 0.4, 0.1])
    
    res = audit_demographic_fairness(df_fake, y_true, y_pred, y_prob)
    assert "sex_audit" in res
    assert "disparate_impact_ratio" in res["sex_audit"]
    assert "fnr_parity_ratio" in res["sex_audit"]
