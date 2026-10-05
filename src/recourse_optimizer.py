"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/recourse_optimizer.py
Description: Constrained counterfactual optimization engine calculating actionable clinical biomarker modifications.
"""

import numpy as np
import pandas as pd
import os
import sys
from scipy.optimize import minimize, differential_evolution
import joblib

sys.path.append(os.path.dirname(__file__))
from data_pipeline import NUMERIC_FEATURES, ENGINEERED_FEATURES, ARTIFACTS_SCALER_PATH

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts", "models")


class ActionableRecourseEngine:
    """
    Solves the constrained optimization problem:
    min_{delta} L(f(x + delta), target_risk) + lambda * ||delta||_MAD
    subject to clinical feasibility bounds and immutability constraints.
    """
    
    ACTIONABLE_BOUNDS = {
        'trestbps': (-40.0, 0.0),    # Blood pressure can be lowered via pharmacotherapy/diet
        'chol': (-120.0, 0.0),       # Cholesterol can be lowered via statins/diet
        'thalach': (0.0, 35.0),      # Peak exercise HR can increase with cardiovascular training
        'oldpeak': (-3.0, 0.0)       # ST depression can improve with revascularization/therapy
    }
    
    IMMUTABLE_FEATURES = ['age', 'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

    def __init__(self, model=None, scaler=None):
        champion_path = os.path.join(MODELS_DIR, "champion_model.joblib")
        self.model = model or joblib.load(champion_path)
        self.scaler = scaler or joblib.load(ARTIFACTS_SCALER_PATH)

    def _prepare_features(self, x_dict):
        """Converts raw clinical dictionary into feature vector including engineered ratios."""
        row = dict(x_dict)
        # Recalculate engineered features
        row['rpp'] = (row['thalach'] * row['trestbps']) / 100.0
        row['duke_proxy'] = row['thalach'] - (5.0 * row['oldpeak']) - (4.0 * row['exang'])
        row['chol_age_ratio'] = row['chol'] / max(row['age'], 1.0)
        
        df = pd.DataFrame([row])
        if hasattr(self.model, 'feature_names_in_'):
            df = df[list(self.model.feature_names_in_)]
        return df

    def predict_risk(self, x_dict):
        """Returns predicted probability of coronary disease (0.0 - 1.0)."""
        df_scaled = self._prepare_features(x_dict)
        prob = self.model.predict_proba(df_scaled)[0, 1]
        return float(prob)

    def compute_counterfactual_recourse(self, patient_dict, target_risk=0.25):
        """
        Calculates the minimum actionable lifestyle and medical intervention delta
        to reduce patient cardiovascular risk below target_risk (default: 25%).
        """
        baseline_risk = self.predict_risk(patient_dict)
        
        # If already low risk, no recourse needed
        if baseline_risk <= target_risk:
            return {
                "status": "already_optimal",
                "baseline_risk": baseline_risk,
                "target_risk": target_risk,
                "recommended_changes": {},
                "projected_risk": baseline_risk,
                "trajectory": [baseline_risk]
            }

        actionable_keys = list(self.ACTIONABLE_BOUNDS.keys())
        bounds = [self.ACTIONABLE_BOUNDS[k] for k in actionable_keys]
        x0 = np.zeros(len(actionable_keys))

        def loss_fn(deltas):
            candidate = dict(patient_dict)
            for i, k in enumerate(actionable_keys):
                candidate[k] = max(0.0, candidate[k] + deltas[i])
                
            risk = self.predict_risk(candidate)
            
            # Risk penalty: strongly incentivize risk reduction toward target_risk
            risk_gap = max(0.0, risk - target_risk)
            penalty = 250.0 * risk_gap + 150.0 * (risk_gap ** 2)
            
            # Clinical effort penalty: modest L1 regularization to prefer minimal changes
            effort = (
                abs(deltas[0]) / 80.0 +   # trestbps effort
                abs(deltas[1]) / 150.0 +  # chol effort
                abs(deltas[2]) / 60.0 +   # thalach effort
                abs(deltas[3]) / 5.0      # oldpeak effort
            )
            return penalty + effort

        res = differential_evolution(loss_fn, bounds=bounds, maxiter=12, popsize=6, seed=42, polish=False)
        best_deltas = res.x

        # Formulate final recommended prescription
        recommended_patient = dict(patient_dict)
        changes = {}
        for i, k in enumerate(actionable_keys):
            d = round(best_deltas[i], 1)
            if abs(d) >= 0.5:
                recommended_patient[k] = round(recommended_patient[k] + d, 1)
                changes[k] = {
                    "baseline": patient_dict[k],
                    "target": recommended_patient[k],
                    "delta": d,
                    "clinical_rationale": self._get_rationale(k, d)
                }

        projected_risk = self.predict_risk(recommended_patient)
        
        # 4-stage trajectory simulation
        trajectory = []
        for step in [0.0, 0.33, 0.66, 1.0]:
            interim = dict(patient_dict)
            for k, info in changes.items():
                interim[k] = patient_dict[k] + info['delta'] * step
            trajectory.append(round(self.predict_risk(interim) * 100, 1))

        return {
            "status": "success",
            "baseline_risk": baseline_risk,
            "target_risk": target_risk,
            "projected_risk": projected_risk,
            "risk_reduction_pct": round((baseline_risk - projected_risk) * 100, 1),
            "recommended_changes": changes,
            "trajectory": trajectory
        }

    def _get_rationale(self, key, delta):
        rationales = {
            'trestbps': f"Reduce resting systolic blood pressure by {abs(delta)} mmHg via DASH diet, sodium restriction, and ACE-inhibitor/ARB therapy.",
            'chol': f"Lower serum cholesterol by {abs(delta)} mg/dL through high-intensity statin therapy (e.g. Atorvastatin 40mg) and dietary lipid control.",
            'thalach': f"Enhance peak heart rate capacity by +{delta} bpm through structured aerobic cardiac rehabilitation (150 min/wk moderate exertion).",
            'oldpeak': f"Minimize exercise-induced ST-depression by {abs(delta)} mm via myocardial reperfusion, beta-blocker optimization, and anti-ischemic medical management."
        }
        return rationales.get(key, f"Modify {key} by {delta}")
