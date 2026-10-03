"""
ArteriSense AI: Automated Test Suite - Counterfactual Recourse Optimization
"""

import os
import sys
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from recourse_optimizer import ActionableRecourseEngine


def test_actionable_recourse_solver():
    engine = ActionableRecourseEngine()
    
    # High risk metabolic profile
    high_risk_pt = {
        'age': 55, 'sex': 1, 'cp': 1, 'trestbps': 175, 'chol': 330, 'fbs': 0,
        'restecg': 1, 'thalach': 105, 'exang': 1, 'oldpeak': 2.8, 'slope': 1,
        'ca': 0, 'thal': 2
    }
    
    baseline_risk = engine.predict_risk(high_risk_pt)
    assert baseline_risk > 0.40, f"Expected elevated baseline risk, got {baseline_risk}"
    
    res = engine.compute_counterfactual_recourse(high_risk_pt, target_risk=0.30)
    assert res['status'] == 'success'
    assert res['projected_risk'] <= res['baseline_risk']
    assert len(res['trajectory']) >= 2
    assert len(res['recommended_changes']) > 0
    
    # Verify recommended modifications respect clinical directions
    changes = res['recommended_changes']
    if 'trestbps' in changes:
        assert changes['trestbps']['delta'] <= 0, "Blood pressure delta must be downward"
    if 'chol' in changes:
        assert changes['chol']['delta'] <= 0, "Cholesterol delta must be downward"
    if 'thalach' in changes:
        assert changes['thalach']['delta'] >= 0, "Heart rate capacity delta must be upward"
