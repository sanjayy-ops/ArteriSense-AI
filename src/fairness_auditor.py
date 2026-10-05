"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/fairness_auditor.py
Description: Demographic disparity auditing, sex-stratified False Negative Rate parity, and FairML compliance.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import recall_score, precision_score, confusion_matrix, roc_auc_score


def audit_demographic_fairness(df, y_true, y_pred, y_prob):
    """
    Evaluates algorithmic fairness across biological sex (Male vs Female)
    and age cohorts (<50, 50-65, >65).
    """
    data = df.copy()
    data['y_true'] = y_true.values if hasattr(y_true, 'values') else y_true
    data['y_pred'] = y_pred
    data['y_prob'] = y_prob
    
    # 1. Sex-Stratified Metrics (0 = Female, 1 = Male)
    female_sub = data[data['sex'] == 0]
    male_sub = data[data['sex'] == 1]
    
    def get_subgroup_metrics(sub):
        if len(sub) == 0:
            return {}
        y_t, y_p, y_pr = sub['y_true'], sub['y_pred'], sub['y_prob']
        rec = float(recall_score(y_t, y_p, zero_division=0))
        prec = float(precision_score(y_t, y_p, zero_division=0))
        auc = float(roc_auc_score(y_t, y_pr)) if len(np.unique(y_t)) > 1 else 0.5
        
        tn, fp, fn, tp = confusion_matrix(y_t, y_p, labels=[0, 1]).ravel()
        fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        selection_rate = float(np.mean(y_p))
        
        return {
            "count": len(sub),
            "prevalence": float(np.mean(y_t)),
            "selection_rate": round(selection_rate, 3),
            "recall_sensitivity": round(rec, 3),
            "precision": round(prec, 3),
            "roc_auc": round(auc, 3),
            "fnr": round(fnr, 3),
            "fpr": round(fpr, 3)
        }
        
    f_metrics = get_subgroup_metrics(female_sub)
    m_metrics = get_subgroup_metrics(male_sub)
    
    # Disparate Impact (Selection Rate Ratio)
    disp_impact = (f_metrics["selection_rate"] / m_metrics["selection_rate"]) if m_metrics["selection_rate"] > 0 else 1.0
    fnr_ratio = (f_metrics["fnr"] / m_metrics["fnr"]) if m_metrics["fnr"] > 0 else 1.0

    # 2. Age Cohort Stratification
    age_bins = [0, 49, 64, 120]
    age_labels = ['<50 yrs (Younger)', '50-64 yrs (Middle)', '65+ yrs (Senior)']
    data['age_group'] = pd.cut(data['age'], bins=age_bins, labels=age_labels)
    
    age_metrics = {}
    for grp in age_labels:
        sub = data[data['age_group'] == grp]
        age_metrics[grp] = get_subgroup_metrics(sub)

    return {
        "sex_audit": {
            "female": f_metrics,
            "male": m_metrics,
            "disparate_impact_ratio": round(disp_impact, 3),
            "four_fifths_rule_pass": bool(0.80 <= disp_impact <= 1.25),
            "fnr_parity_ratio": round(fnr_ratio, 3),
            "fnr_parity_alert": bool(fnr_ratio > 1.35 or fnr_ratio < 0.65)
        },
        "age_audit": age_metrics
    }
