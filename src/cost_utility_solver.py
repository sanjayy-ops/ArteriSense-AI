"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/cost_utility_solver.py
Description: Asymmetric clinical cost-utility threshold optimization and Decision Curve Analysis (DCA).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_cost_utility_curve(y_true, y_probs, c_fn=20.0, c_fp=1.0):
    """
    Computes total clinical loss across classification thresholds tau in [0.05, 0.95].
    Loss(tau) = C_FN * FN(tau) + C_FP * FP(tau)
    Returns optimal threshold tau* that minimizes patient mortality / diagnostic penalty.
    """
    thresholds = np.linspace(0.05, 0.95, 91)
    results = []
    
    n_total = len(y_true)
    n_pos = np.sum(y_true == 1)
    n_neg = np.sum(y_true == 0)

    for tau in thresholds:
        y_pred = (y_probs >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        
        # Clinical Loss
        total_loss = (c_fn * fn) + (c_fp * fp)
        normalized_loss = total_loss / (c_fn * n_pos + c_fp * n_neg)
        
        # Sensitivity (Recall) and Specificity
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Net Benefit (Decision Curve Analysis)
        # NB = (TP/N) - (FP/N) * [tau / (1 - tau)]
        odds_factor = tau / (1.0 - tau) if tau < 1.0 else 0.0
        net_benefit_model = (tp / n_total) - ((fp / n_total) * odds_factor)
        net_benefit_all = (n_pos / n_total) - ((n_neg / n_total) * odds_factor)
        
        results.append({
            "threshold": float(round(tau, 3)),
            "total_loss": float(total_loss),
            "normalized_loss": float(round(normalized_loss, 4)),
            "false_negatives": int(fn),
            "false_positives": int(fp),
            "true_positives": int(tp),
            "true_negatives": int(tn),
            "sensitivity": float(round(sensitivity, 3)),
            "specificity": float(round(specificity, 3)),
            "net_benefit_model": float(round(net_benefit_model, 4)),
            "net_benefit_all": float(round(net_benefit_all, 4))
        })
        
    df_res = pd.DataFrame(results)
    best_row = df_res.loc[df_res['total_loss'].idxmin()]
    optimal_tau = float(best_row['threshold'])
    
    return {
        "optimal_threshold": optimal_tau,
        "default_threshold": 0.50,
        "c_fn_ratio": c_fn / c_fp,
        "min_loss": float(best_row['total_loss']),
        "optimal_sensitivity": float(best_row['sensitivity']),
        "optimal_specificity": float(best_row['specificity']),
        "curve_data": df_res.to_dict(orient='records'),
        "dataframe": df_res
    }


def optimize_clinical_threshold(y_true, y_probs, cost_fn=20.0, cost_fp=1.0):
    """Convenience wrapper returning (optimal_threshold, min_cost, cost_curve_df)."""
    res = compute_cost_utility_curve(y_true, y_probs, c_fn=cost_fn, c_fp=cost_fp)
    df_curve = res["dataframe"]
    return res["optimal_threshold"], res["min_loss"], df_curve


def compute_decision_curve_analysis(y_true, y_probs):
    """Returns a DataFrame with thresholds and net benefit series for DCA."""
    res = compute_cost_utility_curve(y_true, y_probs, c_fn=1.0, c_fp=1.0)
    df_curve = res["dataframe"]
    return pd.DataFrame({
        "threshold": df_curve["threshold"],
        "model_net_benefit": df_curve["net_benefit_model"],
        "treat_all_net_benefit": df_curve["net_benefit_all"],
        "treat_none_net_benefit": np.zeros(len(df_curve))
    })
