"""
ArteriSense AI: Clinical Coronary Decision Twin & Actionable Cardiovascular Recourse Platform
Module: app/pages/3_Model_Benchmarking.py
Description: Clinical benchmarking, 5-Fold Stratified Cross Validation, Calibration & Asymmetric Cost-Utility Optimizer.
"""

import streamlit as st
import json
import os
import sys
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from components.metric_cards import apply_custom_clinical_theme
from cost_utility_solver import optimize_clinical_threshold, compute_decision_curve_analysis

st.set_page_config(page_title="Model Benchmarking | ArteriSense AI", page_icon="📈", layout="wide")
apply_custom_clinical_theme()

st.title("📈 Model Benchmarking & Asymmetric Cost-Utility")
st.markdown("""
Evaluation across **Logistic Regression**, **Random Forest (Champion)**, and **XGBoost**.
Prioritizes **Recall (Safety-First)** and incorporates clinical utility curves under asymmetric cost matrices.
""")

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "metrics", "benchmark_results.json")
if not os.path.exists(RESULTS_PATH):
    st.error("Benchmark results not found. Run model_engine.py first.")
    st.stop()

with open(RESULTS_PATH, "r") as f:
    benchmarks = json.load(f)

# Model Comparison Table
st.subheader("5-Fold Stratified Cross-Validation & Test Holdout Metrics")

table_rows = []
for model_name, data in benchmarks["models"].items():
    cv = data["cv_metrics"]
    table_rows.append({
        "Model Architecture": model_name.replace("_", " "),
        "CV ROC-AUC (Mean ± Std)": f"{cv['mean_roc_auc']:.3f} ± {cv['std_roc_auc']:.3f}",
        "CV Recall (Mean ± Std)": f"{cv['mean_recall']:.3f} ± {cv['std_recall']:.3f}",
        "CV F1-Score": f"{cv['mean_f1']:.3f}",
        "CV Brier Score": f"{cv['mean_brier_score']:.3f}",
        "Test ROC-AUC": f"{data['test_roc_auc']:.3f}",
        "Test Recall (Sensitivity)": f"{data['test_recall']:.3f}",
        "Test Brier Calibration": f"{data['test_brier']:.3f}"
    })

df_metrics = pd.DataFrame(table_rows)
st.dataframe(df_metrics, use_container_width=True, hide_index=True)

st.markdown("<br>", unsafe_allow_html=True)

# Comparative Curves
col_roc, col_cm = st.columns([1.2, 1])

with col_roc:
    st.subheader("Receiver Operating Characteristic (ROC) Curves")
    fig_roc = go.Figure()

    colors = {"Logistic_Regression": "#3b82f6", "Random_Forest": "#10b981", "XGBoost": "#f59e0b"}
    for model_name, data in benchmarks["models"].items():
        fpr = data["roc_curve"]["fpr"]
        tpr = data["roc_curve"]["tpr"]
        auc = data["test_roc_auc"]
        is_champ = model_name == benchmarks["champion_model"]
        label = f"{model_name.replace('_', ' ')} (AUC: {auc:.3f}) {'🏆' if is_champ else ''}"
        fig_roc.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=label,
            line=dict(color=colors.get(model_name, '#94a3b8'), width=3 if is_champ else 2)
        ))

    fig_roc.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Chance (AUC = 0.50)',
        line=dict(color='#64748b', dash='dash')
    ))

    fig_roc.update_layout(
        paper_bgcolor='rgba(15, 23, 42, 0.9)',
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        font=dict(color='#cbd5e1'),
        xaxis=dict(title='False Positive Rate (1 - Specificity)'),
        yaxis=dict(title='True Positive Rate (Recall / Sensitivity)'),
        legend=dict(x=0.4, y=0.1, bgcolor='rgba(15,23,42,0.8)'),
        height=420,
        margin=dict(t=20, b=30, l=40, r=20)
    )
    st.plotly_chart(fig_roc, use_container_width=True)

with col_cm:
    st.subheader("Champion Confusion Matrix (Holdout N=61)")
    champ_name = benchmarks["champion_model"]
    cm = np.array(benchmarks["models"][champ_name]["confusion_matrix"])

    fig_cm = px.imshow(
        cm,
        labels=dict(x="Predicted Diagnosis", y="Actual Diagnosis", color="Patients"),
        x=['No CAD (0)', 'CAD Present (1)'],
        y=['No CAD (0)', 'CAD Present (1)'],
        text_auto=True,
        color_continuous_scale='Tealgrn'
    )
    fig_cm.update_layout(
        paper_bgcolor='rgba(15, 23, 42, 0.9)',
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        font=dict(color='#cbd5e1'),
        height=420,
        margin=dict(t=20, b=30, l=40, r=20)
    )
    st.plotly_chart(fig_cm, use_container_width=True)

st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 30px 0;'>", unsafe_allow_html=True)

# INNOVATION 2: Asymmetric Cost-Utility & Decision Curve Analysis
st.subheader("💡 Innovation 2: Clinical Cost-Utility & Decision Curve Analysis (DCA)")
st.markdown("""
In real cardiology departments, **missing an unstable ischemic patient ($C_{FN}$)** can result in fatal myocardial infarction,
while an unnecessary non-invasive stress test ($C_{FP}$) costs only minor clinical time. Standard $0.5$ classification thresholds are clinically dangerous.
""")

col_slider, col_dca = st.columns([1, 1.4])

with col_slider:
    st.markdown("#### Clinical Cost Penalty Ratio ($C_{FN} : C_{FP}$)")
    cost_fn = st.slider("Cost of False Negative (Missed CAD Infarct)", 5, 50, 20, help="Clinical cost of sending an infarcted patient home.")
    cost_fp = 1

    # Load cleaned dataset to compute live optimal threshold on champion
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "cleaned_heart.csv")
    import joblib
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "models", "champion_model.joblib")
    
    if os.path.exists(DATA_PATH) and os.path.exists(MODEL_PATH):
        df_clean = pd.read_csv(DATA_PATH)
        X = df_clean.drop(columns=['target'])
        y = df_clean['target']
        model = joblib.load(MODEL_PATH)
        y_prob = model.predict_proba(X)[:, 1]

        opt_threshold, min_cost, cost_curve = optimize_clinical_threshold(y, y_prob, cost_fn=cost_fn, cost_fp=cost_fp)
        dca_df = compute_decision_curve_analysis(y, y_prob)

        st.markdown(f"""
        <div class="clinical-card" style="margin-top: 15px;">
            <div style="font-size: 11px; color: #94a3b8;">MATHEMATICALLY OPTIMAL THRESHOLD</div>
            <div style="font-size: 32px; font-weight: 800; color: #00f0ff;">τ* = {opt_threshold:.2f}</div>
            <p style="font-size: 12px; color: #cbd5e1; margin-top: 6px;">
                At a <b>{cost_fn}:1</b> penalty ratio, the clinical decision cutoff automatically shifts from default 0.50 down to 
                <b>{opt_threshold:.2f}</b>, maximizing patient safety and near-eliminating catastrophic false negatives.
            </p>
        </div>
        """, unsafe_allow_html=True)

with col_dca:
    st.markdown("#### Decision Curve Analysis: Net Clinical Benefit")
    if 'dca_df' in locals():
        fig_dca = go.Figure()
        fig_dca.add_trace(go.Scatter(
            x=dca_df['threshold'], y=dca_df['model_net_benefit'],
            mode='lines', name='ArteriSense AI Champion',
            line=dict(color='#00f0ff', width=3)
        ))
        fig_dca.add_trace(go.Scatter(
            x=dca_df['threshold'], y=dca_df['treat_all_net_benefit'],
            mode='lines', name='Treat All Patients Strategy',
            line=dict(color='#f59e0b', dash='dash')
        ))
        fig_dca.add_trace(go.Scatter(
            x=dca_df['threshold'], y=dca_df['treat_none_net_benefit'],
            mode='lines', name='Treat None Strategy',
            line=dict(color='#64748b', dash='dot')
        ))
        fig_dca.update_layout(
            paper_bgcolor='rgba(15, 23, 42, 0.9)',
            plot_bgcolor='rgba(15, 23, 42, 0.9)',
            font=dict(color='#cbd5e1'),
            xaxis=dict(title='Clinical Probability Threshold (Pt Preference / Risk Tolerance)'),
            yaxis=dict(title='Standardized Net Clinical Benefit', range=[-0.1, 0.6]),
            height=350,
            margin=dict(t=10, b=30, l=40, r=20),
            legend=dict(x=0.45, y=0.9, bgcolor='rgba(15,23,42,0.8)')
        )
        st.plotly_chart(fig_dca, use_container_width=True)
