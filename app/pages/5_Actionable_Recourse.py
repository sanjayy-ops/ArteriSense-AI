"""
ArteriSense AI: Clinical Coronary Decision Twin & Actionable Cardiovascular Recourse Platform
Module: app/pages/5_Actionable_Recourse.py
Description: Actionable Counterfactual Recourse & Prescriptive AI Optimization Engine.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from components.metric_cards import apply_custom_clinical_theme
from recourse_optimizer import ActionableRecourseEngine

st.set_page_config(page_title="Actionable Recourse | ArteriSense AI", page_icon="🧬", layout="wide")
apply_custom_clinical_theme()

st.title("🧬 Actionable Counterfactual Recourse (Prescriptive AI)")
st.markdown("""
Instead of merely telling a patient *"You have a high risk of CAD"*, ArteriSense AI's **Prescriptive Recourse Engine** 
solves an inverse constrained optimization problem to compute the **minimal, clinically feasible biomarker changes** 
required to reverse the patient's ischemic trajectory below the safety line.
""")

# Initialize recourse engine
@st.cache_resource
def load_engine():
    return ActionableRecourseEngine()

try:
    engine = load_engine()
except Exception as e:
    st.error(f"Failed to load Recourse Engine: {e}")
    st.stop()

# Interactive Intake for Counterfactual Simulation
st.markdown("#### Patient Biomarker Profile for Recourse Optimization")

p_col1, p_col2, p_col3, p_col4 = st.columns(4)

with p_col1:
    pt_age = st.slider("Age (Immutable)", 30, 80, 62)
    pt_sex = st.radio("Biological Sex (Immutable)", [1, 0], format_func=lambda x: "Male" if x==1 else "Female")
    pt_cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3], index=0, format_func=lambda x: ["Typical Angina", "Atypical Angina", "Non-Anginal", "Asymptomatic"][x])

with p_col2:
    pt_bp = st.slider("Resting Blood Pressure (trestbps)", 110, 200, 162)
    pt_chol = st.slider("Serum Cholesterol (chol)", 150, 450, 290)
    pt_fbs = st.radio("Fasting Blood Sugar > 120", [0, 1], index=1)

with p_col3:
    pt_restecg = st.selectbox("Resting ECG", [0, 1, 2], index=2)
    pt_hr = st.slider("Peak Exercise HR (thalach)", 70, 200, 120)
    pt_exang = st.radio("Exercise Angina (exang)", [0, 1], index=1)

with p_col4:
    pt_oldpeak = st.slider("ST Depression (oldpeak, mm)", 0.0, 5.0, 2.4, step=0.1)
    pt_slope = st.selectbox("ST Slope", [0, 1, 2], index=2, format_func=lambda x: ["Upsloping", "Flat", "Downsloping"][x])
    pt_ca = st.slider("Fluoroscopy Vessels (ca)", 0, 3, 2)
    pt_thal = st.selectbox("Thallium Defect", [1, 2, 3], index=1, format_func=lambda x: ["Normal", "Fixed Defect", "Reversible Defect"][x-1])

patient_dict = {
    'age': pt_age, 'sex': pt_sex, 'cp': pt_cp, 'trestbps': pt_bp, 'chol': pt_chol,
    'fbs': pt_fbs, 'restecg': pt_restecg, 'thalach': pt_hr, 'exang': pt_exang,
    'oldpeak': pt_oldpeak, 'slope': pt_slope, 'ca': pt_ca, 'thal': pt_thal
}

target_risk_threshold = st.slider("Target Safety Risk Cutoff (default: 25%)", 0.10, 0.40, 0.25, step=0.05)

st.markdown("<br>", unsafe_allow_html=True)

if st.button("🚀 Compute Personalized Prescriptive Recourse Plan", use_container_width=True):
    with st.spinner("Solving constrained counterfactual optimization..."):
        recourse_result = engine.compute_counterfactual_recourse(patient_dict, target_risk=target_risk_threshold)
    
    st.session_state['recourse_result'] = recourse_result

if 'recourse_result' in st.session_state:
    res = st.session_state['recourse_result']
    
    st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 25px 0;'>", unsafe_allow_html=True)
    
    # Executive KPI summary
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
        <div class="clinical-card">
            <span style="font-size: 11px; color: #94a3b8;">CURRENT BASELINE RISK</span>
            <div style="font-size: 30px; font-weight: 800; color: #ef4444;">{res['baseline_risk']*100:.1f}%</div>
            <span style="font-size: 11px; color: #ef4444;">Elevated CAD Probability</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi2:
        st.markdown(f"""
        <div class="clinical-card">
            <span style="font-size: 11px; color: #94a3b8;">TARGET THRESHOLD</span>
            <div style="font-size: 30px; font-weight: 800; color: #00f0ff;">&lt; {res['target_risk']*100:.0f}%</div>
            <span style="font-size: 11px; color: #94a3b8;">Clinical Safety Goal</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi3:
        st.markdown(f"""
        <div class="clinical-card">
            <span style="font-size: 11px; color: #94a3b8;">PROJECTED OPTIMIZED RISK</span>
            <div style="font-size: 30px; font-weight: 800; color: #10b981;">{res['projected_risk']*100:.1f}%</div>
            <span style="font-size: 11px; color: #10b981;">Post-Intervention</span>
        </div>
        """, unsafe_allow_html=True)

    with kpi4:
        st.markdown(f"""
        <div class="clinical-card">
            <span style="font-size: 11px; color: #94a3b8;">TOTAL RISK REDUCTION</span>
            <div style="font-size: 30px; font-weight: 800; color: #f59e0b;">-{res.get('risk_reduction_pct', 0.0):.1f}%</div>
            <span style="font-size: 11px; color: #f59e0b;">Achievable Absolute Delta</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart, col_rx = st.columns([1.2, 1.2])

    with col_chart:
        st.subheader("Simulated Therapeutic Trajectory")
        traj = res.get('trajectory', [res['baseline_risk']*100, res['projected_risk']*100])
        stages = ["Baseline Intake", "Stage 1 (30 Days)", "Stage 2 (60 Days)", "Target Reached (90 Days)"]
        
        fig_traj = go.Figure()
        fig_traj.add_trace(go.Scatter(
            x=stages[:len(traj)],
            y=traj,
            mode='lines+markers+text',
            text=[f"{v:.1f}%" for v in traj],
            textposition="top right",
            line=dict(color='#00f0ff', width=3),
            marker=dict(size=10, color=['#ef4444', '#f59e0b', '#3b82f6', '#10b981'][:len(traj)])
        ))
        
        fig_traj.add_hline(
            y=res['target_risk']*100,
            line_dash="dash",
            line_color="#10b981",
            annotation_text=f"Safety Target ({res['target_risk']*100:.0f}%)",
            annotation_position="bottom right"
        )
        
        fig_traj.update_layout(
            paper_bgcolor='rgba(15, 23, 42, 0.9)',
            plot_bgcolor='rgba(15, 23, 42, 0.9)',
            font=dict(color='#cbd5e1'),
            yaxis=dict(title="Coronary Disease Risk (%)", range=[0, 100]),
            height=380,
            margin=dict(t=20, b=30, l=40, r=20)
        )
        st.plotly_chart(fig_traj, use_container_width=True)

    with col_rx:
        st.subheader("Prescribed Clinical Interventions")
        changes = res.get('recommended_changes', {})
        if not changes:
            st.success("✅ Patient is already within safe clinical boundaries. Maintain current lifestyle.")
        else:
            for feat, info in changes.items():
                feat_label = {
                    'trestbps': "Resting Blood Pressure",
                    'chol': "Serum Cholesterol",
                    'thalach': "Peak Exercise Heart Rate",
                    'oldpeak': "ST-Segment Depression"
                }.get(feat, feat)

                st.markdown(f"""
                <div class="clinical-card" style="margin-bottom: 12px; border-left: 3px solid #00f0ff;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <b style="color: #00f0ff; font-size: 14px;">{feat_label}</b>
                        <span class="clinical-badge badge-cyan">{info['baseline']} &rarr; {info['target']} ({info['delta']:+})</span>
                    </div>
                    <p style="font-size: 12px; color: #cbd5e1; margin-top: 6px; line-height: 1.4;">
                        {info['clinical_rationale']}
                    </p>
                </div>
                """, unsafe_allow_html=True)
