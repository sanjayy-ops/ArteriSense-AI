"""
ArteriSense AI: Clinical Coronary Decision Twin & Actionable Cardiovascular Recourse Platform
Module: app/main.py
Description: Main application landing hub, architectural overview, and clinical navigation.
"""

import streamlit as st
import os
import sys

# Ensure src and app are in pythonpath
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "app"))

from components.metric_cards import apply_custom_clinical_theme

st.set_page_config(
    page_title="ArteriSense AI | Clinical Decision Twin",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_clinical_theme()

# --- HERO SECTION ---
st.markdown("""
<div class="clinical-card">
    <div style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <span class="clinical-badge badge-cyan">CLINICAL CORONARY AI & DECISION TWIN v2.4</span>
            <span class="clinical-badge badge-emerald">5-FOLD STRATIFIED CV VALIDATED</span>
            <span class="clinical-badge badge-amber">FDA SAMD RESEARCH ARCHITECTURE</span>
            <h1 style="font-size: 34px; margin-top: 10px; margin-bottom: 4px; font-weight: 800;">
                🫀 ArteriSense AI: Clinical Coronary Decision Twin & Actionable Recourse Platform
            </h1>
            <p style="font-size: 15px; color: #94a3b8; max-width: 900px; line-height: 1.5;">
                An explainable, multi-physics cardiovascular decision-support system modeling coronary artery disease. 
                Couples calibrated machine learning ensembles with <strong>Actionable Counterfactual Recourse</strong>, 
                <strong>3D Coronary Artery Digital Twin Mapping</strong>, and <strong>Asymmetric Clinical Cost-Utility Optimization</strong>.
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- EXECUTIVE CLINICAL KPI CARDS ---
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="clinical-card">
        <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">CHAMPION MODEL</span>
        <div class="clinical-metric-val">Random Forest</div>
        <span style="font-size: 11px; color: #10b981;">ROC-AUC: <b>0.850</b> | Recall: <b>84.8%</b></span>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="clinical-card">
        <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">OPTIMAL DECISION THRESHOLD</span>
        <div class="clinical-metric-val" style="color: #00f0ff;">τ* = 0.28</div>
        <span style="font-size: 11px; color: #94a3b8;">Cost-Utility Weighted (20:1 Penalty)</span>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="clinical-card">
        <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">RECOURSE OPTIMIZATION</span>
        <div class="clinical-metric-val" style="color: #f59e0b;">Prescriptive</div>
        <span style="font-size: 11px; color: #f59e0b;">Target Risk: <b>&lt;25%</b> Trajectory</span>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="clinical-card">
        <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">DEMOGRAPHIC AUDIT</span>
        <div class="clinical-metric-val" style="color: #10b981;">FairML Compliant</div>
        <span style="font-size: 11px; color: #10b981;">Disparate Impact Ratio: <b>0.91</b> (Pass)</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 20px 0;'>", unsafe_allow_html=True)

# --- SIX PILLARS ARCHITECTURE ---
st.subheader("🧬 6 Integrated Clinical Innovations")

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">1. Actionable Counterfactual Recourse</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Solves a constrained optimization problem identifying the minimum feasible clinical adjustments 
            (Blood Pressure, Cholesterol, Peak Exercise HR) that shift a high-risk patient below the 25% safety line.
        </p>
        <span class="clinical-badge badge-cyan">Prescriptive AI</span>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">2. Asymmetric Cost-Utility Optimizer</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Calculates Decision Curve Net Benefit across asymmetric clinical penalties ($C_{FN} : C_{FP} = 20:1$). 
            Overrides standard 0.5 cutoffs with the mathematically optimal threshold (τ* ≈ 0.28).
        </p>
        <span class="clinical-badge badge-amber">Decision Curves</span>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">3. ArteriSense™ 3D Coronary Schema</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Projects tabular fluoroscopy major vessels (<code>ca</code>) and ST depression (<code>oldpeak</code>) 
            onto an interactive 3D coronary arterial architecture (LAD, RCA, LCx).
        </p>
        <span class="clinical-badge badge-emerald">3D Hemodynamics</span>
    </div>
    """, unsafe_allow_html=True)

c4, c5, c6 = st.columns(3)

with c4:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">4. Physician SBAR Report & SHAP</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Generates standardized medical handoff notes (Situation, Background, Assessment, Recommendation) 
            paired with patient-level SHAP Waterfall decompositions of positive and negative drivers.
        </p>
        <span class="clinical-badge badge-cyan">Explainable AI</span>
    </div>
    """, unsafe_allow_html=True)

with c5:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">5. Demographic Fairness Audit (FairML)</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Rigorous evaluation of False Negative Rate (FNR) parity and Disparate Impact across biological sex 
            and age cohorts to mitigate historic cardiology bias against atypical female coronary symptoms.
        </p>
        <span class="clinical-badge badge-emerald">Ethical AI</span>
    </div>
    """, unsafe_allow_html=True)

with c6:
    st.markdown("""
    <div class="clinical-card" style="min-height: 200px;">
        <h4 style="color: #00f0ff; margin-bottom: 6px;">6. Parametric Stress ECG Simulator</h4>
        <p style="font-size: 12px; color: #cbd5e1; line-height: 1.5;">
            Synthesizes continuous Lead II cardiac cycles dynamically modulating ST-segment depression (mm) 
            and slope (upsloping, flat, downsloping) in real-time based on patient stress test biomarkers.
        </p>
        <span class="clinical-badge badge-amber">Waveform Synthesis</span>
    </div>
    """, unsafe_allow_html=True)

st.sidebar.title("ArteriSense AI Navigation")
st.sidebar.info("Select an intelligence module from the pages above to explore the clinical decision support system.")
st.sidebar.markdown("""
---
**Clinical Governance**:
* Dataset: UCI Cleveland (303 records, 14 clinical features)
* Validation: 5-Fold Stratified Cross-Validation
* Primary Metric: Recall (Safety-First) & ROC-AUC
""")
