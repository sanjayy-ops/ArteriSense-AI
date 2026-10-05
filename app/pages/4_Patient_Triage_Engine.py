"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: app/pages/4_Patient_Triage_Engine.py
Description: Full-stack clinical patient intake, 3D coronary support system, Lead II ECG, SHAP attributions & SBAR report.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from components.metric_cards import apply_custom_clinical_theme, render_risk_gauge_indicator, render_medical_hud_card
from components.arterisense_visualizer import render_arterisense_coronary_map
from components.sbar_report_generator import render_sbar_markdown_display
from ecg_synthesizer import create_ecg_plot

st.set_page_config(page_title="Patient Triage Engine | ArteriSense AI", page_icon="🫀", layout="wide")
apply_custom_clinical_theme()

st.title("🫀 Patient Triage & Coronary Vascular Perfusion Model Engine")
st.markdown("Real-time clinical inference, 3D anatomical coronary stenosis mapping, synthetic Lead II stress ECG, and SHAP explainability.")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "models", "champion_model.joblib")
SHAP_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "artifacts", "explainers", "shap_explainer.joblib")

if not os.path.exists(MODEL_PATH):
    st.error("Champion model not found. Please train models first.")
    st.stop()

model = joblib.load(MODEL_PATH)
explainer = joblib.load(SHAP_PATH) if os.path.exists(SHAP_PATH) else None

# Preset Patient Profiles
PRESETS = {
    "Custom Patient Intake": {
        "age": 55, "sex": 1, "cp": 2, "trestbps": 130, "chol": 240, "fbs": 0,
        "restecg": 0, "thalach": 150, "exang": 0, "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2
    },
    "Patient A: Critical Multi-Vessel Ischemia (High Risk)": {
        "age": 63, "sex": 1, "cp": 0, "trestbps": 160, "chol": 290, "fbs": 1,
        "restecg": 2, "thalach": 115, "exang": 1, "oldpeak": 2.8, "slope": 2, "ca": 3, "thal": 3
    },
    "Patient B: Female Atypical Presentation (Elevated Risk)": {
        "age": 58, "sex": 0, "cp": 1, "trestbps": 142, "chol": 265, "fbs": 0,
        "restecg": 1, "thalach": 138, "exang": 1, "oldpeak": 1.6, "slope": 1, "ca": 1, "thal": 2
    },
    "Patient C: Athletic Control / Low Risk": {
        "age": 44, "sex": 1, "cp": 2, "trestbps": 118, "chol": 195, "fbs": 0,
        "restecg": 0, "thalach": 178, "exang": 0, "oldpeak": 0.0, "slope": 0, "ca": 0, "thal": 1
    }
}

preset_choice = st.selectbox("Select Patient Archetype or Custom:", list(PRESETS.keys()))
default_vals = PRESETS[preset_choice]

# Clinical Intake Form
st.markdown("#### Clinical Biomarker Intake")
col_in1, col_in2, col_in3, col_in4 = st.columns(4)

with col_in1:
    in_age = st.number_input("Age (Years)", 25, 90, int(default_vals["age"]))
    in_sex = st.selectbox("Biological Sex", [1, 0], format_func=lambda x: "Male (1)" if x == 1 else "Female (0)", index=0 if default_vals["sex"] == 1 else 1)
    in_cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3], 
                         format_func=lambda x: {0: "Typical Angina (0)", 1: "Atypical Angina (1)", 2: "Non-Anginal (2)", 3: "Asymptomatic (3)"}[x], 
                         index=int(default_vals["cp"]))

with col_in2:
    in_bp = st.number_input("Resting BP (trestbps, mmHg)", 80, 220, int(default_vals["trestbps"]))
    in_chol = st.number_input("Serum Chol (chol, mg/dL)", 100, 580, int(default_vals["chol"]))
    in_fbs = st.selectbox("Fasting Blood Sugar > 120 (fbs)", [0, 1], format_func=lambda x: "Normal (<120)" if x == 0 else "Elevated (>120)", index=int(default_vals["fbs"]))

with col_in3:
    in_restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2], 
                              format_func=lambda x: {0: "Normal (0)", 1: "ST-T Wave Abnormality (1)", 2: "Left Ventricular Hypertrophy (2)"}[x],
                              index=int(default_vals["restecg"]))
    in_thalach = st.number_input("Max Heart Rate (thalach, bpm)", 60, 220, int(default_vals["thalach"]))
    in_exang = st.selectbox("Exercise-Induced Angina (exang)", [0, 1], format_func=lambda x: "No (0)" if x == 0 else "Yes (1)", index=int(default_vals["exang"]))

with col_in4:
    in_oldpeak = st.number_input("ST Depression (oldpeak, mm)", 0.0, 7.0, float(default_vals["oldpeak"]), step=0.1)
    in_slope = st.selectbox("ST Slope (slope)", [0, 1, 2], 
                            format_func=lambda x: {0: "Upsloping (0)", 1: "Flat/Horizontal (1)", 2: "Downsloping (2)"}[x],
                            index=int(default_vals["slope"]))
    in_ca = st.slider("Major Fluoroscopy Vessels (ca)", 0, 3, int(default_vals["ca"]))
    in_thal = st.selectbox("Thallium Scintigraphy (thal)", [1, 2, 3],
                           format_func=lambda x: {1: "Normal (1)", 2: "Fixed Defect (2)", 3: "Reversible Defect (3)"}[x],
                           index=int(default_vals["thal"] - 1))

# Engineered Ratios
in_rpp = (in_bp * in_thalach) / 100.0
in_duke = (in_thalach / 15.0) - (5.0 * in_oldpeak) - (4.0 * in_exang)
in_chol_age = in_chol / max(float(in_age), 1.0)

patient_dict = {
    'age': in_age, 'sex': in_sex, 'cp': in_cp, 'trestbps': in_bp, 'chol': in_chol,
    'fbs': in_fbs, 'restecg': in_restecg, 'thalach': in_thalach, 'exang': in_exang,
    'oldpeak': in_oldpeak, 'slope': in_slope, 'ca': in_ca, 'thal': in_thal,
    'rpp': in_rpp, 'duke_proxy': in_duke, 'chol_age_ratio': in_chol_age
}

patient_df = pd.DataFrame([patient_dict])
if hasattr(model, 'feature_names_in_'):
    patient_df = patient_df[list(model.feature_names_in_)]

# Inference
pred_proba = model.predict_proba(patient_df)[0, 1]
tau_optimal = 0.28
is_flagged = pred_proba >= tau_optimal

if pred_proba >= 0.70:
    risk_tier = "Critical CAD Risk"
    risk_color = "#ef4444"
elif pred_proba >= tau_optimal:
    risk_tier = "Moderate / High Clinical Risk"
    risk_color = "#f59e0b"
else:
    risk_tier = "Low CAD Probability"
    risk_color = "#10b981"

st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 25px 0;'>", unsafe_allow_html=True)

# RESULTS DISPLAY
res_col1, res_col2 = st.columns([1, 1.4])

with res_col1:
    fig_gauge = render_risk_gauge_indicator(pred_proba, optimal_threshold=tau_optimal)
    st.plotly_chart(fig_gauge, use_container_width=True)

    action_text = "🚨 URGENT ANGIOGRAM / CARDIOLOGY CONSULT" if pred_proba >= 0.50 else (
        "⚠️ SEMI-URGENT EVALUATION RECOMMENDED" if is_flagged else "✅ ROUTINE OUTPATIENT FOLLOW-UP"
    )
    st.markdown(f"""
    <div class="clinical-card" style="border-left: 4px solid {risk_color};">
        <div style="font-size: 11px; color: #94a3b8; font-family: monospace;">CLINICAL TRIAGE RECOMMENDATION</div>
        <div style="font-size: 16px; font-weight: 700; color: {risk_color}; margin-top: 4px;">{action_text}</div>
        <p style="font-size: 12px; color: #cbd5e1; margin-top: 6px;">
            Patient probability is <b>{pred_proba*100:.1f}%</b> against optimal safety threshold 
            <b>{tau_optimal*100:.0f}%</b> (C_FN:C_FP = 20:1).
        </p>
    </div>
    """, unsafe_allow_html=True)

with res_col2:
    st.markdown("#### 3D Coronary Vascular Perfusion Model")
    fig_heart = render_arterisense_coronary_map(ca=in_ca, oldpeak=in_oldpeak, slope=in_slope, cp=in_cp, thalach=in_thalach)
    st.plotly_chart(fig_heart, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# Continuous Lead II ECG Simulator
st.markdown("#### Parametric Lead II Stress ECG Strip (Innovation 6)")
fig_ecg = create_ecg_plot(thalach=in_thalach, oldpeak=in_oldpeak, slope=in_slope)
st.plotly_chart(fig_ecg, use_container_width=True)

# SHAP Explainability & SBAR Note
st.markdown("<hr style='border-color: rgba(255,255,255,0.08); margin: 25px 0;'>", unsafe_allow_html=True)
col_shap, col_sbar = st.columns([1.1, 1.2])

top_features_list = []
with col_shap:
    st.markdown("#### Local SHAP Attribution Decomposition")
    if explainer is not None:
        try:
            shap_values = explainer(patient_df)
            if hasattr(shap_values, "values") and len(shap_values.values.shape) == 3:
                # Class 1 attributions
                vals = shap_values.values[0, :, 1]
            elif hasattr(shap_values, "values"):
                vals = shap_values.values[0]
            else:
                vals = explainer.shap_values(patient_df)[1][0]

            feat_names = list(patient_df.columns)
            shap_df = pd.DataFrame({"feature": feat_names, "shap_value": vals})
            shap_df["abs_val"] = shap_df["shap_value"].abs()
            shap_df = shap_df.sort_values(by="abs_val", ascending=False).head(8)
            
            top_features_list = list(zip(shap_df["feature"], shap_df["shap_value"]))

            fig_shap = px.bar(
                shap_df.sort_values(by="shap_value"),
                x="shap_value",
                y="feature",
                orientation='h',
                color="shap_value",
                color_continuous_scale=["#10b981", "#ef4444"],
                labels={"shap_value": "SHAP Contribution (Log-Odds)", "feature": "Clinical Feature"},
                title="Top 8 Biomarker Attributions"
            )
            fig_shap.update_layout(
                paper_bgcolor='rgba(15, 23, 42, 0.9)',
                plot_bgcolor='rgba(15, 23, 42, 0.9)',
                font=dict(color='#cbd5e1'),
                height=380,
                margin=dict(t=30, b=30, l=40, r=20),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_shap, use_container_width=True)
        except Exception as e:
            st.warning(f"SHAP attribution computation: {e}")
    else:
        st.info("SHAP explainer artifact initializing.")

with col_sbar:
    st.markdown("#### Physician SBAR Clinical Note (Innovation 4)")
    render_sbar_markdown_display(
        patient_dict=patient_dict,
        predicted_prob=pred_proba,
        risk_level=risk_tier,
        top_shap_features=top_features_list,
        optimal_threshold=tau_optimal
    )
