"""
ArteriSense AI: Clinical Coronary Decision Twin & Actionable Cardiovascular Recourse Platform
Module: app/pages/2_Biomarker_Engineering.py
Description: Clinical biomarker engineering, Rate-Pressure Product (RPP), and Duke Treadmill Score proxy.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from components.metric_cards import apply_custom_clinical_theme

st.set_page_config(page_title="Biomarker Engineering | ArteriSense AI", page_icon="🧪", layout="wide")
apply_custom_clinical_theme()

st.title("🧪 Hemodynamic & Exercise Biomarker Engineering")
st.markdown("""
Translates raw cardiovascular measurements into validated physiological indicators:
**Rate-Pressure Product (RPP / Double Product)** and the **Duke Treadmill Score (DTS) Proxy**.
""")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "cleaned_heart.csv")
if not os.path.exists(DATA_PATH):
    st.error("Processed dataset not found.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Clinical Theory Box
st.markdown("""
<div class="clinical-card" style="border-left: 4px solid #00f0ff;">
    <h4 style="margin: 0; color: #00f0ff;">Cardiological Mechanics & Formulas</h4>
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 10px; font-size: 13px; color: #cbd5e1;">
        <div>
            <b>1. Rate-Pressure Product (RPP / MVO₂ Proxy):</b><br>
            <code>RPP = (trestbps × thalach) / 100</code><br>
            Directly correlates with myocardial oxygen consumption. Values &gt; 220 indicate extreme metabolic cardiac load.
        </div>
        <div>
            <b>2. Duke Treadmill Score (DTS) Proxy:</b><br>
            <code>DTS = (thalach / 15) - (5 × oldpeak) - (4 × exang)</code><br>
            Standard prognostic index for coronary artery disease: &gt;+5 (Low Risk), -10 to +4 (Moderate), &lt;-10 (High Risk).
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

col_calc, col_viz = st.columns([1, 1.2])

with col_calc:
    st.subheader("Interactive Hemodynamic Calculator")
    calc_bp = st.slider("Resting Blood Pressure (trestbps, mmHg)", 90, 200, 130)
    calc_hr = st.slider("Max Achieved Heart Rate (thalach, bpm)", 70, 210, 150)
    calc_st = st.slider("ST Depression (oldpeak, mm)", 0.0, 6.0, 1.2, step=0.1)
    calc_angina = st.radio("Exercise-Induced Angina (exang)", [0, 1], format_func=lambda x: "Present (1)" if x==1 else "Absent (0)")

    # Calculations
    rpp_val = (calc_bp * calc_hr) / 100.0
    dts_val = (calc_hr / 15.0) - (5.0 * calc_st) - (4.0 * calc_angina)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Result Cards
    k1, k2 = st.columns(2)
    with k1:
        rpp_color = "#ef4444" if rpp_val > 220 else ("#f59e0b" if rpp_val > 180 else "#10b981")
        rpp_tier = "High MVO₂ Stress" if rpp_val > 220 else ("Moderate MVO₂" if rpp_val > 180 else "Normal MVO₂")
        st.markdown(f"""
        <div class="clinical-card" style="text-align: center;">
            <div style="font-size: 11px; color: #94a3b8;">CALCULATED RPP</div>
            <div style="font-size: 28px; font-weight: 800; color: {rpp_color};">{rpp_val:.1f}</div>
            <div style="font-size: 12px; color: {rpp_color};">{rpp_tier}</div>
        </div>
        """, unsafe_allow_html=True)

    with k2:
        dts_color = "#ef4444" if dts_val < -10 else ("#f59e0b" if dts_val <= 4 else "#10b981")
        dts_tier = "High Risk (CAD)" if dts_val < -10 else ("Moderate Risk" if dts_val <= 4 else "Low Risk")
        st.markdown(f"""
        <div class="clinical-card" style="text-align: center;">
            <div style="font-size: 11px; color: #94a3b8;">DUKE TREADMILL PROXY</div>
            <div style="font-size: 28px; font-weight: 800; color: {dts_color};">{dts_val:.1f}</div>
            <div style="font-size: 12px; color: {dts_color};">{dts_tier}</div>
        </div>
        """, unsafe_allow_html=True)

with col_viz:
    st.subheader("Cohort Clinical Stratification")
    metric_choice = st.radio("Display Distribution by CAD Target:", ["Rate-Pressure Product (RPP)", "Duke Treadmill Score Proxy"], horizontal=True)

    col_target = 'rpp' if "Rate-Pressure" in metric_choice else 'duke_proxy'
    
    fig = px.histogram(
        df,
        x=col_target,
        color='target',
        barmode='overlay',
        color_discrete_map={0: '#10b981', 1: '#ef4444'},
        labels={'target': 'CAD Diagnosis', col_target: metric_choice},
        title=f"Cohort Distribution: {metric_choice} vs CAD Presence",
        marginal="box"
    )
    fig.update_layout(
        paper_bgcolor='rgba(15, 23, 42, 0.9)',
        plot_bgcolor='rgba(15, 23, 42, 0.9)',
        font=dict(color='#cbd5e1'),
        legend=dict(title='Diagnosis (0=Clean, 1=CAD)'),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)
st.subheader("Bivariate Hemodynamic Space: RPP vs Duke Treadmill Proxy")
fig_scatter = px.scatter(
    df,
    x='rpp',
    y='duke_proxy',
    color='target',
    size='oldpeak',
    hover_data=['age', 'sex', 'cp', 'trestbps', 'thalach'],
    color_discrete_map={0: '#10b981', 1: '#ef4444'},
    labels={'rpp': 'Rate-Pressure Product (RPP)', 'duke_proxy': 'Duke Treadmill Score Proxy', 'target': 'CAD'},
    title="Hemodynamic Clustering: Separation of Ischemic Cohort"
)
fig_scatter.update_layout(
    paper_bgcolor='rgba(15, 23, 42, 0.9)',
    plot_bgcolor='rgba(15, 23, 42, 0.9)',
    font=dict(color='#cbd5e1'),
    height=480
)
st.plotly_chart(fig_scatter, use_container_width=True)
