"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: app/pages/1_Clinical_Cohort_EDA.py
Description: Exploratory clinical epidemiology, biomarker distributions, and bivariate correlations.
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

st.set_page_config(page_title="Cohort EDA | ArteriSense AI", page_icon="📊", layout="wide")
apply_custom_clinical_theme()

st.title("📊 Clinical Cohort Epidemiology & EDA")
st.markdown("Comprehensive demographic analysis and distribution profiles of the authentic **UCI Cleveland Cardiovascular Cohort (N = 303)**.")

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "cleaned_heart.csv")
if not os.path.exists(DATA_PATH):
    st.error("Processed dataset not found. Please run data pipeline first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Summary Stats Row
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.metric("Total Patient Cohort", f"{len(df)} Patients", "Cleveland Clinic")
with c2:
    prev = df['target'].mean() * 100
    st.metric("CAD Prevalence", f"{prev:.1f}%", f"{df['target'].sum()} Positive Cases")
with c3:
    male_pct = (df['sex'].mean()) * 100
    st.metric("Biological Sex Distribution", f"{male_pct:.1f}% Male", f"{100-male_pct:.1f}% Female")
with c4:
    mean_age = df['age'].mean()
    st.metric("Mean Cohort Age", f"{mean_age:.1f} Years", f"Range: {int(df['age'].min())} - {int(df['age'].max())}")

st.markdown("<br>", unsafe_allow_html=True)

# Tabs for Organized Analysis
tab1, tab2, tab3 = st.tabs(["Biomarker Distributions", "Bivariate Clinical Correlates", "Correlation Matrix"])

with tab1:
    col_left, col_right = st.columns(2)
    
    with col_left:
        feat_selected = st.selectbox(
            "Select Continuous Biomarker to Inspect:",
            ["age", "trestbps", "chol", "thalach", "oldpeak", "rpp", "duke_proxy"],
            index=3
        )
        
        fig_hist = px.histogram(
            df, x=feat_selected, color="target",
            marginal="box",
            barmode="overlay",
            color_discrete_map={0: "#10b981", 1: "#ef4444"},
            labels={"target": "Heart Disease (0=No, 1=Yes)"},
            title=f"Cohort Distribution: {feat_selected.upper()} Stratified by CAD Status",
            template="plotly_dark"
        )
        fig_hist.update_layout(paper_bgcolor="rgba(10,14,22,0.8)", plot_bgcolor="rgba(15,23,42,0.8)")
        st.plotly_chart(fig_hist, use_container_width=True)
        
    with col_right:
        cat_selected = st.selectbox(
            "Select Categorical Risk Factor:",
            ["cp", "sex", "fbs", "restecg", "exang", "slope", "ca", "thal"],
            index=0
        )
        cat_names = {
            "cp": "Chest Pain Type (0: Typical, 1: Atypical, 2: Non-anginal, 3: Asymptomatic)",
            "ca": "Number of Major Fluoroscopy Calcified Vessels (0-3)",
            "thal": "Thallium Scintigraphy (1: Normal, 2: Fixed, 3: Reversible)",
            "exang": "Exercise-Induced Angina (0: Absent, 1: Present)"
        }
        
        fig_bar = px.histogram(
            df, x=cat_selected, color="target",
            barmode="group",
            color_discrete_map={0: "#10b981", 1: "#ef4444"},
            labels={"target": "CAD Status"},
            title=f"Categorical Proportions: {cat_names.get(cat_selected, cat_selected)}",
            template="plotly_dark"
        )
        fig_bar.update_layout(paper_bgcolor="rgba(10,14,22,0.8)", plot_bgcolor="rgba(15,23,42,0.8)")
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.subheader("Bivariate Hemodynamic Scatters")
    x_var = st.selectbox("X-Axis Biomarker:", ["age", "trestbps", "chol", "thalach"], index=0)
    y_var = st.selectbox("Y-Axis Biomarker:", ["thalach", "oldpeak", "rpp", "duke_proxy"], index=0)
    
    fig_scatter = px.scatter(
        df, x=x_var, y=y_var, color="target",
        size="oldpeak",
        color_discrete_map={0: "#10b981", 1: "#ef4444"},
        labels={"target": "CAD Status"},
        title=f"{x_var.upper()} vs {y_var.upper()} (Bubble Size = ST-Depression Severity)",
        template="plotly_dark",
        hover_data=['age', 'sex', 'cp', 'ca']
    )
    fig_scatter.update_layout(paper_bgcolor="rgba(10,14,22,0.8)", plot_bgcolor="rgba(15,23,42,0.8)")
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("Clinical Biomarker Correlation Heatmap")
    corr = df.corr()
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        title="Full Feature Correlation Matrix (Pearson)",
        template="plotly_dark"
    )
    fig_corr.update_layout(paper_bgcolor="rgba(10,14,22,0.8)", plot_bgcolor="rgba(15,23,42,0.8)")
    st.plotly_chart(fig_corr, use_container_width=True)
