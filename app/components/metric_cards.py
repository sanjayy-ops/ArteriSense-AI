"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: app/components/metric_cards.py
Description: Custom styled clinical HUD widgets, risk probability gauges, and vitals cards.
"""

import streamlit as st
import plotly.graph_objects as go


def render_risk_gauge(probability, optimal_threshold=0.28, threshold=None, **kwargs):
    """Renders a sleek medical radial risk probability dial."""
    if threshold is not None:
        optimal_threshold = threshold

    prob_pct = probability * 100
    
    if prob_pct >= 65:
        bar_color = "#ef4444"
        risk_text = "CRITICAL / HIGH RISK"
    elif prob_pct >= optimal_threshold * 100:
        bar_color = "#f59e0b"
        risk_text = "ELEVATED RISK (ABOVE SAFETY CUTOFF)"
    else:
        bar_color = "#10b981"
        risk_text = "LOW RISK / OPTIMAL"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={'suffix': "%", 'font': {'size': 36, 'color': '#ffffff', 'family': 'Inter'}},
        title={'text': f"<b>CORONARY ARTERY DISEASE PROBABILITY</b><br><span style='font-size:12px;color:{bar_color}'>{risk_text}</span>", 'font': {'size': 14, 'color': '#94a3b8'}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "rgba(255,255,255,0.2)"},
            'bar': {'color': bar_color, 'thickness': 0.28},
            'bgcolor': "rgba(30, 41, 59, 0.5)",
            'borderwidth': 1,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, optimal_threshold * 100], 'color': "rgba(16, 185, 129, 0.15)"},
                {'range': [optimal_threshold * 100, 65], 'color': "rgba(245, 158, 11, 0.15)"},
                {'range': [65, 100], 'color': "rgba(239, 68, 68, 0.18)"}
            ],
            'threshold': {
                'line': {'color': "#00f0ff", 'width': 3},
                'thickness': 0.75,
                'value': optimal_threshold * 100
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=220,
        margin=dict(l=20, r=20, t=40, b=10)
    )
    return fig


# Backward-compatible alias
render_risk_gauge_indicator = render_risk_gauge


def render_medical_hud_card(title, value, subtitle="", border_color="#00f0ff"):
    """Renders a medical heads-up display metric block."""
    st.markdown(f"""
    <div class="clinical-card" style="border-left: 3px solid {border_color};">
        <span style="font-size: 11px; color: #94a3b8; font-family: monospace;">{title}</span>
        <div class="clinical-metric-val" style="color: {border_color}; margin-top: 4px;">{value}</div>
        <span style="font-size: 11px; color: #94a3b8;">{subtitle}</span>
    </div>
    """, unsafe_allow_html=True)


def apply_custom_clinical_theme():
    """Injects high-end medical-grade dark CSS styling across Streamlit pages."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    /* Sleek Dark Background */
    .stApp {
        background: radial-gradient(circle at 10% 10%, #0d131f 0%, #06090e 100%);
        color: #f1f5f9;
    }

    /* Top Header Background */
    header[data-testid="stHeader"] {
        background: rgba(13, 19, 31, 0.85) !important;
        backdrop-filter: blur(12px);
    }
    
    /* Medical Cards */
    .clinical-card {
        background: rgba(15, 23, 42, 0.75);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    
    /* Metric Highlights */
    .clinical-metric-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 24px;
        font-weight: 700;
        color: #38bdf8;
    }
    
    .clinical-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
        display: inline-block;
    }
    
    .badge-cyan { background: rgba(0, 240, 255, 0.15); color: #00f0ff; border: 1px solid rgba(0, 240, 255, 0.35); }
    .badge-emerald { background: rgba(16, 185, 129, 0.15); color: #10b981; border: 1px solid rgba(16, 185, 129, 0.35); }
    .badge-amber { background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.35); }
    .badge-rose { background: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.35); }
    
    /* High-Contrast Vibrant Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: #080d16 !important;
        border-right: 1px solid rgba(56, 189, 248, 0.15);
    }

    section[data-testid="stSidebar"] a {
        color: #e2e8f0 !important;
        font-weight: 500 !important;
        font-size: 13.5px !important;
        border-radius: 8px !important;
        padding: 8px 12px !important;
        margin-bottom: 2px !important;
        transition: all 0.15s ease-in-out !important;
    }

    section[data-testid="stSidebar"] a:hover {
        color: #00f0ff !important;
        background: rgba(0, 240, 255, 0.1) !important;
    }

    section[data-testid="stSidebar"] a[aria-current="page"] {
        color: #00f0ff !important;
        background: rgba(0, 240, 255, 0.18) !important;
        border-left: 3px solid #00f0ff !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] span, section[data-testid="stSidebar"] p {
        color: #cbd5e1 !important;
    }

    /* Vibrant Clinical Action Buttons */
    div.stButton > button {
        background: linear-gradient(135deg, #0284c7 0%, #0369a1 100%) !important;
        color: #ffffff !important;
        font-weight: 700 !important;
        font-size: 14px !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 8px !important;
        padding: 10px 24px !important;
        box-shadow: 0 4px 15px rgba(2, 132, 199, 0.4) !important;
        transition: all 0.2s ease-in-out !important;
    }

    div.stButton > button:hover {
        background: linear-gradient(135deg, #0369a1 0%, #0284c7 100%) !important;
        box-shadow: 0 6px 20px rgba(56, 189, 248, 0.6) !important;
        transform: translateY(-1px);
    }
    </style>
    """, unsafe_allow_html=True)
