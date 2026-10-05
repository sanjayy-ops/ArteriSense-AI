"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/ecg_synthesizer.py
Description: Parametric exercise electrocardiogram (Lead II) synthesizer with ST-depression and slope modeling.
"""

import numpy as np
import plotly.graph_objects as go


def generate_synthetic_ecg_lead_ii(thalach=150, oldpeak=1.5, slope=1, n_cycles=3, sampling_rate=250):
    """
    Synthesizes continuous Lead II cardiac cycles with parametric ST-segment morphology:
    - thalach: Heart rate in bpm (determines RR interval)
    - oldpeak: ST-segment depression in millimeters (1 mm = 0.1 mV)
    - slope: 0 = Upsloping, 1 = Flat/Horizontal, 2 = Downsloping
    """
    rr_interval = 60.0 / max(40.0, float(thalach)) # seconds per beat
    total_duration = rr_interval * n_cycles
    time_pts = np.linspace(0, total_duration, int(total_duration * sampling_rate))
    voltage = np.zeros_like(time_pts)
    
    # 1 mm ST depression corresponds to -0.10 mV in standard 10mm/mV calibration
    st_depression_mv = -(oldpeak * 0.10)

    for i in range(n_cycles):
        t0 = i * rr_interval
        
        # P-wave (atrial depolarization: ~t0 + 0.15*rr)
        tp = t0 + 0.16 * rr_interval
        voltage += 0.15 * np.exp(-((time_pts - tp) / (0.04 * rr_interval)) ** 2)
        
        # Q-wave (septal depolarization: ~t0 + 0.30*rr)
        tq = t0 + 0.28 * rr_interval
        voltage -= 0.12 * np.exp(-((time_pts - tq) / (0.015 * rr_interval)) ** 2)
        
        # R-wave (ventricular peak: ~t0 + 0.32*rr)
        tr = t0 + 0.31 * rr_interval
        voltage += 1.40 * np.exp(-((time_pts - tr) / (0.025 * rr_interval)) ** 2)
        
        # S-wave (late ventricular depolarization: ~t0 + 0.35*rr)
        ts = t0 + 0.34 * rr_interval
        voltage -= 0.35 * np.exp(-((time_pts - ts) / (0.018 * rr_interval)) ** 2)
        
        # J-point & ST Segment (from S-wave to T-wave onset: t0 + 0.36*rr to t0 + 0.50*rr)
        t_st_start = t0 + 0.36 * rr_interval
        t_st_end = t0 + 0.52 * rr_interval
        
        st_mask = (time_pts >= t_st_start) & (time_pts <= t_st_end)
        if np.any(st_mask):
            rel_t = (time_pts[st_mask] - t_st_start) / (t_st_end - t_st_start)
            
            # ST morphology modulation based on clinical slope
            if slope == 0:  # Upsloping
                st_morph = st_depression_mv * (1.0 - 0.75 * rel_t)
            elif slope == 1:  # Flat / Horizontal
                st_morph = st_depression_mv * np.ones_like(rel_t)
            else:  # Downsloping (High Risk)
                st_morph = st_depression_mv * (1.0 + 0.40 * rel_t)
                
            voltage[st_mask] += st_morph
            
        # T-wave (ventricular repolarization: ~t0 + 0.58*rr)
        tt = t0 + 0.58 * rr_interval
        # Ischemic T-wave flattening or inversion if severe depression
        t_amp = 0.30 if oldpeak < 2.0 else -0.15
        voltage += t_amp * np.exp(-((time_pts - tt) / (0.06 * rr_interval)) ** 2)

    return time_pts, voltage


def create_ecg_plot(thalach=150, oldpeak=1.5, slope=1):
    """Generates an interactive Plotly Lead II ECG chart formatted in medical grid style."""
    t, v = generate_synthetic_ecg_lead_ii(thalach, oldpeak, slope, n_cycles=3)
    
    slope_desc = {0: "Upsloping (Benign/Mild)", 1: "Horizontal / Flat (Ischemic)", 2: "Downsloping (Severe Ischemia)"}.get(slope, "Unknown")
    
    fig = go.Figure()
    
    # ECG Trace
    fig.add_trace(go.Scatter(
        x=t, y=v,
        mode='lines',
        name='Lead II Waveform',
        line=dict(color='#00ff88', width=2.5)
    ))
    
    # Isoelectric Baseline reference
    fig.add_hline(y=0.0, line_dash="dash", line_color="rgba(255,255,255,0.25)", annotation_text="Isoelectric Baseline", annotation_position="bottom right")

    fig.update_layout(
        title=f"Synthetic Lead II Stress ECG Strip | HR: {thalach} bpm | ST Depression: {oldpeak:.1f} mm | Slope: {slope_desc}",
        xaxis_title="Time (seconds)",
        yaxis_title="Potential (mV)",
        template="plotly_dark",
        paper_bgcolor="rgba(10, 14, 22, 0.9)",
        plot_bgcolor="rgba(14, 19, 30, 0.9)",
        margin=dict(l=40, r=40, t=50, b=40),
        xaxis=dict(showgrid=True, gridcolor="rgba(0, 240, 255, 0.12)", dtick=0.2),
        yaxis=dict(showgrid=True, gridcolor="rgba(0, 240, 255, 0.12)", range=[-0.8, 1.8], dtick=0.5)
    )
    return fig
