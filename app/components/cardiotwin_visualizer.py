"""
ArteriSense AI: Clinical Decision Twin & Actionable Cardiovascular Recourse Platform
Module: app/components/arterisense_visualizer.py
Description: Interactive 3D/Vector anatomical heart risk & coronary stenosis visualizer.
"""

import plotly.graph_objects as go
import numpy as np


def render_arterisense_coronary_map(ca=0, oldpeak=0.0, slope=0, cp=0, thalach=150):
    """
    Renders an interactive 3D coronary vascular tree & myocardial perfusion map:
    - ca: Fluoroscopy major vessels count (0-3) -> Stenosis color coding on LAD, RCA, LCx
    - oldpeak: ST depression in mm -> Left ventricular ischemia heat map
    - cp: Chest pain classification -> Angina radiation vectors
    - thalach: Max heart rate -> Cardiac chronotropic demand
    """
    fig = go.Figure()

    # 1. 3D Myocardial Contour (Approximated Left & Right Ventricles)
    u = np.linspace(0, 2 * np.pi, 30)
    v = np.linspace(0, np.pi, 20)
    x_myo = 5.0 * np.outer(np.cos(u), np.sin(v))
    y_myo = 4.0 * np.outer(np.sin(u), np.sin(v))
    z_myo = 6.0 * np.outer(np.ones(np.size(u)), np.cos(v)) - 2.0

    # Color myocardium based on ischemia depth (oldpeak)
    ischemia_intensity = min(1.0, oldpeak / 3.5)
    myo_color = f"rgba({int(40 + ischemia_intensity * 180)}, {int(50 - ischemia_intensity * 30)}, {int(90 - ischemia_intensity * 40)}, 0.45)"

    fig.add_trace(go.Mesh3d(
        x=x_myo.flatten(), y=y_myo.flatten(), z=z_myo.flatten(),
        color='#1e293b',
        opacity=0.35,
        name='Ventricular Myocardium',
        hoverinfo='skip'
    ))

    # 2. Coronary Arterial Architecture
    # A. Aorta Root
    aorta_z = np.linspace(3, 7, 15)
    aorta_x = np.sin(aorta_z * 0.5) * 0.8
    aorta_y = np.cos(aorta_z * 0.5) * 0.8
    fig.add_trace(go.Scatter3d(
        x=aorta_x, y=aorta_y, z=aorta_z,
        mode='lines',
        line=dict(color='#ff3366', width=10),
        name='Ascending Aorta'
    ))

    # B. Left Anterior Descending (LAD) - affected if ca >= 1
    lad_color = '#ef4444' if ca >= 1 else '#10b981'
    lad_z = np.linspace(3.5, -4.5, 25)
    lad_x = np.linspace(0.5, 3.2, 25) + np.sin(lad_z) * 0.4
    lad_y = np.linspace(0.8, 3.8, 25)
    fig.add_trace(go.Scatter3d(
        x=lad_x, y=lad_y, z=lad_z,
        mode='lines+markers',
        marker=dict(size=ca >= 1 and 4 or 2, color=lad_color),
        line=dict(color=lad_color, width=ca >= 1 and 8 or 5),
        name=f"LAD Artery ({ca >= 1 and 'Stenosis Detected' or 'Patent'})",
        text=["LAD: Interventricular Septum" for _ in lad_z]
    ))

    # C. Right Coronary Artery (RCA) - affected if ca >= 2
    rca_color = '#ef4444' if ca >= 2 else '#10b981'
    rca_z = np.linspace(3.2, -3.5, 25)
    rca_x = np.linspace(-0.5, -3.8, 25) - np.cos(rca_z) * 0.3
    rca_y = np.linspace(0.5, 1.2, 25)
    fig.add_trace(go.Scatter3d(
        x=rca_x, y=rca_y, z=rca_z,
        mode='lines+markers',
        marker=dict(size=ca >= 2 and 4 or 2, color=rca_color),
        line=dict(color=rca_color, width=ca >= 2 and 8 or 5),
        name=f"RCA Artery ({ca >= 2 and 'Stenosis Detected' or 'Patent'})",
        text=["RCA: Inferior LV & RV" for _ in rca_z]
    ))

    # D. Left Circumflex (LCx) - affected if ca >= 3
    lcx_color = '#ef4444' if ca >= 3 else '#10b981'
    lcx_z = np.linspace(3.2, 0.0, 20)
    lcx_x = np.linspace(0.8, 4.2, 20)
    lcx_y = np.linspace(0.5, -3.2, 20)
    fig.add_trace(go.Scatter3d(
        x=lcx_x, y=lcx_y, z=lcx_z,
        mode='lines+markers',
        marker=dict(size=ca >= 3 and 4 or 2, color=lcx_color),
        line=dict(color=lcx_color, width=ca >= 3 and 8 or 5),
        name=f"LCx Artery ({ca >= 3 and 'Stenosis Detected' or 'Patent'})",
        text=["LCx: Lateral LV Wall" for _ in lcx_z]
    ))

    # 3. Subendocardial Ischemia Zone (from ST depression)
    if oldpeak >= 1.0:
        isc_z = np.linspace(-1.0, -4.0, 15)
        isc_x = 2.2 + np.sin(isc_z) * 0.5
        isc_y = 2.5 + np.cos(isc_z) * 0.5
        fig.add_trace(go.Scatter3d(
            x=isc_x, y=isc_y, z=isc_z,
            mode='markers',
            marker=dict(
                size=8 + oldpeak * 2,
                color='#ff9900',
                symbol='diamond',
                opacity=0.85
            ),
            name=f"Myocardial Ischemia ({oldpeak}mm ST-Depression)",
            text=[f"Subendocardial Ischemia: {oldpeak}mm" for _ in isc_z]
        ))

    cp_labels = {0: "Typical Angina (Retrosternal)", 1: "Atypical Angina", 2: "Non-Anginal Chest Pain", 3: "Asymptomatic"}
    pain_type = cp_labels.get(cp, "Unspecified")

    fig.update_layout(
        title=f"ArteriSense™ 3D Coronary Perfusion Twin | Vessels Stenosed: {ca}/3 | Symptom: {pain_type}",
        template="plotly_dark",
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, showticklabels=False, title=''),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2))
        ),
        paper_bgcolor="rgba(10, 14, 22, 0.95)",
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.1, xanchor="center", x=0.5)
    )
    return fig
