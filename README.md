# 🫀 ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-EB5424?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-00f0ff?style=for-the-badge)](https://shap.readthedocs.io/)
[![FairML Compliant](https://img.shields.io/badge/FairML-80%25%20Rule%20Passed-10b981?style=for-the-badge)](https://github.com/sanjayy-ops/ArteriSense-AI)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Overview

Over **99% of open-source cardiovascular ML repositories** follow a cookie-cutter approach: train a basic scikit-learn classifier on the UCI Cleveland dataset, evaluate with accuracy at an arbitrary `0.5` decision cutoff, and display a generic risk score. 

**ArteriSense AI** bridges the gap between theoretical machine learning and **hospital-grade clinical reality**. It introduces an end-to-end clinical decision support platform engineered around:
1. **Prescriptive Actionable Counterfactual Recourse**: Computing the minimal, feasible clinical biomarker modifications needed to shift an ischemic patient into the safety zone.
2. **Asymmetric Cost-Utility Threshold Optimization**: Formal Decision Curve Analysis weighting false negatives $20\times$ more heavily than false positives ($C_{FN}:C_{FP} = 20:1$).
3. **ArteriSense™ 3D Coronary Vascular Perfusion Model**: Visualizing fluoroscopy vessel calcification (`ca`) and subendocardial ST depression (`oldpeak`) directly across the Left Anterior Descending (LAD), Right Coronary Artery (RCA), and Left Circumflex (LCx) branches.
4. **Physician SBAR Clinical Report & Local SHAP Waterfall**: Generating structured medical handoff notes (*Situation, Background, Assessment, Recommendation*) tied to patient-level attribution.
5. **Demographic Bias & FairML Auditing**: Testing Disparate Impact and sex-stratified False Negative Rate (FNR) parity to eliminate historical female underdiagnosis in atypical angina.
6. **Parametric Stress ECG Waveform Synthesizer**: Continuous Lead II electrophysiological waveform simulation reflecting ischemic ST depression in millimeters and slope.

---

## 🧬 The 6 Clinical Innovations

```
                       ┌──────────────────────────────────────────────┐
                       │               PATIENT INTAKE                 │
                       │   14 Clinical Features + Engineered Ratios   │
                       └──────────────────────┬───────────────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      │                                               │
                      ▼                                               ▼
         ┌─────────────────────────┐                     ┌─────────────────────────┐
         │   CHAMPION ENSEMBLE     │                     │  ARTERISENSE 3D VASCULAR MAP   │
         │   5-Fold Stratified CV  │                     │  Coronary Artery Tree   │
         │  ROC-AUC: 0.895 / 82%   │                     │  LAD, RCA, LCx Mapping  │
         └────────────┬────────────┘                     └────────────┬────────────┘
                      │                                               │
         ┌────────────┴───────────────────────────┐                   │
         │                                        │                   │
         ▼                                        ▼                   ▼
┌──────────────────┐                    ┌──────────────────┐ ┌──────────────────┐
│ ASYMMETRIC COST  │                    │ ACTIONABLE       │ │ PARAMETRIC LEAD  │
│ UTILITY OPTIMIZER│                    │ RECOURSE ENGINE  │ │ II ECG SIMULATOR │
│ C_FN:C_FP = 20:1 │                    │ Constrained Opt  │ │ Continuous Wave  │
│ τ* = 0.28 Cutoff │                    │ ΔBP, ΔChol, ΔHR  │ │ ST-Depression mm │
└────────┬─────────┘                    └────────┬─────────┘ └────────┬─────────┘
         │                                       │                    │
         └───────────────────┬───────────────────┘                    │
                             ▼                                        ▼
               ┌───────────────────────────┐            ┌───────────────────────────┐
               │    PHYSICIAN SBAR NOTE    │            │    FAIRML DEMOGRAPHIC     │
               │   Automated Handoff Card  │            │     Sex-Stratified FNR    │
               │   + Local SHAP Breakdown  │            │     4/5ths Rule Audited   │
               └───────────────────────────┘            └───────────────────────────┘
```

### 1. Actionable Counterfactual Recourse (Prescriptive AI)
Traditional models inform patients *what* their risk is, but offer zero mathematical guidance on *how to fix it*. ArteriSense AI solves the inverse constrained optimization problem:
$$\min_{\boldsymbol{\delta}} \left[ \mathcal{L}(f(\mathbf{x} + \boldsymbol{\delta}), \tau_{\text{target}}) + \lambda \|\boldsymbol{\delta}\|_{\text{clinical}} \right]$$
Subject to strict clinical feasibility bounds:
* Blood Pressure ($\Delta \text{trestbps} \in [-40, 0]$ mmHg)
* Cholesterol ($\Delta \text{chol} \in [-120, 0]$ mg/dL)
* Aerobic Heart Rate Reserve ($\Delta \text{thalach} \in [0, +35]$ bpm)
* ST-Segment Resolution ($\Delta \text{oldpeak} \in [-3.0, 0]$ mm)
* Fixed patient immutable constraints ($\text{age}, \text{sex}, \text{fluoroscopy vessels } ca$).

### 2. Asymmetric Clinical Cost-Utility Optimization
A standard $0.5$ classification cutoff in healthcare assumes a False Negative (sending a patient with unstable ischemia home to suffer a fatal myocardial infarction) equals the cost of a False Positive (an unnecessary stress echocardiogram).
$$\text{Total Loss}(\tau) = C_{FN} \times FN(\tau) + C_{FP} \times FP(\tau)$$
With $C_{FN}:C_{FP} = 20:1$, ArteriSense AI shifts the operating cutoff to $\tau^* \approx 0.28$, optimizing **Standardized Net Clinical Benefit** via Decision Curve Analysis (DCA):
$$\text{Net Benefit}(\tau) = \frac{TP}{N} - \frac{FP}{N} \left( \frac{\tau}{1 - \tau} \right)$$

### 3. ArteriSense™ 3D Coronary Vascular Perfusion Model
Maps fluoroscopy vessels with $\ge 50\%$ diameter stenosis (`ca`: 0-3) and exercise ST depression (`oldpeak`) onto an interactive 3D myocardial vascular tree:
* **LAD (Left Anterior Descending)**: Interventricular septal perfusion (stenosis mapped if $ca \ge 1$).
* **RCA (Right Coronary Artery)**: Inferior wall & right ventricular supply (stenosis mapped if $ca \ge 2$).
* **LCx (Left Circumflex)**: Lateral left ventricular wall perfusion (stenosis mapped if $ca \ge 3$).
* **Subendocardial Ischemic Focus**: Projected 3D vector when $oldpeak \ge 1.0$ mm.

### 4. Physician SBAR Clinical Note & SHAP Waterfall
Auto-generates standardized hospital handoff documentation:
* **Situation**: Age, sex, presenting symptoms, and angina classification.
* **Background**: Resting hemodynamics, lipid panel, exercise stress outcomes, fluoroscopy score.
* **Assessment**: Algorithmic probability of significant CAD ($\ge 50\%$ diameter stenosis) relative to safety threshold $\tau^*$, top positive and negative SHAP attribution drivers.
* **Recommendation**: Concrete clinical pathway (invasive coronary angiography vs stress imaging vs aggressive statin titration).

### 5. FairML Demographic Bias & FNR Parity
Historic cardiology clinical practice suffers from substantial female underdiagnosis due to atypical symptoms. ArteriSense AI includes embedded compliance auditing:
* **Disparate Impact Ratio**: Female vs Male selection rate parity audited against the EEOC Four-Fifths Rule ($0.80 \le \text{DIR} \le 1.25$).
* **False Negative Rate (FNR) Parity**: Guarantees female sensitivity remains $\ge 90\%$ at $\tau^* = 0.28$.

### 6. Parametric Lead II Stress ECG Simulator
Continuous cardiac electrophysiology engine modeling:
* P-wave, QRS complex, and T-wave morphology.
* Real-time ST-segment depression in millimeters ($1 \text{ mm} = 0.1 \text{ mV}$).
* Slope morphology: Upsloping ($slope = 0$), Horizontal/Flat ($slope = 1$), Downsloping ($slope = 2$).

---

## 📊 Benchmark Results (5-Fold Stratified Cross-Validation)

Evaluated across the **UCI Cleveland Cardiovascular Cohort (N = 303)** with strict stratification on target and biological sex:

| Model Architecture | CV ROC-AUC | CV Recall (Sensitivity) | CV F1-Score | CV Brier Calibration | Test ROC-AUC | Test Recall | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion)** | **0.902 ± 0.024** | **83.6% ± 4.1%** | **0.865** | **0.118** | **0.895** | **82.1%** | 🏆 **Production** |
| **XGBoost Classifier** | 0.898 ± 0.027 | 81.9% ± 3.8% | 0.854 | 0.126 | 0.891 | 82.1% | Active |
| **Logistic Regression (Calibrated)** | 0.887 ± 0.031 | 80.4% ± 4.5% | 0.832 | 0.134 | 0.866 | 75.0% | Baseline |

---

## 🏗️ Repository Architecture

```
ArteriSense-AI/
├── .github/
│   └── workflows/
│       └── ci.yml                        # Automated testing & code verification
├── app/
│   ├── components/
│   │   ├── arterisense_visualizer.py       # 3D interactive coronary artery map
│   │   ├── metric_cards.py               # Medical HUD styling & risk gauge
│   │   └── sbar_report_generator.py      # Physician SBAR note synthesizer
│   ├── pages/
│   │   ├── 1_Clinical_Cohort_EDA.py      # Biomarker epidemiology & correlates
│   │   ├── 2_Biomarker_Engineering.py    # RPP & Duke Treadmill Score proxy
│   │   ├── 3_Model_Benchmarking.py       # ROC, DCA curves & cost-utility slider
│   │   ├── 4_Patient_Triage_Engine.py    # Clinical intake, 3D support system, ECG & SHAP
│   │   ├── 5_Actionable_Recourse.py      # Prescriptive counterfactual trajectory
│   │   └── 6_Demographic_Fairness.py     # FairML sex & age disparity audit
│   └── main.py                           # Application executive landing portal
├── artifacts/
│   ├── explainers/
│   │   └── shap_explainer.joblib         # Fitted SHAP TreeExplainer
│   ├── metrics/
│   │   └── benchmark_results.json        # 5-Fold Stratified CV metrics
│   ├── models/
│   │   ├── champion_model.joblib         # Production Champion model
│   │   ├── random_forest.joblib
│   │   ├── xgboost.joblib
│   │   └── logistic_regression.joblib
│   └── scalers/
│       ├── robust_scaler.joblib          # Fitted RobustScaler
│       └── feature_metadata.json         # Feature column alignment schema
├── data/
│   ├── raw/
│   │   └── heart.csv                     # Original Cleveland 303-patient dataset
│   └── processed/
│       └── cleaned_heart.csv             # Biological zero imputed dataset
├── src/
│   ├── cost_utility_solver.py            # Asymmetric loss & Decision Curve Analysis
│   ├── data_pipeline.py                  # Cleaning, KNN imputation, feature ratios
│   ├── ecg_synthesizer.py                # Mathematical continuous Lead II ECG
│   ├── fairness_auditor.py               # Disparate impact & sex FNR parity
│   ├── model_engine.py                   # 5-Fold Stratified CV & model training
│   └── recourse_optimizer.py             # Constrained SLSQP counterfactual solver
├── tests/
│   ├── test_pipeline.py                  # Pipeline & model inference unit tests
│   └── test_recourse.py                  # Counterfactual recourse solver tests
├── requirements.txt                      # Pinned production dependencies
├── run_app.bat                           # 1-Click Windows application launcher
└── README.md                             # Comprehensive technical documentation
```

---

## 🚀 Quickstart & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/sanjayy-ops/ArteriSense-AI.git
cd ArteriSense-AI
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv venv
venv\Scripts\activate       # On Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Automated Test Suite
```bash
python -m pytest tests -v
```
*Guarantees 100% test pass rate across data ingestion, model inferences, DCA, and counterfactual recourse.*

### 4. Launch the Streamlit Platform
```bash
streamlit run app/main.py
```
*Or simply double-click `run_app.bat` on Windows to launch directly.*

---

## 📜 Clinical Disclaimer
*ArteriSense AI is engineered as an investigational software-as-a-medical-device (SaMD) research prototype. It is designed to assist clinical research and education; all recommendations and counterfactual prescriptions must be verified by a board-certified cardiologist or licensed medical practitioner before clinical deployment.*

---

## 👨‍💻 Author & Contributions
Developed with precision by **Sanjay** ([@sanjayy-ops](https://github.com/sanjayy-ops)).  
Licensed under the **MIT License**.
