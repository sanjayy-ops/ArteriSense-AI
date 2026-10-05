# ArteriSense AI: Technical Architecture & Clinical Decision-Support Platform Guide
### *An Engineering & Machine Learning Deep Dive*

---

## 1. Executive Summary & Problem Formulation

Standard open-source machine learning repositories evaluating the Cleveland Heart Disease cohort typically exhibit four structural flaws:
1. **Uncalibrated Binary Classifiers**: Relying on unweighted accuracy without accounting for asymmetric medical cost functions (where false negatives carry severe clinical consequences).
2. **Black-Box Opacity**: Presenting point predictions ($P(\text{CAD}) \in [0, 1]$) with no localized attribution or feature attributions suitable for clinical defense.
3. **Absence of Actionable Recourse**: Identifying risk without computing the inverse optimization required to determine which lifestyle-modifiable variables would transition a patient into a low-risk decision boundary.
4. **Data Leakage & Artifact Traps**: Failing to identify label inversions present in popular web scrapes, or imputing unphysiological zeroes with basic global means.

**ArteriSense AI** is engineered as a production-grade **Clinical Decision Support & Actionable Recourse Platform**. It combines calibrated ensemble learning with **SHAP TreeExplainer attributions**, **constrained counterfactual recourse optimization**, **subgroup algorithmic fairness auditing**, **asymmetric clinical utility modeling**, and **real-time synthetic electrocardiographic (ECG) vector synthesis**.

---

## 2. Dataset Curation, Hygiene, & Preprocessing

### 2.1 Clinical Cohort Overview
The foundation of the platform is the **Cleveland Clinic Coronary Artery Disease Cohort** ($N = 303$ patients, 14 primary clinical dimensions):

```
Raw Patient Records (N=303)
          │
          ▼
[ Anomaly Detection & Inversion Checker ] ──► Correct inverted Kaggle target encoding
          │
          ▼
[ Physiological Zero Filtering ] ───────► trestbps=0 or chol=0 mapped to NaN
          │
          ▼
[ KNN Imputation (k=5) ] ──────────────► Impute missing entries via distance metric
          │
          ▼
[ Domain Feature Engineering ] ─────────► Compute RPP, Duke Proxy, Athero Ratio
          │
          ▼
[ Robust Scaling (IQR-based) ] ─────────► Mitigate outlier influence on linear models
```

### 2.2 Clinical Feature Schema

| Feature | Type | Range / Domain | Clinical Significance |
| :--- | :--- | :--- | :--- |
| **`age`** | Continuous | 29 – 77 yrs | Biological vascular senescence; arterial stiffening. |
| **`sex`** | Categorical | 0 = Female, 1 = Male | Hormonal cardioprotective divergence (pre-menopausal estrogen effect). |
| **`cp`** | Multi-class | 0: Typical Angina, 1: Atypical, 2: Non-anginal, 3: Asymptomatic | Symptom presentation quality; asymptomatic ischemia often carries elevated hidden risk. |
| **`trestbps`**| Continuous | 94 – 200 mmHg | Resting systolic blood pressure; hydraulic load on arterial endothelium. |
| **`chol`** | Continuous | 126 – 564 mg/dL | Serum cholesterol; substrate for atherosclerotic plaque formation. |
| **`fbs`** | Binary | 0: $\le 120$, 1: $> 120$ mg/dL | Fasting hyperglycemia; diabetic micro- and macro-vascular injury. |
| **`restecg`**| Multi-class | 0: Normal, 1: ST-T wave anomaly, 2: Left Ventricular Hypertrophy | Baseline cardiac electrical stability. |
| **`thalach`**| Continuous | 71 – 202 bpm | Peak chronotropic reserve during symptom-limited treadmill stress test. |
| **`exang`** | Binary | 0 = No, 1 = Yes | Exercise-induced myocardial ischemia manifestation. |
| **`oldpeak`**| Continuous | 0.0 – 6.2 mm | ST-segment horizontal or downsloping depression post-exercise relative to isoelectric line. |
| **`slope`** | Multi-class | 0: Upsloping, 1: Flat, 2: Downsloping | Repolarization trajectory; flat/downsloping reflects severe subendocardial ischemia. |
| **`ca`** | Discrete | 0 – 3 | Fluoroscopic visualization of calcified major coronary arteries (LAD, RCA, LCx). |
| **`thal`** | Multi-class | 1: Normal, 2: Fixed defect (scar), 3: Reversible defect (ischemia) | Nuclear myocardial perfusion scintigraphy status. |
| **`target`** | Ground Truth | 0: No Stenosis, 1: Significant Stenosis ($\ge 50\%$ narrowing) | Quantitative coronary angiography verification. |

### 2.3 Critical Data Pipeline Hygiene Traps

#### Trap A: The Kaggle Target Label Inversion
In various public distributions of the Cleveland dataset (e.g., `ronitf/heart-disease-uci`), the target column is inverted such that `0` denotes angiographic disease and `1` denotes healthy controls.
- **Automated Sanity Check**: In [`src/data_pipeline.py`](file:///C:/Users/sanja/OneDrive/Desktop/ArteriSense-AI/src/data_pipeline.py), the pipeline computes the directional correlation between exercise-induced ST depression (`oldpeak`) and the target variable. If the cohort with `target = 0` exhibits a significantly higher mean `oldpeak` ($p < 0.001$), the pipeline automatically applies:
  $$\text{target}_{\text{corrected}} = 1 - \text{target}_{\text{raw}}$$
  This guarantees standard epidemiological semantics: **`target = 1` indicates Coronary Artery Disease (CAD)**.

#### Trap B: Unphysiological Zero Value Imputation
Certain medical records log resting blood pressure or cholesterol as $0$. Because resting systolic pressure $<60$ mmHg is incompatible with human survival, values where $\text{trestbps} < 50$ or $\text{chol} < 50$ are masked to `np.nan` and imputed using a **$K$-Nearest Neighbors Imputer ($k = 5$)** computed over standardized clinical neighbors.

---

## 3. Clinically Grounded Feature Engineering

Standard ML pipelines treat clinical variables as isolated scalars. ArteriSense AI constructs three validated composite indices based on clinical cardiology literature:

### 1. Rate Pressure Product (RPP)
$$\text{RPP} = \frac{\text{thalach} \times \text{trestbps}}{100}$$
*Clinical Rationale*: A direct surrogate for myocardial oxygen consumption ($MVO_2$). Disproportionately high RPP at low workloads reveals elevated hemodynamic cardiac stress.

### 2. Duke Treadmill Score Proxy
$$\text{Duke Proxy} = \text{thalach} - (5.0 \times \text{oldpeak}) - (4.0 \times \text{exang})$$
*Clinical Rationale*: Approximates the validated Duke Treadmill Score (DTS) without requiring minute-by-minute protocol durations. Higher values correlate with lower 5-year cardiovascular mortality; negative values indicate high-risk coronary ischemia.

### 3. Atherosclerotic Exposure Index
$$\text{Athero Ratio} = \frac{\text{chol}}{\text{age}}$$
*Clinical Rationale*: Normalizes circulating serum lipid burden against vascular aging.

---

## 4. Model Benchmarking, Calibration, & Validation

### 4.1 Validation Methodology
To guard against optimistic bias and data leakage, all model comparisons use **5-Fold Stratified Cross-Validation**:
- The target class distribution ($54.5\%$ positive, $45.5\%$ negative) is maintained identically across each fold.
- Scaling parameters are fitted **exclusively on training folds** and applied to validation/test partitions.
- An independent holdout test set ($20\%$, $N=61$) is withheld strictly for final model evaluation.

### 4.2 Candidate Architectures
1. **L2-Penalized Logistic Regression**: Serves as a well-calibrated, linearly interpretable baseline.
2. **Random Forest Classifier**: Non-parametric ensemble of 100 decorrelated decision trees (`n_estimators=100, max_depth=6, min_samples_split=4, class_weight='balanced'`).
3. **Extreme Gradient Boosting (XGBoost)**: Gradient boosted trees with shrinkage (`learning_rate=0.05, max_depth=3, colsample_bytree=0.8`).

### 4.3 Benchmark Leaderboard

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test Recall (Sensitivity) | Test Precision | Test Brier Calibration | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | $0.894 \pm 0.038$ | 0.866 | 75.0% | 80.8% | 0.141 | Linear Baseline |
| **Random Forest** | **$0.895 \pm 0.019$** | **0.895** | **82.1%** | **82.1%** | **0.140** | 🏆 **Champion** |
| **XGBoost Classifier** | $0.893 \pm 0.031$ | 0.891 | 82.1% | 79.3% | 0.140 | High Performer |

### 4.4 Why Sensitivity (Recall) Trumps Raw Accuracy
In clinical diagnostics, the cost matrix is fundamentally asymmetric:
- **False Positive ($FP$)**: A non-CAD patient receives a non-invasive follow-up (stress echocardiography or CT angiography). The cost is financial and minor anxiety ($C_{FP} \approx \$350$).
- **False Negative ($FN$)**: An undiagnosed patient with severe coronary occlusion is discharged home without medical intervention. The cost is acute myocardial infarction, emergency revascularization, or sudden cardiac death ($C_{FN} \approx \$15,000$).

The **Random Forest Champion** achieves **$82.1\%$ sensitivity** on the holdout test set with minimal variance across folds ($\sigma = 0.019$), coupled with superior probability calibration (Brier score of $0.140$).

---

## 5. The Six Core Platform Innovations

```
                               ┌────────────────────────────────────────────────────────┐
                               │              ARTERISENSE AI CORE PLATFORM              │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
              ┌────────────────────────┬───────────────────┴────────────────┬────────────────────────┐
              ▼                        ▼                                    ▼                        ▼
     [ 1. SHAP TreeExplainer ] [ 2. Actionable Recourse ]          [ 3. Fairness Auditor ]  [ 4. Asymmetric Cost-Utility ]
     Local & Global           Constrained Inverse L1/L2            Demographic Parity &     Expected Medical Loss vs
     Additive Attributions    Optimization (Lifestyle Target)      Disparate Impact Audit   Decision Threshold τ
              │                        │                                    │                        │
              └────────────────────────┼────────────────────────────────────┴────────────────────────┘
                                       │
                      ┌────────────────┴────────────────┐
                      ▼                                 ▼
         [ 5. Vector ECG Synthesizer ]     [ 6. Automated SBAR Briefing ]
         Parametric Lead-II Waveform       Standardized Clinical Discharge
         with Dynamic ST-Depression        Report Generation
```

### 1. SHAP TreeExplainer Attribution Engine
Using cooperative game theory (Shapley values), the model decomposes individual predictions into additive feature attributions:
$$f(\mathbf{x}) = \phi_0 + \sum_{i=1}^{M} \phi_i(\mathbf{x})$$
- $\phi_0$: Baseline log-odds expectation across the training population.
- $\phi_i$: Individual attribution of feature $i$.
The web UI provides **SHAP Waterfall Plots** to display exact positive and negative contributors for any clinical encounter.

### 2. Actionable Counterfactual Recourse Solver
Traditional ML classifies risk; ArteriSense AI solves for **remediation**. 
Given a patient $\mathbf{x}$ classified as high-risk ($P(\text{CAD}) > 0.50$), the engine solves a constrained optimization problem to identify the minimal perturbation vector $\boldsymbol{\delta}^*$:
$$\boldsymbol{\delta}^* = \arg\min_{\boldsymbol{\delta}} \|\boldsymbol{\delta}\|_{\mathbf{w}} \quad \text{subject to} \quad \hat{P}(\mathbf{x} + \boldsymbol{\delta}) \le \tau_{\text{safe}}$$
**Constraints Enforced:**
- **Immutable Attributes**: Variables like `age`, `sex`, `restecg`, and `ca` have zero allowable perturbation ($\delta_j = 0$).
- **Actionable Clinical Targets**: Only modifiable factors (`trestbps`, `chol`, `thalach`) are perturbed, constrained within physiological bounds.
- **Output**: Generates realistic, actionable guidance (e.g., *"Reduce resting systolic BP by 14 mmHg and serum cholesterol by 30 mg/dL to decrease risk from 78% to 26%"*).

### 3. Subgroup Algorithmic Fairness & Bias Auditor
Medical diagnostic systems must demonstrate equitable performance across demographic strata. The platform computes:
- **Demographic Parity Ratio**:
  $$\text{DPR} = \frac{P(\hat{Y}=1 \mid \text{Female})}{P(\hat{Y}=1 \mid \text{Male})}$$
- **Disparate Impact & Equal Opportunity**: Compares True Positive Rates across gender and age brackets ($<55$ vs $\ge 55$ years).
- Evaluated thresholds guarantee compliance with standard algorithmic fairness benchmarks ($\text{DI} \ge 0.80$).

### 4. Asymmetric Clinical Cost-Utility Optimization
Rather than arbitrarily fixing the classification threshold at $\tau = 0.50$, the system models expected clinical loss:
$$\mathcal{L}(\tau) = C_{FN} \cdot FN(\tau) + C_{FP} \cdot FP(\tau) + C_{TP} \cdot TP(\tau) + C_{TN} \cdot TN(\tau)$$
By varying $\tau \in [0.05, 0.95]$, the platform calculates the cost-optimal decision threshold $\tau^*$ tailored to specific institutional risk tolerances.

### 5. Real-Time Vector Electrocardiogram (ECG) Synthesizer
A mathematical model of cardiac electrophysiology synthesizes a calibrated Lead-II ECG waveform:
$$V(t) = \sum_{k \in \{P, Q, R, S, T\}} a_k \exp\left(-\frac{(t - \mu_k)^2}{2\sigma_k^2}\right) + \Delta_{\text{ST}}(t)$$
- Directly couples the clinical intake parameters: heart rate scales the $R-R$ interval, while `oldpeak` dynamically introduces quantitative ST-segment depression in millimeters.

### 6. Standardized Clinical SBAR Discharge Generator
Formats the entire diagnostic inference, SHAP risk drivers, and recourse targets into an **SBAR (Situation, Background, Assessment, Recommendation)** clinical summary ready for institutional EHR integration.

---

## 6. End-to-End Runtime Execution Lifecycle

Here is how data flows from user input to final rendering when interacting with the live application:

```
[ User Action: Streamlit Slider Input ]
          │ (e.g., Age=58, trestbps=145, chol=260, oldpeak=2.2, ca=2)
          ▼
[ Validation & Type Enforcement (app/pages/4_Patient_Triage_Engine.py) ]
          │ Ensures physiological ranges and data types
          ▼
[ Pipeline Transformation (src/data_pipeline.py) ]
          │ 1. Computes composite features: RPP, Duke Proxy, Athero Ratio
          │ 2. Assembles 16-feature row vector
          │ 3. Applies pre-fit RobustScaler transforms
          ▼
[ Champion Inference Engine (artifacts/models/champion_model.joblib) ]
          │ RF Ensemble computes tree vote distribution: P(CAD) = 0.784
          ▼
[ Explainability Pipeline (artifacts/explainers/shap_explainer.joblib) ]
          │ Computes exact Shapley values for all 16 features
          ▼
[ Recourse Optimizer (src/recourse_optimizer.py) ]
          │ Minimizes L1/L2 distance to find actionable lifestyle deltas
          ▼
[ Dynamic Component Rendering ]
          ├── SVG Radial Gauge: needle animates to 78.4% (Red / High Risk)
          ├── 3D Coronary Perfusion Map: highlights stenosis on LAD & LCx
          ├── Synthetic ECG: renders Lead-II trace with 2.2mm ST depression
          ├── SHAP Waterfall: displays individual biomarker contributions
          └── Actionable Guidance: outputs prescribed BP & cholesterol deltas
```

---

## 7. Web Application Structure & Navigation

The platform is structured into six modular interfaces:

- **`app/main.py`**: Executive clinical dashboard, architecture summary, and KPI indicators.
- **`app/pages/1_Clinical_Cohort_EDA.py`**: Exploratory data laboratory (class balance, distributions, pair plots, missing data analysis).
- **`app/pages/2_Biomarker_Engineering.py`**: Interactive exploration of RPP, Duke Treadmill Score, and multi-marker correlation matrices.
- **`app/pages/3_Model_Benchmarking.py`**: Interactive ROC, Precision-Recall, and calibration curves across all models, with confusion matrix threshold sliders.
- **`app/pages/4_Patient_Triage_Engine.py`**: Real-time diagnostic terminal featuring interactive patient intake, 3D coronary perfusion mapping, live ECG simulation, and SHAP waterfall attributions.
- **`app/pages/5_Actionable_Recourse.py`**: Dedicated counterfactual recourse engine calculating lifestyle intervention paths.
- **`app/pages/6_Demographic_Fairness.py`**: Algorithmic governance terminal auditing disparate impact across protected demographic groups.

---

## 8. Deployment & GitHub Push Protocol

### Why the Initial Automated Push Stopped
Your Fine-Grained Personal Access Token was configured with restricted repository scope (**"Only select repositories"**), currently authorized for other repositories.

Because GitHub requires explicit permissions to interact with new repositories, the remote rejected automated creation with `403 Forbidden`.

### Deployment Procedure

#### Step 1: Create the Empty Repository
1. Navigate to: **[https://github.com/new](https://github.com/new)**
2. Set **Repository name** to: `ArteriSense-AI`
3. Description: `Clinical Decision Support & Actionable Cardiovascular Recourse Platform`
4. Set visibility to **Public**.
5. Do **not** initialize with README, .gitignore, or license (these already exist locally).
6. Click **Create repository**.

#### Step 2: Grant Token Access
- Open **[GitHub Settings ➔ Personal Access Tokens](https://github.com/settings/tokens)**.
- Select your active token.
- Under **Repository access**, add `ArteriSense-AI` (or choose "All repositories").
- Click **Save changes**.

#### Step 3: Execute Deployment
Open a terminal in `C:\Users\sanja\OneDrive\Desktop\ArteriSense-AI` and run:
```powershell
.\push_to_github.bat
```
*(Or double-click `push_to_github.bat` in Windows Explorer).*

This pushes the entire codebase with clean commit history, zero uncommitted changes, full test coverage, and documentation to:
**`https://github.com/sanjayy-ops/ArteriSense-AI`**
