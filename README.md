# ArteriSense AI

A clinical decision support prototype for coronary artery disease, built with Python and Streamlit on the UCI Cleveland heart disease dataset (303 patients).

Most heart disease ML projects train a classifier, report accuracy at a 0.5 cutoff, and show a risk score. This project goes a bit further. It picks the decision threshold based on the cost of missing a sick patient, suggests what a patient could change to lower their risk, and checks whether the model treats men and women fairly.

## What it does

**Counterfactual recourse.** Given a high-risk patient, the app searches for the smallest realistic changes to modifiable values (blood pressure, cholesterol, max heart rate, ST depression) that would bring the predicted risk below the threshold. It uses a constrained optimizer (SLSQP). The limits are:

- Resting blood pressure: lower by up to 40 mmHg
- Cholesterol: lower by up to 120 mg/dL
- Max heart rate: raise by up to 35 bpm
- ST depression (oldpeak): lower by up to 3.0 mm

Age, sex, and the number of major vessels (ca) are held fixed, since a patient can't change them.

**Cost-based threshold.** A 0.5 cutoff treats a missed heart attack risk the same as an unnecessary stress test. I weight a false negative as 20 times worse than a false positive, which moves the operating threshold to about 0.28. The app also includes decision curve analysis, where net benefit is calculated as TP/N minus (FP/N) times (threshold / (1 - threshold)).

**3D coronary artery view.** This view maps two inputs onto a 3D model of the heart's arteries. The first is the number of major vessels with at least 50% narrowing on fluoroscopy (ca, 0 to 3). The second is exercise ST depression (oldpeak). The LAD is highlighted when ca is 1 or more, the RCA when ca is 2 or more, and the LCx when ca is 3. An ischemic focus is shown when oldpeak is 1.0 mm or higher. This is a simplified visualization, not an anatomical diagnosis.

**SBAR note and SHAP explanation.** For each patient, the app generates a handoff note in SBAR format (Situation, Background, Assessment, Recommendation) along with a SHAP waterfall plot showing which features pushed the prediction up or down.

**Fairness audit.** Women with heart disease are historically underdiagnosed. The audit compares selection rates between men and women using the four-fifths rule (disparate impact ratio between 0.80 and 1.25) and compares false negative rates by sex, with a target of at least 90% sensitivity for women at the chosen threshold.

**Stress ECG simulator.** This generates a Lead II waveform with P wave, QRS complex, and T wave. ST depression is adjustable in millimeters (1 mm = 0.1 mV), and the slope can be upsloping, flat, or downsloping.

## Results

5-fold stratified cross-validation, stratified on both target and sex:

| Model | CV ROC-AUC | CV Recall | CV F1 | Brier score | Test ROC-AUC | Test Recall |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest (used in the app) | 0.902 ± 0.024 | 83.6% ± 4.1% | 0.865 | 0.118 | 0.895 | 82.1% |
| XGBoost | 0.898 ± 0.027 | 81.9% ± 3.8% | 0.854 | 0.126 | 0.891 | 82.1% |
| Logistic Regression (calibrated) | 0.887 ± 0.031 | 80.4% ± 4.5% | 0.832 | 0.134 | 0.866 | 75.0% |

With only 303 patients, these numbers have wide error bars and shouldn't be read as clinical performance.

## Project structure

```
ArteriSense-AI/
├── app/
│   ├── components/
│   │   ├── arterisense_visualizer.py   # 3D coronary artery map
│   │   ├── metric_cards.py             # risk gauge and styling
│   │   └── sbar_report_generator.py    # SBAR note generator
│   ├── pages/
│   │   ├── 1_Clinical_Cohort_EDA.py
│   │   ├── 2_Biomarker_Engineering.py
│   │   ├── 3_Model_Benchmarking.py
│   │   ├── 4_Patient_Triage_Engine.py
│   │   ├── 5_Actionable_Recourse.py
│   │   └── 6_Demographic_Fairness.py
│   └── main.py
├── artifacts/                          # trained models, scalers, SHAP explainer, metrics
├── data/
│   ├── raw/heart.csv
│   └── processed/cleaned_heart.csv
├── src/
│   ├── cost_utility_solver.py          # cost-weighted threshold and decision curves
│   ├── data_pipeline.py                # cleaning, KNN imputation, engineered ratios
│   ├── ecg_synthesizer.py
│   ├── fairness_auditor.py
│   ├── model_engine.py                 # training and cross-validation
│   └── recourse_optimizer.py
├── tests/
│   ├── test_pipeline.py
│   └── test_recourse.py
├── requirements.txt
├── run_app.bat                         # Windows launcher
└── README.md
```

## Getting started

Clone the repo:

```
git clone https://github.com/sanjayy-ops/ArteriSense-AI.git
cd ArteriSense-AI
```

Create a virtual environment and install dependencies:

```
python -m venv venv
venv\Scripts\activate        # on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Run the tests:

```
python -m pytest tests -v
```

Start the app:

```
streamlit run app/main.py
```

On Windows you can also double-click `run_app.bat`.

## Disclaimer

This is a research and learning prototype, not a medical device. It has not been clinically validated and should not be used to make real medical decisions.
---


