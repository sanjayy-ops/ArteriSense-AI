"""
ArteriSense AI: Clinical Decision Support & Actionable Cardiovascular Recourse Platform
Module: src/data_pipeline.py
Description: Clinical data validation, biological zero handling, MICE imputation, and feature preparation.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import KNNImputer

DATA_RAW_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "heart.csv")
DATA_PROCESSED_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "cleaned_heart.csv")
ARTIFACTS_SCALER_PATH = os.path.join(os.path.dirname(__file__), "..", "artifacts", "scalers", "robust_scaler.joblib")
ARTIFACTS_META_PATH = os.path.join(os.path.dirname(__file__), "..", "artifacts", "scalers", "feature_metadata.json")

# Clinical Column Definitions
NUMERIC_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_FEATURES = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
ENGINEERED_FEATURES = ['rpp', 'duke_proxy', 'chol_age_ratio']
ALL_FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ENGINEERED_FEATURES
TARGET_COL = 'target'


def load_raw_dataset(filepath=None):
    """Loads raw UCI Cleveland heart disease CSV and applies initial integrity checks."""
    path = filepath or DATA_RAW_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Raw dataset not found at {path}")
    
    df = pd.read_csv(path)
    
    # Standardize column names
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Ensure target is binary (0: No disease, 1: Heart disease)
    if df[TARGET_COL].max() > 1:
        df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)
    elif 'oldpeak' in df.columns:
        # Detect inverted target in Kaggle CSV (where 0 had severe ST depression and 1 was healthy)
        mean_oldpeak_0 = df[df[TARGET_COL] == 0]['oldpeak'].mean()
        mean_oldpeak_1 = df[df[TARGET_COL] == 1]['oldpeak'].mean()
        if mean_oldpeak_0 > mean_oldpeak_1:
            # Invert so 1 = CAD Disease (High Ischemia) and 0 = Healthy
            df[TARGET_COL] = 1 - df[TARGET_COL]
        
    return df


def load_and_clean_data(filepath=None):
    """Convenience pipeline function: loads raw CSV, imputes zeroes, and engineers biomarkers."""
    df_raw = load_raw_dataset(filepath)
    df_clean = clean_biological_zeroes_and_impute(df_raw)
    df_engineered = engineer_clinical_biomarkers(df_clean)
    return df_engineered


def clean_biological_zeroes_and_impute(df):
    """
    Identifies and handles biologically implausible values (e.g. resting BP or Chol <= 0).
    Uses KNN-based multivariate imputation for missing values in ca, thal, or flagged zeroes.
    """
    df_clean = df.copy()
    
    # 1. Flag biologically impossible zeroes in blood pressure and cholesterol
    if 'trestbps' in df_clean.columns:
        df_clean.loc[df_clean['trestbps'] <= 40, 'trestbps'] = np.nan
    if 'chol' in df_clean.columns:
        df_clean.loc[df_clean['chol'] <= 50, 'chol'] = np.nan
        
    # 2. Check for string '?' or sentinel missing values
    df_clean = df_clean.replace('?', np.nan)
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
    # 3. Multivariate KNN Imputation (k=5)
    imputer = KNNImputer(n_neighbors=5, weights='distance')
    imputed_arr = imputer.fit_transform(df_clean)
    df_imputed = pd.DataFrame(imputed_arr, columns=df_clean.columns)
    
    # Re-cast discrete/categorical variables to integers
    discrete_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal', TARGET_COL]
    for col in discrete_cols:
        if col in df_imputed.columns:
            df_imputed[col] = df_imputed[col].round().astype(int)
            
    return df_imputed


def engineer_clinical_biomarkers(df):
    """
    Synthesizes clinical risk indices:
    1. Rate-Pressure Product (RPP): thalach * trestbps / 100
       (Indicator of myocardial oxygen consumption demand)
    2. Duke Treadmill Score Proxy: thalach - (5 * oldpeak) - (4 * exang)
       (Validated cardiology prognostic metric)
    3. Cholesterol-to-Age Metabolic Ratio: chol / age
    """
    df_feat = df.copy()
    
    # Rate-Pressure Product (RPP)
    df_feat['rpp'] = (df_feat['thalach'] * df_feat['trestbps']) / 100.0
    
    # Duke Treadmill Score Proxy
    df_feat['duke_proxy'] = df_feat['thalach'] - (5.0 * df_feat['oldpeak']) - (4.0 * df_feat['exang'])
    
    # Cholesterol / Age ratio
    df_feat['chol_age_ratio'] = df_feat['chol'] / np.maximum(df_feat['age'], 1.0)
    
    return df_feat


def run_pipeline(save_artifacts=True):
    """
    Executes full data ingestion, cleaning, feature engineering, and train/test splitting.
    Serializes fitted scalers and metadata for production inference.
    """
    # 1. Load Raw
    df_raw = load_raw_dataset()
    print(f"Loaded raw dataset with {len(df_raw)} records and {len(df_raw.columns)} features.")
    
    # 2. Clean & Impute
    df_clean = clean_biological_zeroes_and_impute(df_raw)
    
    # 3. Feature Engineering
    df_engineered = engineer_clinical_biomarkers(df_clean)
    
    # 4. Save Processed Dataset
    if save_artifacts:
        os.makedirs(os.path.dirname(DATA_PROCESSED_PATH), exist_ok=True)
        df_engineered.to_csv(DATA_PROCESSED_PATH, index=False)
        print(f"Saved processed dataset to {DATA_PROCESSED_PATH}")
        
    # 5. Stratified 80/20 Train-Test Split (stratified on target and sex)
    X = df_engineered.drop(columns=[TARGET_COL])
    y = df_engineered[TARGET_COL]
    
    # Create combined stratification key
    strat_key = y.astype(str) + "_" + df_engineered['sex'].astype(str)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strat_key
    )
    
    # 6. Fit Robust Scaler on continuous numeric features
    cols_to_scale = NUMERIC_FEATURES + ENGINEERED_FEATURES
    scaler = RobustScaler()
    scaler.fit(X_train[cols_to_scale])
    
    if save_artifacts:
        os.makedirs(os.path.dirname(ARTIFACTS_SCALER_PATH), exist_ok=True)
        joblib.dump(scaler, ARTIFACTS_SCALER_PATH)
        
        # Save feature metadata
        meta = {
            'numeric_features': NUMERIC_FEATURES,
            'categorical_features': CATEGORICAL_FEATURES,
            'engineered_features': ENGINEERED_FEATURES,
            'cols_to_scale': cols_to_scale,
            'all_feature_cols': list(X.columns),
            'target_col': TARGET_COL,
            'n_train': len(X_train),
            'n_test': len(X_test),
            'prevalence_train': float(y_train.mean()),
            'prevalence_test': float(y_test.mean())
        }
        with open(ARTIFACTS_META_PATH, 'w') as f:
            json.dump(meta, f, indent=2)
        print(f"Serialized scaler and metadata to artifacts.")
        
    return X_train, X_test, y_train, y_test, scaler


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, scaler = run_pipeline(save_artifacts=True)
    print(f"Pipeline executed successfully! Train: {X_train.shape}, Test: {X_test.shape}")
