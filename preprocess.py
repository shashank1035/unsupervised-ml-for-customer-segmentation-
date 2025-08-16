"""
Preprocessing utilities for the credit card dataset:
- load_data: reads the Excel file from UCI (header at row 1)
- clean: drop duplicates/unnamed, rename columns
- select features: numeric features useful for segmentation
- remove_outliers_iqr: optional
- scale_features: StandardScaler
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

# Default numeric features chosen for segmentation
DEFAULT_FEATURES = [
    "LIMIT_BAL",
    "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
    "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6",
    # Payment status history (PAY_0..PAY_6) are ordinal and may help segmentation
    "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"
]

def load_data(path):
    # The UCI excel file has column names on the second row (header=1)
    df = pd.read_excel(path, header=1, engine='xlrd')
    # Standardize column names
    df.columns = [str(c).strip() for c in df.columns]
    return df

def basic_clean(df):
    df = df.copy()
    # drop fully empty rows
    df = df.dropna(how="all")
    # drop unnamed columns that sometimes appear
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    # drop duplicates
    df = df.drop_duplicates().reset_index(drop=True)
    return df

def select_features(df, features=None):
    if features is None:
        features = DEFAULT_FEATURES
    available = [f for f in features if f in df.columns]
    X = df[available].copy()
    return X, available

def remove_outliers_iqr(df, features, multiplier=1.5):
    df = df.copy()
    mask = np.ones(len(df), dtype=bool)
    for feat in features:
        if feat not in df.columns:
            continue
        q1 = df[feat].quantile(0.25)
        q3 = df[feat].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        mask &= (df[feat] >= lower) & (df[feat] <= upper)
    return df.loc[mask].reset_index(drop=True), mask

def scale_features(df, features, scaler=None, fit=True):
    df = df.copy()
    X = df[features].astype(float).values
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        Xs = scaler.fit_transform(X)
    else:
        Xs = scaler.transform(X)
    # return scaled array and the scaler
    return Xs, scaler

def save_scaler(scaler, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)