#!/usr/bin/env python3
# run_colab.py
# End-to-end credit card customer segmentation (UCI dataset) for Colab or local use.
# Saves results in ./results and prints summary to stdout.

import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

# Yellowbrick
from yellowbrick.cluster import KElbowVisualizer

# Directories
ROOT = Path.cwd()
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"
TABLE_DIR = RESULTS_DIR / "tables"

for d in (DATA_DIR, FIG_DIR, MODEL_DIR, TABLE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Download dataset (UCI Default of Credit Card Clients)
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls"
OUTPATH = DATA_DIR / "credit_card_clients.xls"

def download(url, outpath):
    if outpath.exists():
        print(f"[download] Already exists: {outpath}")
        return outpath
    print(f"[download] Downloading {url} ...")
    r = requests.get(url, stream=True, timeout=30)
    r.raise_for_status()
    with open(outpath, "wb") as fh:
        for chunk in r.iter_content(1024):
            if chunk:
                fh.write(chunk)
    print(f"[download] Saved to {outpath}")
    return outpath

def load_data(path):
    # header=1: second row has column names in this Excel file
    df = pd.read_excel(path, header=1, engine="xlrd")
    df.columns = [str(c).strip() for c in df.columns]
    return df

def basic_clean(df):
    df = df.dropna(how="all")
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.drop_duplicates().reset_index(drop=True)
    return df

# Feature selection for segmentation
SEG_FEATURES = [
    "LIMIT_BAL",
    "BILL_AMT1","BILL_AMT2","BILL_AMT3","BILL_AMT4","BILL_AMT5","BILL_AMT6",
    "PAY_AMT1","PAY_AMT2","PAY_AMT3","PAY_AMT4","PAY_AMT5","PAY_AMT6",
    "PAY_0","PAY_2","PAY_3","PAY_4","PAY_5","PAY_6"
]

def select_features(df, features):
    available = [f for f in features if f in df.columns]
    return df[available].copy(), available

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

def scale_features(X_df, features):
    X = X_df[features].astype(float).values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    return Xs, scaler

def plot_distributions(df, features, outdir):
    for feat in features:
        plt.figure(figsize=(6,4))
        sns.histplot(df[feat].dropna(), kde=True, bins=30)
        plt.title(f"Distribution: {feat}")
        plt.tight_layout()
        path = outdir / f"dist_{feat}.png"
        plt.savefig(path)
        plt.close()

def plot_correlation_heatmap(df, features, outpath):
    corr = df[features].corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def pick_k_with_kelbow(X, k_min=2, k_max=10, metric="silhouette"):
    model = KMeans(n_init=10, random_state=0)
    viz = KElbowVisualizer(model, k=list(range(k_min, k_max+1)), metric=metric, timings=False)
    viz.fit(X)
    return viz.elbow_value_, viz

def pca_plot_2d(X, labels, outpath):
    pca = PCA(n_components=2, random_state=0)
    pcs = pca.fit_transform(X)
    dfp = pd.DataFrame({"PC1": pcs[:,0], "PC2": pcs[:,1], "cluster": labels})
    plt.figure(figsize=(8,6))
    sns.scatterplot(data=dfp, x="PC1", y="PC2", hue="cluster", palette="tab10", s=40, legend="brief")
    plt.title("PCA 2D Cluster Plot")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    return pca

def save_clustered_table(df_original, mask_indices, labels, path):
    # mask_indices corresponds to rows kept from the selected features, so align with original df index
    df_filtered = df_original.loc[mask_indices].reset_index(drop=True).copy()
    df_filtered["cluster"] = labels
    df_filtered.to_csv(path, index=False)
    return df_filtered

def main():
    print("[main] Start pipeline")
    download(URL, OUTPATH)
    df = load_data(OUTPATH)
    df = basic_clean(df)
    print(f"[main] Loaded data shape: {df.shape}")

    # Save raw snapshot
    df.to_csv(RESULTS_DIR / "tables" / "raw_credit_card_clients.csv", index=False)

    # Select features
    X_df, features = select_features(df, SEG_FEATURES)
    print(f"[main] Features used ({len(features)}): {features}")

    # Outlier removal
    X_no_out, mask = remove_outliers_iqr(X_df, features, multiplier=1.5)
    removed = len(X_df) - len(X_no_out)
    print(f"[main] Removed {removed} rows by IQR outlier removal")

    # EDA
    plot_distributions(X_no_out, features, FIG_DIR)
    plot_correlation_heatmap(X_no_out, features, FIG_DIR / "correlation_heatmap.png")
    print(f"[main] Saved distribution plots and correlation heatmap to {FIG_DIR}")

    # Scaling
    X_scaled, scaler = scale_features(X_no_out, features)
    joblib.dump(scaler, MODEL_DIR / "scaler.joblib")

    # Pick K using Yellowbrick KElbowVisualizer
    try:
        best_k, viz = pick_k_with_kelbow(X_scaled, k_min=2, k_max=10, metric="silhouette")
        # save viz figure
        viz.ax_.figure.savefig(FIG_DIR / "k_elbow_visualizer.png")
        print(f"[main] KElbowVisualizer suggested K = {best_k}")
        if best_k is None:
            best_k = 4
            print("[main] fallback to K=4")
    except Exception as e:
        print(f"[main] KElbowVisualizer failed: {e}")
        best_k = 4

    # Fit KMeans
    km = KMeans(n_clusters=best_k, n_init=50, random_state=0)
    labels = km.fit_predict(X_scaled)
    joblib.dump(km, MODEL_DIR / "kmeans_model.joblib")

    # Evaluate silhouette
    sil = silhouette_score(X_scaled, labels)
    print(f"[main] Silhouette score for K={best_k}: {sil:.4f}")

    # PCA plot
    pca = pca_plot_2d(X_scaled, labels, FIG_DIR / "pca_clusters.png")
    print(f"[main] Saved PCA cluster plot to {FIG_DIR / 'pca_clusters.png'}")

    # Save clustered table (aligning mask with original df indices)
    # mask is computed on X_df; find original indices that were kept
    kept_indices = X_df.index[mask]
    clustered_df = save_clustered_table(df, kept_indices, labels, TABLE_DIR / "credit_card_clients_clustered.csv")
    print(f"[main] Saved clustered table to {TABLE_DIR / 'credit_card_clients_clustered.csv'}")

    # Cluster summary
    agg_dict = {"LIMIT_BAL": ["count", "mean", "median"]}
    for f in features:
        if f != "LIMIT_BAL":
            agg_dict[f] = "mean"
    summary = clustered_df.groupby("cluster").agg(agg_dict).round(2)
    # flatten columns
    summary.columns = ["_".join(map(str, col)).strip() for col in summary.columns.values]
    summary_path = TABLE_DIR / "cluster_summary.csv"
    summary.to_csv(summary_path)
    print(f"[main] Saved cluster summary to {summary_path}")

    # Print brief cluster counts and top feature means
    print("\n[main] Cluster counts:")
    print(clustered_df["cluster"].value_counts().sort_index())
    print("\n[main] Cluster summary (LIMIT_BAL mean, BILL_AMT1 mean, PAY_AMT1 mean):")
    sample_summary = clustered_df.groupby("cluster").agg({
        "LIMIT_BAL": "mean",
        "BILL_AMT1": "mean",
        "PAY_AMT1": "mean"
    }).round(2)
    print(sample_summary)

    print("\n[main] Pipeline finished. Check ./results for outputs.")

if __name__ == "__main__":
    main()