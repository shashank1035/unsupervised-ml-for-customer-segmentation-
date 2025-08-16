#!/usr/bin/env python3
"""
Orchestrator: download -> preprocess -> eda -> clustering -> save outputs
"""
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

from data.download_data import main as download_main
from src.preprocess import load_data, basic_clean, select_features, remove_outliers_iqr, scale_features, save_scaler
from src.eda import plot_distributions, plot_correlation_heatmap, save_dataframe
from src.clustering import pick_k_with_kelbow, fit_kmeans, evaluate_silhouette, pca_plot_2d, save_model, save_clustered_table

RESULTS = Path(__file__).resolve().parent / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

def main():
    print("[run_all] Starting pipeline")

    # 1) Download
    raw_path = download_main()

    # 2) Load
    df = load_data(raw_path)
    df = basic_clean(df)
    print(f"[run_all] Loaded data shape: {df.shape}")

    # Save raw snapshot
    save_dataframe(df, RESULTS / "tables" / "raw_credit_card_clients.csv")

    # 3) Select features for segmentation
    X_df, features = select_features(df)
    print(f"[run_all] Features used for segmentation ({len(features)}): {features}")

    # 4) Optional outlier removal
    X_no_out, mask = remove_outliers_iqr(X_df, features, multiplier=1.5)
    removed = len(X_df) - len(X_no_out)
    print(f"[run_all] Removed {removed} outliers by IQR across features")

    # 5) EDA on the subset used
    plot_distributions(X_no_out, features)
    plot_correlation_heatmap(X_no_out, features)

    # 6) Scale features
    X_scaled, scaler = scale_features(X_no_out, features, scaler=None, fit=True)
    save_scaler(scaler, RESULTS / "models" / "scaler.joblib")

    # 7) Use KElbowVisualizer to pick K (silhouette)
    try:
        best_k, kelbow_path = pick_k_with_kelbow(X_scaled, k_range=(2,10), metric='silhouette', random_state=0)
        print(f"[run_all] KElbowVisualizer suggested K = {best_k}")
        if best_k is None:
            # fallback to 4
            best_k = 4
            print("[run_all] fallback: setting best_k = 4")
    except Exception as e:
        print(f"[run_all] KElbowVisualizer failed: {e}")
        best_k = 4
        kelbow_path = ""
        print("[run_all] fallback: setting best_k = 4")

    # 8) Fit KMeans
    km_model, labels = fit_kmeans(X_scaled, n_clusters=best_k, random_state=0)
    save_model(km_model, RESULTS / "models" / "kmeans_model.joblib")

    # 9) Evaluate
    sil = evaluate_silhouette(X_scaled, labels)
    print(f"[run_all] Silhouette score for K={best_k}: {sil:.4f}")

    # 10) PCA plot
    pca_df, pca_obj, pca_path = pca_plot_2d(X_scaled, labels, outpath=RESULTS / "figures" / "pca_clusters.png")

    # 11) Save clustered dataframe (original rows that remained after outlier removal)
    # Reconstruct a df with original columns, filtered by mask used in remove_outliers_iqr
    # mask is a boolean array relative to X_df; find indices
    df_filtered = df.loc[X_df.index[mask]].reset_index(drop=True)
    clustered = save_clustered_table(df_filtered, labels, RESULTS / "tables" / "credit_card_clients_clustered.csv")

    # 12) Save cluster summary stats
    summary = clustered.groupby("cluster").agg({
        "LIMIT_BAL": ["count","mean","median"],
        **{f: "mean" for f in features if f != "LIMIT_BAL"}
    }).round(2)
    summary.columns = ["_".join(col).strip() for col in summary.columns.values]
    summary_path = RESULTS / "tables" / "cluster_summary.csv"
    summary.to_csv(summary_path)
    print(f"[run_all] Saved cluster summary to {summary_path}")

    print("[run_all] Pipeline finished. Check results/ for figures, models, and tables.")

if __name__ == "__main__":
    main()