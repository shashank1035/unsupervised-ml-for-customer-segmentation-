"""
Clustering: uses Yellowbrick KElbowVisualizer to pick K (silhouette),
fits KMeans, computes silhouette score, creates PCA scatter plot, saves model & tables.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

# Yellowbrick
from yellowbrick.cluster import KElbowVisualizer

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"
TABLE_DIR = RESULTS_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

def pick_k_with_kelbow(X, k_range=(2,10), metric='silhouette', random_state=0, outpath=None):
    model = KMeans(random_state=random_state, n_init=10)
    visualizer = KElbowVisualizer(model, k=list(range(k_range[0], k_range[1]+1)), metric=metric, timings=False)
    visualizer.fit(X)
    # save plot
    if outpath is None:
        outpath = FIG_DIR / "k_elbow_visualizer.png"
    visualizer.ax_.figure.savefig(outpath)
    print(f"[Clustering] Saved KElbowVisualizer plot to {outpath}")
    return visualizer.elbow_value_, str(outpath)

def fit_kmeans(X, n_clusters, random_state=0):
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=50)
    labels = km.fit_predict(X)
    return km, labels

def evaluate_silhouette(X, labels):
    try:
        score = silhouette_score(X, labels)
    except Exception:
        score = float("nan")
    return score

def pca_plot_2d(X, labels, outpath=None, title="PCA 2D Cluster Plot"):
    pca = PCA(n_components=2, random_state=0)
    pcs = pca.fit_transform(X)
    df = pd.DataFrame({"PC1": pcs[:,0], "PC2": pcs[:,1], "cluster": labels})
    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df, x="PC1", y="PC2", hue="cluster", palette="tab10", s=40, legend="full")
    plt.title(title)
    plt.tight_layout()
    if outpath is None:
        outpath = FIG_DIR / "pca_clusters.png"
    plt.savefig(outpath)
    plt.close()
    print(f"[Clustering] Saved PCA cluster plot to {outpath}")
    return df, pca, str(outpath)

def save_model(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    print(f"[Clustering] Saved model to {path}")

def save_clustered_table(df_original, labels, path):
    df = df_original.copy()
    df['cluster'] = labels
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[Clustering] Saved clustered table to {path}")
    return df