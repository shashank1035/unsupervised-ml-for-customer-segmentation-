"""
Simple EDA: distributions, correlation heatmap, save dataframes
"""
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

RESULTS_FIG = Path(__file__).resolve().parents[1] / "results" / "figures"
RESULTS_FIG.mkdir(parents=True, exist_ok=True)
RESULTS_TABLES = Path(__file__).resolve().parents[1] / "results" / "tables"
RESULTS_TABLES.mkdir(parents=True, exist_ok=True)

def plot_distributions(df, features, outdir=RESULTS_FIG):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for feat in features:
        plt.figure(figsize=(6,4))
        sns.histplot(df[feat].dropna(), kde=True, bins=30)
        plt.title(f"Distribution: {feat}")
        plt.tight_layout()
        outpath = outdir / f"dist_{feat}.png"
        plt.savefig(outpath)
        plt.close()
        print(f"[EDA] Saved {outpath}")

def plot_correlation_heatmap(df, features, outpath=None):
    if outpath is None:
        outpath = RESULTS_FIG / "correlation_heatmap.png"
    corr = df[features].corr()
    plt.figure(figsize=(10,8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()
    print(f"[EDA] Saved {outpath}")

def save_dataframe(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[EDA] Saved dataframe to {path}")