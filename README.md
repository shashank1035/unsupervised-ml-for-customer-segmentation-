```markdown
# Credit Card Customer Segmentation — End-to-End (K-Means + KElbowVisualizer)

This repository runs an end-to-end market segmentation pipeline on the UCI "Default of Credit Card Clients" dataset and uses K-Means clustering. It uses Yellowbrick's KElbowVisualizer to choose the number of clusters (silhouette metric), evaluates clusters with silhouette score, and produces PCA 2D visualizations and summary tables.

How to run
1. (Optional) Create and activate a virtual environment:
   - python -m venv venv
   - source venv/bin/activate  (Linux/macOS) or venv\Scripts\activate (Windows)

2. Install dependencies:
   - pip install -r requirements.txt

3. Run the whole pipeline:
   - python run_all.py

What the pipeline does
- Downloads the raw dataset to data/raw/.
- Loads and cleans the data, selects numeric features suitable for segmentation (limit balance, bill amounts, pay amounts, payment history).
- Performs exploratory plots (distributions, correlation heatmap).
- Uses KElbowVisualizer (silhouette) to suggest K.
- Fits KMeans with the chosen K, computes silhouette score, saves cluster labels and summary statistics.
- Saves plots, model (joblib), and CSV outputs to results/.

Results
- results/figures/: distribution plots, heatmap, elbow/silhouette charts, PCA cluster plot.
- results/models/: saved KMeans model and scaler.
- results/tables/: original+labels CSV and cluster summary CSV.

Notes
- The dataset is public at the UCI ML Repository. The downloader saves the Excel file and reads it using pandas.
- You can adjust feature selection, range of K, outlier filtering, or enable PCA dimensionality reduction in the code.
```