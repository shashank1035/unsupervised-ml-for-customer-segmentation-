#!/usr/bin/env python3
"""
Download the UCI "Default of Credit Card Clients" dataset (Excel) to data/raw/.
"""
import os
from pathlib import Path
import requests

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPATH = DATA_DIR / "credit_card_clients.xls"

MIRRORS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00350/default%20of%20credit%20card%20clients.xls",
    # fallback mirror (GitHub raw copy)
    "https://raw.githubusercontent.com/selva86/datasets/master/credit_card_clients.xls",
]

def download(url: str, outpath: Path, chunk_size=1024):
    resp = requests.get(url, stream=True, timeout=20)
    resp.raise_for_status()
    with open(outpath, "wb") as fh:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                fh.write(chunk)
    return outpath

def main():
    if OUTPATH.exists():
        print(f"[download_data] File already exists at {OUTPATH}")
        return OUTPATH
    last_err = None
    for url in MIRRORS:
        try:
            print(f"[download_data] Attempting download from: {url}")
            download(url, OUTPATH)
            print(f"[download_data] Downloaded data to: {OUTPATH}")
            return OUTPATH
        except Exception as e:
            print(f"[download_data] Failed to download from {url}: {e}")
            last_err = e
    raise RuntimeError(f"All download attempts failed. Last error: {last_err}")

if __name__ == "__main__":
    main()