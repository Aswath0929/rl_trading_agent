"""
download_data.py — Fetch historical stock data using yfinance
-------------------------------------------------------------
Run this once before training.
Saves train/test CSVs to the data/ folder.
"""

import yfinance as yf
import pandas as pd
from pathlib import Path

# ── Config ─────────────────────────────────────────────────────────────────
TICKER      = "AAPL"
TRAIN_START = "2015-01-01"
TRAIN_END   = "2022-12-31"
TEST_START  = "2023-01-01"
TEST_END    = "2024-12-31"
DATA_DIR    = Path("data")
# ───────────────────────────────────────────────────────────────────────────


def download_and_save():
    DATA_DIR.mkdir(exist_ok=True)

    print(f"Downloading {TICKER} data...")
    df = yf.download(TICKER, start=TRAIN_START, end=TEST_END, auto_adjust=True)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.columns = ["Open", "High", "Low", "Close", "Volume"]   # flatten MultiIndex if present

    train_df = df.loc[TRAIN_START:TRAIN_END]
    test_df  = df.loc[TEST_START:TEST_END]

    train_path = DATA_DIR / f"{TICKER}_train.csv"
    test_path  = DATA_DIR / f"{TICKER}_test.csv"

    train_df.to_csv(train_path)
    test_df.to_csv(test_path)

    print(f"  Train: {len(train_df)} rows  → {train_path}")
    print(f"  Test : {len(test_df)}  rows  → {test_path}")
    print("Done!")


if __name__ == "__main__":
    download_and_save()
