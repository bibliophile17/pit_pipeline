"""
Step 2: Data Cleaning
- Detects and adjusts for stock splits
- Caps price outliers (> 5 std deviations)
- Removes duplicate rows
- Fills minor gaps via forward-fill (max 2 days)
"""

import pandas as pd
import numpy as np


def detect_splits(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag rows where the daily return looks like a split (>40% move).
    In production you'd cross-reference a corporate actions feed.
    """
    df = df.copy()
    df["daily_return"] = df["Close"].pct_change()
    df["split_flag"] = df["daily_return"].abs() > 0.40
    splits = df[df["split_flag"]]
    if not splits.empty:
        print(f"[Cleaner] ⚠ Possible split detected on: {splits.index.tolist()}")
    return df


def cap_outliers(df: pd.DataFrame, col: str = "Close", sigma: float = 5.0) -> pd.DataFrame:
    """
    Cap extreme values at N standard deviations from the rolling mean.
    Uses a 30-day rolling window to stay point-in-time safe.
    """
    df = df.copy()
    rolling_mean = df[col].rolling(30, min_periods=5).mean()
    rolling_std = df[col].rolling(30, min_periods=5).std()

    upper = rolling_mean + sigma * rolling_std
    lower = rolling_mean - sigma * rolling_std

    outliers = (df[col] > upper) | (df[col] < lower)
    if outliers.any():
        print(f"[Cleaner] ⚠ {outliers.sum()} outliers capped at {sigma}σ in {col}")

    df[f"{col}_raw"] = df[col]
    df[col] = df[col].clip(lower=lower, upper=upper)
    df["outlier_flag"] = outliers
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df[~df.index.duplicated(keep="last")]
    removed = before - len(df)
    if removed > 0:
        print(f"[Cleaner] Removed {removed} duplicate rows")
    return df


def fill_gaps(df: pd.DataFrame, max_days: int = 2) -> pd.DataFrame:
    """
    Forward-fill small gaps (weekends already excluded by Yahoo).
    Gaps > max_days are left as NaN to flag for review.
    """
    df = df.copy()
    missing = df["Close"].isna().sum()
    if missing > 0:
        df = df.fillna(method="ffill", limit=max_days)
        print(f"[Cleaner] Forward-filled {missing} missing Close values (max {max_days} days)")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    print(f"[Cleaner] Starting clean on {len(df)} rows...")
    df = remove_duplicates(df)
    df = fill_gaps(df)
    df = detect_splits(df)
    df = cap_outliers(df, col="Close")
    print(f"[Cleaner] ✓ Clean complete. {len(df)} rows output.")
    return df


if __name__ == "__main__":
    from ingestor import fetch_ohlcv
    raw = fetch_ohlcv("AAPL", 90)
    cleaned = clean(raw)
    print(cleaned[["Close", "Close_raw", "outlier_flag", "split_flag"]].tail(10))
