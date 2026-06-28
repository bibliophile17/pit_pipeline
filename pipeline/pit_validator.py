"""
Step 3: Point-in-Time (PIT) Validator
The most important module. Ensures no look-ahead bias.

Core rule:
  When querying data AS OF date T,
  only rows where known_on <= T are visible.

Without this: your backtest uses restated earnings, revised prices,
or index compositions that weren't available on the actual trading date.
This makes backtests look far better than reality.
"""

import pandas as pd
from datetime import datetime
from typing import Optional


def pit_query(df: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """
    THE KEY FUNCTION.

    Returns only rows that were 'known' on or before as_of date.
    This is what makes a dataset point-in-time safe.

    Args:
        df: DataFrame with a 'known_on' column
        as_of: date string e.g. '2024-06-01'

    Returns:
        Filtered DataFrame — only data visible on as_of date
    """
    as_of_dt = pd.Timestamp(as_of)

    if "known_on" not in df.columns:
        raise ValueError("DataFrame missing 'known_on' column. Run ingestor first.")

    mask = pd.to_datetime(df["known_on"]) <= as_of_dt
    filtered = df[mask].copy()

    leaked = len(df) - len(filtered)
    if leaked > 0:
        print(f"[PIT] ⚠ Blocked {leaked} future rows (look-ahead prevented) as of {as_of}")
    else:
        print(f"[PIT] ✓ No violations. {len(filtered)} rows available as of {as_of}")

    return filtered


def scan_violations(df: pd.DataFrame, query_date: str) -> pd.DataFrame:
    """
    Scan a dataset and return rows that would cause look-ahead bias
    if they were included in a query as of query_date.
    """
    query_dt = pd.Timestamp(query_date)
    future_rows = df[pd.to_datetime(df["known_on"]) > query_dt].copy()
    future_rows["violation_days"] = (
        pd.to_datetime(future_rows["known_on"]) - query_dt
    ).dt.days
    return future_rows


def build_pit_history(df: pd.DataFrame, date_range: pd.DatetimeIndex) -> dict:
    """
    Build a dict of snapshots: for each date, what data was available?
    This is how you generate a proper backtest dataset.

    Returns: {date_str: filtered_dataframe}
    """
    snapshots = {}
    for dt in date_range:
        as_of = dt.strftime("%Y-%m-%d")
        snapshots[as_of] = pit_query(df, as_of)
    return snapshots


def demonstrate_pit_bias(df: pd.DataFrame):
    """
    Show the difference in available data with and without PIT filtering.
    """
    print("\n" + "="*55)
    print("  PIT BIAS DEMONSTRATION")
    print("="*55)

    # Pick a date in the middle of the dataset
    mid_date = df.index[len(df)//2].strftime("%Y-%m-%d")
    print(f"\nQuery date (simulated trading day): {mid_date}")

    print("\n[WITHOUT PIT] — naive query, all rows visible:")
    print(f"  Rows available: {len(df)}")
    print(f"  Latest known_on: {df['known_on'].max().strftime('%Y-%m-%d')}")

    print(f"\n[WITH PIT] — only data known on {mid_date}:")
    pit_df = pit_query(df, mid_date)
    print(f"  Rows available: {len(pit_df)}")
    if not pit_df.empty:
        print(f"  Latest known_on: {pit_df['known_on'].max().strftime('%Y-%m-%d')}")

    blocked = len(df) - len(pit_df)
    print(f"\n  Look-ahead rows blocked: {blocked}")
    print("="*55 + "\n")


if __name__ == "__main__":
    from ingestor import fetch_ohlcv
    from cleaner import clean

    df = fetch_ohlcv("MSFT", 90)
    df = clean(df)

    demonstrate_pit_bias(df)

    # Example: what was available on a specific past date?
    past_date = "2024-09-01"
    available = pit_query(df, past_date)
    print(f"Rows available as of {past_date}: {len(available)}")
    print(available[["Close", "Volume", "known_on"]].tail())
