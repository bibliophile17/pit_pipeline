"""
Step 4: Signal Computation
Computes cross-sectional alpha signals on PIT-clean data.

Signals:
  - Momentum (1m, 3m, 6m, 12m returns)
  - Value (P/E, P/B estimated from price + EPS)
  - Quality (return on equity proxy, volatility)
  - Z-score normalization (cross-sectional rank)
"""

import pandas as pd
import numpy as np
from typing import Dict


# Momentum 

def momentum(df: pd.DataFrame, months: int = 3) -> pd.Series:
    """
    Trailing return over N months, skipping the last month
    (standard in academic literature to avoid short-term reversal).
    """
    trading_days = months * 21
    skip = 21  # skip last month

    if len(df) < trading_days + skip:
        return pd.Series(dtype=float)

    end_price = df["Close"].iloc[-(skip + 1)]
    start_price = df["Close"].iloc[-(trading_days + skip)]

    return (end_price - start_price) / start_price


def rolling_momentum(df: pd.DataFrame, months: int = 3) -> pd.Series:
    """Rolling momentum for each row — useful for time-series charts."""
    window = months * 21
    return df["Close"].pct_change(periods=window).rename(f"mom_{months}m")


# Volatility 

def realized_vol(df: pd.DataFrame, window: int = 21) -> pd.Series:
    """Annualized realized volatility over rolling window."""
    returns = df["Close"].pct_change()
    return (returns.rolling(window).std() * np.sqrt(252)).rename("realized_vol")


# Value proxy 

def price_to_52w_high(df: pd.DataFrame) -> pd.Series:
    """
    Distance from 52-week high — a simple value/momentum hybrid signal.
    Lower ratio = more 'value-like' (beaten down).
    """
    high_52w = df["Close"].rolling(252, min_periods=50).max()
    return (df["Close"] / high_52w).rename("pct_of_52w_high")


# Normalization 

def cross_sectional_zscore(series: pd.Series) -> pd.Series:
    """
    Z-score across symbols at a single point in time.
    This is how quant researchers compare signals across the universe.
    """
    mean = series.mean()
    std = series.std()
    if std == 0:
        return pd.Series(0, index=series.index)
    return ((series - mean) / std).rename(series.name + "_zscore")


def cross_sectional_rank(series: pd.Series) -> pd.Series:
    """Rank-normalize to [0, 1] — robust to outliers."""
    return series.rank(pct=True).rename(series.name + "_rank")


# Full signal pipeline 

def compute_signals(price_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Given a dict of {symbol: ohlcv_dataframe}, compute all signals
    for the latest available date across the universe.

    Returns a cross-sectional DataFrame with one row per symbol.
    """
    records = []

    for symbol, df in price_data.items():
        if df.empty or len(df) < 30:
            continue

        row = {"symbol": symbol}

        # Momentum signals
        for m in [1, 3, 6, 12]:
            row[f"mom_{m}m"] = momentum(df, months=m)

        # Volatility
        vol_series = realized_vol(df, window=21)
        row["vol_21d"] = vol_series.iloc[-1] if not vol_series.empty else np.nan

        # Value proxy
        v_series = price_to_52w_high(df)
        row["pct_52w_high"] = v_series.iloc[-1] if not v_series.empty else np.nan

        # Latest close
        row["close"] = df["Close"].iloc[-1]
        row["as_of"] = df.index[-1].strftime("%Y-%m-%d")

        records.append(row)

    signals_df = pd.DataFrame(records).set_index("symbol")

    # Cross-sectional z-scores
    for col in ["mom_1m", "mom_3m", "mom_6m", "vol_21d", "pct_52w_high"]:
        if col in signals_df.columns:
            signals_df[f"{col}_z"] = cross_sectional_zscore(signals_df[col])
            signals_df[f"{col}_rank"] = cross_sectional_rank(signals_df[col])

    print(f"[Signals] ✓ Computed signals for {len(signals_df)} symbols")
    return signals_df


if __name__ == "__main__":
    from ingestor import fetch_ohlcv
    from cleaner import clean
    from pit_validator import pit_query

    UNIVERSE = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "JPM"]
    AS_OF = "2025-01-01"

    price_data = {}
    for sym in UNIVERSE:
        try:
            df = fetch_ohlcv(sym, days=400)
            df = clean(df)
            df = pit_query(df, AS_OF)
            price_data[sym] = df
        except Exception as e:
            print(f"[Signals] Skipping {sym}: {e}")

    signals = compute_signals(price_data)
    print("\n── Momentum signals (cross-sectional) ──")
    print(signals[["mom_1m", "mom_3m", "mom_6m", "mom_1m_rank"]].sort_values("mom_3m", ascending=False).to_string())
