"""
Step 1: Data Ingestion
Fetches OHLCV data from Yahoo Finance (free) and attaches PIT timestamps.

Fix for JSONDecodeError / empty DataFrame:
  yfinance needs a browser-like User-Agent header.
  We patch the session before every call.
"""

import yfinance as yf
import pandas as pd
import requests
from datetime import datetime, timedelta


def _make_session() -> requests.Session:
    """
    Create a requests Session with browser headers.
    This fixes the 'JSONDecodeError / empty DataFrame' issue
    caused by Yahoo Finance blocking default Python user-agents.
    """
    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/125.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
    })
    return session


def fetch_ohlcv(symbol: str, days: int = 90) -> pd.DataFrame:
    end   = datetime.today()
    start = end - timedelta(days=days)

    print(f"[Ingestor] Fetching {symbol} — {days} days from Yahoo Finance...")

    session = _make_session()
    ticker  = yf.Ticker(symbol, session=session)
    df      = ticker.history(start=start, end=end, auto_adjust=True)

    if df.empty:
        # Fallback: try yf.download which uses a different code path
        print(f"[Ingestor] Ticker.history empty — trying yf.download fallback...")
        df = yf.download(
            symbol, start=start, end=end,
            auto_adjust=True, progress=False,
            session=session,
        )
        # yf.download returns MultiIndex columns when single ticker — flatten
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

    if df.empty:
        raise ValueError(
            f"No data returned for {symbol}.\n"
            f"  Try: pip install --upgrade yfinance\n"
            f"  Or check your internet connection."
        )

    # Keep only OHLCV columns that exist
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df   = df[keep].copy()

    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"

    # PIT timestamp: data is "known" T+1 (next business day after close)
    # In production this comes from the vendor's actual delivery timestamp.
    df["known_on"] = df.index + timedelta(days=1)
    df["symbol"]   = symbol
    df["source"]   = "yahoo_finance"

    print(f"[Ingestor] ✓ {len(df)} rows fetched for {symbol}")
    return df


def fetch_fundamentals(symbol: str) -> pd.DataFrame:
    """
    Fetch quarterly financials and attach PIT timestamps.
    Earnings are 'known' ~45 days after quarter end (standard reporting lag).
    """
    print(f"[Ingestor] Fetching fundamentals for {symbol}...")
    session = _make_session()
    ticker  = yf.Ticker(symbol, session=session)

    try:
        income = ticker.quarterly_income_stmt
    except Exception as e:
        print(f"[Ingestor] ⚠ Could not fetch fundamentals for {symbol}: {e}")
        return pd.DataFrame()

    if income is None or income.empty:
        print(f"[Ingestor] ⚠ No fundamentals found for {symbol}")
        return pd.DataFrame()

    rows = []
    for col in income.columns:
        row = {
            "symbol":     symbol,
            "period_end": col,
            "known_on":   col + timedelta(days=45),
            "revenue":    income.loc["Total Revenue", col] if "Total Revenue" in income.index else None,
            "net_income": income.loc["Net Income",    col] if "Net Income"    in income.index else None,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"[Ingestor] ✓ {len(df)} quarters fetched for {symbol}")
    return df


if __name__ == "__main__":
    df = fetch_ohlcv("AAPL", days=60)
    print(df.tail())