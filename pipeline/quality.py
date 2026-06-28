"""
Step 5: Data Quality Monitor
Runs validation rules and produces a quality report.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class CheckResult:
    name: str
    description: str
    passed: bool
    pass_rate: float
    failures: int
    details: str = ""


def check_no_future_timestamps(df: pd.DataFrame) -> CheckResult:
    """known_on must never be before the trade date."""
    violations = df[pd.to_datetime(df["known_on"]) < df.index.to_series()].shape[0]
    total = len(df)
    return CheckResult(
        name="No future timestamps",
        description="known_on >= trade date for all rows",
        passed=violations == 0,
        pass_rate=round((total - violations) / total * 100, 1),
        failures=violations,
        details=f"{violations} rows have known_on before trade date"
    )


def check_price_continuity(df: pd.DataFrame, threshold: float = 0.25) -> CheckResult:
    """Daily returns should be within ±25% (ex-splits)."""
    returns = df["Close"].pct_change().dropna()
    # Ignore rows flagged as splits
    if "split_flag" in df.columns:
        returns = returns[~df["split_flag"].reindex(returns.index, fill_value=False)]
    violations = (returns.abs() > threshold).sum()
    total = len(returns)
    return CheckResult(
        name="Price continuity",
        description=f"Daily returns within ±{int(threshold*100)}% (ex-splits)",
        passed=violations == 0,
        pass_rate=round((total - violations) / total * 100, 1),
        failures=int(violations),
        details=f"Max return: {returns.abs().max():.1%}"
    )


def check_volume_positive(df: pd.DataFrame) -> CheckResult:
    """Volume must be > 0."""
    violations = (df["Volume"] <= 0).sum()
    total = len(df)
    return CheckResult(
        name="Volume positivity",
        description="All volume fields > 0",
        passed=violations == 0,
        pass_rate=round((total - violations) / total * 100, 1),
        failures=int(violations)
    )


def check_ohlc_consistency(df: pd.DataFrame) -> CheckResult:
    """Low <= Open, Close <= High."""
    bad = (
        (df["Low"] > df["Open"]) |
        (df["Low"] > df["Close"]) |
        (df["High"] < df["Open"]) |
        (df["High"] < df["Close"])
    ).sum()
    total = len(df)
    return CheckResult(
        name="OHLC consistency",
        description="Low ≤ Open,Close ≤ High",
        passed=bad == 0,
        pass_rate=round((total - bad) / total * 100, 1),
        failures=int(bad)
    )


def check_no_duplicates(df: pd.DataFrame) -> CheckResult:
    """No duplicate dates."""
    dups = df.index.duplicated().sum()
    total = len(df)
    return CheckResult(
        name="No duplicate rows",
        description="Unique (symbol, date) pairs",
        passed=dups == 0,
        pass_rate=round((total - dups) / total * 100, 1),
        failures=int(dups)
    )


def check_no_negative_prices(df: pd.DataFrame) -> CheckResult:
    """All prices must be positive."""
    bad = (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).sum()
    total = len(df)
    return CheckResult(
        name="No negative prices",
        description="All OHLC prices > 0",
        passed=bad == 0,
        pass_rate=100.0 if bad == 0 else round((total - bad) / total * 100, 1),
        failures=int(bad)
    )


def run_quality_report(df: pd.DataFrame, symbol: str = "") -> pd.DataFrame:
    """Run all checks and return a summary DataFrame."""
    checks = [
        check_no_future_timestamps(df),
        check_price_continuity(df),
        check_volume_positive(df),
        check_ohlc_consistency(df),
        check_no_duplicates(df),
        check_no_negative_prices(df),
    ]

    rows = []
    all_passed = True
    for c in checks:
        status = "✓ PASS" if c.passed else "✗ FAIL"
        if not c.passed:
            all_passed = False
        rows.append({
            "Check": c.name,
            "Description": c.description,
            "Pass rate": f"{c.pass_rate}%",
            "Failures": c.failures,
            "Status": status,
        })

    df_report = pd.DataFrame(rows)
    label = f" ({symbol})" if symbol else ""
    print(f"\n── Data Quality Report{label} ──────────────────────")
    print(df_report.to_string(index=False))
    overall = "✓ ALL CHECKS PASSED" if all_passed else "⚠ SOME CHECKS FAILED"
    print(f"\n{overall}\n")
    return df_report


if __name__ == "__main__":
    from ingestor import fetch_ohlcv
    from cleaner import clean

    df = fetch_ohlcv("AAPL", 90)
    df = clean(df)
    run_quality_report(df, symbol="AAPL")
