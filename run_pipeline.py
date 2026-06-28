"""
run_pipeline.py — Entry point
Runs the full end-to-end pipeline:
  Ingest → Clean → PIT Validate → Quality Check → Compute Signals → Save

Usage:
    python run_pipeline.py
    python run_pipeline.py --symbols AAPL MSFT NVDA --days 90 --as-of 2025-01-01
"""

import argparse
import os
import sys
import pandas as pd
from datetime import datetime

# Allow imports from subdirectories
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pipeline"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "signals"))

from ingestor import fetch_ohlcv
from cleaner import clean
from pit_validator import pit_query, demonstrate_pit_bias
from quality import run_quality_report
from signal_engine import compute_signals


DEFAULT_UNIVERSE = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "TSLA", "JPM", "GS", "WMT"
]


def run(symbols: list, days: int, as_of: str, output_dir: str = "data"):
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*60)
    print("  POINT-IN-TIME FINANCIAL DATA PIPELINE")
    print(f"  Universe : {', '.join(symbols)}")
    print(f"  History  : {days} days")
    print(f"  As-of    : {as_of}")
    print("="*60 + "\n")

    all_price_data = {}
    quality_reports = []

    for symbol in symbols:
        print(f"\n{'─'*50}")
        print(f"  Processing: {symbol}")
        print(f"{'─'*50}")

        # 1. Ingest
        try:
            raw_df = fetch_ohlcv(symbol, days=days)
        except Exception as e:
            print(f"[Pipeline] ✗ Skipping {symbol} — ingest failed: {e}")
            continue

        # 2. Clean 
        cleaned_df = clean(raw_df)

        # 3. PIT Validate 
        pit_df = pit_query(cleaned_df, as_of)

        if pit_df.empty:
            print(f"[Pipeline] ⚠ No data for {symbol} as of {as_of} — skipping")
            continue

        # 4. Quality Check
        report = run_quality_report(pit_df, symbol=symbol)
        report["symbol"] = symbol
        quality_reports.append(report)

        # 5. Save to CSV 
        out_path = os.path.join(output_dir, f"{symbol}_pit.csv")
        pit_df.to_csv(out_path)
        print(f"[Pipeline] ✓ Saved → {out_path}")

        all_price_data[symbol] = pit_df

    # 6. Compute Signals 
    print(f"\n{'='*60}")
    print("  COMPUTING CROSS-SECTIONAL SIGNALS")
    print(f"{'='*60}\n")

    if all_price_data:
        signals = compute_signals(all_price_data)

        signals_path = os.path.join(output_dir, f"signals_{as_of}.csv")
        signals.to_csv(signals_path)
        print(f"\n[Pipeline] ✓ Signals saved → {signals_path}")

        print("\n── Top momentum stocks (3-month, PIT clean) ──")
        cols = [c for c in ["mom_3m", "mom_6m", "vol_21d", "mom_3m_rank"] if c in signals.columns]
        top = signals[cols].sort_values("mom_3m", ascending=False)
        print(top.to_string())

    # 7. Summary 
    print(f"\n{'='*60}")
    print("  PIPELINE COMPLETE")
    print(f"  Symbols processed : {len(all_price_data)} / {len(symbols)}")
    print(f"  Output directory  : {os.path.abspath(output_dir)}/")
    print(f"  Files created     :")
    for f in os.listdir(output_dir):
        print(f"    • {f}")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="PIT Financial Data Pipeline")
    parser.add_argument("--symbols", nargs="+", default=DEFAULT_UNIVERSE,
                        help="Stock symbols to process")
    parser.add_argument("--days", type=int, default=180,
                        help="Historical days to fetch")
    parser.add_argument("--as-of", default=datetime.today().strftime("%Y-%m-%d"),
                        help="Point-in-time query date (YYYY-MM-DD)")
    parser.add_argument("--output", default="data",
                        help="Output directory for CSVs")
    parser.add_argument("--demo-pit", action="store_true",
                        help="Show a PIT bias demonstration for MSFT")
    args = parser.parse_args()

    if args.demo_pit:
        print("\nRunning PIT bias demonstration...")
        from ingestor import fetch_ohlcv
        from cleaner import clean
        df = fetch_ohlcv("MSFT", 90)
        df = clean(df)
        demonstrate_pit_bias(df)
        return

    run(
        symbols=args.symbols,
        days=args.days,
        as_of=args.as_of,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
