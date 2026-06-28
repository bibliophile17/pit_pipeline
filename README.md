# Point-in-Time Financial Data Pipeline

A production-style equity data pipeline built for systematic trading research.
Uses **Yahoo Finance** (free) as the data source.

---

## What it does

```
Yahoo Finance → Ingest → Clean → PIT Validate → Quality Check → Signals → CSV
```

| Stage            | What happens                                                               |
| ---------------- | -------------------------------------------------------------------------- |
| **Ingest**       | Fetches OHLCV + fundamentals, attaches `known_on` timestamps               |
| **Clean**        | Detects splits, caps outliers (5σ), removes duplicates                     |
| **PIT Validate** | Blocks any data not yet "known" on the query date                          |
| **Quality**      | Runs 6 validation checks, flags failures                                   |
| **Signals**      | Momentum (1m/3m/6m/12m), volatility, value proxy, cross-sectional z-scores |

---

## Setup

```bash
# 1. Clone / open the folder in VS Code
cd pit_pipeline

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies (all free, no API keys needed)
pip install -r requirements.txt
```

---

## Run options

### Option A — Command line (full pipeline)

```bash
# Default: 10 large-cap stocks, 180 days, today as as-of date
python run_pipeline.py

# Custom symbols and date
python run_pipeline.py --symbols AAPL MSFT NVDA --days 90 --as-of 2025-01-01

# Show PIT bias demonstration only
python run_pipeline.py --demo-pit
```

### Option B — Streamlit dashboard (visual UI)

```bash
streamlit run dashboard.py
# Opens at http://localhost:8501
```

### Option C — Run individual modules

```bash
# Just the ingestor
python pipeline/ingestor.py

# Just the PIT validator (with demo)
python pipeline/pit_validator.py

# Just signals
python signals/signal_engine.py

# Just quality checks
python pipeline/quality.py
```

---

## Output files (in /data folder)

| File                     | Contents                                |
| ------------------------ | --------------------------------------- |
| `AAPL_pit.csv`           | PIT-clean OHLCV for AAPL                |
| `signals_2025-01-01.csv` | Cross-sectional signals for all symbols |

---

## Key concept: Point-in-Time

The most important concept in this pipeline.

**Without PIT** — your backtest query on 2024-08-01 might use:

- Earnings of $1.52 (restated on 2024-09-15) ← not known on 8/1!
- A price that was back-adjusted after a split ← didn't exist on 8/1!

**With PIT** — the `pit_query(df, as_of="2024-08-01")` function filters:

```python
mask = df["known_on"] <= as_of_date   # only data available on that day
```

This prevents look-ahead bias and makes backtests realistic.

---

## Project structure

```
pit_pipeline/
├── run_pipeline.py          ← main entry point
├── dashboard.py             ← Streamlit UI
├── requirements.txt
├── pipeline/
│   ├── ingestor.py          ← fetch from Yahoo Finance + PIT timestamps
│   ├── cleaner.py           ← splits, outliers, gaps
│   ├── pit_validator.py     ← THE KEY MODULE — look-ahead prevention
│   └── quality.py           ← validation checks
├── signals/
│   └── signal_engine.py     ← momentum, value, quality signals
└── data/                    ← output CSVs (created on first run)
```

---
