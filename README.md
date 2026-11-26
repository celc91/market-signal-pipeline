# Market Signal Pipeline

[![ci](https://github.com/celc91/market-signal-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/celc91/market-signal-pipeline/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

End-to-end machine learning pipeline for market signals on Google Cloud:
ingestion, feature engineering in BigQuery, training with BigQuery ML and
Vertex AI, batch/online serving, and drift monitoring.

The goal is not to promise returns. The goal is to build a **defensible,
leakage-free ML system** and document the decisions — including the ones that
show the signal is weak.

> Educational project. Not investment advice.

## Why this repo exists

This is the hands-on lab for the Google Cloud Professional Machine Learning
Engineer certification. Every week adds a piece of the production stack:

| Week | Capability | PMLE domain |
|---|---|---|
| 1 | Ingestion + BigQuery ML baseline | Low-code AI (~13%) |
| 2 | Feature engineering, Feature Store, evaluation | Data & experiments (~16%) |
| 3 | Custom training (Vertex AI containers, tuning) | Scaling prototypes (~21%) |
| 4 | Batch + online serving, Model Registry | Serving (~20%) |
| 5 | Vertex Pipelines + Cloud Build CI/CD/CT | Pipelines (~18%) |
| 6 | Model Monitoring, explainability, model card | Monitoring (~13%) |

## Architecture

```mermaid
flowchart LR
    A[Yahoo Finance daily prices] --> B[Cloud Run / local ingest]
    B --> C[GCS raw Parquet]
    C --> D[BigQuery raw_prices]
    D --> E[Features SQL / Python]
    E --> F[features table<br/>partitioned by date]
    F --> G[BigQuery ML baseline]
    F --> H[Vertex AI custom training]
    G --> I[Evaluation + backtest]
    H --> I
    I --> J[Model Registry]
    J --> K[Batch prediction]
    J --> L[Endpoint]
    L --> M[Model Monitoring]
```

## Repository layout

```
.
├── src/market_signals/
│   ├── config.py              # environment-driven settings
│   ├── ingest/fetch_prices.py # Stooq -> Parquet
│   ├── features/build_features.py
│   └── load/bigquery.py       # Parquet -> BigQuery
├── sql/
│   ├── 00_setup.sql
│   ├── 01_features.sql        # features in pure SQL
│   ├── 02_train_bqml.sql
│   ├── 03_evaluate.sql
│   └── 04_predict.sql
├── docs/
│   ├── architecture.md
│   ├── model-card.md
│   └── decisions/0001-problem-framing.md
├── tests/test_features.py
└── .github/workflows/ci.yml
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Download daily prices (no API key required)
python -m market_signals.ingest.fetch_prices --tickers SPY QQQ IWM --start 2010-01-01

# 2. Build features
python -m market_signals.features.build_features

# 3. Load to BigQuery (requires gcloud auth application-default login)
python -m market_signals.load.bigquery

# 4. Train and evaluate in BigQuery
bq query --use_legacy_sql=false < sql/02_train_bqml.sql
bq query --use_legacy_sql=false < sql/03_evaluate.sql
```

Set the project before running SQL:

```bash
export GCP_PROJECT=your-project-id
export BQ_DATASET=market_signals
```

### BigQuery sandbox

This project runs on the **BigQuery sandbox** (no billing account required):
1 TiB of queries per month, tables expire after 60 days, and DML/streaming are
not available. `bq load` and `CREATE MODEL` work, which is all this pipeline
needs. Training a model on the current table processes ~30 GB, so keep an eye
on the monthly quota.

> **Partitioning caveat:** the sandbox enforces a 60-day *partition* expiration.
> A date-partitioned table silently drops every month older than that, which
> would leave two months of history. This repo therefore loads the table
> unpartitioned; add `PARTITION BY date` once billing is enabled.

```bash
bq mk --dataset --location=US "$GCP_PROJECT:market_signals"
bq load --source_format=PARQUET "$GCP_PROJECT:market_signals.features" data/processed/features.parquet
bq query --use_legacy_sql=false < sql/02_train_bqml.sql   # replace YOUR_PROJECT_ID first
```

## Problem framing

- **Universe:** liquid US ETFs (SPY, QQQ, IWM, DIA).
- **Horizon:** 5 trading days.
- **Target:** probability that the forward 5-day return is positive.
- **Split:** strictly temporal (train ≤ 2022, validation 2023, test ≥ 2024).
- **Costs:** the backtest charges commission and slippage. A model that only
  wins before costs is reported as no edge.

See `docs/decisions/0001-problem-framing.md`.

## Data

Daily OHLCV from the public **Yahoo Finance chart API** (no key required).
No data is committed to this repository; `data/` is ignored. Yahoo's terms
apply: this is an educational project, not a data redistribution service.

## First baseline (no edge yet)

Local baseline before BigQuery ML, temporal split at 2022-12-31:

| Model | AUC | Log loss | Accuracy | Precision top 10% |
|---|---|---|---|---|
| Naive (always up) | 0.500 | — | 0.575 | 0.575 |
| Logistic regression | 0.511 | 0.692 | 0.512 | 0.587 |
| Hist. gradient boosting | 0.520 | 0.694 | 0.544 | 0.667 |
| BigQuery ML v1 (price features) | 0.498 | 0.714 | 0.494 | — |
| BigQuery ML v2 (regime features) | 0.506 | 0.725 | 0.502 | — |

Regime features — volatility vs its one-year median, drawdown from the
one-year high, 200-day trend, cross-sectional rank and market dispersion —
moved the local model from 0.494 to 0.520 AUC and top-decile precision from
0.575 to 0.667. The lift is small, but it is the first one that survives an
untouched holdout.

![ROC AUC by model](docs/assets/model_auc.png)

![BigQuery ML confusion matrix](docs/assets/confusion_matrix.png)

Train: 12,892 rows. Test: 3,872 rows (2023-01-03 → 2026-11-10). Positive rate: 57.5%.

These numbers are the point of the project: the pipeline runs end to end and
the evaluation is honest. Even after adding regime features, both models are
close to a coin flip and the naive rule still wins on accuracy. The next
iterations test other horizons and a pure cross-sectional ranking target. If
nothing beats the baseline, this repo will say so.

## Backtest net of costs

Same model, same holdout: signal at the close, entry at the next open, five-day
hold, one position per ticker, 447 trades, 58% of days invested.

| Cost (bps per side) | Total return | CAGR | Sharpe | Max drawdown |
|---|---|---|---|---|
| 0 | 63.2% | 13.6% | 1.08 | -11.9% |
| 2 | 56.1% | 12.3% | 0.99 | -12.1% |
| 5 | 46.0% | 10.3% | 0.85 | -12.6% |
| 10 | 30.5% | 7.2% | 0.62 | -13.7% |
| **Buy & hold** | **91.2%** | **18.4%** | **1.13** | **-20.7%** |

The strategy trails buy-and-hold at every cost level and has a lower Sharpe.
What it captures is market drift while invested, not alpha: the breakeven cost
(22.9 bps per side) is high only because the gross edge is beta. The one honest
argument in its favour is a smaller drawdown, which is a risk-management result,
not a prediction result.

![Equity after costs](docs/assets/backtest_equity.png)

## Cross-sectional experiment (negative)

The second target asks "which ticker will do better" instead of "will the
market go up": each day, is this ticker in the top half by its next 5-day
return? The strategy holds the top two for five days, rebalanced every five.

| Metric | Value |
|---|---|
| Ranking AUC | 0.494 |
| Top-2 hit rate | 47.7% (coin flip = 50%) |
| Total return, 5 bps | 32.4% |
| Sharpe, 5 bps | 0.50 |
| Max drawdown, 5 bps | -29.4% |
| Equal-weight buy & hold | 91.2%, Sharpe 1.13, -20.7% |

Ranking four highly correlated index ETFs is close to noise: the model picks
the top two and still loses to simply holding all four, with a deeper drawdown.
With this universe and these features, neither absolute nor relative timing has
an edge. The next honest step is a wider universe with real cross-sectional
dispersion — sectors or single names — not more tuning on four ETFs.

![Cross-sectional equity](docs/assets/cross_sectional_equity.png)

## Documentation

- [Architecture](docs/architecture.md)
- [Model card](docs/model-card.md)
- [ADR 0001 — problem framing](docs/decisions/0001-problem-framing.md)
- [Local baseline metrics](reports/baseline_metrics.json)
- [BigQuery ML metrics](reports/bqml_metrics.json)

## Status

- [x] Repository scaffold
- [x] Ingestion script
- [x] Feature engineering (Python + SQL)
- [x] Local baseline with honest evaluation
- [x] BigQuery ML baseline (sandbox, no billing account)
- [x] Regime and cross-sectional features
- [x] Cost-aware backtest (underperforms buy & hold)
- [x] Cross-sectional ranking experiment (no edge on four ETFs)
- [ ] Vertex AI custom training
- [ ] Vertex AI custom training
- [ ] Vertex Pipelines + Cloud Build
- [ ] Model Registry, batch/online serving
- [ ] Model Monitoring and model card

## License

MIT
