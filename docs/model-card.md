# Model card — market direction baseline

## Model details

- **Name:** `model_direction_bqml`
- **Type:** BigQuery ML `BOOSTED_TREE_CLASSIFIER`
- **Version:** baseline v0.1 (2026-11-18)
- **Owner:** Carlos Lugo
- **Training code:** `sql/02_train_bqml.sql`
- **Local equivalent:** `src/market_signals/models/baseline.py`

## Intended use

- **Primary use:** educational. Demonstrate an end-to-end, leakage-free ML
  pipeline on Google Cloud for the PMLE certification.
- **Out of scope:** real trading, capital allocation, or any decision with
  financial consequences. The model has no demonstrated edge.
- **Users:** the author and anyone reviewing the portfolio project.

## Training data

- Daily OHLCV for SPY, QQQ, IWM and DIA from Yahoo Finance (2010-03-16 to 2026-11-10).
- 16,764 rows after feature engineering; 12,892 used for training (≤ 2022-12-31).
- No data is redistributed with the repository.
- Label: 1 when the 5-day forward return is positive (58.4% of rows overall).

## Features

`ret_1d`, `log_ret_1d`, `close_to_sma50`, `rsi_14`, `atr_14_pct`, `vol_20`,
`volume_z_20`, `range_pct`, `gap_pct`, `day_of_week`, `month`.

All features use information available at the close of the same day. The
forward return is excluded from training inputs.

## Evaluation

- **Split:** temporal. Train ≤ 2022-12-31; test 2023-01-03 → 2026-11-10 (3,872 rows).
- **Metrics (v0.2):** ROC AUC 0.506, log loss 0.725, accuracy 0.502, precision 0.586,
  recall 0.460, F1 0.515. Local gradient boosting reaches 0.520 AUC and 0.667
  precision on the top decile.
- **Baseline:** always-up rule, accuracy 0.575.
- **Interpretation:** a small lift over v0.1 after adding regime features, but
  still economically meaningless and not enough to trade.

## Version history

| Version | Features | AUC (BQML) | AUC (local HGB) |
|---|---|---|---|
| v0.1 | 11 price/technical features | 0.498 | 0.494 |
| v0.2 | + vol regime, drawdown, 200-day trend, cross-sectional rank and dispersion | 0.506 | 0.520 |

## Limitations

- Single market regime family (US large-cap ETFs); no cross-asset validation.
- Dividends and borrow costs are not modelled; the backtest is not implemented yet.
- Survivorship and look-ahead risks are controlled by construction but not audited
  by a third party.
- Class balance drifts with the market; monitoring is not implemented yet.

## Ethical and legal considerations

- Not investment advice. Do not deploy with real capital.
- The cost-aware backtest (2023-2026, 5 bps per side) returns 46% versus 91%
  for buy-and-hold, with a lower Sharpe. The model does not beat the market.
- The cross-sectional variant (top-2 of four ETFs) ranks at AUC 0.494 with a
  47.7% hit rate, and also loses to equal-weight holding.
- Yahoo Finance terms apply to the data; the repository ships no market data.
- Predictions should never be presented as guaranteed returns.

## Maintenance

- Retraining: manual for now; Vertex Pipelines will automate it.
- Monitoring: Vertex AI Model Monitoring planned for week 6 of the plan.
- Review cadence: after every modelling change, update this card and the README table.
