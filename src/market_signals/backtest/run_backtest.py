"""Cost-aware backtest of the direction model.

Rules, chosen to avoid look-ahead:

- The model is trained on data up to 2022-12-31 and only predicts after that.
- A signal at the close of day *t* enters at the **open of t+1**.
- The position is held for five trading days and exits at that close.
- One position per ticker at a time; signals during a trade are ignored.
- Every side pays `cost_bps`; a round trip pays twice.

The result is a portfolio that either beats buy-and-hold after costs or does
not. Both outcomes are useful, so the script reports the cost at which the
edge disappears.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from ..models.baseline import FEATURES, TRAIN_END

HORIZON = 5
COST_GRID = [0, 2, 5, 10]
TRADING_DAYS = 252


def fit_predict(frame: pd.DataFrame) -> pd.DataFrame:
    """Train on the past, predict on the holdout, never the other way around."""
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    cutoff = pd.Timestamp(TRAIN_END).date()
    train = frame[frame["date"] <= cutoff]
    test = frame[frame["date"] > cutoff].copy()

    model = HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=300,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(train[FEATURES].to_numpy(dtype=float), train["label"].to_numpy(dtype=int))
    test["prob"] = model.predict_proba(test[FEATURES].to_numpy(dtype=float))[:, 1]
    return test


def simulate_ticker(
    group: pd.DataFrame, threshold: float, cost_bps: float
) -> tuple[pd.Series, list[dict]]:
    """Daily net returns and trade log for one ticker."""
    group = group.sort_values("date").reset_index(drop=True)
    dates = group["date"].tolist()
    opens = group["open"].to_numpy(dtype=float)
    closes = group["close"].to_numpy(dtype=float)
    probs = group["prob"].to_numpy(dtype=float)

    daily = pd.Series(0.0, index=pd.Index(dates, name="date"))
    trades: list[dict] = []

    index = 0
    total = len(group)
    while index < total - 1:
        if probs[index] < threshold or index + 1 >= total:
            index += 1
            continue

        entry_index = index + 1
        exit_index = entry_index + HORIZON
        if exit_index >= total:
            break

        entry_price = opens[entry_index]
        exit_price = closes[exit_index]
        gross = exit_price / entry_price - 1
        net = gross - 2 * cost_bps / 10_000

        for day in range(entry_index, exit_index + 1):
            previous = entry_price if day == entry_index else closes[day - 1]
            daily.iloc[day] = closes[day] / previous - 1
        daily.iloc[entry_index] -= cost_bps / 10_000
        daily.iloc[exit_index] -= cost_bps / 10_000

        trades.append(
            {
                "ticker": group["ticker"].iloc[0],
                "entry_date": str(dates[entry_index]),
                "exit_date": str(dates[exit_index]),
                "gross_return": float(gross),
                "net_return": float(net),
                "prob": float(probs[index]),
            }
        )
        index = exit_index

    return daily, trades


def portfolio_returns(
    test: pd.DataFrame, threshold: float, cost_bps: float
) -> tuple[pd.Series, list[dict]]:
    """Equal-weight the ticker sleeves into one daily return series."""
    sleeves = {}
    trades: list[dict] = []
    for ticker, group in test.groupby("ticker"):
        daily, ticker_trades = simulate_ticker(group, threshold, cost_bps)
        sleeves[ticker] = daily
        trades.extend(ticker_trades)

    returns = pd.DataFrame(sleeves).fillna(0.0)
    return returns.mean(axis=1), trades


def buy_and_hold(test: pd.DataFrame) -> pd.Series:
    """Equal-weight buy-and-hold over the same dates."""
    series = {}
    for ticker, group in test.groupby("ticker"):
        group = group.sort_values("date")
        series[ticker] = pd.Series(
            group["close"].to_numpy(dtype=float),
            index=group["date"],
        )
    frame = pd.DataFrame(series).sort_index().ffill()
    returns = frame.pct_change().fillna(0.0)
    return returns.mean(axis=1)


def metrics(returns: pd.Series) -> dict[str, float]:
    equity = (1 + returns).cumprod()
    total_return = float(equity.iloc[-1] - 1)
    years = len(returns) / TRADING_DAYS
    cagr = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    volatility = float(returns.std() * np.sqrt(TRADING_DAYS))
    sharpe = float(returns.mean() / returns.std() * np.sqrt(TRADING_DAYS)) if returns.std() else 0.0
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": float(drawdown.min()),
        "volatility": volatility,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--threshold", type=float, default=0.60)
    parser.add_argument("--output", type=Path, default=Path("reports/backtest_metrics.json"))
    args = parser.parse_args(argv)

    test = fit_predict(pd.read_parquet(args.input))
    benchmark = buy_and_hold(test)

    runs = []
    equity_curves = {}
    for cost in COST_GRID:
        returns, trades = portfolio_returns(test, args.threshold, cost)
        stats = metrics(returns)
        gross_avg = float(np.mean([trade["gross_return"] for trade in trades])) if trades else 0.0
        runs.append(
            {
                "cost_bps_per_side": cost,
                **stats,
                "trades": len(trades),
                "exposure": (
                    len(trades)
                    * HORIZON
                    / (len(test["date"].unique()) * test["ticker"].nunique())
                ),
                "win_rate": float(np.mean([trade["net_return"] > 0 for trade in trades]))
                if trades
                else 0.0,
                "avg_net_trade": float(np.mean([trade["net_return"] for trade in trades]))
                if trades
                else 0.0,
                "avg_gross_trade": gross_avg,
            }
        )
        equity_curves[cost] = (1 + returns).cumprod()

    summary = {
        "threshold": args.threshold,
        "horizon_days": HORIZON,
        "test_start": str(test["date"].min()),
        "test_end": str(test["date"].max()),
        "benchmark": metrics(benchmark),
        "runs": runs,
        "breakeven_cost_bps_per_side": float(
            runs[0]["avg_gross_trade"] / 2 * 10_000
        )
        if runs
        else 0.0,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Threshold {args.threshold:.2f} | {summary['test_start']} -> {summary['test_end']}")
    print(f"Trades at 5 bps: {runs[2]['trades']}")
    print(f"{'cost':>6} {'return':>9} {'cagr':>8} {'sharpe':>8} {'maxdd':>8}")
    for run in runs:
        print(
            f"{run['cost_bps_per_side']:>6} {run['total_return']:>9.2%} "
            f"{run['cagr']:>8.2%} {run['sharpe']:>8.2f} {run['max_drawdown']:>8.2%}"
        )
    bench = summary["benchmark"]
    print(
        f"buy & hold {bench['total_return']:>8.2%} cagr {bench['cagr']:.2%} "
        f"sharpe {bench['sharpe']:.2f} maxdd {bench['max_drawdown']:.2%}"
    )
    print(f"Breakeven cost: {summary['breakeven_cost_bps_per_side']:.1f} bps per side")
    print(f"Wrote {args.output}")

    plot_equity(equity_curves, benchmark)
    return 0


def plot_equity(equity_curves: dict[int, pd.Series], benchmark: pd.Series) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path("docs/assets/backtest_equity.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    for cost, curve in equity_curves.items():
        ax.plot(curve.index, curve.values, label=f"strategy, {cost} bps", linewidth=1.5)
    bench = (1 + benchmark).cumprod()
    ax.plot(bench.index, bench.values, label="buy & hold", linestyle="--", color="#202124")
    ax.set_title("Net equity after costs (out-of-sample)")
    ax.set_ylabel("Growth of $1")
    ax.legend(frameon=False, fontsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"Wrote {output}")


if __name__ == "__main__":
    raise SystemExit(main())
