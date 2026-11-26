"""Cross-sectional experiment: rank tickers instead of timing the market.

Target: for each trading day, is this ticker in the top half of the universe by
its next 5-day return? The model scores all tickers and the strategy holds the
top two for five days, rebalancing every five days.

This asks a different question than the absolute model: not "will the market go
up", but "which of these four will do better".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from ..models.baseline import FEATURES, TRAIN_END

HORIZON = 5
TOP_N = 2
COST_GRID = [0, 2, 5, 10]
TRADING_DAYS = 252


def build_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame["fwd_rank"] = frame.groupby("date")["fwd_ret"].rank(pct=True)
    frame["is_top"] = (frame["fwd_rank"] > 0.5).astype(int)
    return frame


def split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.Timestamp(TRAIN_END).date()
    return frame[frame["date"] <= cutoff], frame[frame["date"] > cutoff].copy()


def metrics(returns: pd.Series) -> dict[str, float]:
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "cagr": float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0,
        "sharpe": float(returns.mean() / returns.std() * np.sqrt(TRADING_DAYS))
        if returns.std()
        else 0.0,
        "max_drawdown": float(drawdown.min()),
        "volatility": float(returns.std() * np.sqrt(TRADING_DAYS)),
    }


def run_strategy(
    close: pd.DataFrame,
    opens: pd.DataFrame,
    scores: pd.DataFrame,
    cost_bps: float,
) -> pd.Series:
    """Long the top N names for five days, rebalancing every five days."""
    dates = close.index.tolist()
    daily = pd.Series(0.0, index=dates)

    for start in range(0, len(dates) - HORIZON - 1, HORIZON):
        entry = start + 1
        exit_ = entry + HORIZON
        if exit_ >= len(dates):
            break

        picks = scores.iloc[start].nlargest(TOP_N).index.tolist()
        picks = [ticker for ticker in picks if not np.isnan(opens[ticker].iloc[entry])]
        if not picks:
            continue

        for day in range(entry, exit_ + 1):
            day_returns = []
            for ticker in picks:
                previous = (
                    opens[ticker].iloc[entry]
                    if day == entry
                    else close[ticker].iloc[day - 1]
                )
                day_returns.append(close[ticker].iloc[day] / previous - 1)
            daily.iloc[day] = float(np.mean(day_returns))

        daily.iloc[entry] -= cost_bps / 10_000
        daily.iloc[exit_] -= cost_bps / 10_000

    return daily


def hit_rate(close: pd.DataFrame, scores: pd.DataFrame, label: pd.Series) -> float:
    """How often the picks beat the universe average over the next five days."""
    dates = close.index.tolist()
    hits = []
    for start in range(0, len(dates) - HORIZON - 1, HORIZON):
        picks = scores.iloc[start].nlargest(TOP_N).index.tolist()
        forward = {}
        for ticker in close.columns:
            entry_price = close[ticker].iloc[start + 1]
            exit_price = close[ticker].iloc[start + 1 + HORIZON]
            forward[ticker] = exit_price / entry_price - 1
        mean_universe = float(np.mean(list(forward.values())))
        mean_picks = float(np.mean([forward[t] for t in picks]))
        hits.append(mean_picks > mean_universe)
    return float(np.mean(hits)) if hits else 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/features.parquet"))
    parser.add_argument("--output", type=Path, default=Path("reports/cross_sectional_metrics.json"))
    args = parser.parse_args(argv)

    frame = build_dataset(pd.read_parquet(args.input))
    train, test = split(frame)

    model = HistGradientBoostingClassifier(
        max_depth=4,
        max_iter=300,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=42,
    )
    model.fit(train[FEATURES].to_numpy(dtype=float), train["is_top"].to_numpy(dtype=int))
    test["score"] = model.predict_proba(test[FEATURES].to_numpy(dtype=float))[:, 1]

    auc = float(roc_auc_score(test["is_top"], test["score"]))

    close = test.pivot(index="date", columns="ticker", values="close")
    opens = test.pivot(index="date", columns="ticker", values="open")
    scores = test.pivot(index="date", columns="ticker", values="score")

    benchmark = close.pct_change().fillna(0.0).mean(axis=1)

    runs = []
    equity_curves = {}
    for cost in COST_GRID:
        returns = run_strategy(close, opens, scores, cost)
        stats = metrics(returns)
        runs.append({"cost_bps_per_side": cost, **stats})
        equity_curves[cost] = (1 + returns).cumprod()

    summary = {
        "target": "is_top_half_5d",
        "top_n": TOP_N,
        "horizon_days": HORIZON,
        "ranking_auc": auc,
        "top2_hit_rate": hit_rate(close, scores, test["is_top"]),
        "test_start": str(test["date"].min()),
        "test_end": str(test["date"].max()),
        "benchmark": metrics(benchmark),
        "runs": runs,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Ranking AUC: {auc:.3f}")
    print(f"Top-{TOP_N} hit rate: {summary['top2_hit_rate']:.1%} (50% = coin flip)")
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
    print(f"Wrote {args.output}")

    plot_equity(equity_curves, benchmark)
    return 0


def plot_equity(equity_curves: dict[int, pd.Series], benchmark: pd.Series) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path("docs/assets/cross_sectional_equity.png")
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    for cost, curve in equity_curves.items():
        ax.plot(curve.index, curve.values, label=f"top-{TOP_N}, {cost} bps", linewidth=1.5)
    bench = (1 + benchmark).cumprod()
    ax.plot(bench.index, bench.values, label="equal-weight hold", linestyle="--", color="#202124")
    ax.set_title("Cross-sectional strategy, net of costs")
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
