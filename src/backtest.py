"""Simple historical backtest of the selected model on the TEST period.

Strategy (long or cash, one stock at a time):
  - At the close of day t, the model predicts tomorrow's close.
  - If predicted close > today's close -> hold the stock until day t+1's close.
  - Otherwise -> stay in cash (earn 0%).
  - A cost is charged every time the position changes.

Benchmark: buy and hold the same stock over the same test period.
No parameter here was tuned on the test set.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    FIGURES_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
    REPORTS_DIR,
    STOCKS,
    TRADING_DAYS_PER_YEAR,
    TRANSACTION_COST,
)


def performance_stats(daily_returns: pd.Series) -> dict:
    """Standard performance numbers from a series of daily returns."""
    equity = (1 + daily_returns).cumprod()
    years = len(daily_returns) / TRADING_DAYS_PER_YEAR

    total_return = equity.iloc[-1] - 1
    annual_return = equity.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    annual_vol = daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    sharpe = (
        daily_returns.mean() / daily_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        if daily_returns.std() > 0 else np.nan
    )
    max_drawdown = (equity / equity.cummax() - 1).min()

    return {
        "total_return_%": round(total_return * 100, 2),
        "annual_return_%": round(annual_return * 100, 2),
        "annual_volatility_%": round(annual_vol * 100, 2),
        "sharpe_ratio": round(sharpe, 2) if not np.isnan(sharpe) else np.nan,
        "max_drawdown_%": round(max_drawdown * 100, 2),
    }


def run_backtest(df: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Day-by-day backtest. Row for day t earns the return from close t to close t+1."""
    result = pd.DataFrame(index=df.index)

    # Return earned from today's close to tomorrow's close
    result["market_return"] = df["actual_close"] / df["prev_close"] - 1

    # Signal known at today's close: 1 = hold the stock, 0 = cash
    result["position"] = (df[model_key] > df["prev_close"]).astype(int)

    # Cost whenever the position changes (first day counts as a buy if position is 1)
    trades = result["position"].diff().abs().fillna(result["position"])
    result["cost"] = trades * TRANSACTION_COST

    result["strategy_return"] = result["position"] * result["market_return"] - result["cost"]
    result["strategy_equity"] = (1 + result["strategy_return"]).cumprod()
    result["buy_hold_equity"] = (1 + result["market_return"]).cumprod()
    result["trade"] = trades
    return result


def plot_backtest(name: str, model_key: str, result: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(result.index, result["strategy_equity"], label=f"Model strategy ({model_key})")
    ax.plot(result.index, result["buy_hold_equity"], label="Buy and hold")
    ax.axhline(1, color="black", linewidth=0.8)
    ax.set_title(f"{name}: Backtest on test period (starts at 1.0, after {TRANSACTION_COST*100:.2f}% cost per trade)")
    ax.set_xlabel("Signal date")
    ax.set_ylabel("Growth of 1 INR")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_backtest.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    selected_path = MODELS_DIR / "selected_models.json"
    if not selected_path.exists():
        print("models/selected_models.json not found. Run src/compare_models.py first.")
        return
    with open(selected_path) as file:
        selected = json.load(file)

    rows = []
    for name in STOCKS:
        if name not in selected:
            print(f"SKIPPED {name}: no selected model recorded.")
            continue

        model_key = selected[name]
        file_path = PREDICTIONS_DIR / f"{name}_predictions.csv"
        if not file_path.exists():
            print(f"SKIPPED {name}: {file_path} not found.")
            continue

        print(f"Backtesting {name} using {model_key} ...")
        df = pd.read_csv(file_path, index_col="Date", parse_dates=True)
        result = run_backtest(df, model_key)
        plot_backtest(name, model_key, result)
        result.to_csv(PREDICTIONS_DIR / f"{name}_backtest.csv")

        in_market = result["position"] == 1
        win_rate = (result.loc[in_market, "market_return"] > 0).mean() * 100 if in_market.any() else np.nan

        strategy = performance_stats(result["strategy_return"])
        buy_hold = performance_stats(result["market_return"])

        rows.append({
            "stock": name,
            "model": model_key,
            "test_days": len(result),
            "days_invested_%": round(in_market.mean() * 100, 1),
            "number_of_trades": int(result["trade"].sum()),
            "win_rate_when_invested_%": round(win_rate, 1) if not np.isnan(win_rate) else np.nan,
            **{f"strategy_{k}": v for k, v in strategy.items()},
            **{f"buyhold_{k}": v for k, v in buy_hold.items()},
        })

    if not rows:
        print("Nothing backtested.")
        return

    summary = pd.DataFrame(rows).set_index("stock")
    summary_path = REPORTS_DIR / "backtest_summary.csv"
    summary.to_csv(summary_path)

    print("\n===== BACKTEST SUMMARY (test period, long-or-cash strategy vs buy and hold) =====")
    print(summary.T.to_string())
    print(f"\nSaved -> {summary_path}")
    print(f"Charts -> {FIGURES_DIR}")
    print("\nREMINDER: this is a simple historical simulation, not evidence of future profit.")


if __name__ == "__main__":
    main()