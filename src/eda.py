"""Exploratory data analysis: charts and summary statistics for all stocks."""

import matplotlib

matplotlib.use("Agg")  # save figures to files instead of opening windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATA_PROCESSED_DIR, FIGURES_DIR, PROJECT_ROOT, STOCKS

REPORTS_DIR = PROJECT_ROOT / "reports"


def load_clean(name: str) -> pd.DataFrame:
    file_path = DATA_PROCESSED_DIR / f"{name}_clean.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run src/data_cleaning.py first.")
    return pd.read_csv(file_path, index_col="Date", parse_dates=True)


def plot_price_volume(name: str, df: pd.DataFrame) -> None:
    """Close price with 50/200-day averages on top, volume below."""
    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_price.plot(df.index, df["Close"], label="Close", linewidth=1)
    ax_price.plot(df.index, df["Close"].rolling(50).mean(), label="50-day average", linewidth=1)
    ax_price.plot(df.index, df["Close"].rolling(200).mean(), label="200-day average", linewidth=1)
    ax_price.set_title(f"{name}: Closing Price and Volume")
    ax_price.set_ylabel("Price (INR)")
    ax_price.legend()
    ax_price.grid(alpha=0.3)

    ax_vol.bar(df.index, df["Volume"] / 1e6, width=1.0)
    ax_vol.set_ylabel("Volume (millions)")
    ax_vol.set_xlabel("Date")
    ax_vol.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_price_volume.png", dpi=150)
    plt.close(fig)


def plot_returns_distribution(name: str, df: pd.DataFrame) -> None:
    """Histogram of daily percentage returns."""
    returns = df["Close"].pct_change().dropna() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(returns, bins=80)
    ax.axvline(returns.mean(), linestyle="--", label=f"Mean: {returns.mean():.3f}%")
    ax.set_title(f"{name}: Daily Returns Distribution (std = {returns.std():.2f}%)")
    ax.set_xlabel("Daily return (%)")
    ax.set_ylabel("Number of days")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_returns_distribution.png", dpi=150)
    plt.close(fig)


def plot_normalized_prices(close_prices: pd.DataFrame) -> None:
    """All stocks rebased to 100 at the start, so growth is comparable."""
    common = close_prices.dropna()
    rebased = common / common.iloc[0] * 100

    fig, ax = plt.subplots(figsize=(12, 6))
    for column in rebased.columns:
        ax.plot(rebased.index, rebased[column], label=column, linewidth=1)
    ax.set_title("Stock Comparison: Price Rebased to 100")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rebased price")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "normalized_prices.png", dpi=150)
    plt.close(fig)


def plot_returns_correlation(close_prices: pd.DataFrame) -> None:
    """Heatmap of how closely daily returns move together."""
    returns = close_prices.pct_change().dropna()
    corr = returns.corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(corr.values, vmin=0, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)

    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", color="white")

    ax.set_title("Correlation of Daily Returns")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "returns_correlation.png", dpi=150)
    plt.close(fig)


def summarize(name: str, df: pd.DataFrame) -> dict:
    """Key statistics for one stock."""
    returns = df["Close"].pct_change().dropna()
    running_peak = df["Close"].cummax()
    drawdown = (df["Close"] - running_peak) / running_peak

    return {
        "stock": name,
        "rows": len(df),
        "start_date": df.index.min().date(),
        "end_date": df.index.max().date(),
        "min_close": round(df["Close"].min(), 2),
        "max_close": round(df["Close"].max(), 2),
        "mean_daily_return_%": round(returns.mean() * 100, 3),
        "daily_volatility_%": round(returns.std() * 100, 3),
        "annualized_volatility_%": round(returns.std() * np.sqrt(252) * 100, 2),
        "max_drawdown_%": round(drawdown.min() * 100, 2),
        "avg_daily_volume": int(df["Volume"].mean()),
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    close_series = {}
    summaries = []

    for name in STOCKS:
        print(f"Analysing {name} ...")
        try:
            df = load_clean(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        plot_price_volume(name, df)
        plot_returns_distribution(name, df)
        summaries.append(summarize(name, df))
        close_series[name] = df["Close"]

    if not close_series:
        print("No data loaded. Run src/data_cleaning.py first.")
        return

    close_prices = pd.DataFrame(close_series)
    plot_normalized_prices(close_prices)
    plot_returns_correlation(close_prices)

    summary_df = pd.DataFrame(summaries).set_index("stock")
    summary_path = REPORTS_DIR / "eda_summary.csv"
    summary_df.to_csv(summary_path)

    print("\n===== EDA SUMMARY =====")
    print(summary_df.to_string())
    print(f"\nSummary saved -> {summary_path}")
    print(f"Charts saved in -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()