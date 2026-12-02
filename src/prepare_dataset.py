"""Build and save the model-ready dataset for every stock, plus indicator charts."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from config import (
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    STOCKS,
    TRAIN_RATIO,
)
from features import FEATURE_COLUMNS, add_features, build_dataset, chronological_split


def load_clean(name: str) -> pd.DataFrame:
    file_path = DATA_PROCESSED_DIR / f"{name}_clean.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run src/data_cleaning.py first.")
    return pd.read_csv(file_path, index_col="Date", parse_dates=True)


def plot_indicators(name: str, df: pd.DataFrame) -> None:
    """Price + averages, RSI and volatility for the last ~1 year (250 trading days)."""
    recent = add_features(df).tail(250)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.3, 1.3]})

    axes[0].plot(recent.index, recent["Close"], label="Close", linewidth=1.2)
    axes[0].plot(recent.index, recent["ma_20"], label="MA 20", linewidth=1)
    axes[0].plot(recent.index, recent["ema_12"], label="EMA 12", linewidth=1)
    axes[0].set_title(f"{name}: Technical Indicators (last 250 trading days)")
    axes[0].set_ylabel("Price (INR)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(recent.index, recent["rsi_14"], linewidth=1)
    axes[1].axhline(70, linestyle="--", linewidth=0.8)
    axes[1].axhline(30, linestyle="--", linewidth=0.8)
    axes[1].set_ylabel("RSI (14)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.3)

    axes[2].plot(recent.index, recent["volatility_20"] * 100, linewidth=1)
    axes[2].set_ylabel("Volatility 20d (%)")
    axes[2].set_xlabel("Date")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_indicators.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    for name in STOCKS:
        print(f"Preparing {name} ...")
        try:
            clean_df = load_clean(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        # 1. Full model-ready dataset (features + targets)
        dataset = build_dataset(clean_df)
        dataset_path = DATA_PROCESSED_DIR / f"{name}_features.csv"
        dataset.to_csv(dataset_path)

        # 2. Latest day's features. This row has NO target (tomorrow is unknown).
        #    The dashboard will use it on Day 7 to predict the next trading day.
        latest = add_features(clean_df).dropna(subset=FEATURE_COLUMNS).tail(1)
        latest[FEATURE_COLUMNS].to_csv(DATA_PROCESSED_DIR / f"{name}_latest.csv")

        # 3. Indicator chart
        plot_indicators(name, clean_df)

        # 4. Report: sizes, split dates and class balance
        train, test = chronological_split(dataset, TRAIN_RATIO)
        rows.append({
            "stock": name,
            "total_rows": len(dataset),
            "train_rows": len(train),
            "test_rows": len(test),
            "train_start": train.index.min().date(),
            "train_end": train.index.max().date(),
            "test_start": test.index.min().date(),
            "test_end": test.index.max().date(),
            "train_up_%": round(train["target_direction"].mean() * 100, 1),
            "test_up_%": round(test["target_direction"].mean() * 100, 1),
            "latest_feature_date": latest.index[0].date(),
        })
        print(f"  Saved {len(dataset)} rows -> {dataset_path}")

    if not rows:
        print("Nothing prepared. Run src/data_cleaning.py first.")
        return

    report = pd.DataFrame(rows).set_index("stock")
    report_path = REPORTS_DIR / "dataset_report.csv"
    report.to_csv(report_path)

    print("\n===== DATASET REPORT =====")
    print(report.to_string())
    print(f"\nReport saved -> {report_path}")


if __name__ == "__main__":
    main()