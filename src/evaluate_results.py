"""Actual vs predicted charts and error analysis for the selected models.

Uses only the TEST-period predictions saved on Day 4.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR, MODELS_DIR, PREDICTIONS_DIR, REPORTS_DIR, STOCKS


def load_predictions(name: str) -> pd.DataFrame:
    file_path = PREDICTIONS_DIR / f"{name}_predictions.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"{file_path} not found. Run src/train_models.py first.")
    return pd.read_csv(file_path, index_col="Date", parse_dates=True)


def plot_actual_vs_predicted(name: str, model_key: str, df: pd.DataFrame) -> None:
    """Top: whole test period. Bottom: last 60 trading days (zoomed in)."""
    fig, (ax_full, ax_zoom) = plt.subplots(2, 1, figsize=(12, 9))

    ax_full.plot(df.index, df["actual_close"], label="Actual", linewidth=1.3)
    ax_full.plot(df.index, df[model_key], label=f"Predicted ({model_key})", linewidth=1)
    ax_full.set_title(f"{name}: Actual vs Predicted Next-Day Close (test period)")
    ax_full.set_ylabel("Price (INR)")
    ax_full.legend()
    ax_full.grid(alpha=0.3)

    recent = df.tail(60)
    ax_zoom.plot(recent.index, recent["actual_close"], marker="o", markersize=3, label="Actual")
    ax_zoom.plot(recent.index, recent[model_key], marker="o", markersize=3,
                 label=f"Predicted ({model_key})")
    ax_zoom.plot(recent.index, recent["Persistence"], linestyle="--", linewidth=1,
                 label="Persistence baseline")
    ax_zoom.set_title("Last 60 test days (zoomed)")
    ax_zoom.set_ylabel("Price (INR)")
    ax_zoom.set_xlabel("Date")
    ax_zoom.legend()
    ax_zoom.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_actual_vs_predicted.png", dpi=150)
    plt.close(fig)


def plot_error_analysis(name: str, model_key: str, df: pd.DataFrame) -> None:
    """Four views of the model's errors."""
    error = df["actual_close"] - df[model_key]
    model_abs_error = error.abs()
    persistence_abs_error = (df["actual_close"] - df["prev_close"]).abs()

    predicted_return = (df[model_key] / df["prev_close"] - 1) * 100
    actual_return = (df["actual_close"] / df["prev_close"] - 1) * 100
    correlation = np.corrcoef(predicted_return, actual_return)[0, 1]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Errors over time
    axes[0, 0].plot(error.index, error, linewidth=0.8)
    axes[0, 0].axhline(0, color="black", linewidth=1)
    axes[0, 0].set_title("Prediction error over time (actual - predicted)")
    axes[0, 0].set_ylabel("Error (INR)")
    axes[0, 0].grid(alpha=0.3)

    # 2. Error distribution
    axes[0, 1].hist(error, bins=50)
    axes[0, 1].axvline(error.mean(), color="red", linestyle="--",
                       label=f"Mean error (bias): {error.mean():.2f}")
    axes[0, 1].set_title("Error distribution")
    axes[0, 1].set_xlabel("Error (INR)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # 3. Rolling 20-day MAE: model vs persistence
    axes[1, 0].plot(model_abs_error.rolling(20).mean(), label="Model", linewidth=1.2)
    axes[1, 0].plot(persistence_abs_error.rolling(20).mean(), label="Persistence", linewidth=1.2)
    axes[1, 0].set_title("Rolling 20-day MAE (lower is better)")
    axes[1, 0].set_ylabel("MAE (INR)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # 4. Predicted vs actual daily return
    axes[1, 1].scatter(predicted_return, actual_return, s=8, alpha=0.5)
    axes[1, 1].axhline(0, color="black", linewidth=0.8)
    axes[1, 1].axvline(0, color="black", linewidth=0.8)
    axes[1, 1].set_title(f"Predicted vs actual daily return (correlation = {correlation:.3f})")
    axes[1, 1].set_xlabel("Predicted return (%)")
    axes[1, 1].set_ylabel("Actual return (%)")
    axes[1, 1].grid(alpha=0.3)

    fig.suptitle(f"{name}: Error analysis for {model_key}", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}_error_analysis.png", dpi=150)
    plt.close(fig)


def analyze_errors(name: str, model_key: str, df: pd.DataFrame) -> dict:
    """Numbers that explain WHERE the model goes wrong."""
    actual = df["actual_close"]
    prev = df["prev_close"]
    pred = df[model_key]

    error = actual - pred
    abs_error = error.abs()
    actual_move = (actual / prev - 1).abs()

    # The 10% of days with the largest real price moves
    big_move_days = actual_move >= actual_move.quantile(0.90)

    pred_up = pred > prev
    actual_up = actual > prev
    predicted_return = pred / prev - 1
    actual_return = actual / prev - 1

    return {
        "stock": name,
        "model": model_key,
        "test_days": len(df),
        "MAE": round(abs_error.mean(), 3),
        "bias_mean_error": round(error.mean(), 3),
        "MAE_on_big_move_days": round(abs_error[big_move_days].mean(), 3),
        "MAE_on_normal_days": round(abs_error[~big_move_days].mean(), 3),
        "share_predicted_UP_%": round(pred_up.mean() * 100, 1),
        "share_actually_UP_%": round(actual_up.mean() * 100, 1),
        "UP_days_caught_%": round(pred_up[actual_up].mean() * 100, 1),
        "DOWN_days_caught_%": round((~pred_up[~actual_up]).mean() * 100, 1),
        "return_correlation": round(float(np.corrcoef(predicted_return, actual_return)[0, 1]), 3),
    }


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
        print(f"Evaluating {name} using {model_key} ...")
        try:
            df = load_predictions(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        plot_actual_vs_predicted(name, model_key, df)
        plot_error_analysis(name, model_key, df)
        rows.append(analyze_errors(name, model_key, df))

        worst = (df["actual_close"] - df[model_key]).abs().nlargest(5)
        print("  5 worst days (absolute error in INR):")
        for date, value in worst.items():
            move = (df.loc[date, "actual_close"] / df.loc[date, "prev_close"] - 1) * 100
            print(f"    {date.date()}: error {value:.2f} (actual move that day: {move:+.2f}%)")

    if not rows:
        print("Nothing evaluated.")
        return

    analysis = pd.DataFrame(rows).set_index("stock")
    analysis_path = REPORTS_DIR / "error_analysis.csv"
    analysis.to_csv(analysis_path)

    print("\n===== ERROR ANALYSIS (selected model per stock, test period) =====")
    print(analysis.to_string())
    print(f"\nSaved -> {analysis_path}")
    print(f"Charts -> {FIGURES_DIR}")


if __name__ == "__main__":
    main()