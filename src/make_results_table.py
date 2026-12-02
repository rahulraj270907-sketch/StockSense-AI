"""Create Markdown result tables for the README from the real report files.

Nothing is typed by hand: every number comes from the CSVs the pipeline produced.
"""

import pandas as pd

from config import REPORTS_DIR


def to_markdown(df: pd.DataFrame, index_name: str = "stock") -> str:
    """Convert a DataFrame to a GitHub-style Markdown table (no extra packages needed)."""
    df = df.reset_index() if df.index.name else df
    columns = [str(column) for column in df.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(value) for value in row.values) + " |")
    return "\n".join(lines)


def main() -> None:
    required = ["selected_models_summary.csv", "model_results.csv", "backtest_summary.csv"]
    missing = [name for name in required if not (REPORTS_DIR / name).exists()]
    if missing:
        print(f"Missing report files: {missing}. Run the pipeline first.")
        return

    selected = pd.read_csv(REPORTS_DIR / "selected_models_summary.csv", index_col="stock")
    results = pd.read_csv(REPORTS_DIR / "model_results.csv")
    backtest = pd.read_csv(REPORTS_DIR / "backtest_summary.csv", index_col="stock")

    selected_table = selected[[
        "selected_model", "test_MAE", "test_MAPE_%",
        "test_directional_accuracy_%", "test_MAE_vs_persistence_%",
    ]]

    average_table = (
        results.dropna(subset=["MAE"])
        .groupby("model")[["MAPE_%", "directional_accuracy_%", "MAE_vs_persistence_%"]]
        .mean()
        .round(3)
    )
    average_table.index.name = "model"

    always_up = results[results["model"] == "AlwaysUP_reference"]["directional_accuracy_%"].mean()

    backtest_table = backtest[[
        "model", "number_of_trades",
        "strategy_total_return_%", "buyhold_total_return_%",
        "strategy_sharpe_ratio", "buyhold_sharpe_ratio",
        "strategy_max_drawdown_%", "buyhold_max_drawdown_%",
    ]]

    output = "\n\n".join([
        "### Selected model per stock (chosen on validation data, scored on the test set)",
        to_markdown(selected_table),
        "### Average test results across the 5 stocks, all models",
        to_markdown(average_table),
        f"Reference: always predicting UP would be right {always_up:.1f}% of days on average.",
        "### Backtest on the test period (model strategy vs buy and hold)",
        to_markdown(backtest_table),
    ])

    output_path = REPORTS_DIR / "results_tables.md"
    output_path.write_text(output + "\n", encoding="utf-8")

    print(output)
    print(f"\nSaved -> {output_path}")


if __name__ == "__main__":
    main()