"""Compare models fairly: SELECT on a validation set, REPORT on the test set.

The test set is never used to choose a model.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error

from config import (
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    STOCKS,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from features import chronological_split
from train_models import MODEL_BUILDERS, MODES, load_features, train_and_predict

ML_MODEL_KEYS = [f"{m}_{mode}" for m in MODEL_BUILDERS for mode in MODES]


def validate_candidates(name: str, train: pd.DataFrame) -> pd.DataFrame:
    """Train every candidate on the older part of TRAIN, score on the newer part."""
    sub_train, validation = chronological_split(train, 1 - VALIDATION_RATIO)

    actual = validation["target_close"].values
    persistence_mae = mean_absolute_error(actual, validation["Close"].values)

    rows = []
    for model_name in MODEL_BUILDERS:
        for mode in MODES:
            _, pred_close = train_and_predict(model_name, mode, sub_train, validation)
            mae = mean_absolute_error(actual, pred_close)
            rows.append({
                "stock": name,
                "model": f"{model_name}_{mode}",
                "val_MAE": round(mae, 3),
                "val_persistence_MAE": round(persistence_mae, 3),
                "val_MAE_vs_persistence_%": round((persistence_mae - mae) / persistence_mae * 100, 2),
            })

    table = pd.DataFrame(rows)
    table["val_rows"] = len(validation)
    table["val_start"] = validation.index.min().date()
    table["val_end"] = validation.index.max().date()
    return table


def plot_comparison(results: pd.DataFrame) -> None:
    """Grouped bar charts of TEST results for all ML models."""
    ml = results[results["model"].isin(ML_MODEL_KEYS)]

    # Chart 1: improvement over persistence (positive = better than baseline)
    pivot_mae = ml.pivot(index="stock", columns="model", values="MAE_vs_persistence_%")[ML_MODEL_KEYS]
    ax = pivot_mae.plot(kind="bar", figsize=(13, 6), width=0.85)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("TEST SET: MAE improvement vs persistence baseline (above 0 = beats baseline)")
    ax.set_ylabel("MAE improvement (%)")
    ax.set_xlabel("")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_mae.png", dpi=150)
    plt.close()

    # Chart 2: directional accuracy (50% is coin-flip level)
    pivot_dir = ml.pivot(index="stock", columns="model", values="directional_accuracy_%")[ML_MODEL_KEYS]
    ax = pivot_dir.plot(kind="bar", figsize=(13, 6), width=0.85)
    ax.axhline(50, color="black", linestyle="--", linewidth=1, label="50% (coin flip)")
    ax.set_title("TEST SET: Directional accuracy (UP/DOWN)")
    ax.set_ylabel("Directional accuracy (%)")
    ax.set_xlabel("")
    ax.set_ylim(40, 70)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "model_comparison_direction.png", dpi=150)
    plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results_path = REPORTS_DIR / "model_results.csv"
    if not results_path.exists():
        print("reports/model_results.csv not found. Run src/train_models.py first.")
        return

    test_results = pd.read_csv(results_path)

    validation_tables = []
    selected = {}
    summary_rows = []

    for name in STOCKS:
        print(f"Validating candidates for {name} ...")
        try:
            dataset = load_features(name)
        except FileNotFoundError as error:
            print(f"  SKIPPED: {error}")
            continue

        train, _test = chronological_split(dataset, TRAIN_RATIO)  # test is not touched
        table = validate_candidates(name, train)
        validation_tables.append(table)

        best = table.loc[table["val_MAE"].idxmin()]
        selected[name] = best["model"]

        test_row = test_results[(test_results["stock"] == name) & (test_results["model"] == best["model"])].iloc[0]
        summary_rows.append({
            "stock": name,
            "selected_model": best["model"],
            "beats_persistence_on_validation": bool(best["val_MAE_vs_persistence_%"] > 0),
            "val_MAE_vs_persistence_%": best["val_MAE_vs_persistence_%"],
            "test_MAE": test_row["MAE"],
            "test_MAPE_%": test_row["MAPE_%"],
            "test_directional_accuracy_%": test_row["directional_accuracy_%"],
            "test_MAE_vs_persistence_%": test_row["MAE_vs_persistence_%"],
        })

    if not validation_tables:
        print("Nothing validated. Run src/prepare_dataset.py first.")
        return

    validation_all = pd.concat(validation_tables, ignore_index=True)
    validation_all.to_csv(REPORTS_DIR / "validation_results.csv", index=False)

    with open(MODELS_DIR / "selected_models.json", "w") as file:
        json.dump(selected, file, indent=2)

    summary = pd.DataFrame(summary_rows).set_index("stock")
    summary.to_csv(REPORTS_DIR / "selected_models_summary.csv")

    plot_comparison(test_results)

    print("\n===== VALIDATION RESULTS (used for choosing) =====")
    print(validation_all[["stock", "model", "val_MAE", "val_persistence_MAE",
                          "val_MAE_vs_persistence_%"]].to_string(index=False))

    print("\n===== SELECTED MODEL PER STOCK (chosen on validation, scored on test) =====")
    print(summary.to_string())

    print("\n===== TEST: AVERAGE ACROSS STOCKS (for reporting only) =====")
    average = (
        test_results[test_results["model"].isin(["Persistence"] + ML_MODEL_KEYS)]
        .groupby("model")[["MAPE_%", "directional_accuracy_%", "MAE_vs_persistence_%"]]
        .mean()
        .round(3)
    )
    print(average.to_string())

    print(f"\nSaved: reports/validation_results.csv, reports/selected_models_summary.csv, "
          f"models/selected_models.json")
    print(f"Charts: {FIGURES_DIR}")


if __name__ == "__main__":
    main()