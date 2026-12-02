"""Run the whole StockSense AI pipeline, in order, stopping at the first failure.

Usage (from the project root):  python src\\run_pipeline.py
"""

import subprocess
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

STEPS = [
    "data_fetch.py",
    "data_cleaning.py",
    "eda.py",
    "prepare_dataset.py",
    "verify_features.py",
    "train_models.py",
    "compare_models.py",
    "evaluate_results.py",
    "backtest.py",
    "make_results_table.py",
]


def main() -> None:
    start = time.time()

    for step in STEPS:
        print(f"\n{'=' * 60}\nRUNNING: {step}\n{'=' * 60}")
        step_start = time.time()
        result = subprocess.run([sys.executable, str(SRC_DIR / step)], cwd=PROJECT_ROOT)

        if result.returncode != 0:
            print(f"\nFAILED at {step}. Fix the error above, then run this script again.")
            sys.exit(result.returncode)
        print(f"Finished {step} in {time.time() - step_start:.1f}s")

    print(f"\nPIPELINE COMPLETE in {(time.time() - start) / 60:.1f} minutes.")
    print("Next: python -m pytest -q   and   streamlit run app\\app.py")


if __name__ == "__main__":
    main()