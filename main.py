from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from phishing_detection.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_FIGURES_DIR,
    DEFAULT_MODELS_DIR,
    DEFAULT_RESULTS_DIR,
    ExperimentConfig,
)
from phishing_detection.data import download_dataset, load_dataset
from phishing_detection.experiment import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate classical ML models on the UCI PhiUSIIL dataset."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the dataset CSV.")
    parser.add_argument("--download", action="store_true", help="Download the dataset from UCI if missing.")
    parser.add_argument("--test-size", type=float, default=0.20, help="Hold-out test ratio (default: 0.20).")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--rf-estimators", type=int, default=30, help="Number of Random Forest trees (default: 30)."
    )
    parser.add_argument(
        "--knn-train-cap", type=int, default=12_000,
        help="Maximum KNN training rows; use 0 for all rows (default: 12000).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=[
            "full_numeric",
            "without_similarity",
            "url_features",
            "url_features_without_similarity",
        ],
        default=None,
        help="Feature scenarios to run; default: all four.",
    )
    parser.add_argument("--save-models", action="store_true", help="Persist trained pipelines with joblib.")
    parser.add_argument("--save-predictions", action="store_true", help="Persist hold-out predictions for each model.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        data_path = args.data
        if not data_path.exists():
            if not args.download:
                raise FileNotFoundError(
                    f"Dataset not found: {data_path}. Use --download or pass --data."
                )
            data_path = download_dataset(data_path)

        frame = load_dataset(data_path)
        config = ExperimentConfig(
            random_state=args.random_state,
            test_size=args.test_size,
            knn_train_cap=args.knn_train_cap,
            random_forest_estimators=args.rf_estimators,
            save_models=args.save_models,
            save_predictions=args.save_predictions,
        )
        metrics = run_experiment(
            frame=frame,
            config=config,
            results_dir=args.results_dir,
            figures_dir=args.figures_dir,
            models_dir=args.models_dir,
            scenarios=args.scenarios,
        )

        columns = [
            "scenario", "model", "accuracy", "precision", "recall", "f1",
            "specificity", "roc_auc", "pr_auc", "train_seconds", "predict_seconds",
        ]
        print("\nExperiment results")
        print(metrics[columns].to_string(index=False, float_format=lambda value: f"{value:.5f}"))
        print(f"\nMetrics: {args.results_dir / 'metrics.csv'}")
        print(f"Figures: {args.figures_dir}")
        return 0
    except Exception as exc:
        logging.exception("Experiment failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
