from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ExperimentConfig
from .data import audit_dataset, build_target, write_json
from .features import SCENARIO_DESCRIPTIONS, get_feature_sets
from .models import build_models, requires_scaling
from .preprocessing import build_pipeline
from .evaluation import evaluate_model
from .visualization import (
    plot_confusion_matrices,
    plot_curves,
    plot_dataset_distribution,
    plot_metric_comparison,
    plot_similarity_diagnostic,
    plot_workflow,
)

LOGGER = logging.getLogger(__name__)


def _stratified_cap(x: pd.DataFrame, y: pd.Series, cap: int, seed: int):
    if cap <= 0 or len(x) <= cap:
        return x, y
    x_keep, _, y_keep, _ = train_test_split(
        x,
        y,
        train_size=cap,
        random_state=seed,
        stratify=y,
    )
    return x_keep, y_keep


def run_experiment(
    frame: pd.DataFrame,
    config: ExperimentConfig,
    results_dir: Path,
    figures_dir: Path,
    models_dir: Path,
    scenarios: list[str] | None = None,
) -> pd.DataFrame:
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    audit = audit_dataset(frame)
    write_json(audit, results_dir / "dataset_audit.json")
    write_json(config.to_dict(), results_dir / "experiment_config.json")
    plot_dataset_distribution(frame, figures_dir / "dataset_distribution.png")
    plot_similarity_diagnostic(frame, figures_dir / "url_similarity_diagnostic.png")
    plot_workflow(figures_dir / "experimental_workflow.png")

    feature_sets = get_feature_sets(frame.columns)
    requested = scenarios or list(feature_sets)
    unknown = sorted(set(requested) - set(feature_sets))
    if unknown:
        raise ValueError(f"Unknown scenario(s): {unknown}. Available: {sorted(feature_sets)}")

    y = build_target(frame)
    x_train_all, x_test_all, y_train, y_test = train_test_split(
        frame,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    split_info = {
        "random_state": config.random_state,
        "test_size": config.test_size,
        "train_rows": int(len(x_train_all)),
        "test_rows": int(len(x_test_all)),
        "train_class_counts_phishing_positive": {
            str(k): int(v) for k, v in y_train.value_counts().sort_index().items()
        },
        "test_class_counts_phishing_positive": {
            str(k): int(v) for k, v in y_test.value_counts().sort_index().items()
        },
        "positive_class": "phishing",
        "split_type": "stratified random hold-out; not domain-disjoint or time-based",
    }
    write_json(split_info, results_dir / "split_info.json")

    models = build_models(config)
    rows: list[dict] = []
    full_scenario_predictions = {}
    full_scenario_curves = {}
    full_scenario_rf_importance = None

    metadata = {
        "scenario_descriptions": SCENARIO_DESCRIPTIONS,
        "features": {},
        "excluded_columns": sorted(
            {"FILENAME", "URL", "Domain", "TLD", "Title", "label"}
        ),
    }

    for scenario in requested:
        selected = feature_sets[scenario]
        metadata["features"][scenario] = selected
        LOGGER.info("Scenario %s: %d features", scenario, len(selected))
        x_train = x_train_all[selected].copy()
        x_test = x_test_all[selected].copy()

        scenario_dir = models_dir / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)

        for model_name, estimator in models.items():
            fit_x, fit_y = x_train, y_train
            if model_name == "K-Nearest Neighbors":
                fit_x, fit_y = _stratified_cap(
                    x_train,
                    y_train,
                    config.knn_train_cap,
                    config.random_state,
                )

            pipeline = build_pipeline(estimator, scale=requires_scaling(model_name))
            start = time.perf_counter()
            pipeline.fit(fit_x, fit_y)
            train_seconds = time.perf_counter() - start

            result, y_pred, y_score, predict_seconds, _ = evaluate_model(
                pipeline,
                x_test,
                y_test,
            )
            row = {
                "scenario": scenario,
                "model": model_name,
                "n_features": len(selected),
                "train_rows": len(x_train),
                "fit_train_rows": len(fit_x),
                "test_rows": len(x_test),
                "train_seconds": train_seconds,
                "predict_seconds": predict_seconds,
                **result,
            }
            rows.append(row)
            LOGGER.info(
                "%s | %s | F1=%.5f | Recall=%.5f | PR-AUC=%.5f",
                scenario,
                model_name,
                result["f1"],
                result["recall"],
                result["pr_auc"],
            )

            if config.save_predictions:
                pred_frame = pd.DataFrame(
                    {
                        "actual_phishing": y_test.to_numpy(),
                        "predicted_phishing": y_pred,
                        "score": y_score,
                    },
                    index=y_test.index,
                )
                prediction_dir = results_dir / "predictions" / scenario
                prediction_dir.mkdir(parents=True, exist_ok=True)
                pred_frame.to_csv(
                    prediction_dir / f"{model_name.lower().replace(' ', '_').replace('-', '')}.csv",
                    index_label="source_row_index",
                )

            if config.save_models:
                artifact = {
                    "pipeline": pipeline,
                    "features": selected,
                    "scenario": scenario,
                    "model_name": model_name,
                    "positive_class": "phishing",
                }
                joblib.dump(artifact, scenario_dir / f"{model_name.lower().replace(' ', '_').replace('-', '')}.joblib")

            if scenario == "full_numeric":
                full_scenario_predictions[model_name] = y_pred
                full_scenario_curves[model_name] = (y_test.to_numpy(), y_score)
                if model_name == "Random Forest":
                    classifier = pipeline.named_steps["classifier"]
                    full_scenario_rf_importance = pd.DataFrame(
                        {
                            "feature": selected,
                            "importance": classifier.feature_importances_,
                        }
                    ).sort_values("importance", ascending=False)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(results_dir / "metrics.csv", index=False)
    write_json(metrics.to_dict(orient="records"), results_dir / "metrics.json")
    write_json(metadata, results_dir / "feature_metadata.json")

    if full_scenario_predictions:
        plot_confusion_matrices(full_scenario_predictions, y_test.to_numpy(), figures_dir)
        plot_curves(full_scenario_curves, figures_dir)
        if full_scenario_rf_importance is not None:
            full_scenario_rf_importance.to_csv(
                results_dir / "random_forest_feature_importance.csv", index=False
            )
            ax = full_scenario_rf_importance.head(20).iloc[::-1].plot(
                x="feature", y="importance", kind="barh", legend=False, figsize=(9, 7)
            )
            ax.set_title("Random Forest — Top 20 Feature Importances")
            ax.set_xlabel("Importance")
            ax.set_ylabel("Feature")
            ax.figure.tight_layout()
            ax.figure.savefig(figures_dir / "random_forest_feature_importance.png", dpi=180)
            import matplotlib.pyplot as plt
            plt.close(ax.figure)

    plot_metric_comparison(metrics, figures_dir / "model_comparison_full_numeric.png")
    return metrics
