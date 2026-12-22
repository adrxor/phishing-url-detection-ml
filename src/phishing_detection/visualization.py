from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix


def plot_dataset_distribution(frame: pd.DataFrame, output: Path) -> None:
    counts = frame["label"].map({0: "Phishing", 1: "Legitimate"}).value_counts()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(counts.index, counts.values)
    ax.set_title("PhiUSIIL Class Distribution")
    ax.set_ylabel("Number of records")
    ax.bar_label(bars, fmt="{:,.0f}")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_similarity_diagnostic(frame: pd.DataFrame, output: Path) -> None:
    if "URLSimilarityIndex" not in frame.columns:
        return
    data = frame.copy()
    data["Class"] = data["label"].map({0: "Phishing", 1: "Legitimate"})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, group in data.groupby("Class"):
        ax.hist(group["URLSimilarityIndex"], bins=30, alpha=0.55, label=label)
    ax.set_title("URLSimilarityIndex by Class")
    ax.set_xlabel("URLSimilarityIndex")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_metric_comparison(metrics: pd.DataFrame, output: Path) -> None:
    display = metrics[metrics["scenario"] == "full_numeric"].copy()
    if display.empty:
        display = metrics.copy()
    columns = ["accuracy", "precision", "recall", "f1", "specificity", "roc_auc", "pr_auc"]
    ax = display.set_index("model")[columns].plot(kind="bar", figsize=(12, 6))
    ax.set_ylim(0.990, 1.001)
    ax.set_ylabel("Score (zoomed view: 0.990–1.001)")
    ax.set_title("Classifier Performance — Full Numeric Features")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", ncol=2)
    ax.figure.tight_layout()
    ax.figure.savefig(output, dpi=180)
    plt.close(ax.figure)


def plot_confusion_matrices(predictions: dict, y_test: np.ndarray, output_dir: Path) -> None:
    for model_name, y_pred in predictions.items():
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.2, 4.5))
        image = ax.imshow(cm, interpolation="nearest")
        ax.figure.colorbar(image, ax=ax)
        ax.set(
            xticks=[0, 1],
            yticks=[0, 1],
            xticklabels=["Legitimate", "Phishing"],
            yticklabels=["Legitimate", "Phishing"],
            ylabel="Actual class",
            xlabel="Predicted class",
            title=f"Confusion Matrix — {model_name}",
        )
        threshold = cm.max() / 2.0 if cm.size else 0
        for row in range(2):
            for col in range(2):
                ax.text(
                    col,
                    row,
                    f"{cm[row, col]:,}",
                    ha="center",
                    va="center",
                    color="white" if cm[row, col] > threshold else "black",
                )
        fig.tight_layout()
        filename = model_name.lower().replace(" ", "_").replace("-", "")
        fig.savefig(output_dir / f"confusion_matrix_{filename}.png", dpi=180)
        plt.close(fig)


def plot_curves(curve_data: dict, output_dir: Path) -> None:
    fig_roc, ax_roc = plt.subplots(figsize=(7, 5.5))
    fig_pr, ax_pr = plt.subplots(figsize=(7, 5.5))
    for name, (y_true, y_score) in curve_data.items():
        RocCurveDisplay.from_predictions(y_true, y_score, name=name, ax=ax_roc)
        PrecisionRecallDisplay.from_predictions(y_true, y_score, name=name, ax=ax_pr)
    ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax_roc.set_title("ROC Curves — Full Numeric Features")
    ax_pr.set_title("Precision–Recall Curves — Full Numeric Features")
    fig_roc.tight_layout()
    fig_pr.tight_layout()
    fig_roc.savefig(output_dir / "roc_curves.png", dpi=180)
    fig_pr.savefig(output_dir / "precision_recall_curves.png", dpi=180)
    plt.close(fig_roc)
    plt.close(fig_pr)


def plot_workflow(output: Path) -> None:
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(13, 3.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    labels = [
        (0.25, "UCI Dataset"),
        (2.35, "Data Audit\n& Cleaning"),
        (4.55, "Feature\nScenarios"),
        (6.75, "Train / Test\nSplit"),
        (8.95, "Five ML\nClassifiers"),
        (11.05, "Evaluation\n& Analysis"),
    ]
    for x, label in labels:
        box = FancyBboxPatch(
            (x, 1.05), 1.55, 1.05,
            boxstyle="round,pad=0.08,rounding_size=0.08",
            linewidth=1.2,
            edgecolor="black",
            facecolor="white",
        )
        ax.add_patch(box)
        ax.text(x + 0.775, 1.575, label, ha="center", va="center", fontsize=9)
    for index in range(len(labels) - 1):
        x1 = labels[index][0] + 1.58
        x2 = labels[index + 1][0] - 0.04
        ax.add_patch(FancyArrowPatch((x1, 1.58), (x2, 1.58), arrowstyle="->", mutation_scale=12))
    ax.set_title("Experimental Workflow", fontsize=13, pad=10)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
