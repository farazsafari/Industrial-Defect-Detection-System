from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay


def save_evaluation_plots(
    predictions: dict,
    metrics: dict,
    output_dir: str | Path,
    prefix: str,
) -> list[Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _save_curves(predictions, output_dir / f"{prefix}_curves.png"),
        _save_score_distribution(predictions, metrics, output_dir / f"{prefix}_scores.png"),
        _save_confusion_matrix(metrics, output_dir / f"{prefix}_confusion_matrix.png"),
        _save_visuals(predictions["visuals"], metrics, output_dir / f"{prefix}_qualitative.png"),
    ]
    return paths


def save_training_history(history: list[float], path: str | Path) -> Path | None:
    if not history:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.plot(range(1, len(history) + 1), history, marker="o")
    axis.set(title="Autoencoder Training Loss", xlabel="Epoch", ylabel="Mean squared error")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_curves(predictions: dict, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(predictions["labels"], predictions["scores"], ax=axes[0])
    PrecisionRecallDisplay.from_predictions(
        predictions["labels"], predictions["scores"], ax=axes[1]
    )
    axes[0].set_title("Image-level ROC curve")
    axes[1].set_title("Image-level precision-recall curve")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_score_distribution(predictions: dict, metrics: dict, path: Path) -> Path:
    fig, axis = plt.subplots(figsize=(7, 4.5))
    scores = predictions["scores"]
    labels = predictions["labels"]
    sns.histplot(scores[labels == 0], label="Normal", color="#2878B5", kde=True, ax=axis)
    sns.histplot(scores[labels == 1], label="Anomalous", color="#D9534F", kde=True, ax=axis)
    axis.axvline(metrics["image"]["threshold"], color="black", linestyle="--", label="Threshold")
    axis.set(title="Image anomaly-score distribution", xlabel="Anomaly score")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_confusion_matrix(metrics: dict, path: Path) -> Path:
    fig, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        np.asarray(metrics["image"]["confusion_matrix"]),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Anomalous"],
        yticklabels=["Normal", "Anomalous"],
        ax=axis,
    )
    axis.set(title="Image-level confusion matrix", xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def _save_visuals(visuals: list[dict], metrics: dict, path: Path) -> Path:
    count = min(len(visuals), 8)
    fig, axes = plt.subplots(count, 4, figsize=(13, max(3, count * 2.8)), squeeze=False)
    pixel_threshold = metrics["pixel"]["threshold"]
    for row, sample in enumerate(visuals[:count]):
        heatmap = sample["map"]
        predicted_mask = heatmap >= pixel_threshold
        overlay = sample["image"].copy()
        overlay[predicted_mask] = overlay[predicted_mask] * 0.35 + np.array([0.9, 0.1, 0.1]) * 0.65
        panels = [sample["image"], sample["mask"], heatmap, overlay]
        titles = [
            f"{sample['defect_type']} | score={sample['score']:.3f}",
            "Ground truth",
            "Anomaly map",
            "Prediction overlay",
        ]
        for column, (panel, title) in enumerate(zip(panels, titles, strict=True)):
            axes[row, column].imshow(panel, cmap="magma" if column in {1, 2} else None)
            axes[row, column].set_title(title, fontsize=9)
            axes[row, column].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path
