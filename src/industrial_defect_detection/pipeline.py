from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from industrial_defect_detection.config import load_config, save_config, with_category
from industrial_defect_detection.data.mvtec import MVTecDataset
from industrial_defect_detection.evaluation.evaluator import calibrate_thresholds, evaluate
from industrial_defect_detection.models import AutoencoderDetector, PatchCore
from industrial_defect_detection.utils import get_device, load_json, save_json, seed_everything
from industrial_defect_detection.visualization.plots import (
    save_evaluation_plots,
    save_training_history,
)


def create_detector(config: dict[str, Any], device):
    name = config["model"]["name"]
    if name == "patchcore":
        return PatchCore.from_config(config, device)
    if name == "autoencoder":
        return AutoencoderDetector.from_config(config, device)
    raise ValueError(f"Unknown model: {name}")


def load_detector(artifact_dir: str | Path, device):
    artifact_dir = Path(artifact_dir)
    metadata = load_json(artifact_dir / "metadata.json")
    if metadata["model"] == "patchcore":
        return PatchCore.load(artifact_dir, device)
    if metadata["model"] == "autoencoder":
        return AutoencoderDetector.load(artifact_dir, device)
    raise ValueError(f"Unknown model in artifact metadata: {metadata['model']}")


def create_loader(
    config: dict[str, Any],
    split: str,
    augment: bool = False,
    shuffle: bool = False,
) -> DataLoader:
    data = config["data"]
    dataset = MVTecDataset(
        root=data["root"],
        category=data["category"],
        split=split,
        image_size=data.get("image_size", 224),
        validation_fraction=data.get("validation_fraction", 0.15),
        seed=config["experiment"].get("seed", 42),
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=data.get("batch_size", 8),
        shuffle=shuffle,
        num_workers=data.get("num_workers", 0),
        pin_memory=False,
    )


def artifact_path(config: dict[str, Any]) -> Path:
    return (
        Path(config["experiment"].get("output_dir", "artifacts"))
        / config["model"]["name"]
        / config["data"]["category"]
    )


def train_experiment(config: dict[str, Any], device_name: str = "auto") -> Path:
    seed_everything(config["experiment"].get("seed", 42))
    device = get_device(device_name)
    detector = create_detector(config, device)
    train_loader = create_loader(
        config,
        "train",
        augment=config["model"]["name"] == "autoencoder",
        shuffle=config["model"]["name"] == "autoencoder",
    )
    detector.fit(train_loader)
    validation_loader = create_loader(config, "validation")
    thresholds = calibrate_thresholds(
        detector, validation_loader, config.get("threshold", {}).get("quantile", 0.99)
    )

    output = artifact_path(config)
    detector.save(output)
    save_config(config, output / "config.yaml")
    metadata = {
        "model": config["model"]["name"],
        "category": config["data"]["category"],
        "image_size": config["data"].get("image_size", 224),
        "thresholds": thresholds,
        "device_used_for_training": str(device),
        "num_train_images": len(train_loader.dataset),
        "num_validation_images": len(validation_loader.dataset),
    }
    if detector.name == "patchcore":
        metadata["memory_bank_patches"] = len(detector.memory_bank)
        metadata["embedding_dimension"] = detector.memory_bank.shape[1]
    if detector.name == "autoencoder":
        metadata["training_history"] = detector.training_history
        save_training_history(detector.training_history, output / "training_loss.png")
    save_json(metadata, output / "metadata.json")
    return output


def evaluate_experiment(artifact_dir: str | Path, device_name: str = "auto") -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    device = get_device(device_name)
    config = load_config(artifact_dir / "config.yaml")
    metadata = load_json(artifact_dir / "metadata.json")
    detector = load_detector(artifact_dir, device)
    test_loader = create_loader(config, "test")
    metrics, predictions = evaluate(detector, test_loader, metadata["thresholds"])
    metrics.update({"model": metadata["model"], "category": metadata["category"]})
    save_json(metrics, artifact_dir / "metrics.json")
    save_evaluation_plots(
        predictions,
        metrics,
        artifact_dir / "figures",
        f"{metadata['model']}_{metadata['category']}",
    )
    metadata["metrics"] = metrics
    save_json(metadata, artifact_dir / "metadata.json")
    return metrics


def run_experiment(config_path: str | Path, category: str | None = None, device: str = "auto"):
    config = load_config(config_path)
    if category:
        config = with_category(config, category)
    output = train_experiment(config, device)
    return output, evaluate_experiment(output, device)


def run_benchmark(config_path: str | Path, device: str = "auto") -> list[dict[str, Any]]:
    benchmark = load_config(config_path)
    rows: list[dict[str, Any]] = []
    for category in benchmark["categories"]:
        for model_name in benchmark["models"]:
            model_config = load_config(benchmark[f"{model_name}_config"])
            model_config = with_category(model_config, category)
            output = train_experiment(model_config, device)
            metrics = evaluate_experiment(output, device)
            rows.append(_flatten_metrics(metrics))
            _write_benchmark_outputs(rows, benchmark["report_dir"])
    return rows


def _flatten_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": metrics["model"],
        "category": metrics["category"],
        "image_auroc": metrics["image"]["auroc"],
        "image_average_precision": metrics["image"]["average_precision"],
        "image_f1": metrics["image"]["f1"],
        "pixel_auroc": metrics["pixel"]["auroc"],
        "pixel_average_precision": metrics["pixel"]["average_precision"],
        "pixel_f1": metrics["pixel"]["f1"],
        "latency_ms_per_image": metrics["latency_ms_per_image"],
        "num_test_images": metrics["num_test_images"],
    }


def _write_benchmark_outputs(rows: list[dict[str, Any]], report_dir: str | Path) -> None:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with (report_dir / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Reproduced Benchmark Results",
        "",
        "Metrics below were produced by this repository using the documented normal-only protocol.",
        "",
        "| Model | Category | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['category']} | {row['image_auroc']:.4f} | "
            f"{row['image_average_precision']:.4f} | {row['pixel_auroc']:.4f} | "
            f"{row['pixel_average_precision']:.4f} | {row['latency_ms_per_image']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## Mean Performance",
            "",
            "| Model | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Latency (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model_name in sorted({row["model"] for row in rows}):
        model_rows = [row for row in rows if row["model"] == model_name]

        def mean(key: str, selected_rows: list[dict[str, Any]] = model_rows) -> float:
            return statistics.fmean(row[key] for row in selected_rows)

        lines.append(
            f"| {model_name} | {mean('image_auroc'):.4f} | "
            f"{mean('image_average_precision'):.4f} | {mean('pixel_auroc'):.4f} | "
            f"{mean('pixel_average_precision'):.4f} | {mean('latency_ms_per_image'):.1f} |"
        )
    lines.extend(
        [
            "",
            "The benchmark was reproduced on an Intel Core i9 CPU at 224 x 224 input resolution. "
            "Thresholds were calibrated exclusively from held-out normal validation images.",
        ]
    )
    (report_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _save_benchmark_plot(rows, report_dir / "figures" / "benchmark_comparison.png")


def _save_benchmark_plot(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{row['model']}\n{row['category']}" for row in rows]
    positions = range(len(rows))
    width = 0.38
    fig, axis = plt.subplots(figsize=(max(8, len(rows) * 1.4), 5))
    axis.bar(
        [position - width / 2 for position in positions],
        [row["image_auroc"] for row in rows],
        width,
        label="Image AUROC",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        [row["pixel_auroc"] for row in rows],
        width,
        label="Pixel AUROC",
    )
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("AUROC")
    axis.set_xticks(list(positions), labels)
    axis.set_title("Industrial anomaly-detection benchmark")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
