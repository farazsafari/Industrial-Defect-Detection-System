from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

from industrial_defect_detection.evaluation.metrics import binary_metrics, pixel_metrics
from industrial_defect_detection.utils import denormalize_image


@torch.inference_mode()
def calibrate_thresholds(detector, loader, quantile: float = 0.99) -> dict[str, float]:
    image_scores: list[np.ndarray] = []
    pixel_scores: list[np.ndarray] = []
    for batch in tqdm(loader, desc="Calibrating thresholds", leave=False):
        scores, maps = detector.predict_batch(batch["image"])
        image_scores.append(scores.numpy())
        pixel_scores.append(maps.numpy().reshape(-1))
    pixel_quantile = min(0.999, 1 - (1 - quantile) / 10)
    return {
        "image": float(np.quantile(np.concatenate(image_scores), quantile)),
        "pixel": float(np.quantile(np.concatenate(pixel_scores), pixel_quantile)),
        "image_quantile": quantile,
        "pixel_quantile": pixel_quantile,
    }


@torch.inference_mode()
def evaluate(
    detector,
    loader,
    thresholds: dict[str, float],
    max_visuals: int = 12,
) -> tuple[dict[str, Any], dict[str, Any]]:
    image_scores: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    maps: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    paths: list[str] = []
    defect_types: list[str] = []
    visuals: list[dict[str, Any]] = []
    elapsed = 0.0
    examples = 0

    for batch in tqdm(loader, desc="Evaluating", leave=False):
        started = time.perf_counter()
        scores, anomaly_maps = detector.predict_batch(batch["image"])
        elapsed += time.perf_counter() - started
        examples += len(scores)
        batch_labels = np.asarray(batch["label"], dtype=np.uint8)
        batch_masks = batch["mask"].numpy()[:, 0]
        batch_maps = anomaly_maps.numpy()[:, 0]

        image_scores.append(scores.numpy())
        labels.append(batch_labels)
        maps.append(batch_maps)
        masks.append(batch_masks)
        paths.extend(batch["path"])
        defect_types.extend(batch["defect_type"])

        for index in range(len(scores)):
            if len(visuals) >= max_visuals:
                break
            if int(batch_labels[index]) == 1 or len(visuals) < max_visuals // 3:
                visuals.append(
                    {
                        "image": denormalize_image(batch["image"][index]),
                        "mask": batch_masks[index],
                        "map": batch_maps[index],
                        "score": float(scores[index]),
                        "label": int(batch_labels[index]),
                        "defect_type": batch["defect_type"][index],
                    }
                )

    scores_array = np.concatenate(image_scores)
    labels_array = np.concatenate(labels)
    maps_array = np.concatenate(maps)
    masks_array = np.concatenate(masks)
    metrics = {
        "image": binary_metrics(labels_array, scores_array, thresholds["image"]),
        "pixel": pixel_metrics(masks_array, maps_array, thresholds["pixel"]),
        "latency_ms_per_image": float(elapsed / max(examples, 1) * 1000),
        "num_test_images": int(examples),
    }
    predictions = {
        "scores": scores_array,
        "labels": labels_array,
        "maps": maps_array,
        "masks": masks_array,
        "paths": paths,
        "defect_types": defect_types,
        "visuals": visuals,
    }
    return metrics, predictions
