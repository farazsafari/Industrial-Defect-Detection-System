from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from industrial_defect_detection.pipeline import load_detector
from industrial_defect_detection.utils import IMAGENET_MEAN, IMAGENET_STD, get_device, load_json


def load_artifact(artifact_dir: str | Path, device_name: str = "auto"):
    artifact_dir = Path(artifact_dir)
    metadata = load_json(artifact_dir / "metadata.json")
    detector = load_detector(artifact_dir, get_device(device_name))
    return detector, metadata


def preprocess(image: Image.Image, image_size: int) -> torch.Tensor:
    transform = v2.Compose(
        [
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transform(image.convert("RGB")).unsqueeze(0)


@torch.inference_mode()
def predict_image(detector, metadata: dict[str, Any], image: Image.Image) -> dict[str, Any]:
    display_image = image.convert("RGB").resize(
        (metadata["image_size"], metadata["image_size"]), Image.Resampling.BILINEAR
    )
    scores, maps = detector.predict_batch(preprocess(image, metadata["image_size"]))
    score = float(scores[0])
    anomaly_map = maps[0, 0].numpy()
    threshold = float(metadata["thresholds"]["image"])
    pixel_threshold = float(metadata["thresholds"]["pixel"])
    overlay = create_overlay(display_image, anomaly_map, pixel_threshold)
    return {
        "category": metadata["category"],
        "model": metadata["model"],
        "score": score,
        "threshold": threshold,
        "is_anomalous": score >= threshold,
        "anomaly_map": anomaly_map,
        "overlay": overlay,
    }


def create_overlay(
    image: Image.Image, anomaly_map: np.ndarray, pixel_threshold: float
) -> Image.Image:
    pixels = np.asarray(image).astype(np.float32) / 255
    mask = anomaly_map >= pixel_threshold
    pixels[mask] = pixels[mask] * 0.35 + np.array([0.95, 0.1, 0.1]) * 0.65
    return Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8))


def image_to_base64(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")
