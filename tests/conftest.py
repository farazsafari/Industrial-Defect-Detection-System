from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def tiny_mvtec(tmp_path: Path) -> Path:
    category = tmp_path / "mvtec" / "widget"
    rng = np.random.default_rng(42)

    def save_image(path: Path, array: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(array.astype(np.uint8)).save(path)

    for index in range(8):
        image = np.full((40, 40, 3), 115, dtype=np.uint8)
        image += rng.integers(0, 8, image.shape, dtype=np.uint8)
        save_image(category / "train" / "good" / f"{index:03d}.png", image)

    for index in range(2):
        image = np.full((40, 40, 3), 118, dtype=np.uint8)
        save_image(category / "test" / "good" / f"{index:03d}.png", image)

    for index in range(2):
        image = np.full((40, 40, 3), 118, dtype=np.uint8)
        image[12:28, 12:28] = [240, 20, 20]
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[12:28, 12:28] = 255
        save_image(category / "test" / "crack" / f"{index:03d}.png", image)
        save_image(category / "ground_truth" / "crack" / f"{index:03d}_mask.png", mask)
    return tmp_path / "mvtec"
