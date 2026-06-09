from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode, v2

from industrial_defect_detection.utils import IMAGENET_MEAN, IMAGENET_STD

Split = Literal["train", "validation", "test"]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class MVTecRecord:
    image_path: Path
    mask_path: Path | None
    defect_type: str
    label: int


def _images_in(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_EXTENSIONS)


def build_records(
    root: str | Path,
    category: str,
    split: Split,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> list[MVTecRecord]:
    category_root = Path(root) / category
    if not category_root.exists():
        raise FileNotFoundError(
            f"MVTec category not found: {category_root}. Run scripts/download_mvtec.py first."
        )

    if split in {"train", "validation"}:
        images = _images_in(category_root / "train" / "good")
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(images), generator=generator).tolist()
        images = [images[index] for index in order]
        validation_size = max(1, round(len(images) * validation_fraction))
        selected = images[:validation_size] if split == "validation" else images[validation_size:]
        return [MVTecRecord(path, None, "good", 0) for path in selected]

    records: list[MVTecRecord] = []
    for defect_dir in sorted((category_root / "test").iterdir()):
        if not defect_dir.is_dir():
            continue
        for image_path in _images_in(defect_dir):
            if defect_dir.name == "good":
                records.append(MVTecRecord(image_path, None, "good", 0))
                continue
            mask_name = f"{image_path.stem}_mask.png"
            mask_path = category_root / "ground_truth" / defect_dir.name / mask_name
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing ground-truth mask: {mask_path}")
            records.append(MVTecRecord(image_path, mask_path, defect_dir.name, 1))
    return records


class MVTecDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        category: str,
        split: Split,
        image_size: int = 224,
        validation_fraction: float = 0.15,
        seed: int = 42,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.records = build_records(root, category, split, validation_fraction, seed)

        transforms: list = [v2.Resize((image_size, image_size), antialias=True)]
        if augment:
            transforms.extend(
                [
                    v2.RandomHorizontalFlip(),
                    v2.RandomVerticalFlip(),
                    v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
                ]
            )
        transforms.extend(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.image_transform = v2.Compose(transforms)
        self.mask_transform = v2.Compose(
            [
                v2.Resize((image_size, image_size), interpolation=InterpolationMode.NEAREST),
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        if record.mask_path is None:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        else:
            mask = self.mask_transform(Image.open(record.mask_path).convert("L"))
            mask = (mask > 0.5).float()
        return {
            "image": self.image_transform(image),
            "mask": mask,
            "label": record.label,
            "path": str(record.image_path),
            "defect_type": record.defect_type,
        }


def validate_mvtec_root(root: str | Path) -> dict[str, dict[str, int]]:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    summary: dict[str, dict[str, int]] = {}
    for category_root in sorted(path for path in root.iterdir() if path.is_dir()):
        train = _images_in(category_root / "train" / "good")
        good_test = _images_in(category_root / "test" / "good")
        anomalous = sum(
            len(_images_in(path))
            for path in (category_root / "test").iterdir()
            if path.is_dir() and path.name != "good"
        )
        masks = sum(
            len(_images_in(path))
            for path in (category_root / "ground_truth").iterdir()
            if path.is_dir()
        )
        if anomalous != masks:
            raise ValueError(
                f"{category_root.name}: found {anomalous} anomalous images but {masks} masks"
            )
        summary[category_root.name] = {
            "train_good": len(train),
            "test_good": len(good_test),
            "test_anomalous": anomalous,
            "masks": masks,
        }
    if not summary:
        raise ValueError(f"No MVTec categories found under {root}")
    return summary
