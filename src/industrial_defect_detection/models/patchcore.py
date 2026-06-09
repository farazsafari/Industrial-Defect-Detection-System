from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from tqdm import tqdm


class WideResNetFeatureExtractor(nn.Module):
    def __init__(
        self, layers: Iterable[str] = ("layer2", "layer3"), pretrained: bool = True
    ) -> None:
        super().__init__()
        self.layers = tuple(layers)
        weights = Wide_ResNet50_2_Weights.DEFAULT if pretrained else None
        self.backbone = wide_resnet50_2(weights=weights)
        self.backbone.eval()
        self.features: dict[str, torch.Tensor] = {}
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for name in self.layers:
            module = getattr(self.backbone, name, None)
            if module is None:
                raise ValueError(f"Unknown WideResNet layer: {name}")
            module.register_forward_hook(self._hook(name))

    def _hook(self, name: str):
        def capture(_module, _inputs, output):
            self.features[name] = output

        return capture

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        self.features.clear()
        self.backbone(images)
        return [self.features[name] for name in self.layers]


class PatchCore:
    name = "patchcore"

    def __init__(
        self,
        device: torch.device,
        layers: Iterable[str] = ("layer2", "layer3"),
        coreset_ratio: float = 0.01,
        embedding_dim: int = 384,
        projection_dim: int = 128,
        max_coreset_candidates: int = 20000,
        max_memory_patches: int = 12000,
        neighbors: int = 1,
        distance_chunk_size: int = 2048,
        seed: int = 42,
        pretrained_backbone: bool = True,
    ) -> None:
        self.device = device
        self.layers = tuple(layers)
        self.coreset_ratio = coreset_ratio
        self.embedding_dim = embedding_dim
        self.projection_dim = projection_dim
        self.max_coreset_candidates = max_coreset_candidates
        self.max_memory_patches = max_memory_patches
        self.neighbors = neighbors
        self.distance_chunk_size = distance_chunk_size
        self.seed = seed
        self.extractor = WideResNetFeatureExtractor(self.layers, pretrained=pretrained_backbone).to(
            device
        )
        self.embedding_projection: torch.Tensor | None = None
        self.memory_bank: torch.Tensor | None = None

    @classmethod
    def from_config(cls, config: dict, device: torch.device) -> PatchCore:
        model = config["model"]
        return cls(
            device=device,
            layers=model.get("layers", ("layer2", "layer3")),
            coreset_ratio=model.get("coreset_ratio", 0.01),
            embedding_dim=model.get("embedding_dim", 384),
            projection_dim=model.get("projection_dim", 128),
            max_coreset_candidates=model.get("max_coreset_candidates", 20000),
            max_memory_patches=model.get("max_memory_patches", 12000),
            neighbors=model.get("neighbors", 1),
            distance_chunk_size=model.get("distance_chunk_size", 2048),
            seed=config["experiment"].get("seed", 42),
        )

    @torch.inference_mode()
    def _embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        feature_maps = self.extractor(images.to(self.device))
        pooled = [
            F.avg_pool2d(features, kernel_size=3, stride=1, padding=1) for features in feature_maps
        ]
        height, width = pooled[0].shape[-2:]
        aligned = [
            features
            if features.shape[-2:] == (height, width)
            else F.interpolate(features, size=(height, width), mode="bilinear", align_corners=False)
            for features in pooled
        ]
        embeddings = (
            torch.cat(aligned, dim=1)
            .permute(0, 2, 3, 1)
            .reshape(-1, sum(x.shape[1] for x in aligned))
        )
        if self.embedding_projection is None:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            projection = torch.randn(
                embeddings.shape[1], self.embedding_dim, generator=generator, dtype=torch.float32
            ) / math.sqrt(self.embedding_dim)
            self.embedding_projection = projection
        embeddings = embeddings @ self.embedding_projection.to(embeddings.device)
        return F.normalize(embeddings, dim=1), (height, width)

    @torch.inference_mode()
    def fit(self, loader) -> None:
        embeddings: list[torch.Tensor] = []
        self.extractor.eval()
        for batch in tqdm(loader, desc="Extracting PatchCore features", leave=False):
            batch_embeddings, _ = self._embed(batch["image"])
            embeddings.append(batch_embeddings.cpu())
        all_embeddings = torch.cat(embeddings)
        self.memory_bank = self._select_coreset(all_embeddings).contiguous()

    def _select_coreset(self, embeddings: torch.Tensor) -> torch.Tensor:
        generator = torch.Generator().manual_seed(self.seed)
        if len(embeddings) > self.max_coreset_candidates:
            indices = torch.randperm(len(embeddings), generator=generator)[
                : self.max_coreset_candidates
            ]
            candidates = embeddings[indices]
        else:
            candidates = embeddings

        size = min(
            self.max_memory_patches,
            len(candidates),
            max(1, round(len(candidates) * self.coreset_ratio)),
        )
        projection = torch.randn(
            candidates.shape[1], self.projection_dim, generator=generator
        ) / math.sqrt(self.projection_dim)
        reduced = F.normalize(candidates @ projection, dim=1)
        selected = [int(torch.randint(len(reduced), (1,), generator=generator).item())]
        min_distances = torch.full((len(reduced),), float("inf"))
        for _ in tqdm(range(1, size), desc="Selecting coreset", leave=False):
            point = reduced[selected[-1]].unsqueeze(0)
            distances = torch.cdist(reduced, point).squeeze(1)
            min_distances = torch.minimum(min_distances, distances)
            selected.append(int(torch.argmax(min_distances).item()))
        return candidates[selected]

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.memory_bank is None:
            raise RuntimeError("PatchCore has not been fitted or loaded.")
        embeddings, (height, width) = self._embed(images)
        bank = self.memory_bank.to(self.device)
        nearest: list[torch.Tensor] = []
        for chunk in embeddings.split(self.distance_chunk_size):
            distances = torch.cdist(chunk, bank)
            nearest.append(distances.topk(self.neighbors, largest=False, dim=1).values.mean(dim=1))
        patch_scores = torch.cat(nearest)
        maps = patch_scores.reshape(len(images), 1, height, width)
        maps = F.interpolate(maps, size=images.shape[-2:], mode="bilinear", align_corners=False)
        image_scores = maps.flatten(1).amax(dim=1)
        return image_scores.cpu(), maps.cpu()

    def save(self, directory: str | Path) -> None:
        if self.memory_bank is None or self.embedding_projection is None:
            raise RuntimeError("Cannot save an unfitted PatchCore model.")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "memory_bank": self.memory_bank,
                "embedding_projection": self.embedding_projection,
                "backbone_state_dict": {
                    name: tensor.cpu()
                    for name, tensor in self.extractor.backbone.state_dict().items()
                },
                "parameters": {
                    "layers": self.layers,
                    "coreset_ratio": self.coreset_ratio,
                    "embedding_dim": self.embedding_dim,
                    "projection_dim": self.projection_dim,
                    "max_coreset_candidates": self.max_coreset_candidates,
                    "max_memory_patches": self.max_memory_patches,
                    "neighbors": self.neighbors,
                    "distance_chunk_size": self.distance_chunk_size,
                    "seed": self.seed,
                },
            },
            directory / "model.pt",
        )

    @classmethod
    def load(cls, directory: str | Path, device: torch.device) -> PatchCore:
        checkpoint = torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True)
        backbone_state = checkpoint.get("backbone_state_dict")
        model = cls(
            device=device,
            pretrained_backbone=backbone_state is None,
            **checkpoint["parameters"],
        )
        if backbone_state is not None:
            model.extractor.backbone.load_state_dict(backbone_state)
        model.memory_bank = checkpoint["memory_bank"]
        model.embedding_projection = checkpoint["embedding_projection"]
        return model
