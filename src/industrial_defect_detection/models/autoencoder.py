from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm


class ConvolutionalAutoencoder(nn.Module):
    def __init__(self, latent_channels: int = 256) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            self._block(3, 32),
            self._block(32, 64),
            self._block(64, 128),
            self._block(128, latent_channels),
        )
        self.decoder = nn.Sequential(
            self._up_block(latent_channels, 128),
            self._up_block(128, 64),
            self._up_block(64, 32),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
        )

    @staticmethod
    def _block(input_channels: int, output_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, stride=2, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _up_block(input_channels: int, output_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.ConvTranspose2d(input_channels, output_channels, 4, stride=2, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(images))


class AutoencoderDetector:
    name = "autoencoder"

    def __init__(
        self,
        device: torch.device,
        latent_channels: int = 256,
        epochs: int = 20,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
    ) -> None:
        self.device = device
        self.latent_channels = latent_channels
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.network = ConvolutionalAutoencoder(latent_channels).to(device)
        self.training_history: list[float] = []

    @classmethod
    def from_config(cls, config: dict, device: torch.device) -> AutoencoderDetector:
        model = config["model"]
        return cls(
            device=device,
            latent_channels=model.get("latent_channels", 256),
            epochs=model.get("epochs", 20),
            learning_rate=model.get("learning_rate", 1e-3),
            weight_decay=model.get("weight_decay", 1e-5),
        )

    def fit(self, loader) -> None:
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        self.training_history = []
        for epoch in range(self.epochs):
            self.network.train()
            total_loss = 0.0
            examples = 0
            progress = tqdm(
                loader, desc=f"Autoencoder epoch {epoch + 1}/{self.epochs}", leave=False
            )
            for batch in progress:
                images = batch["image"].to(self.device)
                optimizer.zero_grad(set_to_none=True)
                reconstruction = self.network(images)
                loss = F.mse_loss(reconstruction, images)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(images)
                examples += len(images)
                progress.set_postfix(loss=f"{loss.item():.4f}")
            self.training_history.append(total_loss / max(examples, 1))

    @torch.inference_mode()
    def predict_batch(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.network.eval()
        images = images.to(self.device)
        reconstruction = self.network(images)
        maps = (images - reconstruction).pow(2).mean(dim=1, keepdim=True)
        maps = F.avg_pool2d(maps, kernel_size=7, stride=1, padding=3)
        image_scores = maps.flatten(1).amax(dim=1)
        return image_scores.cpu(), maps.cpu()

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.network.state_dict(),
                "parameters": {
                    "latent_channels": self.latent_channels,
                    "epochs": self.epochs,
                    "learning_rate": self.learning_rate,
                    "weight_decay": self.weight_decay,
                },
                "training_history": self.training_history,
            },
            directory / "model.pt",
        )

    @classmethod
    def load(cls, directory: str | Path, device: torch.device) -> AutoencoderDetector:
        checkpoint = torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True)
        model = cls(device=device, **checkpoint["parameters"])
        model.network.load_state_dict(checkpoint["state_dict"])
        model.training_history = checkpoint.get("training_history", [])
        return model
