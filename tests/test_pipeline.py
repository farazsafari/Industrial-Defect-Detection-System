from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from industrial_defect_detection.pipeline import evaluate_experiment, train_experiment
from industrial_defect_detection.service.app import create_app


def test_autoencoder_pipeline_creates_deployable_artifact(tiny_mvtec, tmp_path):
    config = {
        "experiment": {"seed": 42, "output_dir": str(tmp_path / "artifacts")},
        "data": {
            "root": str(tiny_mvtec),
            "category": "widget",
            "image_size": 32,
            "batch_size": 4,
            "num_workers": 0,
            "validation_fraction": 0.2,
        },
        "model": {
            "name": "autoencoder",
            "latent_channels": 16,
            "epochs": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
        },
        "threshold": {"quantile": 0.99},
    }
    artifact = train_experiment(config, device_name="cpu")
    metrics = evaluate_experiment(artifact, device_name="cpu")

    assert (artifact / "model.pt").exists()
    assert (artifact / "metadata.json").exists()
    assert (artifact / "metrics.json").exists()
    assert metrics["num_test_images"] == 4
    assert 0 <= metrics["image"]["auroc"] <= 1

    client = TestClient(create_app(artifact, device="cpu"))
    assert client.get("/health").json() == {"status": "ok"}
    buffer = BytesIO()
    Image.open(tiny_mvtec / "widget" / "test" / "crack" / "000.png").save(buffer, format="PNG")
    response = client.post(
        "/predict", files={"file": ("inspection.png", buffer.getvalue(), "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["category"] == "widget"
