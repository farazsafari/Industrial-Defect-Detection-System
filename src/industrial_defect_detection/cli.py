from __future__ import annotations

from pathlib import Path

import typer
import uvicorn
from PIL import Image

from industrial_defect_detection.config import load_config, with_category
from industrial_defect_detection.data.mvtec import validate_mvtec_root
from industrial_defect_detection.inference import load_artifact, predict_image
from industrial_defect_detection.pipeline import (
    evaluate_experiment,
    run_benchmark,
    run_experiment,
    train_experiment,
)
from industrial_defect_detection.service.app import create_app

app = typer.Typer(help="Industrial defect detection training, evaluation, and deployment CLI.")


@app.command("validate-data")
def validate_data(root: Path = typer.Option(Path("data/mvtec"), help="MVTec AD root directory.")):
    summary = validate_mvtec_root(root)
    for category, counts in summary.items():
        typer.echo(f"{category}: {counts}")


@app.command()
def train(
    config: Path = typer.Option(Path("configs/patchcore.yaml"), exists=True),
    category: str | None = typer.Option(None),
    device: str = typer.Option("auto"),
):
    loaded = load_config(config)
    if category:
        loaded = with_category(loaded, category)
    output = train_experiment(loaded, device)
    typer.echo(f"Saved trained artifact to {output}")


@app.command()
def evaluate(
    artifact: Path = typer.Option(..., exists=True),
    device: str = typer.Option("auto"),
):
    metrics = evaluate_experiment(artifact, device)
    typer.echo(
        f"{metrics['model']} / {metrics['category']}: "
        f"image AUROC={metrics['image']['auroc']:.4f}, pixel AUROC={metrics['pixel']['auroc']:.4f}"
    )


@app.command()
def run(
    config: Path = typer.Option(Path("configs/patchcore.yaml"), exists=True),
    category: str | None = typer.Option(None),
    device: str = typer.Option("auto"),
):
    output, metrics = run_experiment(config, category, device)
    typer.echo(
        f"Completed {output}: image AUROC={metrics['image']['auroc']:.4f}, "
        f"pixel AUROC={metrics['pixel']['auroc']:.4f}"
    )


@app.command()
def benchmark(
    config: Path = typer.Option(Path("configs/benchmark.yaml"), exists=True),
    device: str = typer.Option("auto"),
):
    rows = run_benchmark(config, device)
    typer.echo(f"Completed {len(rows)} experiments. Results are in reports/.")


@app.command()
def predict(
    artifact: Path = typer.Option(..., exists=True),
    image: Path = typer.Option(..., exists=True),
    output: Path = typer.Option(Path("prediction_overlay.png")),
    device: str = typer.Option("auto"),
):
    detector, metadata = load_artifact(artifact, device)
    result = predict_image(detector, metadata, Image.open(image))
    result["overlay"].save(output)
    typer.echo(
        f"{'ANOMALY' if result['is_anomalous'] else 'NORMAL'}: score={result['score']:.4f}, "
        f"threshold={result['threshold']:.4f}. Overlay saved to {output}"
    )


@app.command()
def serve(
    artifact: Path = typer.Option(..., exists=True),
    host: str = typer.Option("0.0.0.0"),
    port: int = typer.Option(8000),
    device: str = typer.Option("auto"),
):
    uvicorn.run(create_app(artifact, device), host=host, port=port)


if __name__ == "__main__":
    app()
