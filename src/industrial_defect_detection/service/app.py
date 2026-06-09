from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from industrial_defect_detection.inference import image_to_base64, load_artifact, predict_image

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def create_app(artifact_dir: str | Path, device: str = "auto") -> FastAPI:
    detector, metadata = load_artifact(artifact_dir, device)
    app = FastAPI(
        title="Industrial Defect Detection API",
        version="1.0.0",
        description="Image-level anomaly detection and pixel-level defect localization.",
    )
    templates = Jinja2Templates(directory=PACKAGE_ROOT / "templates")

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request):
        return templates.TemplateResponse(
            request=request, name="index.html", context={"metadata": metadata}
        )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/model-info")
    async def model_info():
        return metadata

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        try:
            image = Image.open(BytesIO(await file.read())).convert("RGB")
        except (UnidentifiedImageError, OSError) as error:
            raise HTTPException(
                status_code=400, detail="Uploaded file is not a valid image."
            ) from error
        result = predict_image(detector, metadata, image)
        return {
            "category": result["category"],
            "model": result["model"],
            "score": result["score"],
            "threshold": result["threshold"],
            "is_anomalous": result["is_anomalous"],
            "overlay_png_base64": image_to_base64(result["overlay"]),
        }

    return app
