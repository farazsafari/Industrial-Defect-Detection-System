# Industrial Defect Detection System

[![CI](https://github.com/farazsafari/industrial-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/farazsafari/industrial-defect-detection/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)](https://pytorch.org/)
[![License](https://img.shields.io/badge/Code%20License-MIT-green)](LICENSE)

A complete, reproducible visual anomaly-detection system for industrial inspection. It learns
only from defect-free images, detects anomalous products, localizes defective regions, evaluates
the result at image and pixel level, and serves the trained detector through a FastAPI application.

The repository is deliberately focused: it implements one strong industrial anomaly detector
(PatchCore), one honest deep-learning baseline (a convolutional autoencoder), and the engineering
needed to train, evaluate, understand, and deploy them.

## What This Project Demonstrates

- A from-scratch PyTorch implementation of PatchCore's feature memory and coreset selection
- Correct one-class evaluation with no defective images used during training or calibration
- Pixel-level defect localization and calibrated image-level decisions
- A reproducible experiment CLI, automated tests, CI, reports, and visual diagnostics
- A browser interface and REST API for deployment

## System Design

```mermaid
flowchart LR
    A["Normal training images"] --> B["Frozen WideResNet50-2"]
    B --> C["Multi-scale patch embeddings"]
    C --> D["Random projection"]
    D --> E["Greedy coreset memory bank"]
    F["Inspection image"] --> G["Patch embeddings"]
    E --> H["Nearest-neighbor distance"]
    G --> H
    H --> I["Image anomaly score"]
    H --> J["Pixel anomaly map"]
    K["Held-out normal validation images"] --> L["Quantile thresholds"]
    L --> I
    L --> J
```

PatchCore is the primary model because industrial inspection is usually a cold-start problem:
normal examples are available, while the shapes of future defects are unknown. A frozen
ImageNet backbone provides useful local visual descriptors, and a compact memory bank represents
normal appearance. At inference time, patches far from that memory are anomalous.

The autoencoder baseline reconstructs normal images and treats reconstruction error as anomaly
evidence. It is easier to understand, but generally less reliable for subtle industrial defects.

## Dataset

The project uses [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), a standard
industrial anomaly-detection benchmark with 15 object and texture categories, defect-free
training images, anomalous test images, and pixel-accurate masks.

The checked benchmark covers four representative categories:

| Category | Purpose |
|---|---|
| `bottle` | Structured object defects |
| `cable` | Complex component defects |
| `tile` | Texture anomalies |
| `transistor` | Subtle structural defects |

MVTec AD is distributed separately under **CC BY-NC-SA 4.0** and is not included in this
repository. Review its license before downloading it.

## Quick Start

The commands below work on CPU, CUDA, and Apple MPS. A CUDA GPU is recommended for the full
benchmark.

```bash
git clone https://github.com/farazsafari/industrial-defect-detection.git
cd industrial-defect-detection
make setup
make download-data
make validate-data
make test
```

Train and evaluate PatchCore for one category:

```bash
.venv/bin/idd run --config configs/patchcore.yaml --category bottle
```

Train and evaluate the autoencoder baseline:

```bash
.venv/bin/idd run --config configs/autoencoder.yaml --category bottle
```

Run the complete four-category comparison:

```bash
make benchmark
```

This produces model artifacts under `artifacts/`, experiment plots beside each artifact, and an
aggregate report under `reports/`.

## CLI

```text
idd validate-data  Validate MVTec directory structure and masks
idd train          Train a model and calibrate thresholds
idd evaluate       Evaluate a saved artifact and create plots
idd run            Train and evaluate one experiment
idd benchmark      Run the configured multi-model benchmark
idd predict        Inspect one image and save a defect overlay
idd serve          Start the browser interface and REST API
```

Examples:

```bash
.venv/bin/idd train --config configs/patchcore.yaml --category cable
.venv/bin/idd evaluate --artifact artifacts/patchcore/cable
.venv/bin/idd predict \
  --artifact artifacts/patchcore/bottle \
  --image data/mvtec/bottle/test/broken_large/000.png \
  --output prediction_overlay.png
```

## Deployment

Start the service locally:

```bash
.venv/bin/idd serve --artifact artifacts/patchcore/bottle --port 8000
```

Open `http://localhost:8000` for the upload interface or use the API:

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@data/mvtec/bottle/test/broken_large/000.png"
```

Available endpoints:

- `GET /health`
- `GET /model-info`
- `POST /predict`
- `GET /docs`

Build and run the CPU Docker image with a trained artifact mounted into the container:

```bash
docker build -t industrial-defect-detection .
docker run --rm -p 8000:8000 \
  -v "$PWD/artifacts:/app/artifacts" \
  industrial-defect-detection
```

## Evaluation Protocol

1. Split MVTec's provided normal training images into normal-only train and validation sets.
2. Fit each model using only the training split.
3. Calibrate image thresholds on the 99th percentile of normal validation scores.
4. Calibrate pixel thresholds on the 99.9th percentile of normal validation-map values.
5. Evaluate once on MVTec's labeled test split.

Reported metrics include image-level AUROC, average precision, precision, recall, F1, pixel-level
AUROC, average precision, F1, confusion matrices, and inference latency.

The repository saves ROC/PR curves, score distributions, confusion matrices, predicted heatmaps,
and overlays for every experiment. Reproduced aggregate results are written to
[`reports/benchmark_report.md`](reports/benchmark_report.md) by `make benchmark`.

## Reproduced Results

These results were reproduced locally on an Intel Core i9 CPU using 224 x 224 inputs. PatchCore
provides a large and consistent improvement over the reconstruction baseline while remaining
practical for an offline or moderate-throughput inspection process.

| Model | Mean Image AUROC | Mean Pixel AUROC | Mean Latency |
|---|---:|---:|---:|
| PatchCore | **0.9641** | **0.9449** | 142.1 ms/image |
| Autoencoder | 0.6479 | 0.6367 | **13.0 ms/image** |

![Benchmark comparison](reports/figures/benchmark_comparison.png)

Detailed per-category metrics are available in
[`reports/benchmark_report.md`](reports/benchmark_report.md) and
[`reports/benchmark_results.csv`](reports/benchmark_results.csv).

Example PatchCore localizations:

![PatchCore bottle defect localizations](reports/figures/patchcore_bottle_qualitative.png)

## Repository Layout

```text
.
├── configs/                         # Reproducible experiment definitions
├── src/industrial_defect_detection/
│   ├── data/                        # MVTec loading and validation
│   ├── models/                      # PatchCore and autoencoder
│   ├── evaluation/                  # Thresholding and metrics
│   ├── visualization/               # Diagnostic plots
│   ├── service/                     # FastAPI application
│   ├── cli.py
│   └── pipeline.py
├── scripts/download_mvtec.py
├── tests/
├── reports/
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Engineering Decisions

- **No anomalous training data:** reflects the industrial cold-start setting.
- **Normal-only threshold calibration:** prevents test-label leakage.
- **Chunked nearest-neighbor search:** bounds peak memory during PatchCore inference.
- **Bounded coreset candidates:** keeps greedy selection practical on CPU.
- **One category per artifact:** matches a realistic production line, where each product has a
  dedicated normal-appearance model.
- **YAML configuration plus CLI:** keeps experiments reproducible without hiding behavior in
  notebooks.

## Limitations

- MVTec AD is a controlled benchmark; real production systems must test camera drift, lighting
  changes, new product variants, throughput constraints, and false-reject costs.
- Thresholds should be recalibrated using representative factory data before deployment.
- PatchCore stores normal feature embeddings, so its memory use grows with product complexity.
- The Docker image defaults to CPU inference and expects a trained artifact to be mounted.

## References

- Bergmann et al., [MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- Roth et al., [Towards Total Recall in Industrial Anomaly Detection](https://arxiv.org/abs/2106.08265)
- Amazon Science, [official PatchCore implementation](https://github.com/amazon-science/patchcore-inspection)

The code is available under the [MIT License](LICENSE). The MVTec AD dataset has a separate
CC BY-NC-SA 4.0 license.
