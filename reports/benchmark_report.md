# Reproduced Benchmark Results

Metrics below were produced by this repository using the documented normal-only protocol.

| Model | Category | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| patchcore | bottle | 1.0000 | 1.0000 | 0.9844 | 0.7550 | 138.1 |
| autoencoder | bottle | 0.7730 | 0.9231 | 0.6961 | 0.1857 | 13.1 |
| patchcore | cable | 0.9145 | 0.9542 | 0.9412 | 0.5658 | 152.3 |
| autoencoder | cable | 0.4541 | 0.5915 | 0.5750 | 0.0447 | 12.8 |
| patchcore | tile | 0.9913 | 0.9968 | 0.9562 | 0.5348 | 137.3 |
| autoencoder | tile | 0.8344 | 0.9404 | 0.6689 | 0.3359 | 13.2 |
| patchcore | transistor | 0.9504 | 0.9202 | 0.8979 | 0.4732 | 140.8 |
| autoencoder | transistor | 0.5300 | 0.5156 | 0.6067 | 0.0812 | 13.0 |

## Mean Performance

| Model | Image AUROC | Image AP | Pixel AUROC | Pixel AP | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| autoencoder | 0.6479 | 0.7427 | 0.6367 | 0.1619 | 13.0 |
| patchcore | 0.9641 | 0.9678 | 0.9449 | 0.5822 | 142.1 |

The benchmark was reproduced on an Intel Core i9 CPU at 224 x 224 input resolution. Thresholds were calibrated exclusively from held-out normal validation images.
