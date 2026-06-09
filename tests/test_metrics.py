import numpy as np

from industrial_defect_detection.evaluation.metrics import binary_metrics, pixel_metrics


def test_metrics_for_perfect_predictions():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    result = binary_metrics(labels, scores, threshold=0.5)
    assert result["auroc"] == 1.0
    assert result["f1"] == 1.0

    masks = labels.reshape(2, 2)
    maps = scores.reshape(2, 2)
    pixel_result = pixel_metrics(masks, maps, threshold=0.5)
    assert pixel_result["auroc"] == 1.0
    assert pixel_result["f1"] == 1.0
