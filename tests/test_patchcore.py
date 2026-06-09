import torch

from industrial_defect_detection.models.patchcore import PatchCore


def test_coreset_is_bounded_and_reproducible():
    model = PatchCore.__new__(PatchCore)
    model.seed = 42
    model.max_coreset_candidates = 100
    model.max_memory_patches = 10
    model.coreset_ratio = 0.2
    model.projection_dim = 4
    embeddings = torch.randn(200, 16, generator=torch.Generator().manual_seed(3))

    first = model._select_coreset(embeddings)
    second = model._select_coreset(embeddings)

    assert first.shape == (10, 16)
    assert torch.equal(first, second)
