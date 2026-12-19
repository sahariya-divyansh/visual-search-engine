import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def clustered(rng: np.random.Generator, n: int, dim: int, clusters: int = 20, spread: float = 0.3) -> np.ndarray:
    """Unit vectors around random centres: easier to reason about than pure noise, like real embeddings."""
    centres = rng.normal(size=(clusters, dim))
    x = centres[rng.integers(0, clusters, n)] + spread * rng.normal(size=(n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def data(rng):
    """(database, queries) drawn from the same distribution, as held-out queries would be."""
    x = clustered(rng, 3050, 64)
    return x[:3000], x[3000:]
