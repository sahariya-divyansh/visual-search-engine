import numpy as np
import pytest

from vsearch.index.base import load_index, top_k
from vsearch.index.flat import FlatIndex
from vsearch.index.hnsw import HNSWIndex
from vsearch.index.ivf import IVFFlatIndex, IVFPQIndex
from vsearch.index.kmeans import assign, kmeans
from vsearch.index.pq import ProductQuantizer


def recall_at(found: np.ndarray, truth: np.ndarray, k: int) -> float:
    return float(np.mean([len(set(f[:k]) & set(t[:k])) / k for f, t in zip(found, truth, strict=True)]))


@pytest.fixture
def truth(data):
    x, q = data
    flat = FlatIndex(x.shape[1])
    flat.add(x)
    return flat.search(q, 10)[1]


def test_top_k_sorted_and_padded():
    v, i = top_k(np.array([[0.1, 0.9, 0.5]]), 5)
    assert i[0].tolist() == [1, 2, 0, -1, -1]
    assert np.isneginf(v[0, 3:]).all()


def test_flat_is_exact(data):
    x, q = data
    flat = FlatIndex(x.shape[1])
    flat.add(x)
    scores, ids = flat.search(q, 5)
    brute = np.argsort(-(q @ x.T), axis=1)[:, :5]
    np.testing.assert_array_equal(ids, brute)
    assert np.all(np.diff(scores, axis=1) <= 0)


def test_kmeans_recovers_separated_clusters(rng):
    centres = rng.normal(scale=10, size=(5, 8)).astype(np.float32)
    labels = rng.integers(0, 5, 2000)
    x = centres[labels] + rng.normal(scale=0.1, size=(2000, 8)).astype(np.float32)
    found = kmeans(x, 5, seed=0)
    assigned, _ = assign(x, found)
    # every true cluster maps to exactly one found cluster
    for c in range(5):
        assert len(np.unique(assigned[labels == c])) == 1
    assert len(np.unique(assigned)) == 5


def test_pq_reconstruction_and_adc(data):
    x, q = data
    pq = ProductQuantizer(64, m=16)
    pq.train(x)
    codes = pq.encode(x)
    assert codes.dtype == np.uint8 and codes.shape == (len(x), 16)
    recon = pq.decode(codes)
    rel_err = np.linalg.norm(recon - x, axis=1).mean() / np.linalg.norm(x, axis=1).mean()
    assert rel_err < 0.5
    # ADC equals the inner product with the decoded vectors
    table = pq.ip_tables(q[:1])[0]
    np.testing.assert_allclose(pq.adc(table, codes), recon @ q[0], rtol=1e-4, atol=1e-4)


def test_ivf_flat_recall_grows_with_nprobe(data, truth):
    x, q = data
    index = IVFFlatIndex(64, nlist=32, nprobe=1)
    index.train(x)
    index.add(x)
    assert index.list_sizes().sum() == len(x)
    low = recall_at(index.search(q, 10)[1], truth, 10)
    index.nprobe = 32  # every list: exact
    assert recall_at(index.search(q, 10)[1], truth, 10) == pytest.approx(1.0)
    assert low < 1.0


def test_ivf_pq_accuracy_grows_with_code_size_and_refinement(data, truth):
    x, q = data
    recalls = {}
    for m, refine in [(8, 0), (32, 0), (16, 0), (16, 10)]:
        index = IVFPQIndex(64, nlist=16, m=m, nprobe=16, refine=refine)
        index.train(x)
        index.add(x)
        recalls[m, refine] = recall_at(index.search(q, 10)[1], truth, 10)
        if not refine:
            assert index.codes.nbytes == m * len(x)  # m bytes per vector instead of 256
    assert recalls[32, 0] > recalls[16, 0] > recalls[8, 0]
    assert recalls[16, 10] > 0.95  # exact re-ranking of a 10x shortlist recovers PQ's losses


def test_hnsw_recall_and_ef_tradeoff(data, truth):
    x, q = data
    index = HNSWIndex(64, m=8, ef_construction=64, ef_search=10)
    index.add(x)
    assert index.max_level >= 1  # the hierarchy exists
    assert max(len(v) for v in index.graph[0].values()) <= 2 * 8
    low = recall_at(index.search(q, 10, ef=10)[1], truth, 10)
    high = recall_at(index.search(q, 10, ef=128)[1], truth, 10)
    assert high > 0.95 and high >= low


@pytest.mark.parametrize(
    "make",
    [
        lambda d: FlatIndex(d),
        lambda d: IVFFlatIndex(d, nlist=8, nprobe=2),
        lambda d: IVFPQIndex(d, nlist=8, m=8, nprobe=2, refine=2),
        lambda d: HNSWIndex(d, m=8, ef_construction=32),
    ],
)
def test_save_load_round_trip(make, data, tmp_path):
    x, q = data
    x = x[:500]
    index = make(64)
    index.train(x)
    index.add(x)
    index.save(tmp_path / "i.npz")
    loaded = load_index(tmp_path / "i.npz")
    assert type(loaded) is type(index) and loaded.ntotal == 500
    np.testing.assert_array_equal(loaded.search(q, 5)[1], index.search(q, 5)[1])
