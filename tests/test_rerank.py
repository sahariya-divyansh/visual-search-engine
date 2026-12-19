import cv2
import numpy as np
import pytest

from vsearch.metrics import evaluate_retrieval, rank
from vsearch.rerank.geometric import (
    LocalFeatures,
    _fit_minimal_affine,
    _fit_minimal_homography,
    extract_local,
    fit_affine,
    fit_homography,
    match,
    project,
    ransac,
    verify,
)
from vsearch.rerank.kreciprocal import k_reciprocal_distance
from vsearch.rerank.qe import alpha_qe, dba


def _textured(rng, h=360, w=480):
    """A synthetic image with plenty of corners and blobs for SIFT."""
    img = np.full((h, w, 3), 200, np.uint8)
    for _ in range(60):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(5, 30)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), c, -1)
    return img


def test_homography_dlt_recovers_exact_transform(rng):
    h_true = np.array([[1.1, 0.05, 20], [-0.03, 0.95, -10], [1e-4, -5e-5, 1]])
    src = rng.uniform(0, 400, (30, 2))
    dst = project(h_true, src)
    h = fit_homography(src, dst)
    np.testing.assert_allclose(h, h_true / h_true[2, 2], atol=1e-6)
    assert fit_homography(np.array([[0, 0], [1, 1], [2, 2], [3, 3.0]]), np.zeros((4, 2))) is None  # collinear


def test_ransac_ignores_outliers(rng):
    a_true = np.array([[0.9, -0.2, 15], [0.2, 0.9, 30], [0, 0, 1]])
    src = rng.uniform(0, 500, (200, 2))
    dst = project(a_true, src) + rng.normal(scale=0.5, size=(200, 2))
    outliers = rng.random(200) < 0.6
    dst[outliers] = rng.uniform(0, 500, (outliers.sum(), 2))
    for model in ("affine", "homography"):
        h, inliers = ransac(src, dst, model=model, threshold=3.0)
        assert h is not None
        assert (inliers == ~outliers).mean() > 0.97
    fitted = fit_affine(src[~outliers], dst[~outliers])
    np.testing.assert_allclose(fitted[:2, :2], a_true[:2, :2], atol=0.01)
    np.testing.assert_allclose(fitted[:2, 2], a_true[:2, 2], atol=0.5)  # pixels


def test_batched_minimal_fits_match_the_single_ones(rng):
    for k, fit_many, fit_one in ((3, _fit_minimal_affine, fit_affine), (4, _fit_minimal_homography, fit_homography)):
        src, dst = rng.uniform(0, 400, (50, k, 2)), rng.uniform(0, 400, (50, k, 2))
        h, ok = fit_many(src, dst)
        assert ok.all()
        for i in range(50):
            np.testing.assert_allclose(h[i], fit_one(src[i], dst[i]), rtol=1e-6, atol=1e-6)
    collinear = np.array([[[0, 0], [1, 1], [2, 2.0]]])
    assert not _fit_minimal_affine(collinear, collinear)[1].any()


def test_ransac_tries_every_sample_when_there_are_few_matches(rng):
    # 5 true matches among 16: a random affine sample is all-inlier 1.8% of the time,
    # but C(16, 3) = 560 samples cover every possibility.
    a_true = np.array([[0.8, 0.3, 40], [-0.3, 0.8, 20], [0, 0, 1]])
    src, dst = rng.uniform(0, 500, (16, 2)), rng.uniform(0, 500, (16, 2))
    true = rng.permutation(16) < 5
    dst[true] = project(a_true, src[true])
    h, inliers = ransac(src, dst, max_iters=600)
    assert h is not None and inliers[true].all() and inliers.sum() <= 6


def test_verification_separates_same_object_from_different(rng):
    image = _textured(rng)
    h, w = image.shape[:2]
    # a "phone photo" of the same scene: perspective warp + blur
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    moved = corners + rng.uniform(-30, 30, (4, 2)).astype(np.float32)
    photo = cv2.GaussianBlur(cv2.warpPerspective(image, cv2.getPerspectiveTransform(corners, moved), (w, h)), (3, 3), 0)
    other = _textured(np.random.default_rng(99))
    a, b, c = extract_local(image), extract_local(photo), extract_local(other)
    assert len(a) > 100
    same, different = verify(a, b), verify(a, c)
    assert same > 50 and different < 10


def test_match_is_mutual_and_handles_tiny_sets(rng):
    d = rng.normal(size=(50, 128)).astype(np.float32)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    f = LocalFeatures(rng.uniform(0, 100, (50, 2)).astype(np.float32), d)
    ia, ib = match(f, f)
    np.testing.assert_array_equal(ia, ib)  # every descriptor's best match is itself
    empty = LocalFeatures(np.zeros((1, 2), np.float32), d[:1])
    assert len(match(f, empty)[0]) == 0


def _toy_embeddings(rng, classes=10, per_class=12, dim=32, noise=0.9):
    centres = rng.normal(size=(classes, dim))
    labels = np.repeat(np.arange(classes), per_class)
    x = centres[labels] + noise * rng.normal(size=(len(labels), dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32), labels


def test_alpha_qe_moves_queries_towards_their_class(rng):
    x, labels = _toy_embeddings(rng)
    ranked = rank(x, x, 5, exclude_self=True)
    expanded = alpha_qe(x, x, ranked, n=5, alpha=3.0)
    np.testing.assert_allclose(np.linalg.norm(expanded, axis=1), 1.0, atol=1e-5)
    assert evaluate_retrieval(expanded, labels)["MAP@R"] >= evaluate_retrieval(x, labels)["MAP@R"] - 0.01
    assert dba(x, k=3).shape == x.shape


def test_k_reciprocal_reranking_helps_on_clustered_data(rng):
    x, labels = _toy_embeddings(rng)
    d = k_reciprocal_distance(x, k1=10, k2=3, lam=0.3)
    assert d.shape == (len(x), len(x))
    np.testing.assert_allclose(np.diag(d), d.min(axis=1), atol=1e-6)  # nothing is closer than yourself
    base = evaluate_retrieval(x, labels)["MAP@R"]
    reranked = evaluate_retrieval_from_distance(d, labels)
    assert reranked > base


def evaluate_retrieval_from_distance(d: np.ndarray, labels: np.ndarray) -> float:
    from vsearch.metrics import map_at_r

    d = d.copy()
    np.fill_diagonal(d, np.inf)
    ranked = np.argsort(d, axis=1)
    counts = np.bincount(labels)
    return map_at_r(labels[ranked], labels, counts[labels] - 1)


@pytest.mark.parametrize("model", ["affine", "homography"])
def test_ransac_with_too_few_points_returns_nothing(model):
    h, inliers = ransac(np.zeros((2, 2)), np.zeros((2, 2)), model=model)
    assert h is None and not inliers.any()
