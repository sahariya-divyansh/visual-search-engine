import numpy as np
import pytest

from vsearch.metrics import average_precision, evaluate_retrieval, map_at_r, rank, recall_at_k


def test_rank_excludes_self(rng):
    x = rng.normal(size=(20, 8)).astype(np.float32)
    ranked = rank(x, x, 3, exclude_self=True)
    assert not (ranked == np.arange(20)[:, None]).any()


def test_recall_at_k():
    ranked_labels = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    r = recall_at_k(ranked_labels, np.array([1, 1, 1]), ks=(1, 3))
    assert r == {"R@1": pytest.approx(1 / 3), "R@3": pytest.approx(2 / 3)}


def test_map_at_r_matches_definition():
    # R = 2 relevant; hits at ranks 1 and 3 -> only rank 1 is inside the top R=2: (1/1)/2
    assert map_at_r(np.array([[7, 0, 7]]), np.array([7]), np.array([2])) == pytest.approx(0.5)
    assert map_at_r(np.array([[7, 7, 0]]), np.array([7]), np.array([2])) == pytest.approx(1.0)


def test_average_precision():
    assert average_precision(np.array([1, 0, 1]), 2) == pytest.approx((1 + 2 / 3) / 2)


def test_perfectly_separated_embeddings_score_one():
    labels = np.repeat(np.arange(4), 5)
    x = np.eye(4, dtype=np.float32)[labels] + 0.01 * np.random.default_rng(0).normal(size=(20, 4)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    r = evaluate_retrieval(x, labels)
    assert r["R@1"] == 1.0 and r["MAP@R"] == pytest.approx(1.0)
