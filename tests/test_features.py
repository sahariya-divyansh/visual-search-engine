import numpy as np

from vsearch.data.images import (
    BOX_VIEWS,
    box_region,
    center_crop,
    crop,
    object_box,
    prepare,
    random_view,
    resize_short,
)
from vsearch.features.whitening import Whitening


def test_prepare_shapes(rng):
    image = rng.integers(0, 255, (300, 500, 3), dtype=np.uint8)
    assert prepare(image, 256).shape == (256, 256, 3)
    assert resize_short(image, 100).shape[:2] == (100, 167)
    assert center_crop(image, 200).shape == (200, 200, 3)
    assert random_view(image, 128, rng).shape == (128, 128, 3)


def test_crop_clips_and_pads(rng):
    image = rng.integers(0, 255, (100, 200, 3), dtype=np.uint8)
    assert crop(image, (10, 20, 60, 70)).shape == (50, 50, 3)
    assert crop(image, (-50, -50, 500, 500)).shape == image.shape
    assert crop(image, (10, 10, 30, 30), pad=0.5).shape == (40, 40, 3)


def test_object_box_keeps_the_object_and_squares_up(rng):
    for _ in range(200):
        h, w = rng.integers(50, 600, 2)
        x1, x2 = np.sort(rng.uniform(0, w, 2))
        y1, y2 = np.sort(rng.uniform(0, h, 2))
        nx1, ny1, nx2, ny2 = object_box((x1, y1, x2, y2), h, w)
        assert nx1 <= x1 + 1e-6 and ny1 <= y1 + 1e-6 and nx2 >= x2 - 1e-6 and ny2 >= y2 - 1e-6
        assert nx1 >= 0 and ny1 >= 0 and nx2 <= w + 1e-6 and ny2 <= h + 1e-6
        side = max(x2 - x1, y2 - y1)
        assert np.isclose(nx2 - nx1, min(side, w)) and np.isclose(ny2 - ny1, min(side, h))
    assert object_box((10, 40, 110, 60), 200, 300) == (10, 0, 110, 100)  # 100 x 20 -> 100 x 100, shifted inside


def test_box_views_keep_or_cut_the_object():
    image = np.zeros((500, 900, 3), np.uint8)
    image[50:350, 100:700] = np.linspace(10, 250, 600).astype(np.uint8)[None, :, None]  # a 600 x 300 ramp
    box = (100, 50, 700, 350)
    views = {mode: prepare(box_region(image, box, mode)[0], 128) for mode in BOX_VIEWS}
    middle = {mode: v[64, :, 0].astype(int) for mode, v in views.items()}
    # crop: the square centre crop keeps only the middle of an elongated box
    assert middle["crop"].min() > 60 and middle["crop"].max() < 200
    # letterbox: all of the box survives and nothing outside it appears (no black pixels)
    assert middle["letterbox"].min() < 20 and middle["letterbox"].max() > 240
    assert (views["letterbox"].reshape(-1, 3).max(axis=1) > 0).all()
    # square: grows into the image around the box, so its surroundings (black) come in
    assert (views["square"].reshape(-1, 3).max(axis=1) == 0).any()


def test_pca_whitening_decorrelates(rng):
    mix = rng.normal(size=(16, 16))
    x = rng.normal(size=(5000, 16)) @ mix
    w = Whitening.pca(x, shrinkage=0.0)
    y = (x - w.mean) @ w.proj.T
    np.testing.assert_allclose(np.cov(y.T), np.eye(16), atol=0.05)
    assert np.allclose(np.linalg.norm(w.apply(x[:5]), axis=1), 1.0, atol=1e-5)


def test_supervised_whitening_separates_classes_better_than_pca(rng):
    from vsearch.metrics import evaluate_retrieval

    labels = np.repeat(np.arange(20), 30)
    centres = rng.normal(size=(20, 32))
    nuisance = rng.normal(size=(1, 32)) * 8  # a strong shared direction unrelated to class
    x = centres[labels] + rng.normal(size=(600, 32)) + rng.normal(size=(600, 1)) * nuisance
    train, test = labels < 10, labels >= 10
    sup = Whitening.supervised(x[train], labels[train], shrinkage=0.05)
    raw = evaluate_retrieval(x[test] / np.linalg.norm(x[test], axis=1, keepdims=True), labels[test])["MAP@R"]
    assert evaluate_retrieval(sup.apply(x[test]), labels[test])["MAP@R"] > raw


def test_whitening_save_load(rng, tmp_path):
    w = Whitening.pca(rng.normal(size=(100, 8)), dim=4)
    w.save(tmp_path / "w.npz")
    w2 = Whitening.load(tmp_path / "w.npz")
    assert w2.dim == 4 and w2.kind == "pca"
    np.testing.assert_array_equal(w2.proj, w.proj)
