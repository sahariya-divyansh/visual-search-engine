import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_gem_interpolates_between_spoc_and_mac():
    from vsearch.features import pooling

    x = torch.rand(2, 8, 5, 5)
    torch.testing.assert_close(pooling.gem(x, p=1.0), pooling.spoc(x), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(pooling.gem(x, p=200.0), pooling.mac(x), atol=0.03, rtol=0.03)


def test_rmac_regions_cover_the_map():
    from vsearch.features.pooling import rmac_regions

    square = rmac_regions(8, 8)
    assert len(square) == 1 + 4 + 9  # l x l regions at levels 1..3 on a square map
    wide = rmac_regions(8, 14)
    assert all(t + s <= 8 and left + s <= 14 for t, left, s in wide)
    assert len(wide) > len(square)


def test_scda_mask_keeps_the_largest_blob():
    from vsearch.features.pooling import mask_box, scda_mask

    x = torch.zeros(1, 4, 10, 10)
    x[:, :, 2:6, 3:8] = 5.0  # big object
    x[:, :, 8, 0] = 9.0  # small bright speck
    mask = scda_mask(x)
    assert mask[0, 3, 4] and not mask[0, 8, 0]
    np.testing.assert_allclose(mask_box(mask, (100, 100))[0], [30, 20, 80, 60])


def test_proxy_losses_train_a_head(rng):
    from vsearch.features.head import HeadConfig, apply_head, train_head
    from vsearch.metrics import evaluate_retrieval

    labels = np.repeat(np.arange(12), 20)
    centres = rng.normal(size=(12, 48))
    x = (centres[labels] + 1.5 * rng.normal(size=(240, 48))).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    base = evaluate_retrieval(x, labels)["MAP@R"]
    for loss in ("proxy_anchor", "norm_softmax"):
        head, cfg = train_head(x, labels, x, labels, HeadConfig(loss=loss, dim=32, epochs=40, batch_size=60, lr=1e-2))
        emb = apply_head(head, x)
        assert emb.shape == (240, 32)
        assert evaluate_retrieval(emb, labels)["MAP@R"] > base
        assert cfg.history[-1]["loss"] < cfg.history[0]["loss"]


@pytest.mark.parametrize("shape", [(8, 8), (6, 6), (5, 9), (1, 7)])
def test_largest_component_matches_scipy(shape):
    from scipy import ndimage

    from vsearch.features.pooling import largest_component

    rng = np.random.default_rng(sum(shape))
    masks = rng.random((300, *shape)) < rng.uniform(0.2, 0.8, size=(300, 1, 1))  # sparse to dense, many ties
    masks[0] = False  # empty mask -> everything
    want = np.zeros_like(masks)
    for i, m in enumerate(masks):
        labels, n = ndimage.label(m)
        if n == 0:
            want[i] = True
            continue
        want[i] = labels == int(np.argmax(ndimage.sum(m, labels, index=range(1, n + 1)))) + 1
    got = largest_component(torch.from_numpy(masks)).numpy()
    np.testing.assert_array_equal(got, want)


def test_largest_component_follows_a_snake():
    from vsearch.features.pooling import largest_component

    mask = torch.zeros(1, 7, 7, dtype=torch.bool)  # one long winding component: the slowest case to label
    for r in range(0, 7, 2):
        mask[0, r, :] = True
    for r, c in ((1, 6), (3, 0), (5, 6)):
        mask[0, r, c] = True
    assert largest_component(mask).sum() == mask.sum()
