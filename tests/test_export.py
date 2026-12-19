import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxscript")

from vsearch.engine import Embedder  # noqa: E402
from vsearch.export import EmbedModel, export_embedder  # noqa: E402
from vsearch.features.backbone import ResNetTrunk  # noqa: E402
from vsearch.features.whitening import Whitening  # noqa: E402


@pytest.mark.slow
def test_exported_embedder_matches_pytorch_and_bakes_in_whitening(tmp_path, rng):
    torch.manual_seed(0)
    w = Whitening.pca(rng.normal(size=(4096, 2048)).astype(np.float32), dim=128)
    model = EmbedModel(ResNetTrunk(None), whitening=w).eval()
    path = export_embedder(model, tmp_path / "e.onnx", size=64)  # raises if ONNX and PyTorch disagree

    embedder = Embedder(path, threads=1)
    assert embedder.size == 64 and embedder.dim == 128
    views = rng.integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    emb, act = embedder.embed_batch(views)
    assert emb.shape == (3, 128) and act.shape == (3, 2, 2)
    assert set(np.unique(act)) <= {0.0, 1.0} and (act.reshape(3, -1).sum(axis=1) >= 1).all()
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-5)
    # whitening inside the graph == whitening applied to the raw GeM descriptor in NumPy
    raw = EmbedModel(model.trunk).eval()
    with torch.inference_mode():
        gem = raw(torch.from_numpy(views))[0].numpy()
    np.testing.assert_allclose(emb, w.apply(gem), atol=1e-4)


@pytest.mark.slow
def test_multiscale_mac_export_matches_extractor_maths(tmp_path, rng):
    from vsearch.features import pooling

    torch.manual_seed(0)
    model = EmbedModel(ResNetTrunk(None), pooling_type="mac", scales=(1.0, 2**-0.5)).eval()
    path = export_embedder(model, tmp_path / "ms.onnx", size=64)
    views = rng.integers(0, 256, (2, 64, 64, 3), dtype=np.uint8)
    emb, _ = Embedder(path, threads=1).embed_batch(views)
    with torch.inference_mode():  # what features/extractor.py computes for "mac_ms"
        x = torch.from_numpy(views)
        per_scale = [pooling.l2n(pooling.mac(model.trunk(pooling.resize_to(x, s)))) for s in (1.0, 2**-0.5)]
        want = pooling.l2n(pooling.power_mean(per_scale, 3.0)).numpy()
    np.testing.assert_allclose(emb, want, atol=1e-3)


def test_rejects_unknown_pooling():
    with pytest.raises(ValueError):
        EmbedModel(ResNetTrunk(None), pooling_type="rmac")


@pytest.mark.slow
def test_scda_export_matches_extractor(tmp_path, rng):
    """The connected-components step runs inside the ONNX graph and must give the extractor's SCDA."""
    from vsearch.features import pooling

    torch.manual_seed(0)
    model = EmbedModel(ResNetTrunk(None), pooling_type="scda", scales=(1.0, 2**-0.5)).eval()
    path = export_embedder(model, tmp_path / "scda.onnx", size=128)
    views = rng.integers(0, 256, (3, 128, 128, 3), dtype=np.uint8)
    emb, mask = Embedder(path, threads=1).embed_batch(views)
    with torch.inference_mode():
        x = torch.from_numpy(views)
        per_scale = [pooling.scda(model.trunk(pooling.resize_to(x, s)))[0]["scda"] for s in (1.0, 2**-0.5)]
        want = pooling.l2n(pooling.power_mean(per_scale, 3.0)).numpy()
        want_mask = pooling.scda_mask(model.trunk(x)).numpy()
    assert emb.shape == (3, 4096)
    np.testing.assert_allclose(emb, want, atol=1e-3)
    np.testing.assert_array_equal(mask > 0.5, want_mask)
