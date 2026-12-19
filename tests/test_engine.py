"""Engine and HTTP API, end to end, with a stand-in embedder (no model weights needed)."""

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from vsearch.engine import Embedder, SearchEngine, mask_box, prepare_with_transform
from vsearch.index.flat import FlatIndex
from vsearch.serve.app import create_app


def _scene(seed: int, h=240, w=320) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), rng.integers(80, 220, 3), np.uint8)
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (x, y), int(rng.integers(4, 25)), c, -1)
    return img


class GridColourEmbedder:
    """Mean colour on a 4x4 grid: crude, deterministic, enough to exercise the plumbing."""

    size, dim = 64, 48

    def embed_batch(self, views):
        v = views.reshape(len(views), 4, 16, 4, 16, 3).mean(axis=(2, 4)).reshape(len(views), -1).astype(np.float32)
        v -= v.mean(axis=1, keepdims=True)
        return v / np.linalg.norm(v, axis=1, keepdims=True), np.ones((len(views), 2, 2), np.float32)

    def embed(self, image, box=None):
        if box is not None:
            x1, y1, x2, y2 = (int(b) for b in box)
            image = image[y1:y2, x1:x2]
        view = cv2.resize(image, (64, 64))
        return self.embed_batch(view[None])[0][0], (0.0, 0.0, float(image.shape[1]), float(image.shape[0]))


@pytest.fixture
def engine(tmp_path):
    embedder = GridColourEmbedder()
    gallery, vectors = [], []
    for i in range(30):
        path = tmp_path / f"{i:02d}.png"
        img = _scene(i)
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        gallery.append({"id": i, "path": path.name, "label": i % 3, "class_name": f"scene {i}"})
        vectors.append(embedder.embed(img)[0])
    index = FlatIndex(embedder.dim)
    index.add(np.stack(vectors))
    # the synthetic scenes are small: a true match gets about 40 inliers, a wrong one under 10
    return SearchEngine(embedder, index, gallery, root=tmp_path, exact_inliers=30)


def _photo_of(img: np.ndarray) -> np.ndarray:
    """A mild 'phone photo': small perspective change and brightness shift."""
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = src + np.float32([[8, 5], [-6, 9], [-10, -4], [5, -7]])
    warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(warped, alpha=1.05, beta=6)


def test_search_finds_the_source_and_verifies_it(engine):
    query = _photo_of(_scene(7))
    results, timing = engine.search(query, k=5)
    assert results[0].id == 7 and results[0].rank == 0
    assert {"embed_ms", "search_ms"} <= set(timing)

    verified, timing = engine.search(query, k=5, verify_top=5)
    assert verified[0].id == 7 and verified[0].exact_match and verified[0].inliers >= 30
    assert not any(r.exact_match for r in verified[1:])
    assert "verify_ms" in timing


def test_reranking_and_the_exact_flag_have_separate_thresholds(engine):
    query = _photo_of(_scene(7))
    results, _ = engine.search(query, k=5, verify_top=5, min_inliers=15, exact_inliers=10_000)
    assert results[0].id == 7 and results[0].inliers >= 15
    assert not any(r.exact_match for r in results)


def test_query_expansion_keeps_working(engine):
    results, _ = engine.search(_scene(3), k=5, expand=True)
    assert results[0].id == 3


def test_prepare_with_transform_maps_back():
    image = np.zeros((300, 600, 3), np.uint8)
    view, scale, (top, left) = prepare_with_transform(image, 128)
    assert view.shape == (128, 128, 3)
    assert scale == pytest.approx(round(128 * 8 / 7) / 300)
    assert top == (round(128 * 8 / 7) - 128) // 2 and left > top


def test_mask_box():
    mask = np.zeros((8, 8), np.float32)
    mask[2:5, 1:4] = 1
    assert mask_box(mask) == (1, 2, 4, 5)
    assert mask_box(np.zeros((8, 8))) == (0, 0, 8, 8)


def test_embed_maps_the_scda_box_back_to_the_photo():
    """A mask cell in the network's 128 px view must land on the right pixels of the original photo,
    through the letterboxed query box, the resize and the centre crop."""
    embedder = object.__new__(Embedder)  # no ONNX file: replace the network with a fixed answer
    embedder.size, embedder.dim = 128, 4
    mask = np.zeros((1, 4, 4), np.float32)
    mask[0, 1:3, 1:3] = 1  # the central 64 x 64 px of the 128 px view
    embedder.embed_batch = lambda views: (np.ones((len(views), 4), np.float32), mask)

    image = np.zeros((500, 900, 3), np.uint8)
    box = (100, 50, 700, 350)  # 600 x 300, letterboxed to 686 x 686 (offset 43, 193)
    _, (x1, y1, x2, y2) = embedder.embed(image, box)
    scale = round(128 * 8 / 7) / 686  # the square -> 146 px, then the central 128 px
    offset = (146 - 128) // 2
    assert (x1, y1) == pytest.approx((100 - 43 + (32 + offset) / scale, 50 - 193 + (32 + offset) / scale))
    assert (x2, y2) == pytest.approx((100 - 43 + (96 + offset) / scale, 50 - 193 + (96 + offset) / scale))
    # the view spans exactly the box's width: the letterbox margin is what the centre crop removes
    assert (x1 + x2) / 2 == pytest.approx(400, abs=1) and x2 - x1 == pytest.approx(300, abs=2)


@pytest.fixture
def client(engine):
    return TestClient(create_app(engine))


def _png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tobytes()


def test_api_health_and_propose(client):
    assert client.get("/health").json()["gallery"] == 30
    r = client.post("/api/propose", files={"file": ("q.png", _png(_scene(1)), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["width"] == 320 and body["proposals"][-1]["source"] == "scda"


def test_api_search_with_box_and_verification(client):
    files = {"file": ("q.png", _png(_photo_of(_scene(12))), "image/png")}
    r = client.post("/api/search", files=files, data={"k": "3", "verify": "true", "box": "0,0,320,240"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["id"] == 12 and body["results"][0]["exact_match"]
    assert len(body["results"]) == 3


def test_api_rejects_bad_input(client):
    assert client.post("/api/search", files={"file": ("x.png", b"not an image", "image/png")}).status_code == 400
    files = {"file": ("q.png", _png(_scene(1)), "image/png")}
    assert client.post("/api/search", files=files, data={"box": "1,2,3"}).status_code == 400
    assert client.post("/api/search", files=files, data={"box": "10,10,12,12"}).status_code == 400


def test_api_thumbnails(client):
    r = client.get("/api/image/4")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert client.get("/api/image/999").status_code == 404
    assert client.get("/").status_code == 200
