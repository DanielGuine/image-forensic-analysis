"""Teste do endpoint /api/identificar com o app Flask existente."""

import io

import cv2
import numpy as np
import pytest

pytest.importorskip("flask_limiter")

from tests.test_prnu import H, W, _shoot  # noqa: E402
from prnu.fingerprint import build_fingerprint  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module=None):
    import os

    rng = np.random.default_rng(3)
    k = rng.normal(0, 0.03, (H, W))
    d = tmp_path_factory.mktemp("fp")
    paths = []
    for i in range(10):
        p = str(d / f"e{i}.png"); cv2.imwrite(p, _shoot(rng, k)); paths.append(p)
    build_fingerprint(paths, "direct").save(str(d / "fingerprint_direct.npz"))
    os.environ["FINGERPRINT_DIR"] = str(d)
    import webapp.identify as ident
    ident.FINGERPRINT_DIR = str(d)
    ident._comparator = None
    import app as appmod
    appmod.app.config["TESTING"] = True
    c = appmod.app.test_client()
    c.rng, c.k = rng, k
    return c


def _png(img):
    return io.BytesIO(cv2.imencode(".png", img)[1].tobytes())


def test_identify_ok_and_uncalibrated(client):
    r = client.post("/api/identificar", data={"imagem": (_png(_shoot(client.rng, client.k)), "a.png")})
    j = r.get_json()
    assert r.status_code == 200 and j["fingerprint"] == "direct" and j["pce"] > 50
    assert j["classificacao"] == "INCONCLUSIVE" and j["calibrado"] is False


def test_identify_rejects_non_image(client):
    r = client.post("/api/identificar", data={"imagem": (io.BytesIO(b"not an image"), "a.png")})
    assert r.status_code == 415


def test_identify_missing_file(client):
    assert client.post("/api/identificar", data={}).status_code == 400


def test_jpeg_without_fingerprint(client):
    ok, buf = cv2.imencode(".jpg", _shoot(client.rng, client.k))
    r = client.post("/api/identificar", data={"imagem": (io.BytesIO(buf.tobytes()), "a.jpg")})
    assert r.status_code == 200 and r.get_json()["classificacao"] == "INCONCLUSIVE"
