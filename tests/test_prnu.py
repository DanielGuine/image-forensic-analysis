"""Testes sintéticos: PRNU simulado (modelo multiplicativo) para validar a matemática.

NÃO substituem a validação com webcams reais.
"""

import os

import cv2
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from prnu.compare import Comparator, Thresholds, classify
from prnu.errors import UnsupportedFormatError
from prnu.evaluation import calibrate_thresholds, confusion_metrics
from prnu.fingerprint import Fingerprint, build_fingerprint
from prnu.imageio import detect_format

H, W = 240, 320


def _scene(rng, h=H, w=W):
    s = gaussian_filter(rng.normal(size=(h, w)), 12)
    s = (s - s.min()) / (s.max() - s.min())
    return 70 + 120 * s


def _shoot(rng, k, h=H, w=W, off=(0, 0)):
    """Imagem uint8 = cena*(1+K) + ruído; `off` recorta a janela do sensor."""
    sc = _scene(rng, k.shape[0], k.shape[1])
    img = sc * (1 + k) + rng.normal(0, 2.0, size=k.shape)
    img = img[off[0]:off[0] + h, off[1]:off[1] + w]
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    rng = np.random.default_rng(1)
    k_ref = rng.normal(0, 0.03, size=(H, W))
    k_other = rng.normal(0, 0.03, size=(H, W))
    d = tmp_path_factory.mktemp("w")
    enr_png, enr_jpg = [], []
    for i in range(30):
        img = _shoot(rng, k_ref)
        p = str(d / f"e{i}.png"); cv2.imwrite(p, img); enr_png.append(p)
        p = str(d / f"e{i}.jpg"); cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 90]); enr_jpg.append(p)
    fp_d = build_fingerprint(enr_png, "direct")
    fp_j = build_fingerprint(enr_jpg, "jpeg")
    return dict(rng=rng, k_ref=k_ref, k_other=k_other, d=d, fp_d=fp_d, fp_j=fp_j)


def _cmp(world, **kw):
    return Comparator({"direct": world["fp_d"], "jpeg": world["fp_j"]}, **kw)


def test_genuine_vs_impostor_png(world):
    rng, d = world["rng"], world["d"]
    c = _cmp(world)
    pg, pi = str(d / "g.png"), str(d / "i.png")
    cv2.imwrite(pg, _shoot(rng, world["k_ref"]))
    cv2.imwrite(pi, _shoot(rng, world["k_other"]))
    g, i = c.compare(pg), c.compare(pi)
    assert g.fingerprint_kind == "direct" and g.pce > 100 and g.ncc > 0.05
    assert i.pce < 20 and abs(i.ncc) < 0.05
    assert g.status == "INCONCLUSIVE" and not g.calibrated  # sem calibração, nunca força decisão


def test_jpeg_and_extension_ignored(world):
    rng, d = world["rng"], world["d"]
    c = _cmp(world)
    p = str(d / "fake.png")  # JPEG com extensão .png
    cv2.imwrite(str(d / "tmp.jpg"), _shoot(rng, world["k_ref"]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    os.replace(str(d / "tmp.jpg"), p)
    assert detect_format(p) == "jpeg"
    r = c.compare(p)
    assert r.fingerprint_kind == "jpeg" and r.pce > 50


def test_crop_shift_alignment(world):
    rng, d = world["rng"], world["d"]
    c = _cmp(world)
    img = _shoot(rng, world["k_ref"], h=180, w=250, off=(30, 47))
    p = str(d / "crop.png"); cv2.imwrite(p, img)
    r = c.compare(p)
    assert r.align_shift == (30, 47)
    assert r.pce > 50
    other = _shoot(rng, world["k_other"], h=180, w=250, off=(30, 47))
    p2 = str(d / "crop2.png"); cv2.imwrite(p2, other)
    assert c.compare(p2).pce < 20


def test_resized_image(world):
    rng, d = world["rng"], world["d"]
    c = _cmp(world)
    big = _shoot(rng, world["k_ref"])
    up = cv2.resize(big, (W * 2, H * 2), interpolation=cv2.INTER_CUBIC)
    p = str(d / "up.png"); cv2.imwrite(p, up)
    r = c.compare(p)
    assert r.scale == 0.5 and r.pce > 50


def test_qc_rejects_small(world):
    d = world["d"]
    p = str(d / "tiny.png"); cv2.imwrite(p, np.random.randint(0, 255, (64, 64), np.uint8))
    r = _cmp(world).compare(p)
    assert r.status == "INCONCLUSIVE" and r.ncc is None and r.reasons


def test_unsupported_format(tmp_path):
    p = tmp_path / "x.png"; p.write_bytes(b"GIF89a....")
    with pytest.raises(UnsupportedFormatError):
        detect_format(str(p))


def test_npz_roundtrip(world, tmp_path):
    p = str(tmp_path / "fp.npz"); world["fp_d"].save(p)
    fp = Fingerprint.load(p)
    assert np.array_equal(fp.k, world["fp_d"].k.astype(np.float32))
    assert fp.metadata["n_images"] == 30 and fp.metadata["acquisition_format"] == "png"


def test_wrong_format_for_kind(world):
    with pytest.raises(Exception):
        build_fingerprint([str(world["d"] / "e0.jpg"), str(world["d"] / "e1.jpg")], "direct")


def test_calibration_and_classification():
    th = calibrate_thresholds([(500, .3)] * 40, [(1.0 + i * 0.1, 0.001 * i) for i in range(40)])
    assert classify(500, .3, th) == "MATCH"
    assert classify(0.5, 0.0, th) == "NO MATCH"
    m = confusion_metrics([True, True, False, False], ["MATCH", "NO MATCH", "NO MATCH", "MATCH"])
    assert m["accuracy"] == 0.5 and m["FAR"] == 0.5 and m["FRR"] == 0.5
