"""Alinhamento espacial entre a imagem questionada e o fingerprint.

Quando as dimensões diferem, procura-se o deslocamento ``s`` que maximiza a correlação
normalizada sobre a região de sobreposição (recorte ou deslocamento), SEM recorte central
cego. O resultado são dois recortes de mesmo tamanho (imagem e fingerprint).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.signal import fftconvolve

from .errors import AlignmentError

logger = logging.getLogger(__name__)


@dataclass
class Alignment:
    shift: Tuple[int, int]  # (sy, sx): pixel p da imagem corresponde a p+s no fingerprint
    q_slice: Tuple[slice, slice]
    k_slice: Tuple[slice, slice]
    overlap_fraction: float  # sobreposição / área do menor entre imagem e fingerprint


def _xcorr_full(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """out[k] = sum_p a(p) b(p+s), com s = k - (shape(a)-1)."""
    return fftconvolve(b, a[::-1, ::-1], mode="full")


def _overlap_counts(n_q: int, n_k: int) -> np.ndarray:
    s = np.arange(-(n_q - 1), n_k)
    lo = np.maximum(0, -s)
    hi = np.minimum(n_q, n_k - s)
    return np.maximum(0, hi - lo)


def align(
    w_q: np.ndarray,
    i_q: np.ndarray,
    k: np.ndarray,
    min_overlap_fraction: float = 0.25,
) -> Alignment:
    """Encontra o deslocamento que melhor casa ``W_q`` com ``I_q * K``.

    Lança ``AlignmentError`` se não há sobreposição mínima.
    """
    hq, wq = w_q.shape
    hk, wk = k.shape
    if (hq, wq) == (hk, wk):
        full = (slice(0, hq), slice(0, wq))
        return Alignment((0, 0), full, full, 1.0)

    w_q = w_q.astype(np.float32)
    a = w_q * i_q.astype(np.float32)
    num = _xcorr_full(a, k.astype(np.float32))
    e_w = _xcorr_full((w_q * w_q), np.ones((hk, wk), np.float32))
    e_ik = _xcorr_full((i_q.astype(np.float32) ** 2), (k.astype(np.float32) ** 2))
    den = np.sqrt(np.maximum(e_w, 0) * np.maximum(e_ik, 0)) + 1e-12
    ncc = num / den

    oy = _overlap_counts(hq, hk)
    ox = _overlap_counts(wq, wk)
    area = np.outer(oy, ox).astype(np.float64)
    min_area = min_overlap_fraction * min(hq * wq, hk * wk)
    ncc = np.where(area >= min_area, ncc, -np.inf)
    if not np.isfinite(ncc).any():
        raise AlignmentError("sobreposição insuficiente entre a imagem e o fingerprint")

    iy, ix = np.unravel_index(int(np.argmax(ncc)), ncc.shape)
    sy, sx = int(iy - (hq - 1)), int(ix - (wq - 1))
    y0, y1 = max(0, -sy), min(hq, hk - sy)
    x0, x1 = max(0, -sx), min(wq, wk - sx)
    q_slice = (slice(y0, y1), slice(x0, x1))
    k_slice = (slice(y0 + sy, y1 + sy), slice(x0 + sx, x1 + sx))
    frac = float((y1 - y0) * (x1 - x0)) / float(min(hq * wq, hk * wk))
    logger.debug("alinhamento: shift=(%d,%d) sobreposição=%.2f", sy, sx, frac)
    return Alignment((sy, sx), q_slice, k_slice, frac)
