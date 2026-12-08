"""Métricas de comparação PRNU: NCC e PCE.

Sejam ``X = W_q`` (resíduo da imagem questionada) e ``Y = I_q * K`` (padrão PRNU esperado
sob o modelo multiplicativo), ambos com média removida. A correlação cruzada circular
normalizada em função do deslocamento ``s`` é

    c(s) = sum_p X(p) Y(p + s) / (||X|| ||Y||)

* NCC: valor de ``c`` no pico (equivale ao coeficiente de correlação de Pearson quando o
  pico está em s = 0).
* PCE (Goljan/Fridrich): ``PCE = sign(c_pico) * c_pico^2 / ( (1/(mn - |N|)) sum_{s not in N} c(s)^2 )``
  com N uma vizinhança 11x11 em torno do pico.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import fft as sfft

from .config import PCE_EXCLUDE


@dataclass
class CorrelationScores:
    ncc: float
    pce: float
    peak_shift: Tuple[int, int]  # (dy, dx), deslocamento circular do pico


def normalized_circular_xcorr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Correlação cruzada circular normalizada (FFT) entre dois arrays de mesmo tamanho."""
    if x.shape != y.shape:
        raise ValueError("arrays devem ter o mesmo formato")
    x = x.astype(np.float64) - float(x.mean())
    y = y.astype(np.float64) - float(y.mean())
    nx = float(np.sqrt(np.sum(x * x)))
    ny = float(np.sqrt(np.sum(y * y)))
    if nx == 0.0 or ny == 0.0:
        return np.zeros(x.shape)
    fx = sfft.rfft2(x)
    fy = sfft.rfft2(y)
    return sfft.irfft2(np.conj(fx) * fy, s=x.shape) / (nx * ny)


def pce_from_surface(c: np.ndarray, exclude: int = PCE_EXCLUDE) -> CorrelationScores:
    """Calcula NCC (no pico) e PCE a partir da superfície de correlação."""
    h, w = c.shape
    py, px = np.unravel_index(int(np.argmax(c)), c.shape)
    peak = float(c[py, px])
    half = exclude // 2
    rows = np.unique((py + np.arange(-half, half + 1)) % h)
    cols = np.unique((px + np.arange(-half, half + 1)) % w)
    sq = c * c
    removed = float(sq[np.ix_(rows, cols)].sum())
    n_rest = c.size - rows.size * cols.size
    if n_rest <= 0:
        return CorrelationScores(peak, 0.0, (0, 0))
    energy = (float(sq.sum()) - removed) / n_rest
    pce = 0.0 if energy <= 0 else float(np.sign(peak) * peak * peak / energy)
    dy = int(py if py <= h // 2 else py - h)
    dx = int(px if px <= w // 2 else px - w)
    return CorrelationScores(peak, pce, (dy, dx))


def correlate(residual: np.ndarray, expected: np.ndarray) -> CorrelationScores:
    """NCC e PCE entre resíduo ``X`` e padrão esperado ``Y`` (mesmo tamanho)."""
    return pce_from_surface(normalized_circular_xcorr(residual, expected))
