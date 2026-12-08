"""Extração do resíduo de ruído PRNU.

Modelo: I = I0 (1 + K) + Theta, com K o PRNU (multiplicativo) e Theta ruído aditivo.
O resíduo é W = I - F(I), onde F é um denoiser que estima a cena I0 (Lukáš, Fridrich,
Goljan, 2006). Aqui F é um denoiser em wavelets (Daubechies 8) com estimação adaptativa
da variância local (Mihçak et al.): para cada sub-banda de detalhe,
``c <- c * v / (v + sigma0^2)``, com ``v = min_w max(0, media_w(c^2) - sigma0^2)`` sobre
janelas w de tamanhos 3, 5, 7 e 9.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pywt
from scipy.ndimage import uniform_filter

from .config import EXTRACTION, ExtractionParams

logger = logging.getLogger(__name__)


def wavelet_denoise(img: np.ndarray, params: ExtractionParams = EXTRACTION) -> np.ndarray:
    """Estima a cena sem ruído F(I) por encolhimento adaptativo de coeficientes wavelet."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape
    level = max(1, min(params.levels, pywt.dwt_max_level(min(h, w), params.wavelet)))
    sigma2 = float(params.sigma0 ** 2)
    coeffs = pywt.wavedec2(img, params.wavelet, mode="symmetric", level=level)
    out = [coeffs[0]]
    for details in coeffs[1:]:
        shrunk = []
        for c in details:
            c2 = c * c
            v = None
            for s in params.window_sizes:
                est = np.maximum(uniform_filter(c2, size=s, mode="reflect") - sigma2, 0.0)
                v = est if v is None else np.minimum(v, est)
            shrunk.append(c * (v / (v + sigma2)))
        out.append(tuple(shrunk))
    rec = pywt.waverec2(out, params.wavelet, mode="symmetric")
    return rec[:h, :w].astype(np.float32)


def zero_mean_rows_cols(x: np.ndarray) -> np.ndarray:
    """Remove a média de cada linha e coluna (padrões lineares do sensor/JPEG não são PRNU)."""
    x = x - x.mean(axis=1, keepdims=True)
    return x - x.mean(axis=0, keepdims=True)


def wiener_in_dft(x: np.ndarray) -> np.ndarray:
    """Achata o espectro: suprime picos periódicos (ex.: grade 8x8 do JPEG).

    Filtro de Wiener adaptativo (janela 3x3) sobre a magnitude da DFT; a fase é preservada.
    Variante simplificada do ``WienerInDFT`` de Goljan/Fridrich.
    """
    f = np.fft.fft2(x.astype(np.float64))
    mag = np.abs(f)
    mean = uniform_filter(mag, size=3, mode="wrap")
    var = np.maximum(uniform_filter(mag * mag, size=3, mode="wrap") - mean * mean, 0.0)
    noise = float(var.mean())
    gain = np.where(var > 0, np.maximum(var - noise, 0.0) / np.maximum(var, 1e-12), 0.0)
    mag_f = mean + gain * (mag - mean)
    scale = mag_f / np.maximum(mag, 1e-12)
    return np.real(np.fft.ifft2(f * scale)).astype(np.float32)


def extract_residual(
    gray: np.ndarray, params: ExtractionParams = EXTRACTION
) -> Tuple[np.ndarray, np.ndarray]:
    """Retorna ``(W, I_valid)``.

    ``W`` é o resíduo (zero médio por linhas/colunas) com pixels saturados/escuros zerados;
    ``I_valid`` é a imagem com esses mesmos pixels zerados (usada no termo multiplicativo
    I*K e no estimador de máxima verossimilhança).
    """
    gray = np.asarray(gray, dtype=np.float32)
    valid = (gray < params.saturation_high) & (gray > params.saturation_low)
    residual = gray - wavelet_denoise(gray, params)
    residual = np.where(valid, residual, 0.0).astype(np.float32)
    residual = zero_mean_rows_cols(residual)
    residual = np.where(valid, residual, 0.0).astype(np.float32)
    return residual, np.where(valid, gray, 0.0).astype(np.float32)
