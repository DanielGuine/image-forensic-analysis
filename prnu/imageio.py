"""Leitura de imagens sem recompressão, formato real e controle de qualidade."""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .config import FORMAT_JPEG, FORMAT_PNG, QUALITY, QualityParams
from .errors import ImageReadError, UnsupportedFormatError

logger = logging.getLogger(__name__)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"

_STD_LUMA = np.array(
    [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
     14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
     18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99],
    dtype=np.float64,
)
_ZIGZAG = np.array(
    [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48,
     41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15,
     23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63]
)


def detect_format(path: str) -> str:
    """Identifica o formato REAL pelos bytes iniciais (a extensão é ignorada).

    Retorna ``"png"`` ou ``"jpeg"``; caso contrário lança ``UnsupportedFormatError``.
    """
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
    except OSError as exc:
        raise ImageReadError("não foi possível ler o arquivo") from exc
    if head.startswith(_PNG_MAGIC):
        return FORMAT_PNG
    if head.startswith(_JPEG_MAGIC):
        return FORMAT_JPEG
    raise UnsupportedFormatError("formato não suportado: apenas PNG e JPEG são aceitos")


def estimate_jpeg_quality(path: str) -> Optional[float]:
    """Estima o fator de qualidade IJG a partir da 1ª tabela de quantização (aproximado).

    Câmeras que não usam tabelas IJG escaladas fornecem apenas um indicador relativo.
    Retorna ``None`` se a tabela não puder ser lida.
    """
    try:
        with open(path, "rb") as fh:
            data = fh.read(1 << 20)  # as tabelas estão no início do arquivo
    except OSError:
        return None
    i = 2
    n = len(data)
    while i + 4 <= n and data[i] == 0xFF:
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xDA:  # início dos dados
            break
        length = struct.unpack(">H", data[i + 2:i + 4])[0]
        if marker == 0xDB:
            pos, end = i + 4, i + 2 + length
            while pos < end:
                pq_tq = data[pos]
                precision, tid = pq_tq >> 4, pq_tq & 0x0F
                pos += 1
                size = 64 * (2 if precision else 1)
                raw = data[pos:pos + size]
                if len(raw) < size:
                    return None
                if tid == 0:
                    table = np.frombuffer(raw, dtype=">u2" if precision else np.uint8).astype(np.float64)
                    natural = np.empty(64)
                    natural[_ZIGZAG] = table
                    scale = 100.0 * float(np.mean(natural / _STD_LUMA))
                    q = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
                    return float(np.clip(q, 1.0, 100.0))
                pos += size
        i += 2 + length
    return None


def load_gray(path: str) -> np.ndarray:
    """Decodifica a imagem em escala de cinza float32 (0-255), sem recompressão.

    O arquivo original nunca é reescrito. A orientação EXIF é ignorada para manter a
    geometria do sensor. A conversão usa os pesos BT.601 em ponto flutuante.
    """
    img = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ImageReadError("arquivo não é uma imagem válida ou está corrompido")
    img = img.astype(np.float32)
    return 0.114 * img[..., 0] + 0.587 * img[..., 1] + 0.299 * img[..., 2]


@dataclass
class QualityReport:
    """Resultado do controle de qualidade."""

    width: int
    height: int
    sharpness: float
    saturated_fraction: float
    jpeg_quality: Optional[float]
    issues: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def assess_quality(
    gray: np.ndarray,
    fmt: str,
    jpeg_quality: Optional[float],
    params: QualityParams = QUALITY,
    sat_high: float = 250.0,
) -> QualityReport:
    """Controle básico de qualidade (imagem pequena, borrada, saturada ou muito comprimida)."""
    h, w = gray.shape
    sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    sat = float(np.mean(gray >= sat_high))
    rep = QualityReport(w, h, sharp, sat, jpeg_quality)
    if min(h, w) < params.min_side_px:
        rep.issues.append(f"imagem pequena ({w}x{h}); mínimo {params.min_side_px}px no menor lado")
    if sharp < params.min_laplacian_var:
        rep.issues.append("imagem muito borrada ou com pouca textura")
    if sat > params.max_saturated_fraction:
        rep.issues.append("imagem excessivamente saturada")
    if fmt == FORMAT_JPEG and jpeg_quality is not None and jpeg_quality < params.min_jpeg_quality:
        rep.issues.append(f"JPEG muito comprimido (qualidade estimada ~{jpeg_quality:.0f})")
    return rep
