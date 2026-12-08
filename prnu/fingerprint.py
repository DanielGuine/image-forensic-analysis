"""Estimação, armazenamento e carregamento de fingerprints PRNU.

Estimador de máxima verossimilhança (Chen, Fridrich, Goljan, Lukáš, 2008) para o modelo
``W_i = I_i K + ruído``:

    K_hat = sum_i W_i I_i / sum_i I_i^2

Pixels saturados/escuros têm I = 0 e W = 0 e portanto não contribuem. Em seguida remove-se
a média de linhas/colunas e aplica-se o filtro de Wiener no domínio de Fourier.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .config import (
    ALGORITHM_VERSION,
    EXTRACTION,
    FORMAT_JPEG,
    FORMAT_PNG,
    KIND_DIRECT,
    KIND_JPEG,
    KINDS,
    ExtractionParams,
)
from .errors import FingerprintError, PrnuError
from .extraction import extract_residual, wiener_in_dft, zero_mean_rows_cols
from .imageio import detect_format, estimate_jpeg_quality, load_gray
from .metrics import correlate

logger = logging.getLogger(__name__)

_KIND_FORMAT = {KIND_DIRECT: FORMAT_PNG, KIND_JPEG: FORMAT_JPEG}
MIN_IMAGES_RECOMMENDED = 20


@dataclass
class Fingerprint:
    """Fingerprint PRNU e metadados."""

    kind: str
    k: np.ndarray  # float32, shape (H, W)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> tuple:
        return tuple(self.k.shape)

    def save(self, path: str) -> None:
        """Grava em NPZ (sem perdas) com metadados em JSON."""
        meta = dict(self.metadata)
        meta.update({"kind": self.kind, "shape": list(self.shape)})
        np.savez_compressed(path, k=self.k.astype(np.float32), metadata=np.array(json.dumps(meta)))
        logger.info("fingerprint salvo em %s", path)

    @classmethod
    def load(cls, path: str) -> "Fingerprint":
        """Carrega um NPZ salvo por :meth:`save` (sem pickle)."""
        try:
            with np.load(path, allow_pickle=False) as data:
                k = np.asarray(data["k"], dtype=np.float32)
                meta = json.loads(str(data["metadata"]))
        except (OSError, KeyError, ValueError) as exc:
            raise FingerprintError(f"fingerprint inválido: {os.path.basename(path)}") from exc
        kind = meta.get("kind")
        if kind not in KINDS or k.ndim != 2:
            raise FingerprintError("fingerprint com conteúdo inesperado")
        return cls(kind=kind, k=k, metadata=meta)


class _Accumulator:
    def __init__(self) -> None:
        self.num: Optional[np.ndarray] = None
        self.den: Optional[np.ndarray] = None
        self.count = 0

    def add(self, w: np.ndarray, i: np.ndarray) -> None:
        if self.num is None:
            self.num = np.zeros(w.shape, np.float64)
            self.den = np.zeros(w.shape, np.float64)
        self.num += w.astype(np.float64) * i
        self.den += i.astype(np.float64) ** 2
        self.count += 1

    def estimate(self) -> np.ndarray:
        return self._finish(self.num, self.den)

    @staticmethod
    def _finish(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        k = num / np.maximum(den, 1e-6)
        k = zero_mean_rows_cols(k.astype(np.float32))
        return wiener_in_dft(k)


def list_images(directory: str) -> List[str]:
    """Lista arquivos regulares de um diretório (ordem alfabética)."""
    if not os.path.isdir(directory):
        raise FingerprintError(f"diretório não encontrado: {directory}")
    exts = (".png", ".jpg", ".jpeg")
    files = sorted(
        os.path.join(directory, f) for f in os.listdir(directory) if f.lower().endswith(exts)
    )
    if not files:
        raise FingerprintError("nenhuma imagem PNG/JPG encontrada no diretório")
    return files


def build_fingerprint(
    paths: Sequence[str],
    kind: str,
    params: ExtractionParams = EXTRACTION,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Fingerprint:
    """Constrói um fingerprint a partir de imagens de cadastramento.

    Direct exige PNG e JPEG exige JPEG (formato real). Todas as imagens devem ter as
    mesmas dimensões. Os arquivos originais não são modificados.
    """
    if kind not in KINDS:
        raise FingerprintError(f"tipo de fingerprint desconhecido: {kind}")
    if len(paths) < 2:
        raise FingerprintError("são necessárias ao menos 2 imagens (recomendado >= 20)")
    if len(paths) < MIN_IMAGES_RECOMMENDED:
        logger.warning("apenas %d imagens; recomendado >= %d", len(paths), MIN_IMAGES_RECOMMENDED)

    acc_all = _Accumulator()
    acc_even, acc_odd = _Accumulator(), _Accumulator()
    shape = None
    qualities: List[float] = []
    for n, path in enumerate(paths):
        try:
            fmt = detect_format(path)
            if fmt != _KIND_FORMAT[kind]:
                raise FingerprintError(
                    f"{os.path.basename(path)}: formato real '{fmt}', esperado '{_KIND_FORMAT[kind]}'"
                )
            gray = load_gray(path)
            if shape is None:
                shape = gray.shape
            elif gray.shape != shape:
                raise FingerprintError(
                    f"{os.path.basename(path)}: dimensões {gray.shape[::-1]} diferem de {shape[::-1]}"
                )
            if fmt == FORMAT_JPEG:
                q = estimate_jpeg_quality(path)
                if q is not None:
                    qualities.append(q)
            w, i = extract_residual(gray, params)
        except FingerprintError:
            raise
        except PrnuError as exc:
            raise FingerprintError(f"{os.path.basename(path)}: {exc}") from exc
        acc_all.add(w, i)
        (acc_even if n % 2 == 0 else acc_odd).add(w, i)
        logger.info("[%d/%d] %s", n + 1, len(paths), os.path.basename(path))

    k = acc_all.estimate()

    split_half_pce = None
    if acc_even.count >= 2 and acc_odd.count >= 2:
        scores = correlate(acc_even.estimate(), acc_odd.estimate())
        split_half_pce = scores.pce

    meta: Dict[str, Any] = {
        "algorithm_version": ALGORITHM_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "n_images": len(paths),
        "width": int(shape[1]),
        "height": int(shape[0]),
        "acquisition_format": _KIND_FORMAT[kind],
        "estimator": "MLE: sum(W*I)/sum(I^2), zero-mean rows/cols, Wiener in DFT",
        "params": params.to_dict(),
        "split_half_pce": split_half_pce,
    }
    if qualities:
        meta["jpeg_quality_est_mean"] = float(np.mean(qualities))
        meta["jpeg_quality_est_min"] = float(np.min(qualities))
    if extra_metadata:
        meta.update(extra_metadata)
    return Fingerprint(kind=kind, k=k, metadata=meta)
