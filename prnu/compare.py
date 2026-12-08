"""Comparador PRNU: seleção do fingerprint, comparação (NCC/PCE) e classificação."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .alignment import align
from .config import (
    EXTRACTION,
    FORMAT_JPEG,
    FORMAT_TO_KIND,
    KINDS,
    QUALITY,
    ExtractionParams,
    QualityParams,
)
from .errors import AlignmentError, FingerprintError, PrnuError
from .extraction import extract_residual
from .fingerprint import Fingerprint
from .imageio import assess_quality, detect_format, estimate_jpeg_quality, load_gray
from .metrics import correlate

logger = logging.getLogger(__name__)

MATCH = "MATCH"
NO_MATCH = "NO MATCH"
INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class Thresholds:
    """Limiares calibrados experimentalmente (ver ``prnu.evaluation.calibrate_thresholds``)."""

    pce_match: float
    pce_nomatch: float
    ncc_match: float
    info: Dict = field(default_factory=dict)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Thresholds":
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
        return cls(float(d["pce_match"]), float(d["pce_nomatch"]), float(d["ncc_match"]), d.get("info", {}))


def thresholds_filename(kind: str) -> str:
    return f"thresholds_{kind}.json"


@dataclass
class RawScores:
    ncc: float
    pce: float
    peak_shift: tuple
    scale: float
    align_shift: tuple
    overlap_fraction: float


@dataclass
class ComparisonResult:
    status: str
    fingerprint_kind: str
    detected_format: str
    ncc: Optional[float] = None
    pce: Optional[float] = None
    peak_shift: Optional[tuple] = None
    align_shift: Optional[tuple] = None
    scale: Optional[float] = None
    overlap_fraction: Optional[float] = None
    image_size: Optional[tuple] = None
    fingerprint_size: Optional[tuple] = None
    jpeg_quality_est: Optional[float] = None
    sharpness: Optional[float] = None
    calibrated: bool = False
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def select_kind(fmt: str, pipeline: Optional[str] = None) -> str:
    """Regra de seleção: PNG -> direct, JPEG -> jpeg.

    ``pipeline`` permite informar explicitamente o pipeline de aquisição no futuro; quando
    fornecido, prevalece sobre o formato. A extensão/formato não prova a origem da imagem.
    """
    if pipeline is not None:
        if pipeline not in KINDS:
            raise PrnuError(f"pipeline desconhecido: {pipeline}")
        return pipeline
    return FORMAT_TO_KIND[fmt]


def _scale_candidates(q_shape: tuple, k_shape: tuple) -> List[float]:
    """Escala 1.0 sempre; se a proporção coincide mas o tamanho difere, tenta reescalar."""
    cands = [1.0]
    if q_shape != k_shape:
        r_q, r_k = q_shape[1] / q_shape[0], k_shape[1] / k_shape[0]
        if abs(r_q - r_k) / r_k < 0.01:
            cands.append(k_shape[1] / q_shape[1])
    return cands


def _resize(gray: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return gray
    h, w = gray.shape
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, size, interpolation=interp)


def score_gray(
    gray: np.ndarray,
    fp: Fingerprint,
    params: ExtractionParams = EXTRACTION,
    min_overlap: float = QUALITY.min_overlap_fraction,
) -> RawScores:
    """NCC/PCE de uma imagem em cinza contra o fingerprint (com alinhamento/escala)."""
    best: Optional[RawScores] = None
    last_err: Optional[Exception] = None
    for scale in _scale_candidates(gray.shape, fp.shape):
        g = _resize(gray, scale)
        w, i = extract_residual(g, params)
        try:
            al = align(w, i, fp.k, min_overlap)
        except AlignmentError as exc:
            last_err = exc
            continue
        w_c, i_c = w[al.q_slice], i[al.q_slice]
        expected = i_c * fp.k[al.k_slice]
        sc = correlate(w_c, expected)
        cand = RawScores(sc.ncc, sc.pce, sc.peak_shift, scale, al.shift, al.overlap_fraction)
        if best is None or cand.pce > best.pce:
            best = cand
    if best is None:
        raise last_err or AlignmentError("falha no alinhamento")
    return best


def classify(pce: float, ncc: float, th: Optional[Thresholds]) -> str:
    """MATCH / NO MATCH / INCONCLUSIVE a partir de limiares calibrados."""
    if th is None:
        return INCONCLUSIVE
    if pce > th.pce_match and ncc > th.ncc_match:
        return MATCH
    if pce < th.pce_nomatch:
        return NO_MATCH
    return INCONCLUSIVE


class Comparator:
    """Compara imagens com fingerprints previamente cadastrados.

    ``fingerprints`` mapeia ``kind`` -> :class:`Fingerprint`; ``thresholds`` mapeia
    ``kind`` -> :class:`Thresholds` (ausente = não calibrado => INCONCLUSIVE).
    """

    def __init__(
        self,
        fingerprints: Dict[str, Fingerprint],
        thresholds: Optional[Dict[str, Thresholds]] = None,
        quality: QualityParams = QUALITY,
    ) -> None:
        self.fingerprints = fingerprints
        self.thresholds = thresholds or {}
        self.quality = quality

    @classmethod
    def from_directory(cls, directory: str) -> "Comparator":
        """Carrega ``fingerprint_<kind>.npz`` e ``thresholds_<kind>.json`` de um diretório."""
        fps: Dict[str, Fingerprint] = {}
        ths: Dict[str, Thresholds] = {}
        for kind in KINDS:
            fp_path = os.path.join(directory, f"fingerprint_{kind}.npz")
            if os.path.isfile(fp_path):
                fps[kind] = Fingerprint.load(fp_path)
            th_path = os.path.join(directory, thresholds_filename(kind))
            if os.path.isfile(th_path):
                ths[kind] = Thresholds.load(th_path)
        if not fps:
            raise FingerprintError("nenhum fingerprint encontrado no diretório configurado")
        return cls(fps, ths)

    def compare(self, path: str, pipeline: Optional[str] = None) -> ComparisonResult:
        """Executa o fluxo completo para um arquivo (que não é modificado)."""
        fmt = detect_format(path)
        kind = select_kind(fmt, pipeline)
        res = ComparisonResult(status=INCONCLUSIVE, fingerprint_kind=kind, detected_format=fmt)
        fp = self.fingerprints.get(kind)
        if fp is None:
            res.reasons.append(f"fingerprint '{kind}' não cadastrado")
            return res

        gray = load_gray(path)
        jq = estimate_jpeg_quality(path) if fmt == FORMAT_JPEG else None
        qc = assess_quality(gray, fmt, jq, self.quality, EXTRACTION.saturation_high)
        res.image_size = (gray.shape[1], gray.shape[0])
        res.fingerprint_size = (fp.shape[1], fp.shape[0])
        res.jpeg_quality_est, res.sharpness = jq, qc.sharpness
        if not qc.ok:
            res.reasons.extend(qc.issues)
            return res  # sem classificação forçada

        try:
            raw = score_gray(gray, fp, min_overlap=self.quality.min_overlap_fraction)
        except AlignmentError as exc:
            res.reasons.append(str(exc))
            return res

        res.ncc, res.pce = raw.ncc, raw.pce
        res.peak_shift, res.align_shift = raw.peak_shift, raw.align_shift
        res.scale, res.overlap_fraction = raw.scale, raw.overlap_fraction
        th = self.thresholds.get(kind)
        res.calibrated = th is not None
        if th is None:
            res.reasons.append("limiares não calibrados para este fingerprint")
        res.status = classify(raw.pce, raw.ncc, th)
        return res
