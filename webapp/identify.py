"""Integração web do comparador PRNU (Blueprint Flask).

Expõe ``POST /api/identificar``: recebe UM arquivo JPG/PNG e devolve classificação e
indicadores (NCC/PCE). O processamento ocorre no backend; os arquivos de fingerprint ficam
em ``FINGERPRINT_DIR`` (fora de ``static/``) e nunca são servidos.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from typing import Optional

import cv2
from flask import Blueprint, jsonify, request

from prnu.compare import Comparator
from prnu.errors import AlignmentError, FingerprintError, PrnuError, UnsupportedFormatError
from prnu.imageio import detect_format

logger = logging.getLogger("pericia_prnu.identify")

MAX_IDENTIFY_MB = float(os.environ.get("MAX_IDENTIFY_MB", "15"))
MAX_IDENTIFY_MP = float(os.environ.get("MAX_IDENTIFY_MP", "24"))
FINGERPRINT_DIR = os.environ.get("FINGERPRINT_DIR", "fingerprints_private")

_lock = threading.Lock()
_comparator: Optional[Comparator] = None


def _get_comparator() -> Comparator:
    """Carrega os fingerprints uma única vez (cache em memória)."""
    global _comparator
    with _lock:
        if _comparator is None:
            _comparator = Comparator.from_directory(FINGERPRINT_DIR)
            logger.info("fingerprints carregados: %s", sorted(_comparator.fingerprints))
        return _comparator


def create_identify_blueprint(limiter=None, rate_limit: str = "10 per minute") -> Blueprint:
    """Cria o blueprint; ``limiter`` (Flask-Limiter) é aplicado se fornecido."""
    bp = Blueprint("identify", __name__)

    def route(fn):
        if limiter is not None:
            fn = limiter.limit(rate_limit)(fn)
        return bp.route("/api/identificar", methods=["POST"])(fn)

    @route
    def identificar():
        f = request.files.get("imagem")
        if f is None or not f.filename:
            return jsonify({"erro": "Envie uma imagem JPG/JPEG ou PNG no campo 'imagem'."}), 400

        with tempfile.TemporaryDirectory(prefix="prnu_id_") as tmp:
            path = os.path.join(tmp, "upload.bin")  # nome fixo: o cliente não controla o caminho
            f.save(path)
            if os.path.getsize(path) > MAX_IDENTIFY_MB * 1024 * 1024:
                return jsonify({"erro": f"Arquivo excede {MAX_IDENTIFY_MB:g} MB."}), 413
            try:
                detect_format(path)
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    return jsonify({"erro": "Arquivo não é uma imagem válida ou está corrompido."}), 400
                if img.shape[0] * img.shape[1] / 1e6 > MAX_IDENTIFY_MP:
                    return jsonify({"erro": f"Imagem excede {MAX_IDENTIFY_MP:g} MP."}), 400
                del img
                result = _get_comparator().compare(path)
            except UnsupportedFormatError as exc:
                return jsonify({"erro": str(exc)}), 415
            except FingerprintError:
                logger.exception("fingerprints indisponíveis")
                return jsonify({"erro": "Serviço de identificação não configurado."}), 503
            except (AlignmentError, PrnuError) as exc:
                return jsonify({"erro": str(exc)}), 422
            except Exception:
                logger.exception("erro inesperado na identificação")
                return jsonify({"erro": "Erro interno ao processar a imagem."}), 500

        d = result.to_dict()
        return jsonify({
            "classificacao": d["status"],
            "fingerprint": d["fingerprint_kind"],
            "formato_detectado": d["detected_format"],
            "ncc": d["ncc"],
            "pce": d["pce"],
            "calibrado": d["calibrated"],
            "sobreposicao": d["overlap_fraction"],
            "motivos": d["reasons"],
        })

    return bp
