"""Aquisição direta da webcam via OpenCV (Windows e Linux).

IMPORTANTE: PNG NÃO é sinônimo de RAW. O PNG é apenas um contêiner sem perdas para o frame
que o driver/OpenCV entrega. Demosaicing, balanço de branco, redução de ruído, nitidez e
conversão YUY2->BGR podem ocorrer na câmera, no driver ou no OpenCV ANTES do frame chegar
ao Python. Além disso, nem todo backend permite forçar o formato solicitado: o formato
efetivamente negociado é lido de volta e registrado em ``capture_log.json``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Sequence

import cv2

logger = logging.getLogger(__name__)

# Formatos candidatos em ordem de preferência (sem compressão primeiro).
FOURCC_PREFERENCE = ("YUY2", "YUYV", "NV12", "MJPG")
UNCOMPRESSED = {"YUY2", "YUYV", "NV12", "BGR3", "RGB3"}
COMMON_RESOLUTIONS = (
    (1920, 1080), (1600, 1200), (1280, 960), (1280, 720), (1024, 768),
    (800, 600), (640, 480), (352, 288), (320, 240),
)

PROPS = {
    "brightness": cv2.CAP_PROP_BRIGHTNESS, "contrast": cv2.CAP_PROP_CONTRAST,
    "saturation": cv2.CAP_PROP_SATURATION, "gain": cv2.CAP_PROP_GAIN,
    "exposure": cv2.CAP_PROP_EXPOSURE, "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "white_balance": cv2.CAP_PROP_WB_TEMPERATURE, "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "sharpness": cv2.CAP_PROP_SHARPNESS, "fps": cv2.CAP_PROP_FPS,
}


@dataclass
class CameraMode:
    requested_fourcc: str
    fourcc: str  # efetivamente negociado
    width: int
    height: int
    uncompressed: bool


@dataclass
class CameraInfo:
    index: int
    backend: str
    width: int
    height: int
    fourcc: str


def default_backend() -> int:
    """DirectShow no Windows, V4L2 no Linux, automático nos demais."""
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW
    if sys.platform.startswith("linux"):
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


BACKENDS = {"auto": cv2.CAP_ANY, "dshow": getattr(cv2, "CAP_DSHOW", 0),
            "msmf": getattr(cv2, "CAP_MSMF", 0), "v4l2": getattr(cv2, "CAP_V4L2", 0)}


def _fourcc_to_str(v: float) -> str:
    v = int(v)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip("\x00") else ""


def _fourcc_code(s: str) -> int:
    return cv2.VideoWriter_fourcc(*s)


def list_cameras(max_devices: int = 10, backend: Optional[int] = None) -> List[CameraInfo]:
    """Detecta as webcams disponíveis testando os índices ``0..max_devices-1``."""
    backend = default_backend() if backend is None else backend
    found: List[CameraInfo] = []
    for idx in range(max_devices):
        cap = cv2.VideoCapture(idx, backend)
        try:
            if cap.isOpened() and cap.read()[0]:
                found.append(CameraInfo(
                    idx, cap.getBackendName(),
                    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
                ))
        finally:
            cap.release()
    return found


def probe_modes(
    index: int,
    backend: Optional[int] = None,
    fourccs: Sequence[str] = FOURCC_PREFERENCE,
    resolutions: Sequence[tuple] = COMMON_RESOLUTIONS,
) -> List[CameraMode]:
    """Testa combinações formato/resolução e devolve os modos que a câmera aceitou e entregou."""
    backend = default_backend() if backend is None else backend
    modes: Dict[tuple, CameraMode] = {}
    for fc in fourccs:
        for (w, h) in resolutions:
            cap = cv2.VideoCapture(index, backend)
            try:
                if not cap.isOpened():
                    continue
                cap.set(cv2.CAP_PROP_FOURCC, _fourcc_code(fc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                got = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
                aw, ah = frame.shape[1], frame.shape[0]
                key = (got, aw, ah)
                modes.setdefault(key, CameraMode(fc, got, aw, ah, got in UNCOMPRESSED))
            finally:
                cap.release()
    return sorted(modes.values(), key=lambda m: (not m.uncompressed, -(m.width * m.height)))


def choose_mode(modes: Sequence[CameraMode]) -> Optional[CameraMode]:
    """Prioriza formato sem compressão e, dentro dele, a maior resolução."""
    return modes[0] if modes else None


def capture_frames(
    index: int,
    count: int,
    out_dir: str,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fourcc: Optional[str] = None,
    backend: Optional[int] = None,
    warmup: int = 30,
    interval_s: float = 0.5,
    prefix: str = "frame",
) -> dict:
    """Captura ``count`` frames, salva PNG (sem perdas) e grava ``capture_log.json``.

    Frames de aquecimento são descartados para estabilizar exposição/balanço de branco.
    Retorna o dicionário do log.
    """
    backend = default_backend() if backend is None else backend
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        raise RuntimeError(f"não foi possível abrir a webcam {index}")
    try:
        if fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, _fourcc_code(fourcc))
        if width and height:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(warmup):
            cap.read()
        files: List[str] = []
        shape = None
        while len(files) < count:
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("falha ao ler frame da webcam")
            if shape is None:
                shape = frame.shape
            name = f"{prefix}_{len(files):04d}.png"
            if not cv2.imwrite(os.path.join(out_dir, name), frame, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise RuntimeError(f"falha ao gravar {name}")
            files.append(name)
            logger.info("capturado %s (%d/%d)", name, len(files), count)
            time.sleep(interval_s)
        log = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "device_index": index,
            "backend": cap.getBackendName(),
            "requested": {"width": width, "height": height, "fourcc": fourcc},
            "negotiated_fourcc": _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
            "frame_width": int(shape[1]), "frame_height": int(shape[0]),
            "frame_dtype": "uint8 BGR (convertido pelo driver/OpenCV)",
            "camera_properties": {k: cap.get(p) for k, p in PROPS.items()},
            "warmup_frames": warmup,
            "n_images": len(files),
            "files": files,
            "note": "PNG não é RAW: o processamento interno da câmera/driver ocorre antes do OpenCV.",
        }
    finally:
        cap.release()
    with open(os.path.join(out_dir, "capture_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=2)
    return log
