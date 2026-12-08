"""Parâmetros do algoritmo PRNU e heurísticas de controle de qualidade."""

from __future__ import annotations

from dataclasses import asdict, dataclass

ALGORITHM_VERSION = "1.0.0"

KIND_DIRECT = "direct"
KIND_JPEG = "jpeg"
KINDS = (KIND_DIRECT, KIND_JPEG)

FORMAT_PNG = "png"
FORMAT_JPEG = "jpeg"

# Convenção de aquisição: formato real do arquivo -> fingerprint.
FORMAT_TO_KIND = {FORMAT_PNG: KIND_DIRECT, FORMAT_JPEG: KIND_JPEG}


@dataclass(frozen=True)
class ExtractionParams:
    """Parâmetros da extração do resíduo (escala de intensidade 0-255)."""

    wavelet: str = "db8"
    levels: int = 4
    sigma0: float = 5.0  # desvio-padrão do ruído assumido no denoiser (Lukáš et al.)
    window_sizes: tuple = (3, 5, 7, 9)
    saturation_high: float = 250.0  # pixels >= são excluídos
    saturation_low: float = 5.0  # pixels <= são excluídos

    def to_dict(self) -> dict:
        d = asdict(self)
        d["window_sizes"] = list(self.window_sizes)
        return d


@dataclass(frozen=True)
class QualityParams:
    """Heurísticas de QC. NÃO são calibradas experimentalmente: ajuste-as aos seus dados."""

    min_side_px: int = 128
    min_laplacian_var: float = 5.0
    min_jpeg_quality: float = 50.0  # estimativa aproximada via tabela de quantização
    max_saturated_fraction: float = 0.5
    min_overlap_fraction: float = 0.25  # sobreposição mínima com o fingerprint


# Região excluída em torno do pico no cálculo do PCE (Goljan/Fridrich: 11x11).
PCE_EXCLUDE = 11

EXTRACTION = ExtractionParams()
QUALITY = QualityParams()
