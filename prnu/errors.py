"""Exceções do pacote. Mensagens são seguras para exibição ao cliente."""


class PrnuError(Exception):
    """Erro base."""


class UnsupportedFormatError(PrnuError):
    """Arquivo não é PNG nem JPEG reais."""


class ImageReadError(PrnuError):
    """Arquivo corrompido ou não decodificável."""


class FingerprintError(PrnuError):
    """Problema ao construir, salvar ou carregar um fingerprint."""


class AlignmentError(PrnuError):
    """Não foi possível obter sobreposição espacial suficiente."""
