"""Identificação individual de webcam por PRNU (Photo Response Non-Uniformity).

Pacote independente do Flask. Módulos:

- ``capture``     : aquisição direta via OpenCV (opcional, requer ``opencv-python``).
- ``imageio``     : detecção do formato real, leitura sem recompressão e controle de qualidade.
- ``extraction``  : resíduo de ruído W = I - F(I).
- ``fingerprint`` : estimador MLE, armazenamento NPZ.
- ``alignment``   : alinhamento espacial (deslocamento/recorte).
- ``metrics``     : NCC e PCE.
- ``compare``     : seleção do fingerprint, comparação e classificação.
- ``evaluation``  : métricas de desempenho e calibração de limiares.
"""

from .config import ALGORITHM_VERSION

__all__ = ["ALGORITHM_VERSION"]
