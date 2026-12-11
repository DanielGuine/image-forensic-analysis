import os
import cv2
import numpy as np

# ==========================================================
# Analisador LRD — Lens Radial Distortion
# ==========================================================
# Identifica características da LENTE da webcam a partir da distorção geométrica
# (radial k1,k2,k3 e tangencial p1,p2) estimada por calibração com um tabuleiro
# de xadrez (chessboard) de dimensões conhecidas.
#
# Fluxo (análogo ao analisador.py / PRNU):
#   1. Recebe imagens de calibração contendo o(s) tabuleiro(s) ChArUco.
#   2. Extrai os parâmetros ópticos de cada imagem (cv2.calibrateCamera).
#   3. Constrói um fingerprint (parâmetros médios + dispersão + erro de reprojeção).
#   4. Recebe imagens de teste (mesmo padrão de calibração).
#   5. Compara os parâmetros ópticos do teste com o fingerprint.
#   6. Calcula um score (distância normalizada pela dispersão da calibração).
#   7. Classifica em POSITIVO / NEGATIVO / INCONCLUSIVO.
#
# IMPORTANTE: este analisador NÃO reutiliza nada do PRNU. Threshold próprio.
# ==========================================================

EXTENSOES_VALIDAS = (".jpg", ".jpeg", ".png")

# Parâmetros do padrão ChArUco (dataset net-2-base, network_specification_file.yaml):
#   type: charuco | squaresX: 13 | squaresY: 28 | squareLength: 300 | markerLength: 150
#   numberBoards: 3 | arcCode: 11 (=> cv2.aruco.DICT_6X6_1000)
# Os 3 tabuleiros usam IDs de marcadores sequenciais (board k => ids k*N .. (k+1)*N-1,
# com N = squaresX*squaresY/2 marcadores por tabuleiro).
CHARUCO_SQUARES_X = 13
CHARUCO_SQUARES_Y = 28
CHARUCO_SQUARE_LENGTH = 1.0   # unidade = "quadrado" (a escala não afeta a distorção)
CHARUCO_MARKER_LENGTH = 150 / 300  # razão marcador/quadrado do YAML
CHARUCO_NUM_BOARDS = 3
CHARUCO_DICIONARIO = cv2.aruco.DICT_6X6_1000

# Mínimo de cantos ChArUco por vista para ela ser usada na calibração.
MIN_CANTOS_POR_VISTA = 12

# Threshold da distância normalizada (z-score combinado dos parâmetros de lente).
# Abaixo => parâmetros compatíveis (POSITIVO); acima => diferentes (NEGATIVO).
# Valor calibrável experimentalmente; o padrão é um ponto de partida conservador.
THRESHOLD_PADRAO = 3.0

# Erro de reprojeção (em pixels) acima do qual a calibração é considerada
# pouco confiável -> resultado INCONCLUSIVO em vez de uma decisão forçada.
MAX_ERRO_REPROJECAO = 1.5

# Vetor de parâmetros de lente usado na comparação: distorção (k1,k2,p1,p2,k3)
# mais a distância focal normalizada (fx, fy). Centros ópticos (cx, cy) são
# excluídos por serem dominados pela resolução/recorte, não pela lente física.
_N_DISTORCAO = 5


def _criar_detectores() -> list:
    """Cria um CharucoDetector por tabuleiro (cada um com sua faixa de IDs)."""
    dicionario = cv2.aruco.getPredefinedDictionary(CHARUCO_DICIONARIO)
    n_marcadores = (CHARUCO_SQUARES_X * CHARUCO_SQUARES_Y) // 2
    detectores = []
    for k in range(CHARUCO_NUM_BOARDS):
        ids = np.arange(k * n_marcadores, (k + 1) * n_marcadores, dtype=np.int32)
        board = cv2.aruco.CharucoBoard(
            (CHARUCO_SQUARES_X, CHARUCO_SQUARES_Y),
            CHARUCO_SQUARE_LENGTH,
            CHARUCO_MARKER_LENGTH,
            dicionario,
            ids,
        )
        detectores.append((board, cv2.aruco.CharucoDetector(board)))
    return detectores


def _detectar_vistas(gray: np.ndarray, detectores: list) -> list:
    """
    Detecta os cantos ChArUco em uma imagem em escala de cinza.
    Devolve uma lista de (pontos_objeto Nx3, pontos_imagem Nx1x2), uma por
    tabuleiro detectado com cantos suficientes. Os cantos ChArUco já saem
    refinados em sub-pixel; ao contrário do chessboard, o padrão pode estar
    apenas parcialmente visível.
    """
    vistas = []
    for board, detector in detectores:
        corners, ids, _mc, _mi = detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < MIN_CANTOS_POR_VISTA:
            continue
        obj_pts, img_pts = board.matchImagePoints(corners, ids)
        obj_pts = np.asarray(obj_pts, np.float32).reshape(-1, 3)
        img_pts = np.asarray(img_pts, np.float32).reshape(-1, 1, 2)
        if len(obj_pts) < MIN_CANTOS_POR_VISTA:
            continue
        vistas.append((obj_pts, img_pts))
    return vistas


_CACHE_DETECCAO = {}  # caminho -> (tamanho, vistas); evita redetectar a mesma imagem


def limpar_cache() -> None:
    """
    Esvazia o cache de detecção ChArUco.

    O cache acelera a calibração quando a mesma imagem é reprocessada em
    sub-lotes dentro de uma execução. Na aplicação web, cada requisição usa
    arquivos temporários com caminhos novos; chamar esta função ao fim de cada
    análise evita que o cache cresça indefinidamente (vazamento de memória) e
    descarta referências a arquivos já removidos.
    """
    _CACHE_DETECCAO.clear()


def extrair_parametros_opticos(image_paths: list[str]) -> dict:
    """
    Executa a calibração geométrica sobre um conjunto de imagens do chessboard
    e devolve os parâmetros ópticos estimados.

    Retorna um dicionário com:
      - 'dist'      : coeficientes de distorção [k1, k2, p1, p2, k3]
      - 'fx', 'fy'  : distâncias focais (pixels)
      - 'erro'      : erro de reprojeção médio (pixels)
      - 'n_imagens' : nº de vistas (imagem x tabuleiro) ChArUco detectadas
      - 'resolucao' : (largura, altura) usada na calibração
    """
    if not image_paths:
        raise ValueError("Nenhuma imagem de calibração foi fornecida.")

    detectores = _criar_detectores()
    obj_points = []  # pontos 3D no mundo
    img_points = []  # pontos 2D detectados
    tamanho = None   # (w, h)

    for path in image_paths:
        if path not in _CACHE_DETECCAO:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"Não foi possível abrir a imagem: {path}")
            _CACHE_DETECCAO[path] = (
                (img.shape[1], img.shape[0]),
                _detectar_vistas(img, detectores),
            )
        tam, vistas = _CACHE_DETECCAO[path]

        if tamanho is None:
            tamanho = tam
        elif tam != tamanho:
            # A calibração exige resolução constante; a geometria depende disso.
            raise ValueError(
                f"Dimensões incompatíveis em '{os.path.basename(path)}' "
                f"({tam} vs {tamanho}). "
                "Todas as imagens devem ter a mesma resolução."
            )

        for obj_pts, img_pts in vistas:
            obj_points.append(obj_pts)
            img_points.append(img_pts)

    if len(img_points) < 3:
        # Calibração confiável exige múltiplas vistas do padrão.
        raise ValueError(
            f"ChArUco {CHARUCO_SQUARES_X}x{CHARUCO_SQUARES_Y} detectado em apenas "
            f"{len(img_points)} vista(s); são necessárias ao menos 3."
        )

    erro, mtx, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points, img_points, tamanho, None, None
    )

    dist = np.asarray(dist, dtype=np.float64).ravel()[:_N_DISTORCAO]
    if dist.size < _N_DISTORCAO:
        dist = np.pad(dist, (0, _N_DISTORCAO - dist.size))

    return {
        "dist": dist,
        "fx": float(mtx[0, 0]),
        "fy": float(mtx[1, 1]),
        "erro": float(erro),
        "n_imagens": len(img_points),
        "resolucao": tamanho,
    }


def _vetor_caracteristicas(params: dict) -> np.ndarray:
    """
    Monta o vetor de características da lente a partir dos parâmetros ópticos.
    As focais são normalizadas pela largura da imagem para ficarem
    adimensionais e comparáveis entre resoluções equivalentes.
    """
    w = params["resolucao"][0]
    fx_n = params["fx"] / w
    fy_n = params["fy"] / w
    return np.concatenate([params["dist"], [fx_n, fy_n]])


def build_lens_fingerprint(calibration_image_paths: list[str]) -> dict:
    """
    Constrói o fingerprint da lente a partir das imagens de calibração.

    Para estimar a DISPERSÃO dos parâmetros (necessária para normalizar a
    comparação), a calibração é repetida em sub-lotes das imagens. Com poucos
    sub-lotes a dispersão é grosseira — isso é tratado com um piso mínimo.
    """
    params_global = extrair_parametros_opticos(calibration_image_paths)

    # Estima a variabilidade dos parâmetros reprocessando sub-lotes das imagens.
    vetores = [_vetor_caracteristicas(params_global)]
    n = len(calibration_image_paths)
    if n >= 6:
        metade = n // 2
        for lote in (calibration_image_paths[:metade], calibration_image_paths[metade:]):
            try:
                vetores.append(_vetor_caracteristicas(extrair_parametros_opticos(lote)))
            except ValueError:
                # Sub-lote sem detecções suficientes: ignora (usa o global).
                pass

    V = np.vstack(vetores)
    media = V.mean(axis=0)
    desvio = V.std(axis=0)

    # Piso de dispersão: evita divisão por ~0 em parâmetros muito estáveis e
    # impede que diferenças ínfimas inflem artificialmente a distância.
    piso = np.maximum(np.abs(media) * 0.05, 1e-4)
    desvio = np.maximum(desvio, piso)

    return {
        "media": media,
        "desvio": desvio,
        "erro_calibracao": params_global["erro"],
        "resolucao": params_global["resolucao"],
        "n_imagens": params_global["n_imagens"],
    }


def salvar_fingerprint(fingerprint: dict, caminho: str = "fingerprint_lrd.npz") -> None:
    """Persiste o fingerprint da lente em formato .npz."""
    np.savez(
        caminho,
        media=fingerprint["media"],
        desvio=fingerprint["desvio"],
        erro_calibracao=np.array([fingerprint["erro_calibracao"]]),
        resolucao=np.array(fingerprint["resolucao"]),
        n_imagens=np.array([fingerprint["n_imagens"]]),
    )


def carregar_fingerprint(caminho: str = "fingerprint_lrd.npz") -> dict:
    """Carrega o fingerprint da lente de um arquivo .npz."""
    dados = np.load(caminho)
    return {
        "media": dados["media"],
        "desvio": dados["desvio"],
        "erro_calibracao": float(dados["erro_calibracao"][0]),
        "resolucao": tuple(int(x) for x in dados["resolucao"]),
        "n_imagens": int(dados["n_imagens"][0]),
    }


def calculate_lrd_distance(
    test_image_paths: list[str],
    fingerprint: dict,
    threshold: float = THRESHOLD_PADRAO,
) -> dict:
    """
    Compara os parâmetros ópticos de imagens de teste (mesmo padrão ChArUco)
    com o fingerprint da lente.

    O 'threshold' (distância normalizada máxima para POSITIVO) é configurável;
    o padrão é THRESHOLD_PADRAO.

    Devolve um dicionário com:
      - 'score'     : distância normalizada (z-score combinado); menor = mais parecido
      - 'erro'      : erro de reprojeção da calibração de teste
      - 'veredito'  : POSITIVO / NEGATIVO / INCONCLUSIVO
      - 'detalhe'   : texto explicativo
    """
    try:
        params_teste = extrair_parametros_opticos(test_image_paths)
    except ValueError as exc:
        # Sem ChArUco detectável o bastante: não dá para decidir.
        return {
            "score": None,
            "erro": None,
            "veredito": "INCONCLUSIVO",
            "detalhe": str(exc),
        }

    if params_teste["erro"] > MAX_ERRO_REPROJECAO:
        return {
            "score": None,
            "erro": params_teste["erro"],
            "veredito": "INCONCLUSIVO",
            "detalhe": (
                f"Erro de reprojeção alto ({params_teste['erro']:.3f} px > "
                f"{MAX_ERRO_REPROJECAO} px): calibração de teste pouco confiável."
            ),
        }

    vetor_teste = _vetor_caracteristicas(params_teste)

    # Distância normalizada pela dispersão observada na calibração (z-score RMS).
    z = (vetor_teste - fingerprint["media"]) / fingerprint["desvio"]
    score = float(np.sqrt(np.mean(z**2)))

    veredito = "POSITIVO" if score <= threshold else "NEGATIVO"
    return {
        "score": score,
        "erro": params_teste["erro"],
        "veredito": veredito,
        "detalhe": "",
    }


# ==========================================================
# Exemplo de Execução — dataset net-2-base
# ==========================================================
# Estrutura: net-2-base/data/<ID_DISPOSITIVO>/external/image_XXXXX.png (20 por câmera).
# Para cada câmera: fingerprint com as 10 primeiras imagens; teste com as 10
# restantes dela (esperado POSITIVO) e contra as demais câmeras (esperado NEGATIVO).
if __name__ == "__main__":
    pasta_base = os.path.join("net-2-base", "data")

    try:
        if not os.path.isdir(pasta_base):
            print(f"[!] Pasta '{pasta_base}' não encontrada.")
            raise SystemExit()

        dispositivos = {}
        for disp in sorted(os.listdir(pasta_base)):
            arquivos = sorted(
                os.path.join(root, f)
                for root, _, files in os.walk(os.path.join(pasta_base, disp))
                for f in files
                if f.lower().endswith(EXTENSOES_VALIDAS)
            )
            if arquivos:
                dispositivos[disp] = arquivos

        fingerprints = {}
        for disp, arqs in dispositivos.items():
            metade = len(arqs) // 2
            try:
                fingerprints[disp] = build_lens_fingerprint(arqs[:metade])
                print(
                    f"[+] {disp}: {fingerprints[disp]['n_imagens']} vistas | "
                    f"erro calibração {fingerprints[disp]['erro_calibracao']:.4f} px"
                )
            except ValueError as exc:
                print(f"[!] {disp}: {exc}")

        print(f"\n[+] Comparações (Limiar: {THRESHOLD_PADRAO}):")
        print("-" * 80)
        for ref, fp in fingerprints.items():
            for disp, arqs in dispositivos.items():
                teste = arqs[len(arqs) // 2:]
                r = calculate_lrd_distance(teste, fp)
                esperado = "POSITIVO" if disp == ref else "NEGATIVO"
                score = f"{r['score']:.3f}" if r["score"] is not None else "  -  "
                print(
                    f"  fingerprint {ref} x teste {disp}: score={score} "
                    f"-> {r['veredito']} (esperado {esperado})"
                )
        print("-" * 80)

    except Exception as e:
        print(f"Erro na execução: {e}")
