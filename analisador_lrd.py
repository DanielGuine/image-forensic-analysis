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
#   1. Recebe imagens de calibração contendo o chessboard.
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

# Dimensão interna do tabuleiro: número de CANTOS internos (colunas x linhas),
# que é (quadrados - 1) em cada direção. Um tabuleiro 10x7 quadrados => 9x6 cantos.
CHESSBOARD_COLS = 9
CHESSBOARD_ROWS = 6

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


def _detectar_cantos(gray: np.ndarray):
    """
    Procura os cantos internos do chessboard em uma imagem em escala de cinza.
    Devolve (sucesso, cantos_refinados) — cantos em precisão sub-pixel.
    """
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ok, corners = cv2.findChessboardCorners(
        gray, (CHESSBOARD_COLS, CHESSBOARD_ROWS), flags
    )
    if not ok:
        return False, None

    # Refinamento sub-pixel para estimativas de distorção mais estáveis.
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, corners


def _pontos_objeto() -> np.ndarray:
    """
    Coordenadas 3D dos cantos do tabuleiro em um plano (z=0), em unidades de
    "quadrado". A escala é irrelevante para a distorção (adimensional).
    """
    objp = np.zeros((CHESSBOARD_COLS * CHESSBOARD_ROWS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:CHESSBOARD_COLS, 0:CHESSBOARD_ROWS].T.reshape(-1, 2)
    return objp


def extrair_parametros_opticos(image_paths: list[str]) -> dict:
    """
    Executa a calibração geométrica sobre um conjunto de imagens do chessboard
    e devolve os parâmetros ópticos estimados.

    Retorna um dicionário com:
      - 'dist'      : coeficientes de distorção [k1, k2, p1, p2, k3]
      - 'fx', 'fy'  : distâncias focais (pixels)
      - 'erro'      : erro de reprojeção médio (pixels)
      - 'n_imagens' : nº de imagens em que o chessboard foi detectado
      - 'resolucao' : (largura, altura) usada na calibração
    """
    if not image_paths:
        raise ValueError("Nenhuma imagem de calibração foi fornecida.")

    objp = _pontos_objeto()
    obj_points = []  # pontos 3D no mundo
    img_points = []  # pontos 2D detectados
    tamanho = None   # (w, h)

    for path in image_paths:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Não foi possível abrir a imagem: {path}")

        if tamanho is None:
            tamanho = (img.shape[1], img.shape[0])
        elif (img.shape[1], img.shape[0]) != tamanho:
            # A calibração exige resolução constante; a geometria depende disso.
            raise ValueError(
                f"Dimensões incompatíveis em '{os.path.basename(path)}' "
                f"({(img.shape[1], img.shape[0])} vs {tamanho}). "
                "Todas as imagens devem ter a mesma resolução."
            )

        ok, corners = _detectar_cantos(img)
        if ok:
            obj_points.append(objp)
            img_points.append(corners)

    if len(img_points) < 3:
        # Calibração confiável exige múltiplas vistas do padrão.
        raise ValueError(
            f"Chessboard {CHESSBOARD_COLS}x{CHESSBOARD_ROWS} detectado em apenas "
            f"{len(img_points)} imagem(ns); são necessárias ao menos 3."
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
    Compara os parâmetros ópticos de imagens de teste (mesmo padrão chessboard)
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
        # Sem chessboard detectável o bastante: não dá para decidir.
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
# Exemplo de Execução (lê imagens de pastas locais)
# ==========================================================
if __name__ == "__main__":
    pasta_calibracao = "fotos_lrd_calib"
    pasta_testes = "fotos_lrd_teste"

    try:
        for pasta in (pasta_calibracao, pasta_testes):
            if not os.path.exists(pasta):
                os.makedirs(pasta)
                print(f"[!] Pasta '{pasta}/' criada. Adicione as imagens do chessboard nela.")

        calibration_files = sorted(
            os.path.join(pasta_calibracao, f)
            for f in os.listdir(pasta_calibracao)
            if f.lower().endswith(EXTENSOES_VALIDAS)
        )
        test_files = sorted(
            os.path.join(pasta_testes, f)
            for f in os.listdir(pasta_testes)
            if f.lower().endswith(EXTENSOES_VALIDAS)
        )

        if not calibration_files:
            print(f"[!] Nenhuma imagem de calibração em '{pasta_calibracao}/'.")
            raise SystemExit()
        if not test_files:
            print(f"[!] Nenhuma imagem de teste em '{pasta_testes}/'.")
            raise SystemExit()

        print(f"[+] Calibrando a lente com {len(calibration_files)} imagens...")
        fingerprint = build_lens_fingerprint(calibration_files)
        salvar_fingerprint(fingerprint)
        print(
            f"    Erro de reprojeção da calibração: {fingerprint['erro_calibracao']:.4f} px | "
            f"fingerprint salvo em fingerprint_lrd.npz"
        )

        print(f"\n[+] Comparando {len(test_files)} imagem(ns) de teste (Limiar: {THRESHOLD_PADRAO}):")
        print("-" * 80)
        resultado = calculate_lrd_distance(test_files, fingerprint)
        if resultado["score"] is not None:
            print(f"    Score (distância normalizada): {resultado['score']:.4f}")
            print(f"    Erro de reprojeção do teste:   {resultado['erro']:.4f} px")
        print(f"    VEREDITO: {resultado['veredito']}")
        if resultado["detalhe"]:
            print(f"    Detalhe:  {resultado['detalhe']}")
        print("-" * 80)

    except Exception as e:
        print(f"Erro na execução: {e}")
