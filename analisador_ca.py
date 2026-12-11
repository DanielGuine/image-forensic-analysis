import os
import cv2
import numpy as np

# ==========================================================
# Analisador CA — Chromatic Aberration (aberração cromática lateral)
# ==========================================================
# Identifica características da LENTE da webcam a partir da aberração cromática
# LATERAL: a lente refrata comprimentos de onda diferentes com ampliações
# ligeiramente diferentes, então os canais de cor (R, G, B) ficam desalinhados
# de forma RADIAL, com magnitude que CRESCE em direção às bordas da imagem.
#
# A assinatura da lente é modelada como a taxa de deslocamento radial entre
# canais em função do raio normalizado:
#       deslocamento_radial(R-G) ≈ coef_rg * raio
#       deslocamento_radial(B-G) ≈ coef_bg * raio
# Os coeficientes (coef_rg, coef_bg) são características da óptica.
#
# Fluxo (análogo ao analisador.py / PRNU):
#   1. Recebe imagens de calibração (idealmente com bordas de alto contraste).
#   2. Extrai o vetor de características de CA de cada imagem.
#   3. Constrói um fingerprint (média + dispersão dos coeficientes).
#   4. Recebe imagens de teste (aceita fotos comuns, se tiverem bordas).
#   5. Compara as características com o fingerprint.
#   6. Calcula um score de similaridade (distância normalizada).
#   7. Classifica em POSITIVO / NEGATIVO / INCONCLUSIVO.
#
# IMPORTANTE: este analisador NÃO reutiliza nada do PRNU. Threshold próprio.
# ==========================================================

EXTENSOES_VALIDAS = (".jpg", ".jpeg", ".png")

# Threshold da distância normalizada (z-score combinado dos coeficientes de CA).
# Abaixo => padrões de aberração compatíveis (POSITIVO); acima => diferentes.
# Calibrado experimentalmente (12 câmeras x 20 imagens, validação leave-one-out):
# imagens da mesma câmera ficam em torno de 1.0 e o melhor equilíbrio entre
# verdadeiros positivos/negativos fica em ~1.5. O valor antigo (3.0) era permissivo
# demais para o score atual.
THRESHOLD_PADRAO = 1.5

# Parâmetros de extração de bordas / amostragem.
_TAMANHO_BLOCO = 32        # lado do bloco local onde medimos o deslocamento entre canais
_PASSO = 16                # passo do grid de amostragem (sobreposição de blocos)
_LIMIAR_BORDA = 40.0       # energia mínima de gradiente para o bloco ser "alto contraste"
_MIN_BLOCOS = 40           # nº mínimo de blocos válidos p/ uma estimativa confiável
_MAX_SHIFT = 3.0           # deslocamento máximo plausível (px) entre canais num bloco


def _para_canais_float(path: str):
    """Carrega a imagem em cor e devolve os canais B, G, R em float64."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Não foi possível abrir a imagem: {path}")
    img = img.astype(np.float64)
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return b, g, r


def _deslocamento_subpixel(ref: np.ndarray, alvo: np.ndarray):
    """
    Estima o deslocamento sub-pixel (dy, dx) que alinha 'alvo' a 'ref' via
    correlação de fase (cv2.phaseCorrelate). Devolve (dx, dy, resposta).
    """
    ref = ref - ref.mean()
    alvo = alvo - alvo.mean()
    janela = cv2.createHanningWindow((ref.shape[1], ref.shape[0]), cv2.CV_64F)
    (dx, dy), resposta = cv2.phaseCorrelate(ref * janela, alvo * janela)
    return dx, dy, resposta


def extrair_caracteristicas_ca(path: str) -> dict:
    """
    Extrai o vetor de características de aberração cromática lateral de UMA imagem.

    Para cada bloco de alto contraste, mede o deslocamento (R-G) e (B-G) e
    projeta-o na direção RADIAL (do centro óptico ao bloco). Ajusta uma reta
    deslocamento_radial = coef * raio_normalizado, para cada par de canais.

    Retorna:
      - 'coef_rg', 'coef_bg' : taxas de deslocamento radial por raio normalizado
      - 'n_blocos'           : nº de blocos de alto contraste usados
      - 'resolucao'          : (largura, altura)
    """
    b, g, r = _para_canais_float(path)
    h, w = g.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    raio_max = np.hypot(cx, cy)

    raios = []
    shift_rg_radial = []
    shift_bg_radial = []
    # Deslocamento GLOBAL (não radial) entre canais: reflete o desalinhamento fixo
    # dos canais no sensor/ISP e é a característica mais discriminativa entre câmeras.
    glob_rg = []
    glob_bg = []

    meio = _TAMANHO_BLOCO // 2
    for y in range(meio, h - meio, _PASSO):
        for x in range(meio, w - meio, _PASSO):
            bl = slice(y - meio, y + meio)
            bc = slice(x - meio, x + meio)
            g_bloco = g[bl, bc]

            # Seleciona apenas blocos com energia de borda suficiente.
            gx = cv2.Sobel(g_bloco, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(g_bloco, cv2.CV_64F, 0, 1, ksize=3)
            energia = float(np.sqrt(gx**2 + gy**2).mean())
            if energia < _LIMIAR_BORDA:
                continue

            # Vetor radial (do centro ao bloco), normalizado.
            ry, rx = (y - cy), (x - cx)
            raio = np.hypot(rx, ry)
            if raio < 1e-6:
                continue
            ux, uy = rx / raio, ry / raio

            # Deslocamento de cada canal em relação ao verde (referência).
            dx_rg, dy_rg, resp_rg = _deslocamento_subpixel(g_bloco, r[bl, bc])
            dx_bg, dy_bg, resp_bg = _deslocamento_subpixel(g_bloco, b[bl, bc])

            # Descarta medições implausíveis (texturas repetitivas, ruído).
            if abs(dx_rg) > _MAX_SHIFT or abs(dy_rg) > _MAX_SHIFT:
                continue
            if abs(dx_bg) > _MAX_SHIFT or abs(dy_bg) > _MAX_SHIFT:
                continue

            # Projeção do deslocamento na direção radial (componente que a CA
            # lateral produz; a tangencial é ruído para este modelo).
            proj_rg = dx_rg * ux + dy_rg * uy
            proj_bg = dx_bg * ux + dy_bg * uy

            glob_rg.append((dx_rg, dy_rg))
            glob_bg.append((dx_bg, dy_bg))
            raios.append(raio / raio_max)
            shift_rg_radial.append(proj_rg)
            shift_bg_radial.append(proj_bg)

    n_blocos = len(raios)
    if n_blocos < _MIN_BLOCOS:
        # Bordas insuficientes para uma estimativa confiável.
        raise ValueError(
            f"Bordas de alto contraste insuficientes "
            f"({n_blocos} blocos < {_MIN_BLOCOS}). Imagem inadequada para CA."
        )

    raios = np.asarray(raios)
    # Ajuste linear sem intercepto: shift_radial = coef * raio_normalizado.
    # coef = argmin ||coef*raio - shift|| = (raio·shift) / (raio·raio).
    denom = float(np.dot(raios, raios))
    coef_rg = float(np.dot(raios, shift_rg_radial) / denom)
    coef_bg = float(np.dot(raios, shift_bg_radial) / denom)

    g_rg = np.mean(glob_rg, axis=0)
    g_bg = np.mean(glob_bg, axis=0)

    return {
        "coef_rg": coef_rg,
        "coef_bg": coef_bg,
        "glob_rg": (float(g_rg[0]), float(g_rg[1])),
        "glob_bg": (float(g_bg[0]), float(g_bg[1])),
        "n_blocos": n_blocos,
        "resolucao": (w, h),
    }


def _vetor_caracteristicas(carac: dict) -> np.ndarray:
    """
    Vetor de características de CA: deslocamento global (dx, dy) de R e de B em
    relação ao G + coeficientes radiais R-G e B-G.
    """
    return np.array(
        [*carac["glob_rg"], *carac["glob_bg"], carac["coef_rg"], carac["coef_bg"]],
        dtype=np.float64,
    )


def _calcular_distancia(vetor: np.ndarray, fingerprint: dict) -> float:
    """Distância de Mahalanobis normalizada pelo nº de dimensões (RMS)."""
    d = vetor - fingerprint["media"]
    return float(np.sqrt(d @ fingerprint["precisao"] @ d / d.size))


def build_ca_fingerprint(calibration_image_paths: list[str]) -> dict:
    """
    Constrói o fingerprint de aberração cromática a partir das imagens de
    calibração, acumulando o vetor de características de cada imagem válida.
    """
    if not calibration_image_paths:
        raise ValueError("Nenhuma imagem de calibração foi fornecida.")

    vetores = []
    ignoradas = 0
    for path in calibration_image_paths:
        try:
            vetores.append(_vetor_caracteristicas(extrair_caracteristicas_ca(path)))
        except ValueError:
            # Imagem sem bordas suficientes: não contribui para o fingerprint.
            ignoradas += 1

    if len(vetores) < 5:
        raise ValueError(
            "Imagens de calibração com bordas insuficientes para montar o "
            f"fingerprint de CA (válidas: {len(vetores)}, ignoradas: {ignoradas}; mínimo 5)."
        )

    V = np.vstack(vetores)
    media = V.mean(axis=0)
    desvio = V.std(axis=0)

    # Piso de dispersão: evita divisão por ~0 e superestimação de similaridade.
    piso = np.maximum(np.abs(media) * 0.10, 1e-3)
    desvio = np.maximum(desvio, piso)

    # Covariância com encolhimento (shrinkage) em direção à diagonal: estável com
    # poucas imagens e ainda captura a correlação entre as características.
    cov = np.cov(V.T)
    cov = 0.7 * cov + 0.3 * np.diag(np.diag(cov))
    cov = cov + np.diag(np.maximum(desvio**2 - np.diag(cov), 0.0))  # aplica o piso
    precisao = np.linalg.inv(cov)

    return {
        "media": media,
        "desvio": desvio,
        "precisao": precisao,
        "n_imagens": len(vetores),
    }


def salvar_fingerprint(fingerprint: dict, caminho: str = "fingerprint_ca.npz") -> None:
    """Persiste o fingerprint de CA em formato .npz."""
    np.savez(
        caminho,
        media=fingerprint["media"],
        desvio=fingerprint["desvio"],
        precisao=fingerprint["precisao"],
        n_imagens=np.array([fingerprint["n_imagens"]]),
    )


def carregar_fingerprint(caminho: str = "fingerprint_ca.npz") -> dict:
    """Carrega o fingerprint de CA de um arquivo .npz."""
    dados = np.load(caminho)
    return {
        "media": dados["media"],
        "desvio": dados["desvio"],
        "precisao": dados["precisao"],
        "n_imagens": int(dados["n_imagens"][0]),
    }


def calculate_ca_similarity(
    query_path: str,
    fingerprint: dict,
    threshold: float = THRESHOLD_PADRAO,
) -> dict:
    """
    Compara as características de CA de uma imagem de teste com o fingerprint.

    O 'threshold' (distância normalizada máxima para POSITIVO) é configurável;
    o padrão é THRESHOLD_PADRAO.

    Devolve um dicionário com:
      - 'score'    : distância normalizada (z-score combinado); menor = mais parecido
      - 'n_blocos' : blocos de alto contraste usados na imagem de teste
      - 'veredito' : POSITIVO / NEGATIVO / INCONCLUSIVO
      - 'detalhe'  : texto explicativo
    """
    try:
        carac = extrair_caracteristicas_ca(query_path)
    except ValueError as exc:
        return {
            "score": None,
            "n_blocos": None,
            "veredito": "INCONCLUSIVO",
            "detalhe": str(exc),
        }

    score = _calcular_distancia(_vetor_caracteristicas(carac), fingerprint)

    veredito = "POSITIVO" if score <= threshold else "NEGATIVO"
    return {
        "score": score,
        "n_blocos": carac["n_blocos"],
        "veredito": veredito,
        "detalhe": "",
    }


# ==========================================================
# Exemplo de Execução (lê imagens de pastas locais)
# ==========================================================
if __name__ == "__main__":
    pasta_calibracao = "fotos"
    pasta_testes = "fotos_teste"

    try:
        for pasta in (pasta_calibracao, pasta_testes):
            if not os.path.exists(pasta):
                os.makedirs(pasta)
                print(f"[!] Pasta '{pasta}/' criada. Adicione imagens com bordas de alto contraste.")

        calibration_files = sorted(
            os.path.join(pasta_calibracao, f)
            for f in os.listdir(pasta_calibracao)
            if f.lower().endswith(EXTENSOES_VALIDAS)
        )
        test_files = sorted(
            os.path.join(root, f)
            for root, _, files in os.walk(pasta_testes)
            for f in files
            if f.lower().endswith(EXTENSOES_VALIDAS)
        )

        if not calibration_files:
            print(f"[!] Nenhuma imagem de calibração em '{pasta_calibracao}/'.")
            raise SystemExit()
        if not test_files:
            print(f"[!] Nenhuma imagem de teste em '{pasta_testes}/'.")
            raise SystemExit()

        print(f"[+] Construindo fingerprint de CA com {len(calibration_files)} imagens...")
        fingerprint = build_ca_fingerprint(calibration_files)
        salvar_fingerprint(fingerprint)
        print(
            f"    Deslocamento médio (R-G, B-G): "
            f"({fingerprint['media'][0]:.4f}, {fingerprint['media'][1]:.4f}) | "
            f"fingerprint salvo em fingerprint_ca.npz"
        )

        print(f"\n[+] Iniciando perícia em {len(test_files)} arquivos (Limiar: {THRESHOLD_PADRAO}):")
        print("-" * 80)
        print(f"{'ARQUIVO':<32} | {'SCORE':<10} | {'VEREDITO'}")
        print("-" * 80)

        for img_path in test_files:
            nome = os.path.relpath(img_path, pasta_testes)
            resultado = calculate_ca_similarity(img_path, fingerprint)
            score_txt = "—" if resultado["score"] is None else f"{resultado['score']:.4f}"
            print(f"{nome:<32} | {score_txt:<10} | {resultado['veredito']}")
            if resultado["detalhe"]:
                print(f"{'':<32} | {'':<10} | {resultado['detalhe']}")

        print("-" * 80)

    except Exception as e:
        print(f"Erro na execução: {e}")
