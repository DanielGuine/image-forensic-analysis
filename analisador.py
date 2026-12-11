import glob
import os
import cv2
import numpy as np
from scipy.signal import wiener

# ==========================================================
# Parâmetros padrão do algoritmo (reutilizados pela aplicação web)
# ==========================================================
EXTENSOES_VALIDAS = (".jpg", ".jpeg", ".png")
THRESHOLD_PADRAO = 0.004


def suppress_jpeg_artifacts(residual: np.ndarray) -> np.ndarray:
    """
    Remove a média de cada linha e de cada coluna para eliminar padrões periódicos
    (como os artefatos de bloco 8x8 do JPEG e ruído de leitura em linha do sensor CMOS).
    """
    res_zero_row = residual - np.mean(residual, axis=1, keepdims=True)
    res_zero_col = res_zero_row - np.mean(res_zero_row, axis=0, keepdims=True)
    return res_zero_col


def extract_noise_residual(image_path: str) -> np.ndarray:
    """
    Carrega a imagem JPEG em escala de cinza, extrai o resíduo de ruído W = I - F(I)
    via filtro adaptativo de Wiener e aplica a supressão de artefatos JPEG.
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Não foi possível abrir a imagem: {image_path}")

    img_float = img.astype(np.float64)

    # Aplica filtro de Wiener (janela 3x3) para estimar a cena sem ruído
    denoised = wiener(img_float, mysize=(3, 3))

    # Proteção contra NaN: em JPEGs muito comprimidos, blocos 3x3 totalmente uniformes
    # possuem variância zero, gerando divisão por zero no filtro de Wiener
    denoised = np.where(np.isnan(denoised), img_float, denoised)

    # Resíduo de ruído: imagem original menos a imagem filtrada
    residual = img_float - denoised

    # Remove componentes lineares e padrões periódicos da grade 8x8 do JPEG
    residual = suppress_jpeg_artifacts(residual)
    return residual


def build_camera_fingerprint(calibration_image_paths: list[str]) -> np.ndarray:
    """
    Acumula os resíduos de ruído de múltiplas imagens JPEG do mesmo sensor
    para sintetizar a assinatura PRNU (K).
    """
    if not calibration_image_paths:
        raise ValueError("Nenhuma imagem de calibração foi fornecida.")

    residuals = []
    first_shape = None

    for path in calibration_image_paths:
        res = extract_noise_residual(path)
        if first_shape is None:
            first_shape = res.shape
        elif res.shape != first_shape:
            raise ValueError(
                f"Dimensões incompatíveis em '{path}' ({res.shape} vs {first_shape}). "
                "Todas as fotos devem estar na resolução nativa do sensor."
            )
        residuals.append(res)

    # Média aritmética dos resíduos para anular ruídos aleatórios e resquícios de cena
    fingerprint = np.mean(residuals, axis=0)

    # Segunda passagem de normalização linha/coluna para limpar qualquer viés residual
    fingerprint = suppress_jpeg_artifacts(fingerprint)
    return fingerprint


def center_crop(matrix: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """
    Recorta o centro da matriz para (target_h, target_w) sem interpolar pixels,
    preservando o alinhamento físico 1:1 do sensor.
    """
    h, w = matrix.shape
    start_y = (h - target_h) // 2
    start_x = (w - target_w) // 2
    return matrix[start_y : start_y + target_h, start_x : start_x + target_w]


def calculate_prnu_correlation(query_path: str, fingerprint: np.ndarray) -> float:
    """
    Calcula o Coeficiente de Correlação de Pearson entre o resíduo da imagem
    investigada e o padrão PRNU, ajustando via recorte central caso difiram em resolução.
    """
    query_residual = extract_noise_residual(query_path)

    if query_residual.shape != fingerprint.shape:
        print(
            f"[!] Aviso: Resolução divergente em '{os.path.basename(query_path)}' "
            f"({query_residual.shape} vs {fingerprint.shape}). Aplicando center crop."
        )
        min_h = min(query_residual.shape[0], fingerprint.shape[0])
        min_w = min(query_residual.shape[1], fingerprint.shape[1])

        query_residual = center_crop(query_residual, min_h, min_w)
        fingerprint = center_crop(fingerprint, min_h, min_w)

    # Garante média zero exata após eventual recorte
    q_centered = query_residual - np.mean(query_residual)
    f_centered = fingerprint - np.mean(fingerprint)

    numerator = np.sum(q_centered * f_centered)
    denominator = np.sqrt(np.sum(q_centered**2) * np.sum(f_centered**2))

    if denominator == 0:
        return 0.0

    correlation = numerator / denominator
    return float(correlation)


# ==========================================================
# Exemplo de Execução com Imagens JPEG
# ==========================================================
if __name__ == "__main__":
    pasta_calibracao = "fotos"
    pasta_testes = "fotos_teste"
    extensoes_validas = EXTENSOES_VALIDAS
    threshold = THRESHOLD_PADRAO

    try:
        # 1. Carrega todas as imagens de calibração da câmera alvo
        calibration_files = sorted([
            os.path.join(pasta_calibracao, f)
            for f in os.listdir(pasta_calibracao)
            if f.lower().endswith(extensoes_validas)
        ])

        # 2. Carrega todas as imagens da pasta de testes (incluindo subpastas)
        if not os.path.exists(pasta_testes):
            os.makedirs(pasta_testes)
            print(f"[!] Pasta '{pasta_testes}/' criada. Adicione as imagens de teste nela e rode novamente.")
            exit()

        test_files = sorted([
            os.path.join(root, f)
            for root, _, files in os.walk(pasta_testes)
            for f in files
            if f.lower().endswith(extensoes_validas)
        ])

        if not test_files:
            print(f"[!] Nenhuma imagem encontrada na pasta '{pasta_testes}/'.")
            exit()

        # Gera a assinatura do sensor uma única vez antes do loop
        print(f"[+] Processando {len(calibration_files)} imagens de calibração...")
        fingerprint = build_camera_fingerprint(calibration_files)

        positivos = 0
        negativos = 0

        print(f"\n[+] Iniciando perícia em {len(test_files)} arquivos (Limiar: {threshold}):")
        print("-" * 80)
        print(f"{'ARQUIVO':<32} | {'CORRELAÇÃO':<12} | {'VEREDITO FORENSE'}")
        print("-" * 80)

        # 3. Itera sobre todas as imagens da pasta de testes
        for img_path in test_files:
            nome_arquivo = os.path.relpath(img_path, pasta_testes)
            try:
                corr = calculate_prnu_correlation(img_path, fingerprint)

                if corr > threshold:
                    veredito = "POSITIVO (Mesma câmera)"
                    positivos += 1
                else:
                    veredito = "NEGATIVO (Outra câmera)"
                    negativos += 1

                print(f"{nome_arquivo:<32} | {corr:>12.6f} | {veredito}")

            except Exception as err_img:
                print(f"{nome_arquivo:<32} | {'ERRO':>12} | Falha: {err_img}")

        print("-" * 80)
        print(f"[Resumo da Análise] Total: {len(test_files)} | Positivos: {positivos} | Negativos: {negativos}")

    except Exception as e:
        print(f"Erro na execução: {e}")