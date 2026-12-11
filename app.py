"""
Aplicação web para a perícia forense de sensores (PRNU).

Este backend NÃO reimplementa o algoritmo: ele importa e reutiliza exatamente
as mesmas funções de `analisador.py`. Qualquer evolução no algoritmo da branch
master é refletida automaticamente aqui.

As imagens enviadas são gravadas apenas em arquivos temporários do sistema
operacional e apagadas ao final de cada requisição. Nada é persistido no
projeto nem versionado no repositório.

A aplicação é pensada para exposição pública: valida o conteúdo real das
imagens, limita recursos por requisição e aplica rate limiting por IP para
mitigar abuso e negação de serviço.
"""

import logging
import os
import tempfile

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.utils import secure_filename

# Reutiliza o algoritmo da branch master, sem duplicação.
from analisador import (
    EXTENSOES_VALIDAS,
    THRESHOLD_PADRAO,
    build_camera_fingerprint,
    calculate_prnu_correlation,
)

# Analisadores complementares, independentes do PRNU. Cada um tem seu próprio
# fingerprint, threshold e processo de comparação.
import analisador_lrd
import analisador_ca

logger = logging.getLogger("pericia_prnu")
logging.basicConfig(level=logging.INFO)

# ==========================================================
# Limites de segurança (ajustáveis por variável de ambiente)
# ==========================================================
# Tamanho máximo do corpo da requisição inteira.
MAX_CONTENT_LENGTH = int(os.environ.get("MAX_CONTENT_LENGTH_MB", "500")) * 1024 * 1024
# Quantidade máxima de arquivos por requisição, por categoria.
MAX_CALIBRACAO = int(os.environ.get("MAX_CALIBRACAO", "200"))
MAX_TESTE = int(os.environ.get("MAX_TESTE", "200"))
# Teto de resolução por imagem (megapixels). Barra imagens gigantes que
# estourariam a RAM do worker. 120 MP cobre qualquer webcam com folga larga.
MAX_MEGAPIXELS = float(os.environ.get("MAX_MEGAPIXELS", "120"))
# Rate limit por IP para o endpoint de análise.
RATE_LIMIT_ANALISE = os.environ.get("RATE_LIMIT_ANALISE", "10 per minute")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Rate limiting por IP.
#
# ATENÇÃO (importante para produção): o storage "memory://" é POR PROCESSO.
# Cada worker do gunicorn mantém seu próprio contador, então com N workers o
# limite efetivo fica multiplicado por N e deixa de ser confiável. O mesmo vale
# para múltiplas instâncias do Cloud Run.
#
# Para um rate limit confiável em produção pública, use um backend compartilhado
# definindo RATELIMIT_STORAGE_URI (ex.: "redis://HOST:6379"). Sem isso, rode com
# um único worker gunicorn (--workers 1) e escale via threads/instâncias.
_storage_uri = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    storage_uri=_storage_uri,
    default_limits=["120 per hour"],
)

if _storage_uri.startswith("memory://"):
    logger.warning(
        "Rate limiter usando storage em memória (por processo). Em produção com "
        "múltiplos workers/instâncias o limite NÃO é confiável — defina "
        "RATELIMIT_STORAGE_URI (ex.: redis://...) ou rode com --workers 1."
    )


# ==========================================================
# Cabeçalhos de segurança HTTP
# ==========================================================
@app.after_request
def set_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    # A interface não carrega recursos de terceiros; CSP restritiva.
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; style-src 'self'; "
        "script-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
        "form-action 'self'"
    )
    return response


# ==========================================================
# Validação de uploads
# ==========================================================
def _has_valid_extension(filename: str) -> bool:
    return bool(filename) and filename.lower().endswith(EXTENSOES_VALIDAS)


def _save_temp(file_storage, tmp_dir: str) -> str:
    """Grava um upload em arquivo temporário e devolve o caminho."""
    safe_name = secure_filename(file_storage.filename) or "upload"
    dest = os.path.join(tmp_dir, safe_name)
    base, ext = os.path.splitext(dest)
    counter = 1
    while os.path.exists(dest):
        dest = f"{base}_{counter}{ext}"
        counter += 1
    file_storage.save(dest)
    return dest


def _validar_imagem(path: str) -> None:
    """
    Garante que o arquivo é uma imagem real (e não apenas um nome com extensão
    de imagem) e que a resolução está dentro do teto permitido.

    Lança ValueError com mensagem segura para o cliente em caso de problema.
    """
    # Lê apenas o cabeçalho para checar dimensões sem decodificar tudo? OpenCV
    # não expõe isso de forma portátil, então decodificamos e validamos o shape.
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("arquivo não é uma imagem válida ou está corrompido")
    h, w = img.shape[:2]
    megapixels = (h * w) / 1_000_000.0
    if megapixels > MAX_MEGAPIXELS:
        raise ValueError(
            f"imagem excede o limite de {MAX_MEGAPIXELS:g} MP "
            f"({megapixels:.1f} MP)"
        )


@app.route("/")
def index():
    return render_template(
        "index.html",
        threshold_prnu=THRESHOLD_PADRAO,
        threshold_lrd=analisador_lrd.THRESHOLD_PADRAO,
        threshold_ca=analisador_ca.THRESHOLD_PADRAO,
        charuco_squares_x=analisador_lrd.CHARUCO_SQUARES_X,
        charuco_squares_y=analisador_lrd.CHARUCO_SQUARES_Y,
        charuco_num_boards=analisador_lrd.CHARUCO_NUM_BOARDS,
    )


@app.route("/api/analisar", methods=["POST"])
@limiter.limit(RATE_LIMIT_ANALISE)
def analisar():
    calibracao = request.files.getlist("calibracao")
    testes = request.files.getlist("teste")

    # Threshold vindo do formulário (fallback para o padrão do algoritmo).
    try:
        threshold = float(request.form.get("threshold", THRESHOLD_PADRAO))
    except (TypeError, ValueError):
        threshold = THRESHOLD_PADRAO

    calibracao = [f for f in calibracao if _has_valid_extension(f.filename)]
    testes = [f for f in testes if _has_valid_extension(f.filename)]

    if not calibracao:
        return jsonify({"erro": "Envie ao menos uma imagem de calibração."}), 400
    if not testes:
        return jsonify({"erro": "Envie ao menos uma imagem de teste."}), 400

    # Teto de quantidade de arquivos para conter o custo de processamento.
    if len(calibracao) > MAX_CALIBRACAO:
        return (
            jsonify({"erro": f"Máximo de {MAX_CALIBRACAO} imagens de calibração por análise."}),
            400,
        )
    if len(testes) > MAX_TESTE:
        return (
            jsonify({"erro": f"Máximo de {MAX_TESTE} imagens de teste por análise."}),
            400,
        )

    # Diretório temporário isolado; é removido por inteiro ao sair do bloco.
    with tempfile.TemporaryDirectory(prefix="prnu_") as tmp_dir:
        try:
            calib_paths = []
            for f in calibracao:
                p = _save_temp(f, tmp_dir)
                _validar_imagem(p)
                calib_paths.append(p)
            fingerprint = build_camera_fingerprint(calib_paths)
        except ValueError as exc:
            # Erro esperado de validação/algoritmo: mensagem segura ao cliente.
            return jsonify({"erro": f"Falha ao gerar a assinatura do sensor: {exc}"}), 400
        except Exception:
            # Erro inesperado: loga internamente, não expõe detalhes.
            logger.exception("Erro ao construir a assinatura do sensor")
            return jsonify({"erro": "Erro interno ao processar as imagens de calibração."}), 500

        resultados = []
        positivos = 0
        negativos = 0

        for f in testes:
            nome = secure_filename(f.filename) or "imagem"
            try:
                query_path = _save_temp(f, tmp_dir)
                _validar_imagem(query_path)
                corr = calculate_prnu_correlation(query_path, fingerprint)
                mesma_camera = corr > threshold
                if mesma_camera:
                    positivos += 1
                    veredito = "POSITIVO (Mesma câmera)"
                else:
                    negativos += 1
                    veredito = "NEGATIVO (Outra câmera)"
                resultados.append(
                    {
                        "arquivo": nome,
                        "correlacao": corr,
                        "mesma_camera": mesma_camera,
                        "veredito": veredito,
                        "erro": None,
                    }
                )
            except ValueError as exc:
                # Problema específico daquela imagem: reporta de forma segura.
                resultados.append(
                    {
                        "arquivo": nome,
                        "correlacao": None,
                        "mesma_camera": None,
                        "veredito": None,
                        "erro": str(exc),
                    }
                )
            except Exception:
                logger.exception("Erro ao analisar imagem de teste")
                resultados.append(
                    {
                        "arquivo": nome,
                        "correlacao": None,
                        "mesma_camera": None,
                        "veredito": None,
                        "erro": "erro interno ao processar esta imagem",
                    }
                )

    return jsonify(
        {
            "threshold": threshold,
            "total_calibracao": len(calibracao),
            "total_teste": len(testes),
            "positivos": positivos,
            "negativos": negativos,
            "resultados": resultados,
        }
    )


# ==========================================================
# Helpers compartilhados pelos analisadores LRD e CA
# ==========================================================
def _coletar_uploads(tmp_dir, campo):
    """
    Coleta os uploads de um campo do formulário, filtra por extensão válida,
    grava em arquivos temporários e valida cada imagem (conteúdo real + MP).
    Devolve a lista de caminhos. Lança ValueError em caso de problema.
    """
    arquivos = [f for f in request.files.getlist(campo) if _has_valid_extension(f.filename)]
    paths = []
    for f in arquivos:
        p = _save_temp(f, tmp_dir)
        _validar_imagem(p)
        paths.append(p)
    return paths


# ==========================================================
# Endpoint LRD — Lens Radial Distortion (independente do PRNU)
# ==========================================================
@app.route("/api/analisar_lrd", methods=["POST"])
@limiter.limit(RATE_LIMIT_ANALISE)
def analisar_lrd():
    with tempfile.TemporaryDirectory(prefix="lrd_") as tmp_dir:
        try:
            calib_paths = _coletar_uploads(tmp_dir, "calibracao")
            test_paths = _coletar_uploads(tmp_dir, "teste")
        except ValueError as exc:
            return jsonify({"erro": str(exc)}), 400

        if not calib_paths:
            return jsonify({"erro": "Envie imagens de calibração do chessboard."}), 400
        if not test_paths:
            return jsonify({"erro": "Envie ao menos uma imagem de teste do chessboard."}), 400
        if len(calib_paths) > MAX_CALIBRACAO or len(test_paths) > MAX_TESTE:
            return jsonify({"erro": f"Máximo de {MAX_CALIBRACAO} imagens por categoria."}), 400

        # Threshold vindo do formulário (fallback para o padrão do algoritmo).
        try:
            threshold = float(request.form.get("threshold", analisador_lrd.THRESHOLD_PADRAO))
        except (TypeError, ValueError):
            threshold = analisador_lrd.THRESHOLD_PADRAO

        # O cache de detecção do LRD é por processo; limpamos ao fim da
        # requisição (sucesso ou erro) porque os caminhos são temporários.
        try:
            try:
                fingerprint = analisador_lrd.build_lens_fingerprint(calib_paths)
            except ValueError as exc:
                return jsonify({"erro": f"Falha na calibração da lente: {exc}"}), 400
            except Exception:
                logger.exception("Erro ao construir fingerprint LRD")
                return jsonify({"erro": "Erro interno ao calibrar a lente."}), 500

            try:
                # No LRD a decisão usa o conjunto de teste em bloco (precisa de >=3 vistas).
                resultado = analisador_lrd.calculate_lrd_distance(test_paths, fingerprint, threshold)
            except Exception:
                logger.exception("Erro na comparação LRD")
                return jsonify({"erro": "Erro interno ao comparar a lente."}), 500
        finally:
            analisador_lrd.limpar_cache()

    return jsonify(
        {
            "algoritmo": "LRD",
            "threshold": threshold,
            "total_calibracao": len(calib_paths),
            "total_teste": len(test_paths),
            "erro_calibracao": fingerprint["erro_calibracao"],
            "score": resultado["score"],
            "erro_reprojecao_teste": resultado["erro"],
            "veredito": resultado["veredito"],
            "detalhe": resultado["detalhe"],
        }
    )


# ==========================================================
# Endpoint CA — Chromatic Aberration (independente do PRNU)
# ==========================================================
@app.route("/api/analisar_ca", methods=["POST"])
@limiter.limit(RATE_LIMIT_ANALISE)
def analisar_ca():
    with tempfile.TemporaryDirectory(prefix="ca_") as tmp_dir:
        try:
            calib_paths = _coletar_uploads(tmp_dir, "calibracao")
            test_paths = _coletar_uploads(tmp_dir, "teste")
        except ValueError as exc:
            return jsonify({"erro": str(exc)}), 400

        if not calib_paths:
            return jsonify({"erro": "Envie imagens de calibração (bordas de alto contraste)."}), 400
        if not test_paths:
            return jsonify({"erro": "Envie ao menos uma imagem de teste."}), 400
        if len(calib_paths) > MAX_CALIBRACAO or len(test_paths) > MAX_TESTE:
            return jsonify({"erro": f"Máximo de {MAX_CALIBRACAO} imagens por categoria."}), 400

        # Threshold vindo do formulário (fallback para o padrão do algoritmo).
        try:
            threshold = float(request.form.get("threshold", analisador_ca.THRESHOLD_PADRAO))
        except (TypeError, ValueError):
            threshold = analisador_ca.THRESHOLD_PADRAO

        try:
            fingerprint = analisador_ca.build_ca_fingerprint(calib_paths)
        except ValueError as exc:
            return jsonify({"erro": f"Falha ao construir o fingerprint de CA: {exc}"}), 400
        except Exception:
            logger.exception("Erro ao construir fingerprint CA")
            return jsonify({"erro": "Erro interno ao processar a calibração de CA."}), 500

        resultados = []
        positivos = 0
        negativos = 0
        inconclusivos = 0

        for p in test_paths:
            nome = os.path.basename(p)
            try:
                r = analisador_ca.calculate_ca_similarity(p, fingerprint, threshold)
                if r["veredito"] == "POSITIVO":
                    positivos += 1
                elif r["veredito"] == "NEGATIVO":
                    negativos += 1
                else:
                    inconclusivos += 1
                resultados.append(
                    {
                        "arquivo": nome,
                        "score": r["score"],
                        "n_blocos": r["n_blocos"],
                        "veredito": r["veredito"],
                        "detalhe": r["detalhe"],
                        "erro": None,
                    }
                )
            except Exception:
                logger.exception("Erro ao analisar imagem de teste (CA)")
                resultados.append(
                    {
                        "arquivo": nome,
                        "score": None,
                        "n_blocos": None,
                        "veredito": None,
                        "detalhe": None,
                        "erro": "erro interno ao processar esta imagem",
                    }
                )

    return jsonify(
        {
            "algoritmo": "CA",
            "threshold": threshold,
            "total_calibracao": len(calib_paths),
            "total_teste": len(test_paths),
            "positivos": positivos,
            "negativos": negativos,
            "inconclusivos": inconclusivos,
            "resultados": resultados,
        }
    )


@app.errorhandler(413)
def too_large(_err):
    limite_mb = MAX_CONTENT_LENGTH // (1024 * 1024)
    return jsonify({"erro": f"Upload excede o tamanho máximo permitido ({limite_mb} MB)."}), 413


@app.errorhandler(429)
def rate_limited(_err):
    return jsonify({"erro": "Muitas requisições. Aguarde um momento e tente novamente."}), 429


if __name__ == "__main__":
    # debug só é ativado explicitamente via env var (nunca em produção).
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    app.run(host="127.0.0.1", port=5000, debug=debug)
