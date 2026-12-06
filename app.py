"""
Aplicação web para a perícia forense de sensores (PRNU).

Este backend NÃO reimplementa o algoritmo: ele importa e reutiliza exatamente
as mesmas funções de `analisador.py`. Qualquer evolução no algoritmo da branch
master é refletida automaticamente aqui.

As imagens enviadas são gravadas apenas em arquivos temporários do sistema
operacional e apagadas ao final de cada requisição. Nada é persistido no
projeto nem versionado no repositório.
"""

import os
import tempfile
import traceback

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

# Reutiliza o algoritmo da branch master, sem duplicação.
from analisador import (
    EXTENSOES_VALIDAS,
    THRESHOLD_PADRAO,
    build_camera_fingerprint,
    calculate_prnu_correlation,
)

app = Flask(__name__)
# Limite generoso de upload (100 MB no total da requisição).
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024


def _is_valid(filename: str) -> bool:
    return bool(filename) and filename.lower().endswith(EXTENSOES_VALIDAS)


def _save_temp(file_storage, tmp_dir: str) -> str:
    """Grava um upload em arquivo temporário e devolve o caminho."""
    safe_name = secure_filename(file_storage.filename) or "upload"
    dest = os.path.join(tmp_dir, safe_name)
    # Evita colisão de nomes ao sufixar quando necessário.
    base, ext = os.path.splitext(dest)
    counter = 1
    while os.path.exists(dest):
        dest = f"{base}_{counter}{ext}"
        counter += 1
    file_storage.save(dest)
    return dest


@app.route("/")
def index():
    return render_template("index.html", threshold_padrao=THRESHOLD_PADRAO)


@app.route("/api/analisar", methods=["POST"])
def analisar():
    calibracao = request.files.getlist("calibracao")
    testes = request.files.getlist("teste")

    # Threshold vindo do formulário (fallback para o padrão do algoritmo).
    try:
        threshold = float(request.form.get("threshold", THRESHOLD_PADRAO))
    except (TypeError, ValueError):
        threshold = THRESHOLD_PADRAO

    calibracao = [f for f in calibracao if _is_valid(f.filename)]
    testes = [f for f in testes if _is_valid(f.filename)]

    if not calibracao:
        return jsonify({"erro": "Envie ao menos uma imagem de calibração."}), 400
    if not testes:
        return jsonify({"erro": "Envie ao menos uma imagem de teste."}), 400

    # Diretório temporário isolado; é removido por inteiro ao sair do bloco.
    with tempfile.TemporaryDirectory(prefix="prnu_") as tmp_dir:
        try:
            calib_paths = [_save_temp(f, tmp_dir) for f in calibracao]
            fingerprint = build_camera_fingerprint(calib_paths)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"erro": f"Falha ao gerar a assinatura do sensor: {exc}"}), 400

        resultados = []
        positivos = 0
        negativos = 0

        for f in testes:
            nome = secure_filename(f.filename) or f.filename
            try:
                query_path = _save_temp(f, tmp_dir)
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
                        "arquivo": f.filename,
                        "correlacao": corr,
                        "mesma_camera": mesma_camera,
                        "veredito": veredito,
                        "erro": None,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                resultados.append(
                    {
                        "arquivo": f.filename,
                        "correlacao": None,
                        "mesma_camera": None,
                        "veredito": None,
                        "erro": str(exc),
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


@app.errorhandler(413)
def too_large(_err):
    return jsonify({"erro": "Upload excede o tamanho máximo permitido (100 MB)."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
