# Imagem base enxuta com Python 3.12
FROM python:3.12-slim

# Evita prompts e bytecode .pyc; logs sem buffer para aparecerem no Cloud Logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Dependências de sistema do OpenCV.
# Mesmo usando opencv-python-headless, a libglib2.0 é exigida em runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Instala dependências primeiro para aproveitar o cache de camadas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia o restante da aplicação
COPY . .

# Cloud Run injeta a porta via variável de ambiente PORT (padrão 8080)
ENV PORT=8080
EXPOSE 8080

# gunicorn em produção:
# - shell form para expandir ${PORT}
# - 1 worker por padrão: o rate limiter usa storage em memória (por processo);
#   com vários workers o limite por IP deixaria de ser confiável. Para escalar
#   com mais workers, configure RATELIMIT_STORAGE_URI (Redis) — veja o README.
# - 8 threads para absorver uploads concorrentes com um único worker
# - timeout alto: a perícia PRNU pode levar dezenas de segundos com muitas imagens
CMD exec gunicorn --bind "0.0.0.0:${PORT}" --workers 1 --threads 8 --timeout 300 app:app
