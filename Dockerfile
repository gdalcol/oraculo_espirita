# =============================================================================
# Oráculo Espírita — Dockerfile Multi-stage (CPU-only p/ VPS Hostinger)
# =============================================================================

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 1. Instala PyTorch CPU-only (evita ~2,5 GB de bibliotecas CUDA desnecessárias na VPS)
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch

# 2. Instala dependências leves da API + RAG
COPY requirements-server.txt .
RUN pip install -r requirements-server.txt

# 3. Pré-baixa o modelo multilíngue E5 no cache para startup instantâneo em produção
ENV HF_HOME=/opt/hf_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small', device='cpu')"


# =============================================================================
# Estágio final enxuto
# =============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    TOKENIZERS_PARALLELISM=false \
    FORCE_CPU=true \
    EMBEDDING_DEVICE=cpu \
    USE_RERANKER=false \
    USE_QUERY_REWRITE=true \
    BASE_VETORIAL_DIR=/app/base_vetorial

WORKDIR /app

RUN groupadd --system appuser && useradd --system --gid appuser --create-home appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf_cache /opt/hf_cache

# Copia apenas os módulos necessários para servir a API e a interface web
COPY embeddings_local.py busca_hibrida.py oraculo_espirita.py ./
COPY api/ ./api/
COPY web/ ./web/

RUN chown -R appuser:appuser /app /opt/hf_cache
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=45s --retries=3 \
  CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=5).status == 200 else 1)"

# 1 worker por padrão para não duplicar o modelo E5 e o índice HNSW em RAM
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips", "*"]
