"""
Backend Web de Produção (FastAPI) — Oráculo Espírita.

Endpoints:
  - GET  /                   Interface web editorial (web/index.html)
  - GET  /api/health         Status do serviço, dispositivo, contagem de chunks e disponibilidade Gemini
  - POST /api/perguntar      Consulta RAG híbrida + síntese Gemini (com rate limit e cache LRU+TTL)
  - GET  /api/filtros        Categorias, pesos doutrinários e principais autores indexados
  - GET  /api/estatisticas   Totais de livros e chunks por categoria

Execução local:
    uvicorn api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    EstatisticasResponse,
    FiltrosResponse,
    HealthResponse,
    PerguntaRequest,
    PerguntaResponse,
)
from api.service import (
    ErroServicoIndisponivel,
    RateLimiterPorIP,
    ServicoOraculo,
)
from oraculo_espirita import carregar_dotenv_local

carregar_dotenv_local()
logger = logging.getLogger("oraculo.api")

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_WEB = RAIZ_PROJETO / "web"


def _parse_origens_cors() -> list[str]:
    bruto = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    if not bruto or bruto == "*":
        return ["*"]
    return [o.strip() for o in bruto.split(",") if o.strip()]


def _extrair_ip_cliente(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    x_real = request.headers.get("x-real-ip")
    if x_real:
        return x_real.strip()
    return request.client.host if request.client else "local"


def criar_app(
    servico_override: ServicoOraculo | None = None,
    rate_limit_por_minuto: int | None = None,
) -> FastAPI:
    limite_rpm = (
        rate_limit_por_minuto
        if rate_limit_por_minuto is not None
        else int(os.environ.get("RATE_LIMIT_PER_MINUTE", "20"))
    )
    limiter = RateLimiterPorIP(max_requisicoes=limite_rpm, janela_segundos=60)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if servico_override is not None:
            app.state.servico = servico_override
            yield
        else:
            servico = ServicoOraculo()
            app.state.servico = servico
            try:
                yield
            finally:
                servico.fechar()

    app = FastAPI(
        title="Oráculo Espírita API",
        description="API RAG híbrida (ChromaDB + SQLite FTS5 BM25 + Gemini) sobre biblioteca espírita.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.rate_limiter = limiter

    origens = _parse_origens_cors()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origens,
        allow_credentials=(origens != ["*"]),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # --- Tratadores de erro limpos (nunca vazam tracebacks ou segredos) ---
    @app.exception_handler(RequestValidationError)
    async def tratar_validacao(request: Request, exc: RequestValidationError):
        erros = [
            {
                "campo": ".".join(str(p) for p in e.get("loc", [])),
                "mensagem": e.get("msg", "Valor inválido"),
            }
            for e in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"erro": "Dados de entrada inválidos.", "detalhes": erros},
        )

    @app.exception_handler(HTTPException)
    async def tratar_http(request: Request, exc: HTTPException):
        headers = exc.headers or {}
        return JSONResponse(
            status_code=exc.status_code,
            content={"erro": str(exc.detail)},
            headers=headers,
        )

    @app.exception_handler(ErroServicoIndisponivel)
    async def tratar_indisponivel(request: Request, exc: ErroServicoIndisponivel):
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"erro": str(exc)},
        )

    @app.exception_handler(Exception)
    async def tratar_erro_interno(request: Request, exc: Exception):
        logger.exception("Erro interno não tratado na API.")
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"erro": "Erro interno no servidor. Tente novamente em instantes."},
        )

    def obter_servico(request: Request) -> ServicoOraculo:
        servico = getattr(request.app.state, "servico", None)
        if servico is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Serviço ainda inicializando.",
            )
        return servico

    # --- Endpoints da API ---
    @app.get("/api/health", response_model=HealthResponse)
    def api_health(servico: ServicoOraculo = Depends(obter_servico)):
        return servico.health()

    @app.get("/api/estatisticas", response_model=EstatisticasResponse)
    def api_estatisticas(servico: ServicoOraculo = Depends(obter_servico)):
        return servico.estatisticas()

    @app.get("/api/filtros", response_model=FiltrosResponse)
    def api_filtros(servico: ServicoOraculo = Depends(obter_servico)):
        return servico.filtros()

    @app.post("/api/perguntar", response_model=PerguntaResponse)
    def api_perguntar(
        req: PerguntaRequest,
        request: Request,
        servico: ServicoOraculo = Depends(obter_servico),
    ):
        ip = _extrair_ip_cliente(request)
        permitido, retry_after = request.app.state.rate_limiter.permitir(ip)
        if not permitido:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Limite de consultas por minuto excedido. Aguarde alguns segundos e tente novamente.",
                headers={"Retry-After": str(retry_after)},
            )
        return servico.perguntar(req)

    # --- Frontend estático (web/) ---
    if PASTA_WEB.exists():
        app.mount("/static", StaticFiles(directory=str(PASTA_WEB)), name="static")

        @app.get("/", include_in_schema=False)
        def pagina_inicial():
            index_file = PASTA_WEB / "index.html"
            if not index_file.exists():
                raise HTTPException(status_code=404, detail="Interface web não encontrada.")
            return FileResponse(str(index_file))

    return app


app = criar_app()
