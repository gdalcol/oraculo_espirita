"""
Camada de serviço singleton do Oráculo Espírita para FastAPI.

Reutiliza diretamente `busca_hibrida.BuscadorHibridoEspirita` e
`oraculo_espirita.gerar_resposta_gemini_detalhada`, adicionando:
  - Cache LRU com TTL em memória (thread-safe) para consultas recentes idênticas
  - Rate limiter por IP (sliding window) em memória
  - Conversão limpa para schemas de resposta da API
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

from api.schemas import (
    CitacaoResponse,
    EstatisticasResponse,
    FiltrosResponse,
    HealthResponse,
    LatenciaResponse,
    PerguntaRequest,
    PerguntaResponse,
)
from busca_hibrida import BuscadorHibridoEspirita, ResultadoBusca
from oraculo_espirita import (
    MODELO_GEMINI_PADRAO,
    carregar_dotenv_local,
    gerar_resposta_gemini_detalhada,
)


class ErroServicoIndisponivel(RuntimeError):
    """Indica indisponibilidade temporária do LLM ou falta de chave de API."""


class CacheLRUComTTL:
    """Cache em memória simples, thread-safe, com limite LRU e expiração TTL."""

    def __init__(self, capacidade: int = 256, ttl_segundos: int = 600):
        self.capacidade = max(1, capacidade)
        self.ttl_segundos = max(1, ttl_segundos)
        self._dados: OrderedDict[str, tuple[float, PerguntaResponse]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, chave: str) -> PerguntaResponse | None:
        agora = time.monotonic()
        with self._lock:
            item = self._dados.get(chave)
            if item is None:
                return None
            expira_em, valor = item
            if agora > expira_em:
                del self._dados[chave]
                return None
            self._dados.move_to_end(chave)
            return valor

    def set(self, chave: str, valor: PerguntaResponse) -> None:
        expira_em = time.monotonic() + self.ttl_segundos
        with self._lock:
            self._dados[chave] = (expira_em, valor)
            self._dados.move_to_end(chave)
            while len(self._dados) > self.capacidade:
                self._dados.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._dados.clear()


class RateLimiterPorIP:
    """Limitador sliding-window por IP em memória para proteger a cota da API."""

    def __init__(self, max_requisicoes: int = 20, janela_segundos: int = 60):
        self.max_requisicoes = max_requisicoes
        self.janela_segundos = janela_segundos
        self._historico: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def permitir(self, ip: str) -> tuple[bool, int]:
        """Retorna (permitido, retry_after_segundos)."""
        if self.max_requisicoes <= 0:
            return True, 0
        agora = time.monotonic()
        limite_inicio = agora - self.janela_segundos
        with self._lock:
            fila = self._historico.setdefault(ip, deque())
            while fila and fila[0] < limite_inicio:
                fila.popleft()
            if len(fila) >= self.max_requisicoes:
                retry = max(1, int(self.janela_segundos - (agora - fila[0])) + 1)
                return False, retry
            fila.append(agora)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._historico.clear()


class ServicoOraculo:
    def __init__(
        self,
        pasta_base: Path | None = None,
        nome_colecao: str | None = None,
        modelo_gemini: str | None = None,
        cache_capacidade: int | None = None,
        cache_ttl: int | None = None,
        buscador: BuscadorHibridoEspirita | None = None,
    ):
        carregar_dotenv_local()
        self.pasta_base = Path(pasta_base or os.environ.get("BASE_VETORIAL_DIR", "./base_vetorial"))
        self.nome_colecao = nome_colecao or os.environ.get("CHROMA_COLLECTION", "biblioteca_espirita")
        self.modelo_gemini = modelo_gemini or os.environ.get("GEMINI_MODEL", MODELO_GEMINI_PADRAO)

        cap = cache_capacidade if cache_capacidade is not None else int(os.environ.get("CACHE_MAX_SIZE", "256"))
        ttl = cache_ttl if cache_ttl is not None else int(os.environ.get("CACHE_TTL_SECONDS", "600"))
        self.cache = CacheLRUComTTL(capacidade=cap, ttl_segundos=ttl)

        self.buscador = buscador or BuscadorHibridoEspirita(
            pasta_base=self.pasta_base,
            nome_colecao=self.nome_colecao,
        )

    def fechar(self) -> None:
        self.buscador.fechar()

    def gemini_disponivel(self) -> bool:
        return bool(os.environ.get("GEMINI_API_KEY", "").strip())

    def health(self) -> HealthResponse:
        stats = self.buscador.estatisticas()
        return HealthResponse(
            status="ok",
            dispositivo=self.buscador.embedder.device,
            modelo_embedding=self.buscador.embedder.model_name,
            reranker_ativo=bool(self.buscador.use_reranker),
            chroma_chunks=int(stats.get("chroma_chunks", stats["total_chunks"])),
            sqlite_chunks=int(stats["total_chunks"]),
            total_livros=int(stats["total_livros"]),
            gemini_disponivel=self.gemini_disponivel(),
        )

    def estatisticas(self) -> EstatisticasResponse:
        stats = self.buscador.estatisticas()
        return EstatisticasResponse(
            total_livros=int(stats["total_livros"]),
            total_chunks=int(stats["total_chunks"]),
            chroma_chunks=int(stats.get("chroma_chunks", stats["total_chunks"])),
            por_categoria=stats["por_categoria"],
            chunks_por_categoria=stats.get("chunks_por_categoria", {}),
        )

    def filtros(self) -> FiltrosResponse:
        dados = self.buscador.listar_filtros()
        return FiltrosResponse(**dados)

    def _chave_cache(self, req: PerguntaRequest) -> str:
        payload = {
            "p": req.pergunta.lower(),
            "e": req.estilo,
            "c": sorted(req.categorias) if req.categorias else None,
            "a": req.autor.lower() if req.autor else None,
            "k": req.top_k,
            "b": req.apenas_busca,
            "h": [(m.role, m.content) for m in (req.historico or [])[-4:]],
        }
        bruto = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(bruto.encode("utf-8")).hexdigest()

    @staticmethod
    def _converter_citacoes(resultados: list[ResultadoBusca]) -> list[CitacaoResponse]:
        return [
            CitacaoResponse(
                indice=i,
                obra=r.livro,
                autor=r.autor,
                categoria=r.categoria,
                capitulo=r.capitulo,
                questao=r.questao,
                pagina_inicio=r.pagina_inicio,
                pagina_fim=r.pagina_fim,
                trecho=r.texto,
                score=round(float(r.score_final), 5),
                rank_vetorial=r.rank_vetorial,
                rank_bm25=r.rank_bm25,
                similaridade_vetorial=(
                    round(float(r.similaridade_vetorial), 4)
                    if r.similaridade_vetorial is not None
                    else None
                ),
            )
            for i, r in enumerate(resultados, start=1)
        ]

    @staticmethod
    def _montar_markdown_somente_busca(
        pergunta: str, citacoes: list[CitacaoResponse]
    ) -> str:
        if not citacoes:
            return (
                "Nenhum trecho relevante foi encontrado para os filtros selecionados. "
                "Tente ampliar as categorias ou reformular os termos da busca."
            )
        linhas = [
            f"### Trechos recuperados para: *{pergunta}*",
            "",
            f"Foram encontrados **{len(citacoes)}** trechos relevantes na biblioteca espírita (modo somente busca, sem síntese por IA):",
            "",
        ]
        for c in citacoes:
            detalhes = []
            if c.capitulo:
                detalhes.append(c.capitulo)
            if c.questao:
                detalhes.append(f"Questão {c.questao}")
            if c.pagina_inicio > 0:
                pag = (
                    f"p. {c.pagina_inicio}–{c.pagina_fim}"
                    if c.pagina_fim > c.pagina_inicio
                    else f"p. {c.pagina_inicio}"
                )
                detalhes.append(pag)
            loc = f" ({' | '.join(detalhes)})" if detalhes else ""
            previa = c.trecho[:360].replace("\n", " ").strip()
            sufixo = "..." if len(c.trecho) > 360 else ""
            linhas.append(f"- **[{c.indice}] {c.obra}** — {c.autor}{loc}: {previa}{sufixo}")
        return "\n".join(linhas)

    def perguntar(self, req: PerguntaRequest) -> PerguntaResponse:
        t_inicio = time.perf_counter()
        chave = self._chave_cache(req)
        cached = self.cache.get(chave)
        if cached is not None:
            total_ms = round((time.perf_counter() - t_inicio) * 1000.0, 1)
            return cached.model_copy(
                update={
                    "cache_hit": True,
                    "latencia": LatenciaResponse(busca_ms=0.0, llm_ms=0.0, total_ms=total_ms),
                }
            )

        t_busca0 = time.perf_counter()
        resultados = self.buscador.buscar(
            pergunta=req.pergunta,
            top_k=req.top_k,
            categorias=req.categorias,
            autor=req.autor,
        )
        busca_ms = round((time.perf_counter() - t_busca0) * 1000.0, 1)
        citacoes = self._converter_citacoes(resultados)

        llm_ms = 0.0
        modelo_usado: str | None = None

        if req.apenas_busca or not resultados:
            resposta_md = self._montar_markdown_somente_busca(req.pergunta, citacoes)
        else:
            t_llm0 = time.perf_counter()
            hist_dicts = (
                [{"role": m.role, "content": m.content} for m in req.historico]
                if req.historico
                else None
            )
            try:
                resposta_md, modelo_usado = gerar_resposta_gemini_detalhada(
                    pergunta=req.pergunta,
                    resultados=resultados,
                    estilo=req.estilo,
                    modelo=self.modelo_gemini,
                    historico=hist_dicts,
                )
            except RuntimeError as exc:
                raise ErroServicoIndisponivel(str(exc)) from exc
            except Exception as exc:
                raise ErroServicoIndisponivel(
                    "Serviço de geração temporariamente indisponível. Tente novamente ou ative 'Somente busca'."
                ) from exc
            llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 1)

        total_ms = round((time.perf_counter() - t_inicio) * 1000.0, 1)
        resp = PerguntaResponse(
            pergunta=req.pergunta,
            estilo=req.estilo,
            resposta_markdown=resposta_md,
            citacoes=citacoes,
            modelo_usado=modelo_usado,
            apenas_busca=req.apenas_busca,
            cache_hit=False,
            latencia=LatenciaResponse(
                busca_ms=busca_ms,
                llm_ms=llm_ms,
                total_ms=total_ms,
            ),
        )
        self.cache.set(chave, resp)
        return resp
