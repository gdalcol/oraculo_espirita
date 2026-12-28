"""Schemas Pydantic v2 para validação estrita da API do Oráculo Espírita."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

CATEGORIAS_VALIDAS = {
    "codificacao",
    "revista_espirita",
    "classicos",
    "estudos_feb",
    "complementares",
    "geral",
}


class MensagemHistorico(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class PerguntaRequest(BaseModel):
    pergunta: str = Field(..., min_length=2, max_length=1000)
    estilo: Literal["estudo", "direto", "pastoral"] = "estudo"
    categorias: list[str] | None = None
    autor: str | None = Field(default=None, max_length=120)
    top_k: int = Field(default=8, ge=1, le=12)
    apenas_busca: bool = False
    historico: list[MensagemHistorico] | None = Field(default=None, max_length=12)

    @field_validator("pergunta")
    @classmethod
    def limpar_pergunta(cls, v: str) -> str:
        limpo = v.strip()
        if len(limpo) < 2:
            raise ValueError("A pergunta deve ter pelo menos 2 caracteres úteis.")
        return limpo

    @field_validator("categorias")
    @classmethod
    def validar_categorias(cls, v: list[str] | None) -> list[str] | None:
        if v is None:
            return None
        limpas = [c.strip().lower() for c in v if c and c.strip()]
        if not limpas:
            return None
        invalidas = [c for c in limpas if c not in CATEGORIAS_VALIDAS]
        if invalidas:
            raise ValueError(
                f"Categoria(s) inválida(s): {', '.join(invalidas)}. "
                f"Válidas: {', '.join(sorted(CATEGORIAS_VALIDAS))}."
            )
        return list(dict.fromkeys(limpas))

    @field_validator("autor")
    @classmethod
    def limpar_autor(cls, v: str | None) -> str | None:
        if v is None:
            return None
        limpo = v.strip()
        return limpo or None


class CitacaoResponse(BaseModel):
    indice: int
    obra: str
    autor: str
    categoria: str
    capitulo: str
    questao: str
    pagina_inicio: int
    pagina_fim: int
    trecho: str
    score: float
    rank_vetorial: int | None = None
    rank_bm25: int | None = None
    similaridade_vetorial: float | None = None


class LatenciaResponse(BaseModel):
    busca_ms: float
    llm_ms: float
    total_ms: float


class PerguntaResponse(BaseModel):
    pergunta: str
    estilo: str
    resposta_markdown: str
    citacoes: list[CitacaoResponse]
    modelo_usado: str | None = None
    apenas_busca: bool = False
    cache_hit: bool = False
    latencia: LatenciaResponse


class HealthResponse(BaseModel):
    status: str
    dispositivo: str
    modelo_embedding: str
    reranker_ativo: bool
    chroma_chunks: int
    sqlite_chunks: int
    total_livros: int
    gemini_disponivel: bool


class CategoriaFiltro(BaseModel):
    id: str
    rotulo: str
    peso_doutrinario: float
    livros: int
    chunks: int


class AutorFiltro(BaseModel):
    nome: str
    livros: int
    chunks: int


class FiltrosResponse(BaseModel):
    categorias: list[CategoriaFiltro]
    autores: list[AutorFiltro]


class EstatisticasResponse(BaseModel):
    total_livros: int
    total_chunks: int
    chroma_chunks: int
    por_categoria: dict[str, int]
    chunks_por_categoria: dict[str, int]
