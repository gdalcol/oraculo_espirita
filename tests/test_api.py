"""Testes automatizados da API FastAPI do Oráculo Espírita."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from api.main import criar_app
from api.schemas import (
    CitacaoResponse,
    EstatisticasResponse,
    FiltrosResponse,
    HealthResponse,
    LatenciaResponse,
    PerguntaRequest,
    PerguntaResponse,
)
from api.service import CacheLRUComTTL, ErroServicoIndisponivel, ServicoOraculo
from busca_hibrida import ResultadoBusca


class FakeBuscador:
    """Buscador em memória para testes determinísticos e rápidos da API."""

    def __init__(self):
        self.embedder = SimpleNamespace(
            device="cpu",
            model_name="intfloat/multilingual-e5-small",
        )
        self.use_reranker = False
        self.chamadas_busca = 0

    def fechar(self):
        pass

    def estatisticas(self) -> dict:
        return {
            "total_livros": 222,
            "total_chunks": 105624,
            "chroma_chunks": 105624,
            "por_categoria": {"codificacao": 15, "classicos": 185},
            "chunks_por_categoria": {"codificacao": 9625, "classicos": 73000},
        }

    def listar_filtros(self) -> dict:
        return {
            "categorias": [
                {
                    "id": "codificacao",
                    "rotulo": "Codificação (Allan Kardec)",
                    "peso_doutrinario": 1.0,
                    "livros": 15,
                    "chunks": 9625,
                },
                {
                    "id": "classicos",
                    "rotulo": "Obras Clássicas",
                    "peso_doutrinario": 0.85,
                    "livros": 185,
                    "chunks": 73000,
                },
            ],
            "autores": [
                {"nome": "Allan Kardec", "livros": 28, "chunks": 27000},
                {"nome": "Léon Denis", "livros": 18, "chunks": 9000},
            ],
        }

    def buscar(self, pergunta: str, top_k: int = 8, categorias=None, autor=None):
        self.chamadas_busca += 1
        return [
            ResultadoBusca(
                id="le_459",
                livro="O Livro dos Espíritos",
                autor="Allan Kardec",
                categoria="codificacao",
                peso_doutrinario=1.0,
                tipo_chunk="questao",
                capitulo="Influência oculta dos Espíritos em nossos pensamentos e atos",
                questao="459",
                pagina_inicio=238,
                pagina_fim=238,
                texto='459. Influem os Espíritos em nossos pensamentos e em nossos atos? “Muito mais do que imaginais.”',
                score_final=0.0205,
                rank_vetorial=1,
                rank_bm25=1,
                similaridade_vetorial=0.923,
                hash_arquivo="abc123",
            )
        ][:top_k]


@pytest.fixture
def cliente_mock(monkeypatch):
    fake_buscador = FakeBuscador()
    monkeypatch.setenv("GEMINI_API_KEY", "chave-super-secreta-teste-nao-vazar")
    servico = ServicoOraculo(buscador=fake_buscador, cache_capacidade=32, cache_ttl=60)
    app = criar_app(servico_override=servico, rate_limit_por_minuto=5)
    with TestClient(app) as client:
        yield client, servico, fake_buscador


def test_health_nao_vaza_chave_e_retorna_metricas(cliente_mock):
    client, _, _ = cliente_mock
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dispositivo"] == "cpu"
    assert body["chroma_chunks"] == 105624
    assert body["sqlite_chunks"] == 105624
    assert body["gemini_disponivel"] is True
    assert "chave-super-secreta" not in resp.text


def test_filtros_e_estatisticas(cliente_mock):
    client, _, _ = cliente_mock
    r_filtros = client.get("/api/filtros")
    assert r_filtros.status_code == 200
    dados_f = r_filtros.json()
    assert dados_f["categorias"][0]["id"] == "codificacao"
    assert dados_f["autores"][0]["nome"] == "Allan Kardec"

    r_stats = client.get("/api/estatisticas")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_livros"] == 222


def test_perguntar_somente_busca_e_cache_lru(cliente_mock):
    client, _, fake_buscador = cliente_mock
    payload = {
        "pergunta": "Os Espíritos influem em nossos pensamentos?",
        "estilo": "estudo",
        "top_k": 4,
        "apenas_busca": True,
    }
    r1 = client.post("/api/perguntar", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["cache_hit"] is False
    assert d1["apenas_busca"] is True
    assert d1["modelo_usado"] is None
    assert len(d1["citacoes"]) == 1
    assert d1["citacoes"][0]["obra"] == "O Livro dos Espíritos"
    assert d1["citacoes"][0]["questao"] == "459"
    assert fake_buscador.chamadas_busca == 1

    # Segunda chamada idêntica deve vir do cache sem consultar o buscador novamente
    r2 = client.post("/api/perguntar", json=payload)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["cache_hit"] is True
    assert fake_buscador.chamadas_busca == 1


def test_perguntar_com_gemini_mockado(cliente_mock, monkeypatch):
    client, _, _ = cliente_mock
    monkeypatch.setattr(
        "api.service.gerar_resposta_gemini_detalhada",
        lambda **kwargs: ("### 1. Síntese Direta\nSim, influem profundamente [1].", "gemini-3.5-flash"),
    )
    resp = client.post(
        "/api/perguntar",
        json={
            "pergunta": "Os Espíritos influem em nossos pensamentos?",
            "estilo": "estudo",
            "categorias": ["codificacao"],
            "top_k": 5,
            "apenas_busca": False,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["modelo_usado"] == "gemini-3.5-flash"
    assert "[1]" in data["resposta_markdown"]
    assert data["latencia"]["total_ms"] >= 0


def test_validacao_pydantic_rejeita_entradas_invalidas(cliente_mock):
    client, _, _ = cliente_mock
    # Pergunta muito curta
    assert client.post("/api/perguntar", json={"pergunta": "a"}).status_code == 422
    # top_k fora do limite 1..12
    assert client.post("/api/perguntar", json={"pergunta": "O que é Deus?", "top_k": 50}).status_code == 422
    # Categoria inexistente
    r_cat = client.post(
        "/api/perguntar",
        json={"pergunta": "O que é Deus?", "categorias": ["categoria_invalida"]},
    )
    assert r_cat.status_code == 422
    assert "erro" in r_cat.json()


def test_rate_limit_por_ip_retorna_429(cliente_mock):
    client, _, _ = cliente_mock
    # Limite configurado na fixture é 5 requisições por minuto
    for i in range(5):
        r = client.post(
            "/api/perguntar",
            json={"pergunta": f"Pergunta teste {i}", "apenas_busca": True},
        )
        assert r.status_code == 200

    r_block = client.post(
        "/api/perguntar",
        json={"pergunta": "Pergunta excedente", "apenas_busca": True},
    )
    assert r_block.status_code == 429
    assert "Retry-After" in r_block.headers
    assert "erro" in r_block.json()


def test_erro_503_limpo_sem_vazar_traceback(cliente_mock, monkeypatch):
    client, _, _ = cliente_mock

    def falhar_llm(**kwargs):
        raise RuntimeError("Modelo Gemini indisponível temporariamente.")

    monkeypatch.setattr("api.service.gerar_resposta_gemini_detalhada", falhar_llm)
    resp = client.post(
        "/api/perguntar",
        json={"pergunta": "Teste falha temporária LLM", "apenas_busca": False},
    )
    assert resp.status_code == 503
    body = resp.json()
    assert "erro" in body
    assert "Traceback" not in resp.text


def test_frontend_html_e_estaticos_servidos(cliente_mock):
    client, _, _ = cliente_mock
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Oráculo Espírita" in r_index.text

    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "--accent:" in r_css.text

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "/api/perguntar" in r_js.text
