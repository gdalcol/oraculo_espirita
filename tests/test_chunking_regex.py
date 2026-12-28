"""Testes unitários do chunking estrutural e heurísticas de busca do RAG espírita."""

from pathlib import Path

import pytest

from busca_hibrida import (
    _shingles_texto,
    _sobreposicao_textual,
    reescrever_consulta_doutrinaria,
)
from chunking_espirita import (
    _detectar_numero_questao,
    _eh_numero_questao_valido,
    criar_chunks_estruturais,
)


@pytest.mark.parametrize(
    "ano",
    ["1800", "1857", "1868", "1869", "1920", "1944", "2026", "2100"],
)
def test_anos_entre_1800_e_2100_nao_sao_questoes(ano: str):
    assert _eh_numero_questao_valido(ano) is False
    assert _detectar_numero_questao(f"{ano}. Publicação histórica em Paris sobre o Espiritismo.") is None
    assert _detectar_numero_questao(f"**{ano}.** Edição comemorativa do centenário.") is None
    assert _detectar_numero_questao(f"## Questão {ano}") is None


@pytest.mark.parametrize(
    ("linha", "esperado"),
    [
        ("1. Que é Deus? “Deus é a inteligência suprema.”", "1"),
        ("459. Influem os Espíritos em nossos pensamentos e em nossos atos?", "459"),
        ("460. De par com os pensamentos que nos são próprios...", "460"),
        ("919. Qual o meio prático mais eficaz que tem o homem?", "919"),
        ("936. Como o Espiritismo consola a perda dos entes queridos?", "936"),
        ("1019. Poderá jamais implantar-se na Terra o reinado do bem?", "1019"),
        ("**459a.** Subquestão importante de Kardec.", "459a"),
        ("## Questão 459", "459"),
    ],
)
def test_questoes_validas_continuam_reconhecidas(linha: str, esperado: str):
    assert _detectar_numero_questao(linha) == esperado


def test_chunking_ignora_anos_no_texto_mas_separa_questoes_reais():
    # Monta documento com 16 questões inline + referências a anos 1857, 1868 e 1920
    questoes = []
    for num in range(450, 466):
        questoes.append(
            f"{num}. Pergunta doutrinária de estudo número {num}? "
            f"“Resposta esclarecedora dos Espíritos para a questão {num}.”"
        )
    texto = (
        "<!-- pagina:10 -->\n\n"
        "## Posfácio Histórico\n\n"
        "1857. Primeira edição de O Livro dos Espíritos publicada em Paris por Allan Kardec.\n\n"
        "1920. Revisão comemorativa com notas históricas e referências doutrinárias.\n\n"
        "<!-- pagina:238 -->\n\n"
        "## Influência oculta dos Espíritos\n\n"
        + " ".join(questoes)
    )

    chunks = criar_chunks_estruturais(texto, "O Livro dos Espíritos", "Allan Kardec")
    nums_encontrados = {c.questao for c in chunks if c.questao}

    assert "1857" not in nums_encontrados
    assert "1920" not in nums_encontrados
    assert "459" in nums_encontrados
    assert "460" in nums_encontrados
    for c in chunks:
        if c.questao:
            val = int("".join(ch for ch in c.questao if ch.isdigit()))
            assert not (1800 <= val <= 2100)


def test_livro_dos_espiritos_real_preserva_questoes_canonicas():
    caminho = Path("dados/convertidos/codificacao/allan_kardec_o_livro_dos_espiritos.md")
    if not caminho.exists():
        pytest.skip("Arquivo real de O Livro dos Espíritos não encontrado no workspace.")

    from conversor_livros import ler_markdown_com_frontmatter_texto

    meta, corpo = ler_markdown_com_frontmatter_texto(caminho.read_text(encoding="utf-8"))
    chunks = criar_chunks_estruturais(corpo, meta["titulo"], meta["autor"])
    por_questao = {c.questao for c in chunks if c.questao}

    for q in ("459", "460", "919", "936"):
        assert q in por_questao, f"Questão {q} não detectada em O Livro dos Espíritos!"

    # Nenhum chunk pode ter um ano entre 1800 e 2100 como número de questão
    for q in por_questao:
        val = int("".join(ch for ch in q if ch.isdigit()))
        assert not (1800 <= val <= 2100), f"Falso positivo de ano detectado: {q}"


def test_query_rewrite_e_deduplicacao_textual():
    reescrita = reescrever_consulta_doutrinaria("Como superar o luto pela morte de um familiar?")
    assert "desencarne" in reescrita or "consolação" in reescrita

    t1 = "Os Espíritos protetores são guias fornecidos por Deus para nos assistirem com conselhos."
    t2 = "Os Espíritos protetores são guias fornecidos por Deus para nos assistirem com conselhos e amor."
    t3 = "A gravitação universal rege o movimento dos astros no espaço cósmico infinito."

    s1, s2, s3 = _shingles_texto(t1), _shingles_texto(t2), _shingles_texto(t3)
    assert _sobreposicao_textual(s1, s2) >= 0.8
    assert _sobreposicao_textual(s1, s3) < 0.1
