"""
Chunking consciente da estrutura para obras espíritas.

Resolve os dois maiores problemas do chunking fixo por caracteres em livros espíritas:
1. Em obras no formato Pergunta & Resposta (como O Livro dos Espíritos), mantém
   Número da Questão + Pergunta + Resposta + Comentário de Kardec juntos.
2. Em obras discursivas (O Evangelho segundo o Espiritismo, Revista Espírita,
   Léon Denis, ESDE, etc.), preserva capítulos/seções, não quebra frases na virada
   de página e grava pagina_inicio / pagina_fim + secao nos metadados.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MARCADOR_PAGINA_RE = re.compile(r"<!--\s*pagina:(\d+)\s*-->")
TITULO_MD_RE = re.compile(r"^(#{1,6})\s+(.+)$")

# Detecta questões numeradas (ignorando anos entre 1800 e 2100):
# "## Questão 459", "**459.** Pergunta...", "459. Pergunta...", "459a. ..."
QUESTAO_INICIO_RE = re.compile(
    r"^(?:##+\s*Quest[aã]o\s+(\d+[a-z]?)\b.*|\*\*(?!1[89]\d\d\b|20\d\d\b|2100\b)(\d{1,4}[a-z]?)[.)]?\*\*\s+.+|(?!1[89]\d\d\b|20\d\d\b|2100\b)(\d{1,4}[a-z]?)[.)]\s+(?=[A-ZÁÉÍÓÚÂÊÔÃÕÇ«\"—–-]).+)"
)


def _eh_numero_questao_valido(numero: str | None) -> bool:
    """Valida número de questão descartando zero e anos (1800–2100)."""
    if not numero:
        return False
    m = re.match(r"^(\d+)", numero.strip())
    if not m:
        return False
    valor = int(m.group(1))
    if valor <= 0 or 1800 <= valor <= 2100:
        return False
    return True


@dataclass
class ChunkEstruturado:
    texto: str
    texto_para_embedding: str
    tipo_chunk: str  # "questao" | "secao" | "fixo"
    capitulo: str
    questao: str
    pagina_inicio: int
    pagina_fim: int


def _extrair_paginas_e_limpar(bloco: str, pagina_padrao: int) -> tuple[str, int, int]:
    pags = [int(m.group(1)) for m in MARCADOR_PAGINA_RE.finditer(bloco)]
    limpo = MARCADOR_PAGINA_RE.sub("", bloco)
    limpo = re.sub(r"\n{3,}", "\n\n", limpo).strip()
    if pags:
        return limpo, min(pags), max(pags)
    return limpo, pagina_padrao, pagina_padrao


def _prefixar_contexto(
    texto: str,
    titulo_livro: str,
    autor: str,
    capitulo: str,
    questao: str = "",
) -> str:
    partes = [f"Obra: {titulo_livro}"]
    if autor and autor != "Desconhecido":
        partes.append(f"Autor: {autor}")
    if capitulo:
        partes.append(f"Seção: {capitulo}")
    if questao:
        partes.append(f"Questão: {questao}")
    cabecalho = "[" + " | ".join(partes) + "]"
    return f"{cabecalho}\n{texto}"


def _quebrar_paragrafo_longo(paragrafo: str, tamanho_max: int, sobreposicao: int) -> list[str]:
    if len(paragrafo) <= tamanho_max:
        return [paragrafo]

    # Tenta dividir por frases antes de recorrer a corte bruto
    frases = re.split(r"(?<=[.!?…])\s+", paragrafo)
    partes: list[str] = []
    atual = ""
    for frase in frases:
        if len(frase) > tamanho_max:
            if atual:
                partes.append(atual.strip())
                atual = ""
            passo = max(1, tamanho_max - sobreposicao)
            for i in range(0, len(frase), passo):
                fatia = frase[i : i + tamanho_max].strip()
                if fatia:
                    partes.append(fatia)
            continue

        if not atual:
            atual = frase
        elif len(atual) + 1 + len(frase) <= tamanho_max:
            atual = f"{atual} {frase}"
        else:
            partes.append(atual.strip())
            # Sobreposição leve pegando o final da parte anterior
            cauda = atual[-sobreposicao:].strip() if sobreposicao > 0 else ""
            atual = f"{cauda} {frase}".strip() if cauda and len(cauda) + 1 + len(frase) <= tamanho_max else frase

    if atual.strip():
        partes.append(atual.strip())
    return partes


def _detectar_numero_questao(paragrafo: str) -> str | None:
    primeira_linha = paragrafo.splitlines()[0].strip()
    m = QUESTAO_INICIO_RE.match(primeira_linha)
    if not m:
        return None
    numero = m.group(1) or m.group(2) or m.group(3)
    if not _eh_numero_questao_valido(numero):
        return None
    return numero


def _separar_questoes_inline(texto_markdown: str) -> str:
    """
    Em PDFs como O Livro dos Espíritos, duas questões consecutivas às vezes
    ficam no mesmo parágrafo (ex.: '...dirigem.” 460. De par com...').
    Insere quebra de parágrafo antes de questões numeradas inline quando o
    documento tem padrão claro de perguntas e respostas numeradas, ignorando
    anos entre 1800 e 2100 (ex.: '1857. O Espiritismo...').
    """
    padrao_inline = re.compile(
        r"(?<=[.”\"!?])\s+(?=(?:\*\*)?(?!1[89]\d\d\b|20\d\d\b|2100\b)\d{1,4}[a-z]?\.(?:\*\*)?\s+[A-ZÁÉÍÓÚÂÊÔÃÕÇ«\"—–])"
    )
    if len(padrao_inline.findall(texto_markdown)) >= 15:
        return padrao_inline.sub("\n\n", texto_markdown)
    return texto_markdown


def _parece_livro_de_questoes(paragrafos: list[str]) -> bool:
    encontradas = 0
    for p in paragrafos:
        if _detectar_numero_questao(p):
            encontradas += 1
            if encontradas >= 8:
                return True
    return False


def criar_chunks_estruturais(
    texto_markdown: str,
    titulo_livro: str,
    autor: str = "Desconhecido",
    tamanho_chunk: int = 1000,
    sobreposicao: int = 150,
    incluir_cabecalho_contextual: bool = True,
) -> list[ChunkEstruturado]:
    """
    Divide um texto Markdown limpo em chunks preservando:
    - Hierarquia de títulos/capítulos
    - Questões completas (Pergunta + Resposta + Comentário) quando detectadas
    - Parágrafos inteiros e intervalo de páginas (pagina_inicio..pagina_fim)
    """
    texto_markdown = _separar_questoes_inline(texto_markdown)
    blocos_raw = [b.strip() for b in re.split(r"\n{2,}", texto_markdown) if b.strip()]
    if not blocos_raw:
        return []

    modo_questoes = _parece_livro_de_questoes(blocos_raw)
    chunks: list[ChunkEstruturado] = []

    capitulo_atual = ""
    pagina_corrente = 1

    # Buffer de blocos: lista de tuplas (texto, pag_inicio, pag_fim)
    buffer_blocos: list[tuple[str, int, int]] = []
    questao_atual = ""

    def emitir_chunk(texto: str, tipo: str, cap: str, quest: str, p_ini: int, p_fim: int):
        limpo = texto.strip()
        if len(limpo) < 45:
            return
        texto_emb = (
            _prefixar_contexto(limpo, titulo_livro, autor, cap, quest)
            if incluir_cabecalho_contextual
            else limpo
        )
        chunks.append(
            ChunkEstruturado(
                texto=limpo,
                texto_para_embedding=texto_emb,
                tipo_chunk=tipo,
                capitulo=cap,
                questao=quest,
                pagina_inicio=p_ini,
                pagina_fim=p_fim,
            )
        )

    def descarregar_questao():
        nonlocal questao_atual
        if not buffer_blocos:
            questao_atual = ""
            return
        conteudo = "\n\n".join(t for t, _, _ in buffer_blocos)
        p_ini = min(pi for _, pi, _ in buffer_blocos)
        p_fim = max(pf for _, _, pf in buffer_blocos)
        # Questões com comentário muito longo são divididas mantendo o número da questão
        limite_questao = max(tamanho_chunk, 1800)
        if len(conteudo) <= limite_questao:
            emitir_chunk(conteudo, "questao", capitulo_atual, questao_atual, p_ini, p_fim)
        else:
            partes = _quebrar_paragrafo_longo(conteudo, tamanho_chunk, sobreposicao)
            for i, parte in enumerate(partes, start=1):
                prefixo = f"(Questão {questao_atual} — parte {i}/{len(partes)})\n" if i > 1 else ""
                emitir_chunk(
                    prefixo + parte,
                    "questao",
                    capitulo_atual,
                    questao_atual,
                    p_ini,
                    p_fim,
                )
        buffer_blocos.clear()
        questao_atual = ""

    def descarregar_secao():
        if not buffer_blocos:
            return
        # Agrupa parágrafos até tamanho_chunk preservando páginas exatas de cada chunk
        acumulado: list[tuple[str, int, int]] = []
        tam_acum = 0

        for par, pi, pf in buffer_blocos:
            subpartes = _quebrar_paragrafo_longo(par, tamanho_chunk, sobreposicao)
            for sp in subpartes:
                if acumulado and tam_acum + 2 + len(sp) > tamanho_chunk:
                    emitir_chunk(
                        "\n\n".join(t for t, _, _ in acumulado),
                        "secao",
                        capitulo_atual,
                        "",
                        min(a[1] for a in acumulado),
                        max(a[2] for a in acumulado),
                    )
                    # Mantém sobreposição pegando o último parágrafo se couber
                    if sobreposicao > 0 and len(acumulado[-1][0]) <= sobreposicao * 2:
                        acumulado = [acumulado[-1], (sp, pi, pf)]
                        tam_acum = len(acumulado[0][0]) + 2 + len(sp)
                    else:
                        acumulado = [(sp, pi, pf)]
                        tam_acum = len(sp)
                else:
                    acumulado.append((sp, pi, pf))
                    tam_acum += (2 if tam_acum else 0) + len(sp)

        if acumulado:
            emitir_chunk(
                "\n\n".join(t for t, _, _ in acumulado),
                "secao",
                capitulo_atual,
                "",
                min(a[1] for a in acumulado),
                max(a[2] for a in acumulado),
            )
        buffer_blocos.clear()

    for bloco in blocos_raw:
        # Bloco exclusivamente marcador de página
        pags_bloco = [int(m.group(1)) for m in MARCADOR_PAGINA_RE.finditer(bloco)]
        texto_limpo, p_ini, p_fim = _extrair_paginas_e_limpar(bloco, pagina_corrente)
        if pags_bloco:
            pagina_corrente = max(pags_bloco)
        if not texto_limpo:
            continue

        # Verifica se é cabeçalho Markdown (exceto "## Questão N" no modo Q&A)
        m_titulo = TITULO_MD_RE.match(texto_limpo)
        num_q = _detectar_numero_questao(texto_limpo) if modo_questoes else None

        if m_titulo and not num_q:
            if modo_questoes and questao_atual:
                descarregar_questao()
            else:
                descarregar_secao()
            capitulo_atual = m_titulo.group(2).strip()
            continue

        if modo_questoes and num_q:
            if questao_atual:
                descarregar_questao()
            else:
                descarregar_secao()
            questao_atual = num_q
            buffer_blocos = [(texto_limpo, p_ini, p_fim)]
            continue

        buffer_blocos.append((texto_limpo, p_ini, p_fim))

    if modo_questoes and questao_atual:
        descarregar_questao()
    else:
        descarregar_secao()

    return chunks


def criar_chunks_fixos(
    texto_markdown: str,
    titulo_livro: str,
    autor: str = "Desconhecido",
    tamanho_chunk: int = 1000,
    sobreposicao: int = 150,
    incluir_cabecalho_contextual: bool = True,
) -> list[ChunkEstruturado]:
    """Modo clássico por janela fixa de caracteres (útil para comparação didática)."""
    limpo = MARCADOR_PAGINA_RE.sub("", texto_markdown)
    limpo = re.sub(r"\n{3,}", "\n\n", limpo).strip()
    passo = max(1, tamanho_chunk - sobreposicao)
    chunks: list[ChunkEstruturado] = []
    inicio = 0
    while inicio < len(limpo):
        trecho = limpo[inicio : inicio + tamanho_chunk].strip()
        if len(trecho) > 60:
            emb = (
                _prefixar_contexto(trecho, titulo_livro, autor, "")
                if incluir_cabecalho_contextual
                else trecho
            )
            chunks.append(
                ChunkEstruturado(
                    texto=trecho,
                    texto_para_embedding=emb,
                    tipo_chunk="fixo",
                    capitulo="",
                    questao="",
                    pagina_inicio=1,
                    pagina_fim=1,
                )
            )
        inicio += passo
    return chunks
