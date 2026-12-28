"""
Conversor Universal de Livros e Materiais Espíritas para RAG.

Converte arquivos .pdf, .epub, .docx, .html, .htm, .txt, .md e .json em
Markdown limpo com cabeçalho YAML (frontmatter) de metadados, preservando
estrutura de capítulos/seções, removendo cabeçalhos/rodapés repetidos,
detectando PDFs escaneados para OCR, deduplicando por hash SHA-256 e
suportando processamento paralelo com retomada automática.

Uso via terminal:
    python conversor_livros.py livros
    python conversor_livros.py dados/brutos --workers 6
    python conversor_livros.py "caminho/livro.epub" --saida dados/convertidos
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pymupdf
from bs4 import BeautifulSoup, Tag

# Silencia avisos internos verbosos do MuPDF em PDFs antigos/malformados
try:
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
except Exception:
    pass

EXTENSOES_SUPORTADAS = {
    ".pdf",
    ".epub",
    ".docx",
    ".html",
    ".htm",
    ".txt",
    ".md",
    ".json",
}

CATEGORIAS_PADRAO: dict[str, tuple[str, float]] = {
    "01_codificacao": ("codificacao", 1.0),
    "codificacao": ("codificacao", 1.0),
    "02_revista_espirita": ("revista_espirita", 0.9),
    "revista_espirita": ("revista_espirita", 0.9),
    "03_classicos": ("classicos", 0.85),
    "classicos": ("classicos", 0.85),
    "04_estudos_feb": ("estudos_feb", 0.8),
    "estudos_feb": ("estudos_feb", 0.8),
    "05_complementares": ("complementares", 0.7),
    "complementares": ("complementares", 0.7),
    "livros_chico_xavier": ("complementares", 0.75),
    "livros_feees": ("codificacao", 1.0),
    "bvespirita": ("complementares", 0.75),
}

AUTORES_CLASSICOS = {
    "leon_denis",
    "gabriel_delanne",
    "ernesto_bozzano",
    "camille_flammarion",
    "bezerra_de_menezes",
    "adolfo_bezerra_de_menezes",
    "cairbar_schutel",
    "alexandre_aksakof",
    "william_crookes",
    "amelie_boudet",
    "pietro_ubaldi",
    "jose_herculano_pires",
    "j_herculano_pires",
    "herculano_pires",
    "gustave_geley",
    "charles_richet",
    "oliver_lodge",
    "arthur_conan_doyle",
    "euripedes_barsanulfo",
    "inacio_bittencourt",
}

METADADOS_LIXO = {
    "untitled",
    "sem titulo",
    "sem título",
    "microsoft word",
    "document",
    "documento",
    "admin",
    "administrator",
    "user",
    "usuario",
    "usuário",
    "pc",
    "windows",
    "unknown",
    "desconhecido",
}

MARCADOR_PAGINA_RE = re.compile(r"<!--\s*pagina:(\d+)\s*-->")


@dataclass
class DocumentoConvertido:
    titulo: str
    autor: str
    categoria: str
    peso_doutrinario: float
    formato_origem: str
    arquivo_origem: str
    caminho_origem: str
    hash_arquivo: str
    paginas: int
    caracteres: int
    status_ocr: str  # "ok", "ocr_parcial", "precisa_ocr", "nao_aplicavel", "erro"
    paginas_sem_texto: list[int] = field(default_factory=list)
    texto_markdown: str = ""
    caminho_saida: str = ""
    convertido_em: str = ""
    erro: str = ""


def calcular_hash_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()[:16]


def slugificar(texto: str) -> str:
    normalizado = unicodedata.normalize("NFKD", texto)
    ascii_limpo = normalizado.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_limpo).strip("_")
    return slug[:90] or "documento"


def inferir_categoria_e_peso(caminho: Path) -> tuple[str, float]:
    for parte in reversed(caminho.parts[:-1]):
        chave = slugificar(parte)
        if chave in CATEGORIAS_PADRAO:
            return CATEGORIAS_PADRAO[chave]
        for padrao, valor in CATEGORIAS_PADRAO.items():
            if padrao in chave:
                return valor
    return ("geral", 0.7)


def _metadado_valido(valor: str | None) -> str:
    if not valor:
        return ""
    limpo = re.sub(r"\s+", " ", valor).strip()
    if not limpo or len(limpo) < 2:
        return ""
    baixo = limpo.lower()
    if baixo in METADADOS_LIXO:
        return ""
    if baixo.startswith(("microsoft word", "libreoffice", "acrobat", "pdf")):
        return ""
    if re.search(r"\.(docx?|pdf|epub|txt|html?|indd|rtf?|odt|qxd)$", baixo):
        return ""
    return limpo


def inferir_autor_e_titulo_por_nome(caminho: Path) -> tuple[str, str]:
    nome = caminho.stem.replace("_", " ").strip()
    nome = re.sub(r"\s+", " ", nome)
    for sep in (" - ", " — ", " – "):
        if sep in nome:
            partes = [p.strip() for p in nome.split(sep, 1)]
            if len(partes) == 2 and len(partes[0]) <= 110 and len(partes[1]) >= 2:
                return partes[0], partes[1]
    return "Desconhecido", nome


def combinar_metadados(
    caminho: Path,
    titulo_interno: str | None = None,
    autor_interno: str | None = None,
) -> tuple[str, str]:
    autor_nome, titulo_nome = inferir_autor_e_titulo_por_nome(caminho)
    if autor_nome != "Desconhecido":
        return autor_nome, titulo_nome

    titulo_ok = _metadado_valido(titulo_interno)
    autor_ok = _metadado_valido(autor_interno)
    return (autor_ok or autor_nome), (titulo_ok or titulo_nome)


def limpar_texto_markdown(texto: str) -> str:
    if not texto:
        return ""
    texto = texto.replace("\r\n", "\n").replace("\r", "\n")
    texto = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad]", "", texto)
    # Junta palavras quebradas por hífen no fim da linha (ex.: "reencar-\nnação")
    texto = re.sub(r"([A-Za-zÀ-ÿ])-\s*\n\s*([a-zà-ÿ])", r"\1\2", texto)

    linhas = texto.split("\n")
    saida: list[str] = []
    bloco_atual: list[str] = []

    def descarregar_bloco():
        if bloco_atual:
            paragrafo = " ".join(bloco_atual)
            paragrafo = re.sub(r"[ \t]{2,}", " ", paragrafo).strip()
            if paragrafo:
                saida.append(paragrafo)
            bloco_atual.clear()

    padrao_linha_estrutural = re.compile(
        r"^(?:#{1,6}\s+|[-*•]\s+|\d+[.)]\s+|\*\*\d+[a-z]?[.)]?\*\*|>\s*|<!--\s*pagina:\d+\s*-->|---+$|\|.*\|$)"
    )

    for linha in linhas:
        stripped = linha.strip()
        if not stripped:
            descarregar_bloco()
            continue
        if padrao_linha_estrutural.match(stripped):
            descarregar_bloco()
            saida.append(stripped)
        else:
            bloco_atual.append(stripped)

    descarregar_bloco()
    resultado = "\n\n".join(saida)
    resultado = re.sub(r"\n{3,}", "\n\n", resultado)
    return resultado.strip()


def _normalizar_linha_cabecalho(linha: str) -> str:
    s = re.sub(r"^#{1,6}\s+", "", linha.strip())
    s = re.sub(r"\d+", "#", s.lower())
    s = re.sub(r"\s+", " ", s)
    return s


def _remover_cabecalhos_e_rodapes_repetidos(paginas: list[str]) -> list[str]:
    if len(paginas) < 4:
        return paginas

    topo_counter: Counter[str] = Counter()
    rodape_counter: Counter[str] = Counter()
    linhas_por_pagina: list[list[str]] = []

    for txt in paginas:
        linhas = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        linhas_por_pagina.append(linhas)
        if not linhas:
            continue
        for ln in linhas[:2]:
            if len(ln) <= 95:
                topo_counter[_normalizar_linha_cabecalho(ln)] += 1
        for ln in linhas[-2:]:
            if len(ln) <= 95:
                rodape_counter[_normalizar_linha_cabecalho(ln)] += 1

    limiar = max(3, int(len(paginas) * 0.35))
    topos_ruido = {k for k, v in topo_counter.items() if v >= limiar}
    rodapes_ruido = {k for k, v in rodape_counter.items() if v >= limiar}

    paginas_limpas: list[str] = []
    for linhas in linhas_por_pagina:
        if not linhas:
            paginas_limpas.append("")
            continue
        inicio = 0
        fim = len(linhas)
        while inicio < min(2, fim):
            norm = _normalizar_linha_cabecalho(linhas[inicio])
            sem_hash = re.sub(r"^#{1,6}\s+", "", linhas[inicio]).strip()
            if norm in topos_ruido or re.fullmatch(r"[-—–\s]*\d+[-—–\s]*", sem_hash):
                inicio += 1
            else:
                break
        while fim > max(inicio, len(linhas) - 2):
            norm = _normalizar_linha_cabecalho(linhas[fim - 1])
            sem_hash = re.sub(r"^#{1,6}\s+", "", linhas[fim - 1]).strip()
            if norm in rodapes_ruido or re.fullmatch(r"[-—–\s]*\d+[-—–\s]*", sem_hash):
                fim -= 1
            else:
                break
        paginas_limpas.append("\n".join(linhas[inicio:fim]))
    return paginas_limpas


def _extrair_pdf_estruturado_rapido(doc: pymupdf.Document) -> tuple[list[str], list[int], int]:
    """
    Extrai texto de todas as páginas em uma única passagem C via PyMuPDF `dict`,
    detectando automaticamente títulos (#, ##, ###) a partir do tamanho de fonte
    dominante do livro e identificando páginas escaneadas (sem texto selecionável).
    É ~50x–150x mais rápido que layouts neurais em acervos de milhares de livros.
    """
    paginas_blocos: list[list[tuple[str, float, bool]]] = []
    hist_fontes: Counter[float] = Counter()
    paginas_sem_texto: list[int] = []
    paginas_com_imagem_sem_texto = 0

    for num_pag, pag in enumerate(doc, start=1):
        d = pag.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)
        blocos_pag: list[tuple[str, float, bool]] = []
        letras_pag = 0

        for bloco in d.get("blocks", []):
            if bloco.get("type", 0) != 0:
                continue
            linhas_txt: list[str] = []
            tamanhos_bloco: list[float] = []
            chars_bloco = 0
            chars_bold = 0

            for linha in bloco.get("lines", []):
                spans_txt: list[str] = []
                for span in linha.get("spans", []):
                    t = span.get("text", "")
                    if not t:
                        continue
                    spans_txt.append(t)
                    tam = round(float(span.get("size", 11.0)), 1)
                    n_chars = len(t.strip())
                    if n_chars > 0:
                        hist_fontes[tam] += n_chars
                        tamanhos_bloco.append(tam)
                        chars_bloco += n_chars
                        flags = int(span.get("flags", 0))
                        font_name = str(span.get("font", "")).lower()
                        if (flags & 16) or "bold" in font_name or "black" in font_name:
                            chars_bold += n_chars

                linha_str = "".join(spans_txt).strip()
                if linha_str:
                    linhas_txt.append(linha_str)

            if not linhas_txt:
                continue

            texto_bloco = "\n".join(linhas_txt)
            letras_pag += len(re.findall(r"[A-Za-zÀ-ÿ]", texto_bloco))
            tam_medio = (
                sum(tamanhos_bloco) / len(tamanhos_bloco) if tamanhos_bloco else 11.0
            )
            eh_bold = chars_bloco > 0 and (chars_bold / chars_bloco) >= 0.75
            blocos_pag.append((texto_bloco, tam_medio, eh_bold))

        if letras_pag < 40:
            paginas_sem_texto.append(num_pag)
            if pag.get_images():
                paginas_com_imagem_sem_texto += 1

        paginas_blocos.append(blocos_pag)

    tamanho_corpo = hist_fontes.most_common(1)[0][0] if hist_fontes else 11.0
    textos_paginas: list[str] = []

    for blocos_pag in paginas_blocos:
        partes_pag: list[str] = []
        for texto_bloco, tam_medio, eh_bold in blocos_pag:
            uma_linha = re.sub(r"\s+", " ", texto_bloco).strip()
            curto = 3 <= len(uma_linha) <= 130 and len(texto_bloco.splitlines()) <= 3
            nao_eh_numero_puro = not re.fullmatch(r"[\d\s\-–—.,/]+", uma_linha)
            nao_eh_questao = not re.match(r"^\d{1,4}[a-z]?[.)]\s+", uma_linha)

            if curto and nao_eh_numero_puro and nao_eh_questao:
                ratio = tam_medio / max(1.0, tamanho_corpo)
                if ratio >= 1.45:
                    partes_pag.append(f"# {uma_linha}")
                    continue
                if ratio >= 1.22:
                    partes_pag.append(f"## {uma_linha}")
                    continue
                if eh_bold and ratio >= 1.05 and len(uma_linha) <= 95 and not uma_linha.endswith((".", ",", ";")):
                    partes_pag.append(f"### {uma_linha}")
                    continue

            partes_pag.append(texto_bloco)
        textos_paginas.append("\n\n".join(partes_pag))

    return textos_paginas, paginas_sem_texto, paginas_com_imagem_sem_texto


def _extrair_pdf(caminho: Path, usar_pymupdf4llm: bool = False) -> tuple[str, str, str, int, str, list[int]]:
    with pymupdf.open(caminho) as doc:
        meta = doc.metadata or {}
        total_paginas = len(doc)
        autor, titulo = combinar_metadados(
            caminho,
            titulo_interno=meta.get("title"),
            autor_interno=meta.get("author"),
        )

        textos_paginas, paginas_sem_texto, paginas_com_imagem_sem_texto = (
            _extrair_pdf_estruturado_rapido(doc)
        )

        # Verifica OCR antes de qualquer processamento pesado
        if total_paginas == 0 or (
            len(paginas_sem_texto) / max(1, total_paginas) > 0.65
        ):
            letras_check = sum(
                len(re.findall(r"[A-Za-zÀ-ÿ]", t)) for t in textos_paginas
            )
            if letras_check < 200 or len(paginas_sem_texto) / max(1, total_paginas) > 0.65:
                return autor, titulo, "", total_paginas, "precisa_ocr", paginas_sem_texto

        if usar_pymupdf4llm:
            try:
                import pymupdf4llm

                chunks_pag = pymupdf4llm.to_markdown(
                    doc,
                    page_chunks=True,
                    show_progress=False,
                )
                textos_paginas = [
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in chunks_pag
                ]
            except Exception:
                pass

    textos_paginas = _remover_cabecalhos_e_rodapes_repetidos(textos_paginas)

    partes_md: list[str] = []
    for num_pag, texto_pag in enumerate(textos_paginas, start=1):
        limpo = limpar_texto_markdown(texto_pag)
        if limpo:
            partes_md.append(f"<!-- pagina:{num_pag} -->\n\n{limpo}")

    markdown_final = "\n\n".join(partes_md)
    total_letras = len(re.findall(r"[A-Za-zÀ-ÿ]", markdown_final))

    if total_letras < 200:
        status_ocr = "precisa_ocr"
    elif paginas_com_imagem_sem_texto >= 3 and len(paginas_sem_texto) / max(1, total_paginas) > 0.15:
        status_ocr = "ocr_parcial"
    else:
        status_ocr = "ok"

    return autor, titulo, markdown_final, total_paginas, status_ocr, paginas_sem_texto


def _html_para_markdown(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag_ruido in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag_ruido.decompose()

    raiz = soup.body or soup
    blocos: list[str] = []

    def processar_elemento(el: Tag):
        nome = (el.name or "").lower()
        if nome in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            nivel = int(nome[1])
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if txt:
                blocos.append(f"{'#' * nivel} {txt}")
        elif nome == "p":
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if txt:
                blocos.append(txt)
        elif nome == "blockquote":
            txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if txt:
                blocos.append(f"> {txt}")
        elif nome in {"ul", "ol"}:
            for idx, li in enumerate(el.find_all("li", recursive=False), start=1):
                txt = re.sub(r"\s+", " ", li.get_text(" ", strip=True))
                if txt:
                    prefixo = f"{idx}." if nome == "ol" else "-"
                    blocos.append(f"{prefixo} {txt}")
        elif nome in {"div", "section", "article", "main", "body", "span"}:
            filhos_bloco = [
                f for f in el.children
                if isinstance(f, Tag) and (f.name or "").lower()
                in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "blockquote", "ul", "ol", "div", "section", "article", "main"}
            ]
            if filhos_bloco:
                for filho in filhos_bloco:
                    processar_elemento(filho)
            else:
                txt = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
                if txt:
                    blocos.append(txt)

    processar_elemento(raiz)
    if not blocos:
        return limpar_texto_markdown(raiz.get_text("\n"))
    return limpar_texto_markdown("\n\n".join(blocos))


def _decodificar_bytes(dados: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return dados.decode(enc)
        except UnicodeDecodeError:
            continue
    return dados.decode("utf-8", errors="ignore")


def _extrair_epub(caminho: Path) -> tuple[str, str, str, int]:
    titulo_interno = ""
    autor_interno = ""
    secoes_md: list[str] = []

    with zipfile.ZipFile(caminho, "r") as zf:
        nomes_zip = set(zf.namelist())
        caminho_opf = ""

        if "META-INF/container.xml" in nomes_zip:
            container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
            for elem in container_xml.iter():
                if elem.tag.endswith("rootfile") and elem.attrib.get("full-path"):
                    caminho_opf = elem.attrib["full-path"]
                    break

        if not caminho_opf:
            for nome in nomes_zip:
                if nome.lower().endswith(".opf"):
                    caminho_opf = nome
                    break

        arquivos_capitulos: list[str] = []
        if caminho_opf and caminho_opf in nomes_zip:
            opf_root = ET.fromstring(zf.read(caminho_opf))
            opf_dir = posixpath.dirname(caminho_opf)

            for elem in opf_root.iter():
                tag_local = elem.tag.split("}")[-1].lower()
                if tag_local == "title" and not titulo_interno and elem.text:
                    titulo_interno = elem.text.strip()
                elif tag_local == "creator" and not autor_interno and elem.text:
                    autor_interno = elem.text.strip()

            manifest: dict[str, str] = {}
            for elem in opf_root.iter():
                if elem.tag.endswith("item"):
                    item_id = elem.attrib.get("id")
                    href = elem.attrib.get("href")
                    media = elem.attrib.get("media-type", "")
                    if item_id and href and ("html" in media or href.lower().endswith((".xhtml", ".html", ".htm"))):
                        resolvido = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
                        manifest[item_id] = resolvido

            for elem in opf_root.iter():
                if elem.tag.endswith("itemref"):
                    idref = elem.attrib.get("idref")
                    if idref in manifest and manifest[idref] in nomes_zip:
                        arquivos_capitulos.append(manifest[idref])

        if not arquivos_capitulos:
            arquivos_capitulos = sorted(
                n for n in nomes_zip if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for cap_path in arquivos_capitulos:
            raw = zf.read(cap_path)
            html = _decodificar_bytes(raw)
            md = _html_para_markdown(html)
            if len(md) >= 30:
                secoes_md.append(md)

    autor, titulo = combinar_metadados(caminho, titulo_interno, autor_interno)
    return autor, titulo, "\n\n".join(secoes_md), len(secoes_md)


def _extrair_docx(caminho: Path) -> tuple[str, str, str, int]:
    titulo_interno = ""
    autor_interno = ""
    blocos: list[str] = []

    with zipfile.ZipFile(caminho, "r") as zf:
        if "docProps/core.xml" in zf.namelist():
            core = ET.fromstring(zf.read("docProps/core.xml"))
            for elem in core.iter():
                tag = elem.tag.split("}")[-1].lower()
                if tag == "title" and elem.text:
                    titulo_interno = elem.text.strip()
                elif tag == "creator" and elem.text:
                    autor_interno = elem.text.strip()

        doc_xml = ET.fromstring(zf.read("word/document.xml"))
        ns_w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

        for p in doc_xml.iter(f"{ns_w}p"):
            estilo = ""
            p_pr = p.find(f"{ns_w}pPr")
            if p_pr is not None:
                p_style = p_pr.find(f"{ns_w}pStyle")
                if p_style is not None:
                    estilo = p_style.attrib.get(f"{ns_w}val", "").lower()

            textos = [t.text for t in p.iter(f"{ns_w}t") if t.text]
            linha = re.sub(r"\s+", " ", "".join(textos)).strip()
            if not linha:
                continue

            m_head = re.search(r"(?:heading|titulo|título)\s*(\d)", estilo)
            if estilo in {"title", "titulo"}:
                blocos.append(f"# {linha}")
            elif m_head:
                nivel = min(6, max(1, int(m_head.group(1))))
                blocos.append(f"{'#' * nivel} {linha}")
            else:
                blocos.append(linha)

    autor, titulo = combinar_metadados(caminho, titulo_interno, autor_interno)
    md = limpar_texto_markdown("\n\n".join(blocos))
    return autor, titulo, md, 1


def _extrair_html(caminho: Path) -> tuple[str, str, str, int]:
    html = _decodificar_bytes(caminho.read_bytes())
    soup = BeautifulSoup(html, "html.parser")
    titulo_html = soup.title.string.strip() if soup.title and soup.title.string else ""
    meta_autor = soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)})
    autor_html = meta_autor.get("content", "").strip() if meta_autor else ""
    autor, titulo = combinar_metadados(caminho, titulo_html, autor_html)
    md = _html_para_markdown(html)
    return autor, titulo, md, 1


def _extrair_json(caminho: Path) -> tuple[str, str, str, int]:
    bruto = _decodificar_bytes(caminho.read_bytes())
    dados = json.loads(bruto)
    autor, titulo = combinar_metadados(caminho)
    blocos: list[str] = []

    def formatar_item_qa(item: dict) -> str | None:
        chaves = {k.lower(): v for k, v in item.items()}
        num = chaves.get("numero") or chaves.get("questao") or chaves.get("number") or chaves.get("id")
        perg = chaves.get("pergunta") or chaves.get("question")
        resp = chaves.get("resposta") or chaves.get("answer")
        coment = chaves.get("comentario") or chaves.get("comentarios") or chaves.get("comment") or chaves.get("nota")
        cap = chaves.get("capitulo") or chaves.get("chapter")

        if perg or resp:
            partes = []
            if cap:
                partes.append(f"### {cap}")
            cab = f"## Questão {num}" if num is not None else "## Questão"
            partes.append(cab)
            if perg:
                partes.append(f"**Pergunta:** {str(perg).strip()}")
            if resp:
                partes.append(f"**Resposta:** {str(resp).strip()}")
            if coment:
                partes.append(f"**Comentário:** {str(coment).strip()}")
            return "\n\n".join(partes)

        texto = chaves.get("texto") or chaves.get("conteudo") or chaves.get("content") or chaves.get("text")
        if texto:
            subtitulo = chaves.get("titulo") or chaves.get("capitulo") or chaves.get("secao")
            if subtitulo:
                return f"## {subtitulo}\n\n{str(texto).strip()}"
            return str(texto).strip()
        return None

    if isinstance(dados, dict):
        titulo = _metadado_valido(str(dados.get("titulo") or dados.get("title") or "")) or titulo
        autor = _metadado_valido(str(dados.get("autor") or dados.get("author") or "")) or autor
        for chave_lista in ("questoes", "perguntas", "capitulos", "itens", "items", "data", "books"):
            if isinstance(dados.get(chave_lista), list):
                dados = dados[chave_lista]
                break

    if isinstance(dados, list):
        for item in dados:
            if isinstance(item, dict):
                formatado = formatar_item_qa(item)
                if formatado:
                    blocos.append(formatado)
            elif isinstance(item, str) and item.strip():
                blocos.append(item.strip())
    elif isinstance(dados, dict):
        formatado = formatar_item_qa(dados)
        if formatado:
            blocos.append(formatado)
        else:
            blocos.append(json.dumps(dados, ensure_ascii=False, indent=2))

    md = limpar_texto_markdown("\n\n".join(blocos))
    return autor, titulo, md, max(1, len(blocos))


def _extrair_texto_ou_md(caminho: Path) -> tuple[str, str, str, int, dict[str, str]]:
    bruto = _decodificar_bytes(caminho.read_bytes())
    meta_yaml, corpo = ler_markdown_com_frontmatter_texto(bruto)
    autor, titulo = combinar_metadados(
        caminho,
        titulo_interno=meta_yaml.get("titulo"),
        autor_interno=meta_yaml.get("autor"),
    )
    md = limpar_texto_markdown(corpo)
    return autor, titulo, md, 1, meta_yaml


def _escapar_yaml(valor: str) -> str:
    limpo = str(valor).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
    return f'"{limpo}"'


def montar_markdown_com_frontmatter(doc: DocumentoConvertido) -> str:
    linhas_yaml = [
        "---",
        f"titulo: {_escapar_yaml(doc.titulo)}",
        f"autor: {_escapar_yaml(doc.autor)}",
        f"categoria: {_escapar_yaml(doc.categoria)}",
        f"peso_doutrinario: {doc.peso_doutrinario}",
        f"formato_origem: {_escapar_yaml(doc.formato_origem)}",
        f"arquivo_origem: {_escapar_yaml(doc.arquivo_origem)}",
        f"hash_arquivo: {_escapar_yaml(doc.hash_arquivo)}",
        f"paginas: {doc.paginas}",
        f"status_ocr: {_escapar_yaml(doc.status_ocr)}",
        f"convertido_em: {_escapar_yaml(doc.convertido_em)}",
        "---",
        "",
    ]
    return "\n".join(linhas_yaml) + doc.texto_markdown.strip() + "\n"


def ler_markdown_com_frontmatter_texto(conteudo: str) -> tuple[dict[str, str], str]:
    if not conteudo.startswith("---\n") and not conteudo.startswith("---\r\n"):
        return {}, conteudo
    partes = re.split(r"^---\s*$", conteudo, maxsplit=2, flags=re.MULTILINE)
    if len(partes) < 3:
        return {}, conteudo
    cabecalho_raw, corpo = partes[1], partes[2]
    meta: dict[str, str] = {}
    for linha in cabecalho_raw.splitlines():
        if ":" not in linha:
            continue
        chave, valor = linha.split(":", 1)
        chave = chave.strip()
        valor = valor.strip().strip('"').strip("'")
        if chave:
            meta[chave] = valor
    return meta, corpo.lstrip("\r\n")


def refinar_categoria_por_autor(
    autor: str, titulo: str, categoria: str, peso: float
) -> tuple[str, float]:
    autor_slug = slugificar(autor)
    titulo_slug = slugificar(titulo)
    if autor_slug == "allan_kardec":
        if "revista_espirita" in titulo_slug:
            return ("revista_espirita", 0.9)
        return ("codificacao", 1.0)
    if categoria in {"geral", "complementares"}:
        if any(c in autor_slug for c in AUTORES_CLASSICOS):
            return ("classicos", 0.85)
        if (
            autor_slug.startswith("feb")
            or "federacao_espirita" in autor_slug
            or any(
                k in titulo_slug
                for k in ("esde", "eade", "estudo_sistematizado", "estudo_aprofundado")
            )
        ):
            return ("estudos_feb", 0.8)
    return (categoria, peso)


def converter_arquivo(
    caminho: Path,
    usar_pymupdf4llm: bool = False,
    hash_precalculado: str | None = None,
) -> DocumentoConvertido:
    ext = caminho.suffix.lower()
    categoria, peso = inferir_categoria_e_peso(caminho)
    hash_arq = hash_precalculado or calcular_hash_arquivo(caminho)
    agora = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    status_ocr = "nao_aplicavel"
    paginas_sem_texto: list[int] = []

    try:
        if ext == ".pdf":
            autor, titulo, md, paginas, status_ocr, paginas_sem_texto = _extrair_pdf(
                caminho, usar_pymupdf4llm=usar_pymupdf4llm
            )
        elif ext == ".epub":
            autor, titulo, md, paginas = _extrair_epub(caminho)
        elif ext == ".docx":
            autor, titulo, md, paginas = _extrair_docx(caminho)
        elif ext in {".html", ".htm"}:
            autor, titulo, md, paginas = _extrair_html(caminho)
        elif ext == ".json":
            autor, titulo, md, paginas = _extrair_json(caminho)
        elif ext in {".txt", ".md"}:
            autor, titulo, md, paginas, meta_yaml = _extrair_texto_ou_md(caminho)
            if meta_yaml.get("categoria"):
                categoria = meta_yaml["categoria"]
            if meta_yaml.get("peso_doutrinario"):
                try:
                    peso = float(meta_yaml["peso_doutrinario"])
                except ValueError:
                    pass
        else:
            raise ValueError(f"Extensão não suportada: {ext}")

        categoria, peso = refinar_categoria_por_autor(autor, titulo, categoria, peso)

        return DocumentoConvertido(
            titulo=titulo,
            autor=autor,
            categoria=categoria,
            peso_doutrinario=peso,
            formato_origem=ext.lstrip("."),
            arquivo_origem=caminho.name,
            caminho_origem=str(caminho),
            hash_arquivo=hash_arq,
            paginas=paginas,
            caracteres=len(md),
            status_ocr=status_ocr,
            paginas_sem_texto=paginas_sem_texto,
            texto_markdown=md,
            convertido_em=agora,
        )
    except Exception as exc:
        autor_fb, titulo_fb = inferir_autor_e_titulo_por_nome(caminho)
        return DocumentoConvertido(
            titulo=titulo_fb,
            autor=autor_fb,
            categoria=categoria,
            peso_doutrinario=peso,
            formato_origem=ext.lstrip("."),
            arquivo_origem=caminho.name,
            caminho_origem=str(caminho),
            hash_arquivo=hash_arq,
            paginas=0,
            caracteres=0,
            status_ocr="erro",
            convertido_em=agora,
            erro=str(exc),
        )


def salvar_documento_convertido(doc: DocumentoConvertido, pasta_saida: Path) -> Path:
    subpasta = pasta_saida / doc.categoria
    subpasta.mkdir(parents=True, exist_ok=True)
    slug = slugificar(f"{doc.autor}_{doc.titulo}" if doc.autor != "Desconhecido" else doc.titulo)
    destino = subpasta / f"{slug}.md"
    if destino.exists():
        existente = destino.read_text(encoding="utf-8", errors="ignore")
        meta_ex, _ = ler_markdown_com_frontmatter_texto(existente)
        if meta_ex.get("hash_arquivo") and meta_ex.get("hash_arquivo") != doc.hash_arquivo:
            destino = subpasta / f"{slug}_{doc.hash_arquivo[:6]}.md"

    conteudo = montar_markdown_com_frontmatter(doc)
    destino.write_text(conteudo, encoding="utf-8")
    doc.caminho_saida = str(destino)
    return destino


def _worker_converter_e_salvar(
    args: tuple[str, str, str, bool]
) -> dict:
    """Função top-level serializável para execução em ProcessPoolExecutor."""
    caminho_str, hash_arq, pasta_saida_str, usar_pymupdf4llm = args
    caminho = Path(caminho_str)
    pasta_saida = Path(pasta_saida_str)

    doc = converter_arquivo(
        caminho,
        usar_pymupdf4llm=usar_pymupdf4llm,
        hash_precalculado=hash_arq,
    )
    if not doc.erro and doc.status_ocr != "precisa_ocr" and doc.caracteres > 0:
        salvar_documento_convertido(doc, pasta_saida)

    # Retorna resumo sem texto_markdown para não trafegar dezenas de MB entre processos
    resumo = asdict(doc)
    resumo["texto_markdown"] = ""
    return resumo


def listar_arquivos_suportados(origem: Path, incluir_subpastas: bool = True) -> list[Path]:
    if origem.is_file():
        return [origem] if origem.suffix.lower() in EXTENSOES_SUPORTADAS else []
    padrao = "**/*" if incluir_subpastas else "*"
    return sorted(
        p
        for p in origem.glob(padrao)
        if p.is_file() and p.suffix.lower() in EXTENSOES_SUPORTADAS
    )


def salvar_relatorios(
    resultados: list[DocumentoConvertido],
    duplicados: list[str],
    pasta_relatorios: Path,
) -> tuple[Path, Path]:
    pasta_relatorios.mkdir(parents=True, exist_ok=True)

    precisam_ocr = [
        r for r in resultados if r.status_ocr in {"precisa_ocr", "ocr_parcial"}
    ]
    erros = [r for r in resultados if r.erro]

    resumo = {
        "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "totais": {
            "arquivos_processados": len(resultados),
            "convertidos_com_sucesso": sum(
                1 for r in resultados if not r.erro and r.status_ocr != "precisa_ocr" and r.caracteres > 0
            ),
            "duplicados_ignorados": len(duplicados),
            "precisam_ocr": sum(1 for r in resultados if r.status_ocr == "precisa_ocr"),
            "ocr_parcial": sum(1 for r in resultados if r.status_ocr == "ocr_parcial"),
            "erros": len(erros),
            "total_caracteres": sum(r.caracteres for r in resultados),
        },
        "duplicados": duplicados,
        "documentos": [
            {k: v for k, v in asdict(r).items() if k != "texto_markdown"}
            for r in resultados
        ],
    }

    caminho_json = pasta_relatorios / "relatorio_conversao.json"
    caminho_json.write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    caminho_ocr = pasta_relatorios / "pdfs_precisam_ocr.txt"
    linhas_ocr = [
        "# PDFs que precisam de OCR (escaneados ou parcialmente sem texto)",
        f"# Gerado em: {resumo['gerado_em']}",
        "",
    ]
    if not precisam_ocr:
        linhas_ocr.append("Nenhum PDF escaneado detectado neste lote.")
    else:
        for r in precisam_ocr:
            pags = ", ".join(str(p) for p in r.paginas_sem_texto[:20])
            if len(r.paginas_sem_texto) > 20:
                pags += f" ... (+{len(r.paginas_sem_texto) - 20} págs.)"
            linhas_ocr.append(
                f"[{r.status_ocr.upper()}] {r.caminho_origem} "
                f"(págs. sem texto: {len(r.paginas_sem_texto)}/{r.paginas} -> {pags})"
            )

    caminho_ocr.write_text("\n".join(linhas_ocr) + "\n", encoding="utf-8")
    return caminho_json, caminho_ocr


def _carregar_estado_anterior(caminho_estado: Path) -> dict[str, DocumentoConvertido]:
    anteriores: dict[str, DocumentoConvertido] = {}
    if not caminho_estado.exists():
        return anteriores
    for linha in caminho_estado.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not linha.strip():
            continue
        try:
            obj = json.loads(linha)
            h = obj.get("hash_arquivo")
            if not h:
                continue
            # Só reaproveita se não houve erro e (se converteu) o .md ainda existe
            if obj.get("erro"):
                continue
            saida = obj.get("caminho_saida", "")
            if obj.get("status_ocr") != "precisa_ocr" and (not saida or not Path(saida).exists()):
                continue
            anteriores[h] = DocumentoConvertido(**obj)
        except Exception:
            continue
    return anteriores


def converter_lote(
    arquivos: list[Path],
    pasta_saida: Path,
    pasta_relatorios: Path | None = None,
    workers: int = 1,
    retomar: bool = True,
    usar_pymupdf4llm: bool = False,
    log_fn: Callable[[str], None] | None = None,
    progresso_fn: Callable[[int, int], None] | None = None,
    cancelado_fn: Callable[[], bool] | None = None,
) -> tuple[list[DocumentoConvertido], list[str]]:
    resultados: list[DocumentoConvertido] = []
    duplicados: list[str] = []
    hashes_vistos: dict[str, str] = {}
    total = len(arquivos)

    def log(msg: str):
        if log_fn:
            log_fn(msg)

    pasta_saida.mkdir(parents=True, exist_ok=True)
    caminho_estado = (
        pasta_relatorios / "estado_conversao.jsonl" if pasta_relatorios is not None else None
    )
    if pasta_relatorios is not None:
        pasta_relatorios.mkdir(parents=True, exist_ok=True)

    ja_processados = (
        _carregar_estado_anterior(caminho_estado)
        if (retomar and caminho_estado is not None)
        else {}
    )

    # Fase 1: hash + deduplicação + checagem de retomada
    tarefas: list[tuple[str, str, str, bool]] = []
    reaproveitados = 0
    for caminho in arquivos:
        h = calcular_hash_arquivo(caminho)
        if h in hashes_vistos:
            duplicados.append(f"{caminho} (duplicata de {hashes_vistos[h]})")
            continue
        hashes_vistos[h] = str(caminho)

        if h in ja_processados:
            resultados.append(ja_processados[h])
            reaproveitados += 1
            continue

        tarefas.append((str(caminho), h, str(pasta_saida), usar_pymupdf4llm))

    if duplicados or reaproveitados:
        log(
            f"Triagem concluída: {len(tarefas)} a converter | "
            f"{reaproveitados} já convertidos (retomada) | "
            f"{len(duplicados)} duplicado(s) ignorado(s)."
        )

    t0 = time.time()
    processados_agora = 0
    total_tarefas = len(tarefas)

    def registrar_resumo(res_dict: dict, estado_fp):
        nonlocal processados_agora
        doc = DocumentoConvertido(**res_dict)
        resultados.append(doc)
        processados_agora += 1
        if estado_fp is not None:
            estado_fp.write(json.dumps(res_dict, ensure_ascii=False) + "\n")
            if processados_agora % 25 == 0:
                estado_fp.flush()

        feito_global = reaproveitados + len(duplicados) + processados_agora
        if progresso_fn:
            progresso_fn(feito_global, total)

        if workers <= 1:
            if doc.erro:
                log(f"[{processados_agora}/{total_tarefas}] ERRO {doc.arquivo_origem}: {doc.erro}")
            elif doc.status_ocr == "precisa_ocr":
                log(
                    f"[{processados_agora}/{total_tarefas}] AVISO OCR: '{doc.arquivo_origem}' "
                    f"({len(doc.paginas_sem_texto)}/{doc.paginas} págs. sem texto)"
                )
            else:
                log(
                    f"[{processados_agora}/{total_tarefas}] OK {Path(doc.caminho_saida).name} "
                    f"({doc.caracteres:,} chars | {doc.categoria})"
                )
        elif processados_agora % 50 == 0 or processados_agora == total_tarefas:
            dt = max(0.1, time.time() - t0)
            vel = processados_agora / dt
            restante = (total_tarefas - processados_agora) / max(0.01, vel)
            ok_now = sum(1 for r in resultados if not r.erro and r.status_ocr != "precisa_ocr" and r.caracteres > 0)
            ocr_now = sum(1 for r in resultados if r.status_ocr == "precisa_ocr")
            err_now = sum(1 for r in resultados if r.erro)
            log(
                f"Progresso: {processados_agora}/{total_tarefas} "
                f"| OK={ok_now} | OCR={ocr_now} | Erros={err_now} "
                f"| {vel:.1f} livros/s | ETA ~{restante:.0f}s"
            )

    estado_fp = caminho_estado.open("a", encoding="utf-8") if caminho_estado is not None else None
    try:
        if workers > 1 and total_tarefas > 1:
            log(f"Convertendo {total_tarefas} livro(s) em paralelo ({workers} processos)...")
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futuros = {ex.submit(_worker_converter_e_salvar, t): t for t in tarefas}
                for fut in as_completed(futuros):
                    if cancelado_fn and cancelado_fn():
                        log("Conversão cancelada pelo usuário.")
                        break
                    try:
                        res_dict = fut.result()
                    except Exception as exc:
                        c_str, h_arq, _, _ = futuros[fut]
                        p_err = Path(c_str)
                        a_fb, t_fb = inferir_autor_e_titulo_por_nome(p_err)
                        cat_fb, peso_fb = inferir_categoria_e_peso(p_err)
                        res_dict = asdict(
                            DocumentoConvertido(
                                titulo=t_fb,
                                autor=a_fb,
                                categoria=cat_fb,
                                peso_doutrinario=peso_fb,
                                formato_origem=p_err.suffix.lstrip(".").lower(),
                                arquivo_origem=p_err.name,
                                caminho_origem=c_str,
                                hash_arquivo=h_arq,
                                paginas=0,
                                caracteres=0,
                                status_ocr="erro",
                                convertido_em=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                erro=str(exc),
                            )
                        )
                    registrar_resumo(res_dict, estado_fp)
        else:
            for t in tarefas:
                if cancelado_fn and cancelado_fn():
                    log("Conversão cancelada pelo usuário.")
                    break
                res_dict = _worker_converter_e_salvar(t)
                registrar_resumo(res_dict, estado_fp)
    finally:
        if estado_fp is not None:
            estado_fp.flush()
            estado_fp.close()

    if pasta_relatorios is not None:
        c_json, c_ocr = salvar_relatorios(resultados, duplicados, pasta_relatorios)
        log(f"Relatórios salvos em: {c_json.name} e {c_ocr.name}")

    return resultados, duplicados


def main():
    default_workers = max(1, min((os.cpu_count() or 4) - 1, 8))
    parser = argparse.ArgumentParser(
        description="Conversor Universal de Livros Espíritas para Markdown (RAG)."
    )
    parser.add_argument(
        "origem",
        help="Arquivo único ou pasta contendo os livros (.pdf, .epub, .docx, .html, .txt, .md, .json).",
    )
    parser.add_argument(
        "--saida",
        default="./dados/convertidos",
        help="Pasta onde serão salvos os arquivos .md limpos (padrão: ./dados/convertidos).",
    )
    parser.add_argument(
        "--relatorios",
        default="./dados/relatorios",
        help="Pasta para relatórios de conversão e OCR (padrão: ./dados/relatorios).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Número de processos paralelos (padrão: {default_workers}).",
    )
    parser.add_argument(
        "--sem-retomar",
        action="store_true",
        help="Reprocessa todos os arquivos ignorando estado anterior.",
    )
    parser.add_argument(
        "--usar-pymupdf4llm",
        action="store_true",
        help="Usa pymupdf4llm (mais lento; útil para PDFs complexos de múltiplas colunas).",
    )
    parser.add_argument(
        "--sem-subpastas",
        action="store_true",
        help="Não procurar recursivamente em subpastas.",
    )
    args = parser.parse_args()

    origem = Path(args.origem)
    if not origem.exists():
        raise SystemExit(f"Erro: caminho não encontrado -> {origem}")

    arquivos = listar_arquivos_suportados(origem, incluir_subpastas=not args.sem_subpastas)
    if not arquivos:
        raise SystemExit("Nenhum arquivo suportado encontrado.")

    t0 = time.time()
    print(f"Encontrados {len(arquivos)} arquivo(s). Iniciando conversão ({args.workers} workers)...\n", flush=True)
    resultados, duplicados = converter_lote(
        arquivos=arquivos,
        pasta_saida=Path(args.saida),
        pasta_relatorios=Path(args.relatorios),
        workers=max(1, args.workers),
        retomar=not args.sem_retomar,
        usar_pymupdf4llm=args.usar_pymupdf4llm,
        log_fn=lambda msg: print(msg, flush=True),
    )
    ok = sum(1 for r in resultados if not r.erro and r.status_ocr != "precisa_ocr" and r.caracteres > 0)
    ocr = sum(1 for r in resultados if r.status_ocr == "precisa_ocr")
    ocr_parcial = sum(1 for r in resultados if r.status_ocr == "ocr_parcial")
    erros = sum(1 for r in resultados if r.erro)
    print(
        f"\nConcluído em {time.time() - t0:.1f}s: "
        f"{ok} convertido(s), {len(duplicados)} duplicado(s), "
        f"{ocr} precisa(m) OCR, {ocr_parcial} OCR parcial, {erros} erro(s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
