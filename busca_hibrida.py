"""
Motor de Busca Híbrida para o Oráculo Espírita (v2 — Etapa 3).

Combina técnicas modernas de recuperação de informação para alta precisão:
  1. Query Rewriting leve opcional (expansão determinística de sinônimos doutrinários).
  2. Busca Vetorial Semântica (ChromaDB + intfloat/multilingual-e5-small).
  3. Busca Lexical BM25 (SQLite FTS5 com dobra de acentos em português).
  4. Fusão RRF (Reciprocal Rank Fusion) + detecção exata de número de questão
     + boost de hierarquia doutrinária.
  5. Reranker Cross-Encoder opcional (ativado via env USE_RERANKER=true;
     desligado por padrão na VPS para economizar RAM/CPU).
  6. Deduplicação de trechos quase idênticos entre obras diferentes (ex.: O Evangelho
     vs. A Prece Segundo o Evangelho) + diversidade por livro (max_por_livro).
  7. Expansão automática de janela/contexto para questões longas divididas em partes.
"""

from __future__ import annotations

import os
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from embeddings_local import MODELO_EMBEDDING_PADRAO, EmbedderLocalE5

STOPWORDS_PT = {
    "a", "as", "o", "os", "um", "uma", "uns", "umas", "de", "da", "das", "do", "dos",
    "em", "na", "nas", "no", "nos", "por", "pelo", "pela", "pelos", "pelas", "para",
    "com", "sem", "sob", "sobre", "entre", "ate", "que", "qual", "quais", "quem",
    "como", "onde", "quando", "porque", "porquê", "se", "ou", "e", "mas", "nem",
    "ao", "aos", "eu", "tu", "ele", "ela", "nos", "vos", "eles", "elas", "meu",
    "minha", "seu", "sua", "nosso", "nossa", "este", "esta", "esse", "essa", "isso",
    "isto", "aquilo", "ser", "estar", "ter", "haver", "fazer", "dizer", "diz",
    "fala", "falam", "explica", "explicam", "espiritismo", "doutrina", "espirita",
    "segundo", "acerca", "respeito", "significa", "existe", "existem", "pode", "podem",
}

MULTIPLICADOR_DOUTRINARIO: dict[str, float] = {
    "codificacao": 1.25,
    "revista_espirita": 1.12,
    "classicos": 1.06,
    "estudos_feb": 1.03,
    "complementares": 0.96,
    "geral": 0.95,
}

ROTULOS_CATEGORIAS: dict[str, str] = {
    "codificacao": "Codificação (Allan Kardec)",
    "revista_espirita": "Revista Espírita (1858–1869)",
    "classicos": "Obras Clássicas",
    "estudos_feb": "Estudos FEB (ESDE/EADE)",
    "complementares": "Obras Complementares",
    "geral": "Acervo Geral",
}

PESOS_CATEGORIAS: dict[str, float] = {
    "codificacao": 1.0,
    "revista_espirita": 0.9,
    "classicos": 0.85,
    "estudos_feb": 0.8,
    "complementares": 0.75,
    "geral": 0.7,
}

# Expansão leve e determinística de termos populares para vocabulário doutrinário
EXPANSAO_DOUTRINARIA: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(luto|morreu|faleceu|perdeu|perda\b.*querid)", re.I), "perda entes queridos desencarne consolação"),
    (re.compile(r"\b(karma|carma|castigo divino|destino)\b", re.I), "lei de causa e efeito provas expiação justiça divina"),
    (re.compile(r"\b(encosto|espiritos? ruins?|ataque espiritual|obsess[aã]o)\b", re.I), "obsessão fascinação subjugação espíritos imperfeitos"),
    (re.compile(r"\b(anjo da guarda|guia espiritual|mentor)\b", re.I), "espírito protetor anjo de guarda"),
    (re.compile(r"\b(reencarna[cç][aã]o|vidas passadas)\b", re.I), "reencarnação pluralidade das existências"),
    (re.compile(r"\b(suic[ií]dio|tirar a pr[oó]pria vida)\b", re.I), "suicídio lei de conservação desgosto da vida"),
    (re.compile(r"\b(prece|ora[cç][aã]o|rezar)\b", re.I), "prece oração eficácia da prece"),
    (re.compile(r"\b(perisp[ií]rito|corpo espiritual|duplo et[eé]rico)\b", re.I), "perispírito envoltório fluídico"),
    (re.compile(r"\b(mediunidade|m[eé]dium|m[eé]diuns|psicografia)\b", re.I), "mediunidade médiuns manifestações espíritas"),
    (re.compile(r"\b(passe|cura espiritual|fluidoterapia)\b", re.I), "passe fluidos magnetismo ação fluídica"),
    (re.compile(r"\b(umbral|inferno|penas futuras|sofrimento ap[oó]s a morte)\b", re.I), "penas futuras justiça divina estado da alma após a morte"),
]

MODELO_RERANKER_PADRAO = os.environ.get(
    "RERANKER_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)


def _env_bool(nome: str, padrao: bool = False) -> bool:
    val = os.environ.get(nome)
    if val is None:
        return padrao
    return val.strip().lower() in {"1", "true", "yes", "sim", "on"}


def _normalizar_sem_acento(texto: str) -> str:
    return (
        unicodedata.normalize("NFKD", texto)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )


def reescrever_consulta_doutrinaria(pergunta: str) -> str:
    """
    Expande termos coloquiais para termos canônicos da Codificação sem alterar
    o sentido da pergunta. Útil para melhorar o recall na busca híbrida.
    """
    norm = _normalizar_sem_acento(pergunta)
    extras: list[str] = []
    for padrao, termos in EXPANSAO_DOUTRINARIA:
        if padrao.search(pergunta) or padrao.search(norm):
            for palavra in termos.split():
                if _normalizar_sem_acento(palavra) not in norm and palavra not in extras:
                    extras.append(palavra)
    if not extras:
        return pergunta
    return f"{pergunta} {' '.join(extras[:8])}"


def _shingles_texto(texto: str, n: int = 4) -> set[str]:
    palavras = re.findall(r"[a-z]{3,}", _normalizar_sem_acento(texto))
    if len(palavras) < n:
        return set(palavras)
    return {" ".join(palavras[i : i + n]) for i in range(len(palavras) - n + 1)}


def _sobreposicao_textual(a: set[str], b: set[str]) -> float:
    """Mede sobreposição (overlap coefficient + Jaccard) para detectar trechos repetidos."""
    if not a or not b:
        return 0.0
    inter = len(a & b)
    menor = min(len(a), len(b))
    return inter / menor if menor else 0.0


@dataclass
class ResultadoBusca:
    id: str
    livro: str
    autor: str
    categoria: str
    peso_doutrinario: float
    tipo_chunk: str
    capitulo: str
    questao: str
    pagina_inicio: int
    pagina_fim: int
    texto: str
    score_final: float
    rank_vetorial: int | None = None
    rank_bm25: int | None = None
    similaridade_vetorial: float | None = None
    score_reranker: float | None = None
    hash_arquivo: str = ""

    def formatar_citacao(self) -> str:
        partes = [f"{self.livro} — {self.autor}"]
        detalhes = []
        if self.capitulo:
            detalhes.append(self.capitulo)
        if self.questao:
            detalhes.append(f"Questão {self.questao}")
        if self.pagina_inicio > 0:
            if self.pagina_fim > self.pagina_inicio:
                detalhes.append(f"p. {self.pagina_inicio}–{self.pagina_fim}")
            else:
                detalhes.append(f"p. {self.pagina_inicio}")
        if detalhes:
            partes.append("(" + " | ".join(detalhes) + ")")
        return " ".join(partes)


def _montar_query_fts5(pergunta: str) -> str:
    sem_acento = _normalizar_sem_acento(pergunta)
    tokens = re.findall(r"[a-z0-9]{2,}", sem_acento)
    termos = [t for t in tokens if t not in STOPWORDS_PT]
    if not termos:
        termos = tokens
    if not termos:
        return ""

    unicos = list(dict.fromkeys(termos))[:12]
    return " OR ".join(f'"{t}"' for t in unicos)


class BuscadorHibridoEspirita:
    def __init__(
        self,
        pasta_base: Path = Path("./base_vetorial"),
        nome_colecao: str = "biblioteca_espirita",
        modelo_embedding: str = MODELO_EMBEDDING_PADRAO,
        embedder: EmbedderLocalE5 | None = None,
        use_reranker: bool | None = None,
        modelo_reranker: str = MODELO_RERANKER_PADRAO,
        use_query_rewrite: bool | None = None,
    ):
        self.pasta_base = Path(pasta_base)
        self.caminho_sqlite = self.pasta_base / "indice_bm25.sqlite"
        if not self.caminho_sqlite.exists():
            raise FileNotFoundError(
                f"Índice BM25 não encontrado em {self.caminho_sqlite}. "
                "Execute primeiro: python indexar_base.py --escopo nucleo"
            )

        # Somente leitura e seguro para threads do FastAPI
        self.conn = sqlite3.connect(str(self.caminho_sqlite), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA query_only = ON;")

        import chromadb

        self.client = chromadb.PersistentClient(path=str(self.pasta_base))
        self.collection = self.client.get_collection(name=nome_colecao)
        self.embedder = embedder or EmbedderLocalE5(model_name=modelo_embedding)

        self.use_reranker = (
            _env_bool("USE_RERANKER", False) if use_reranker is None else bool(use_reranker)
        )
        self.modelo_reranker = modelo_reranker
        self._reranker = None

        self.use_query_rewrite = (
            _env_bool("USE_QUERY_REWRITE", True)
            if use_query_rewrite is None
            else bool(use_query_rewrite)
        )

    def fechar(self):
        self.conn.close()

    def _obter_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            try:
                self._reranker = CrossEncoder(
                    self.modelo_reranker,
                    device=self.embedder.device,
                    local_files_only=True,
                )
            except Exception:
                self._reranker = CrossEncoder(
                    self.modelo_reranker,
                    device=self.embedder.device,
                )
        return self._reranker

    def estatisticas(self) -> dict:
        total_chunks = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        total_livros = int(self.conn.execute("SELECT COUNT(*) FROM livros_indexados").fetchone()[0])
        livros_por_cat = dict(
            self.conn.execute(
                "SELECT categoria, COUNT(*) FROM livros_indexados GROUP BY categoria"
            ).fetchall()
        )
        chunks_por_cat = dict(
            self.conn.execute(
                "SELECT categoria, COUNT(*) FROM chunks GROUP BY categoria"
            ).fetchall()
        )
        try:
            chroma_chunks = int(self.collection.count())
        except Exception:
            chroma_chunks = total_chunks

        return {
            "total_livros": total_livros,
            "total_chunks": total_chunks,
            "chroma_chunks": chroma_chunks,
            "por_categoria": livros_por_cat,
            "chunks_por_categoria": chunks_por_cat,
        }

    def listar_filtros(self, limite_autores: int = 80) -> dict:
        rows_cat = self.conn.execute(
            """
            SELECT categoria, COUNT(*) AS livros, SUM(qtd_chunks) AS chunks
            FROM livros_indexados
            GROUP BY categoria
            ORDER BY MAX(peso_doutrinario) DESC
            """
        ).fetchall()
        categorias = [
            {
                "id": r["categoria"],
                "rotulo": ROTULOS_CATEGORIAS.get(r["categoria"], r["categoria"]),
                "peso_doutrinario": PESOS_CATEGORIAS.get(r["categoria"], 0.7),
                "livros": int(r["livros"]),
                "chunks": int(r["chunks"] or 0),
            }
            for r in rows_cat
        ]

        rows_aut = self.conn.execute(
            """
            SELECT autor, COUNT(*) AS livros, SUM(qtd_chunks) AS chunks
            FROM livros_indexados
            GROUP BY autor
            ORDER BY livros DESC, chunks DESC
            LIMIT ?
            """,
            (limite_autores,),
        ).fetchall()
        autores = [
            {
                "nome": r["autor"],
                "livros": int(r["livros"]),
                "chunks": int(r["chunks"] or 0),
            }
            for r in rows_aut
        ]
        return {"categorias": categorias, "autores": autores}

    def _resolver_autores_correspondentes(self, filtro_autor: str | None) -> list[str] | None:
        if not filtro_autor or not filtro_autor.strip():
            return None
        alvo = _normalizar_sem_acento(filtro_autor.strip())
        todos = [
            r[0]
            for r in self.conn.execute("SELECT DISTINCT autor FROM livros_indexados").fetchall()
        ]
        casados = [a for a in todos if alvo in _normalizar_sem_acento(a)]
        return casados

    def _buscar_vetorial(
        self,
        consulta: str,
        top_n: int,
        categorias: list[str] | None = None,
        autores_resolvidos: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if autores_resolvidos is not None and len(autores_resolvidos) == 0:
            return []

        q_emb = self.embedder.embed_consulta(consulta)
        condicoes = []
        if categorias:
            if len(categorias) == 1:
                condicoes.append({"categoria": categorias[0]})
            else:
                condicoes.append({"categoria": {"$in": categorias}})
        if autores_resolvidos:
            if len(autores_resolvidos) == 1:
                condicoes.append({"autor": autores_resolvidos[0]})
            else:
                condicoes.append({"autor": {"$in": autores_resolvidos[:50]}})

        where = None
        if len(condicoes) == 1:
            where = condicoes[0]
        elif len(condicoes) > 1:
            where = {"$and": condicoes}

        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_n,
            where=where,
            include=["distances"],
        )
        ids = res["ids"][0] if res.get("ids") else []
        dists = res["distances"][0] if res.get("distances") else []
        return [(doc_id, max(0.0, 1.0 - float(d))) for doc_id, d in zip(ids, dists)]

    def _buscar_bm25(
        self,
        consulta: str,
        top_n: int,
        categorias: list[str] | None = None,
        autores_resolvidos: list[str] | None = None,
    ) -> list[str]:
        if autores_resolvidos is not None and len(autores_resolvidos) == 0:
            return []

        fts_query = _montar_query_fts5(consulta)
        if not fts_query:
            return []

        filtros_sql = ["chunks_fts MATCH ?"]
        params: list = [fts_query]
        precisa_join = bool(categorias or autores_resolvidos)

        if categorias:
            placeholders = ",".join("?" for _ in categorias)
            filtros_sql.append(f"c.categoria IN ({placeholders})")
            params.extend(categorias)
        if autores_resolvidos:
            placeholders = ",".join("?" for _ in autores_resolvidos)
            filtros_sql.append(f"c.autor IN ({placeholders})")
            params.extend(autores_resolvidos)

        params.append(top_n)
        if precisa_join:
            sql = f"""
                SELECT f.id
                FROM chunks_fts f
                JOIN chunks c ON c.id = f.id
                WHERE {' AND '.join(filtros_sql)}
                ORDER BY bm25(chunks_fts, 2.0, 1.0, 2.5, 4.0, 1.0)
                LIMIT ?
            """
        else:
            sql = """
                SELECT id
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY bm25(chunks_fts, 2.0, 1.0, 2.5, 4.0, 1.0)
                LIMIT ?
            """

        try:
            rows = self.conn.execute(sql, params).fetchall()
            return [r["id"] for r in rows]
        except sqlite3.OperationalError:
            return []

    def _buscar_questao_exata(
        self,
        pergunta: str,
        categorias: list[str] | None = None,
        autores_resolvidos: list[str] | None = None,
    ) -> list[str]:
        """Se o usuário perguntar explicitamente por 'questão 459' ou 'q. 459', traz direto."""
        if autores_resolvidos is not None and len(autores_resolvidos) == 0:
            return []
        m = re.search(
            r"\b(?:quest[aã]o|pergunta|q\.?)\s*n?[º°]?\s*(\d{1,4}[a-z]?)\b",
            pergunta,
            re.I,
        )
        if not m:
            return []
        num = m.group(1).lower()
        m_val = re.match(r"^(\d+)", num)
        if m_val and 1800 <= int(m_val.group(1)) <= 2100:
            return []

        # Usa o índice invertido FTS5 em `questao` para busca instantânea (< 5 ms) sem full-table scan
        filtros = ["chunks_fts MATCH ?", "lower(c.questao) = ?"]
        params: list = [f'questao:"{num}"', num]
        if categorias:
            placeholders = ",".join("?" for _ in categorias)
            filtros.append(f"c.categoria IN ({placeholders})")
            params.extend(categorias)
        if autores_resolvidos:
            placeholders = ",".join("?" for _ in autores_resolvidos)
            filtros.append(f"c.autor IN ({placeholders})")
            params.extend(autores_resolvidos)

        rows = self.conn.execute(
            f"""
            SELECT c.id FROM chunks_fts f
            JOIN chunks c ON c.id = f.id
            WHERE {' AND '.join(filtros)}
            ORDER BY c.peso_doutrinario DESC, c.rowid ASC
            LIMIT 4
            """,
            params,
        ).fetchall()
        return [r["id"] for r in rows]

    def _carregar_chunks_por_ids(self, ids: list[str]) -> dict[str, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.conn.execute(
            f"SELECT * FROM chunks WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        return {r["id"]: r for r in rows}

    def _expandir_janela_questao(self, item: ResultadoBusca, limite_chars: int = 2200) -> None:
        """
        Quando uma questão longa foi dividida em partes (ex.: Questão 919 parte 2/6),
        resgata a parte anterior (enunciado da questão) ou próxima parte adjacente da
        mesma obra/questão para devolver contexto completo ao LLM.
        """
        if item.tipo_chunk != "questao" or not item.questao or not item.hash_arquivo:
            return

        m_parte = re.match(r"^\(Questão\s+\S+\s+—\s+parte\s+(\d+)/(\d+)\)", item.texto)
        rows = self.conn.execute(
            """
            SELECT id, texto, pagina_inicio, pagina_fim
            FROM chunks
            WHERE hash_arquivo = ? AND questao = ? AND capitulo = ? AND tipo_chunk = 'questao'
            ORDER BY rowid ASC
            """,
            (item.hash_arquivo, item.questao, item.capitulo),
        ).fetchall()
        if len(rows) <= 1:
            return

        idx_atual = next((i for i, r in enumerate(rows) if r["id"] == item.id), None)
        if idx_atual is None:
            return

        indices_escolhidos = [idx_atual]
        # Se estamos na parte 2+ (não começa no enunciado), inclui a parte 1 (enunciado) ou anterior
        if idx_atual > 0 and m_parte:
            indices_escolhidos.insert(0, idx_atual - 1)
            if idx_atual > 1 and 0 not in indices_escolhidos:
                # Garante também o início do enunciado da questão se couber
                indices_escolhidos.insert(0, 0)
        elif idx_atual + 1 < len(rows):
            indices_escolhidos.append(idx_atual + 1)

        partes_texto: list[str] = []
        p_ini = item.pagina_inicio
        p_fim = item.pagina_fim
        acum = 0
        for idx in indices_escolhidos:
            r = rows[idx]
            txt_limpo = re.sub(r"^\(Questão\s+\S+\s+—\s+parte\s+\d+/\d+\)\s*", "", r["texto"]).strip()
            if acum + len(txt_limpo) > limite_chars and partes_texto:
                break
            partes_texto.append(txt_limpo)
            acum += len(txt_limpo) + 2
            p_ini = min(p_ini, int(r["pagina_inicio"]))
            p_fim = max(p_fim, int(r["pagina_fim"]))

        if len(partes_texto) > 1:
            item.texto = "\n\n".join(partes_texto)
            item.pagina_inicio = p_ini
            item.pagina_fim = p_fim

    def buscar(
        self,
        pergunta: str,
        top_k: int = 8,
        candidatos_por_fonte: int = 40,
        categorias: list[str] | None = None,
        autor: str | None = None,
        peso_vetorial: float = 0.65,
        peso_bm25: float = 0.35,
        usar_boost_doutrinario: bool = True,
        max_por_livro: int = 2,
        k_rrf: int = 60,
        deduplicar_trechos: bool = True,
        limiar_duplicidade: float = 0.52,
        expandir_questao: bool = True,
        usar_reranker: bool | None = None,
        usar_query_rewrite: bool | None = None,
    ) -> list[ResultadoBusca]:
        aplicar_rewrite = self.use_query_rewrite if usar_query_rewrite is None else usar_query_rewrite
        consulta_busca = reescrever_consulta_doutrinaria(pergunta) if aplicar_rewrite else pergunta

        autores_resolvidos = self._resolver_autores_correspondentes(autor)
        if autores_resolvidos is not None and len(autores_resolvidos) == 0:
            return []

        vet_res = self._buscar_vetorial(
            consulta_busca, candidatos_por_fonte, categorias, autores_resolvidos
        )
        bm25_ids = self._buscar_bm25(
            consulta_busca, candidatos_por_fonte, categorias, autores_resolvidos
        )
        exatas_ids = self._buscar_questao_exata(pergunta, categorias, autores_resolvidos)

        rank_vet: dict[str, int] = {}
        sim_vet: dict[str, float] = {}
        for pos, (doc_id, sim) in enumerate(vet_res, start=1):
            rank_vet[doc_id] = pos
            sim_vet[doc_id] = sim

        rank_bm25: dict[str, int] = {
            doc_id: pos for pos, doc_id in enumerate(bm25_ids, start=1)
        }

        todos_ids = list(dict.fromkeys([*exatas_ids, *rank_vet.keys(), *rank_bm25.keys()]))
        mapa_rows = self._carregar_chunks_por_ids(todos_ids)

        candidatos_pontuados: list[ResultadoBusca] = []
        for doc_id in todos_ids:
            row = mapa_rows.get(doc_id)
            if row is None:
                continue

            # Ignora falsos positivos de ano que possam ter sido indexados antes da correção do chunker
            questao_str = str(row["questao"] or "")
            if questao_str:
                m_q = re.match(r"^(\d+)", questao_str)
                if m_q and 1800 <= int(m_q.group(1)) <= 2100:
                    questao_str = ""

            score = 0.0
            rv = rank_vet.get(doc_id)
            rb = rank_bm25.get(doc_id)
            if rv is not None:
                score += peso_vetorial / (k_rrf + rv)
            if rb is not None:
                score += peso_bm25 / (k_rrf + rb)
            if doc_id in exatas_ids:
                score += 0.05

            if usar_boost_doutrinario:
                mult = MULTIPLICADOR_DOUTRINARIO.get(row["categoria"], 1.0)
                score *= mult

            candidatos_pontuados.append(
                ResultadoBusca(
                    id=doc_id,
                    livro=row["livro"],
                    autor=row["autor"],
                    categoria=row["categoria"],
                    peso_doutrinario=float(row["peso_doutrinario"]),
                    tipo_chunk=row["tipo_chunk"],
                    capitulo=row["capitulo"],
                    questao=questao_str,
                    pagina_inicio=int(row["pagina_inicio"]),
                    pagina_fim=int(row["pagina_fim"]),
                    texto=row["texto"],
                    score_final=score,
                    rank_vetorial=rv,
                    rank_bm25=rb,
                    similaridade_vetorial=sim_vet.get(doc_id),
                    hash_arquivo=row["hash_arquivo"],
                )
            )

        candidatos_pontuados.sort(key=lambda r: r.score_final, reverse=True)

        # Reranker Cross-Encoder opcional sobre Top-30 do RRF
        aplicar_reranker = self.use_reranker if usar_reranker is None else usar_reranker
        if aplicar_reranker and candidatos_pontuados:
            top_rerank = candidatos_pontuados[:30]
            try:
                reranker = self._obter_reranker()
                pares = [(pergunta, c.texto[:1200]) for c in top_rerank]
                scores_ce = reranker.predict(pares)
                for cand, s_ce in zip(top_rerank, scores_ce):
                    cand.score_reranker = float(s_ce)
                    mult = (
                        MULTIPLICADOR_DOUTRINARIO.get(cand.categoria, 1.0)
                        if usar_boost_doutrinario
                        else 1.0
                    )
                    bonus_exato = 5.0 if cand.id in exatas_ids else 0.0
                    cand.score_final = (float(s_ce) + bonus_exato) * mult
                candidatos_pontuados = sorted(top_rerank, key=lambda r: r.score_final, reverse=True)
            except Exception:
                # Falha silenciosa graciosa para não derrubar a busca em produção
                pass

        # Seleção final com diversidade por livro + deduplicação de trechos quase idênticos
        selecionados: list[ResultadoBusca] = []
        contagem_livro: Counter[str] = Counter()
        shingles_selecionados: list[set[str]] = []
        questoes_ja_selecionadas: set[tuple[str, str]] = set()

        for item in candidatos_pontuados:
            chave_livro = f"{item.autor}::{item.livro}".lower()
            if max_por_livro > 0 and contagem_livro[chave_livro] >= max_por_livro:
                continue

            # Evita selecionar 2 partes da mesma questão quando a expansão de janela está ligada
            if expandir_questao and item.tipo_chunk == "questao" and item.questao:
                chave_q = (item.hash_arquivo, item.questao)
                if chave_q in questoes_ja_selecionadas:
                    continue

            if deduplicar_trechos:
                sh = _shingles_texto(item.texto)
                eh_repetido = any(
                    _sobreposicao_textual(sh, prev) >= limiar_duplicidade
                    for prev in shingles_selecionados
                )
                if eh_repetido:
                    continue
                shingles_selecionados.append(sh)

            if expandir_questao:
                self._expandir_janela_questao(item)
                if item.tipo_chunk == "questao" and item.questao:
                    questoes_ja_selecionadas.add((item.hash_arquivo, item.questao))

            contagem_livro[chave_livro] += 1
            selecionados.append(item)
            if len(selecionados) >= top_k:
                break

        return selecionados
