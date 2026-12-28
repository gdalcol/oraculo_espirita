"""
Indexador Híbrido em Lote (ChromaDB Vetorial em GPU + SQLite FTS5 BM25).

Lê os livros limpos e deduplicados em dados/convertidos/, aplica chunking
estrutural consciente de capítulos e questões numeradas (O Livro dos Espíritos),
gera embeddings multilíngues em português localmente na RTX 3050 e grava os
trechos simultaneamente em:
  1. ChromaDB (busca semântica vetorial por cosseno)
  2. SQLite FTS5 (busca lexical BM25 com dobra de acentos em português)

Suporta retomada automática: se rodar primeiro `--escopo nucleo` (222 livros)
e depois `--escopo tudo` (2.766 livros), pula automaticamente os já indexados!

Exemplos:
    python indexar_base.py --escopo nucleo
    python indexar_base.py --escopo tudo
    python indexar_base.py --escopo codificacao
"""

from __future__ import annotations

import argparse
import signal
import sqlite3
import time
from pathlib import Path

import chromadb

from chunking_espirita import criar_chunks_estruturais
from conversor_livros import ler_markdown_com_frontmatter_texto, slugificar
from embeddings_local import MODELO_EMBEDDING_PADRAO, EmbedderLocalE5

ESCOPOS: dict[str, list[str]] = {
    "codificacao": ["codificacao"],
    "nucleo": ["codificacao", "revista_espirita", "classicos", "estudos_feb"],
    "tudo": [
        "codificacao",
        "revista_espirita",
        "classicos",
        "estudos_feb",
        "complementares",
        "geral",
    ],
}


def inicializar_sqlite_bm25(caminho_db: Path) -> sqlite3.Connection:
    caminho_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(caminho_db))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS livros_indexados (
            hash_arquivo TEXT PRIMARY KEY,
            arquivo_md TEXT NOT NULL,
            titulo TEXT NOT NULL,
            autor TEXT NOT NULL,
            categoria TEXT NOT NULL,
            peso_doutrinario REAL NOT NULL,
            qtd_chunks INTEGER NOT NULL,
            modelo_embedding TEXT NOT NULL,
            indexado_em TEXT NOT NULL DEFAULT (datetime('now'))
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            hash_arquivo TEXT NOT NULL,
            livro TEXT NOT NULL,
            autor TEXT NOT NULL,
            categoria TEXT NOT NULL,
            peso_doutrinario REAL NOT NULL,
            tipo_chunk TEXT NOT NULL,
            capitulo TEXT NOT NULL,
            questao TEXT NOT NULL,
            pagina_inicio INTEGER NOT NULL,
            pagina_fim INTEGER NOT NULL,
            texto TEXT NOT NULL,
            texto_contextual TEXT NOT NULL
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_cat ON chunks(categoria);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(hash_arquivo);")

    # Tabela virtual FTS5 com remoção de acentos para português ("perispirito" == "perispírito")
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            id UNINDEXED,
            livro,
            autor,
            capitulo,
            questao,
            texto,
            tokenize='unicode61 remove_diacritics 2'
        )
        """
    )
    conn.commit()
    return conn


def listar_mds_por_escopo(pasta_convertidos: Path, escopo: str) -> list[Path]:
    categorias = ESCOPOS[escopo]
    arquivos: list[Path] = []
    for cat in categorias:
        sub = pasta_convertidos / cat
        if sub.exists():
            arquivos.extend(sorted(sub.glob("*.md")))
    return arquivos


def indexar_escopo(
    pasta_convertidos: Path,
    pasta_base: Path,
    nome_colecao: str,
    escopo: str,
    modelo_embedding: str,
    tamanho_chunk: int = 1000,
    sobreposicao: int = 150,
    batch_embed: int | None = None,
    lote_upsert: int = 2048,
    reindexar: bool = False,
):
    arquivos = listar_mds_por_escopo(pasta_convertidos, escopo)
    if not arquivos:
        raise SystemExit(
            f"Nenhum arquivo .md encontrado em {pasta_convertidos} para escopo '{escopo}'."
        )

    pasta_base.mkdir(parents=True, exist_ok=True)
    caminho_sqlite = pasta_base / "indice_bm25.sqlite"
    conn = inicializar_sqlite_bm25(caminho_sqlite)

    ja_indexados = set()
    if not reindexar:
        rows = conn.execute(
            "SELECT hash_arquivo FROM livros_indexados WHERE modelo_embedding = ?",
            (modelo_embedding,),
        ).fetchall()
        ja_indexados = {r[0] for r in rows}

    # Pré-filtra livros pendentes
    pendentes: list[tuple[Path, dict[str, str], str]] = []
    pulados = 0
    for p in arquivos:
        bruto = p.read_text(encoding="utf-8", errors="ignore")
        meta, corpo = ler_markdown_com_frontmatter_texto(bruto)
        h = meta.get("hash_arquivo") or slugificar(p.stem)
        if h in ja_indexados:
            pulados += 1
            continue
        pendentes.append((p, meta, corpo))

    print(
        f"Escopo '{escopo}': {len(arquivos)} livro(s) encontrados | "
        f"{pulados} já indexados (retomada) | {len(pendentes)} a indexar.",
        flush=True,
    )
    if not pendentes:
        print("Nada a indexar — base já está atualizada!", flush=True)
        conn.close()
        return

    print(f"Carregando modelo de embedding local: {modelo_embedding}...", flush=True)
    embedder = EmbedderLocalE5(model_name=modelo_embedding, batch_size=batch_embed)
    print(
        f"Embedder pronto em {embedder.device.upper()} "
        f"(dim={embedder.dimensao}, batch={embedder.batch_size}).",
        flush=True,
    )

    client = chromadb.PersistentClient(path=str(pasta_base))
    collection = client.get_or_create_collection(
        name=nome_colecao,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": modelo_embedding,
        },
    )

    t0 = time.time()
    total_chunks_novos = 0
    total_livros = len(pendentes)
    parar_solicitado = False

    def _tratar_interrupcao(signum, frame):
        nonlocal parar_solicitado
        parar_solicitado = True
        print("\n[Aviso] Parada solicitada — concluindo o livro atual com segurança antes de sair...", flush=True)

    signal.signal(signal.SIGINT, _tratar_interrupcao)

    for idx_livro, (md_path, meta, corpo) in enumerate(pendentes, start=1):
        if parar_solicitado:
            break
        titulo = meta.get("titulo") or md_path.stem
        autor = meta.get("autor") or "Desconhecido"
        categoria = meta.get("categoria") or md_path.parent.name
        try:
            peso = float(meta.get("peso_doutrinario", "0.75"))
        except ValueError:
            peso = 0.75
        h = meta.get("hash_arquivo") or slugificar(md_path.stem)

        chunks = criar_chunks_estruturais(
            texto_markdown=corpo,
            titulo_livro=titulo,
            autor=autor,
            tamanho_chunk=tamanho_chunk,
            sobreposicao=sobreposicao,
            incluir_cabecalho_contextual=True,
        )
        if not chunks:
            continue

        # Se estiver reindexando o mesmo livro, limpa entradas antigas no SQLite FTS5
        if reindexar:
            ids_antigos = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM chunks WHERE hash_arquivo = ?", (h,)
                ).fetchall()
            ]
            if ids_antigos:
                conn.executemany("DELETE FROM chunks_fts WHERE id = ?", [(i,) for i in ids_antigos])
                conn.execute("DELETE FROM chunks WHERE hash_arquivo = ?", (h,))

        slug_doc = slugificar(titulo)[:36]
        ids_livro: list[str] = []
        docs_emb: list[str] = []
        metas_chroma: list[dict] = []
        rows_chunks: list[tuple] = []
        rows_fts: list[tuple] = []

        for c_idx, ch in enumerate(chunks):
            doc_id = f"{slug_doc}_{h[:8]}_c{c_idx}"
            ids_livro.append(doc_id)
            docs_emb.append(ch.texto_para_embedding)
            metas_chroma.append(
                {
                    "livro": titulo,
                    "autor": autor,
                    "categoria": categoria,
                    "peso_doutrinario": peso,
                    "tipo_chunk": ch.tipo_chunk,
                    "capitulo": ch.capitulo[:200],
                    "questao": ch.questao[:20],
                    "pagina_inicio": ch.pagina_inicio,
                    "pagina_fim": ch.pagina_fim,
                }
            )
            rows_chunks.append(
                (
                    doc_id,
                    h,
                    titulo,
                    autor,
                    categoria,
                    peso,
                    ch.tipo_chunk,
                    ch.capitulo[:200],
                    ch.questao[:20],
                    ch.pagina_inicio,
                    ch.pagina_fim,
                    ch.texto,
                    ch.texto_para_embedding,
                )
            )
            rows_fts.append(
                (
                    doc_id,
                    titulo,
                    autor,
                    ch.capitulo[:200],
                    ch.questao[:20],
                    ch.texto,
                )
            )

        # Gera embeddings na GPU e faz upsert em blocos
        for inicio in range(0, len(ids_livro), lote_upsert):
            fim = inicio + lote_upsert
            embs = embedder.embed_documentos(docs_emb[inicio:fim], mostrar_progresso=False)
            collection.upsert(
                ids=ids_livro[inicio:fim],
                embeddings=embs,
                documents=docs_emb[inicio:fim],
                metadatas=metas_chroma[inicio:fim],
            )

        # Grava no SQLite + FTS5 BM25 em uma transação atômica por livro
        with conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    id, hash_arquivo, livro, autor, categoria, peso_doutrinario,
                    tipo_chunk, capitulo, questao, pagina_inicio, pagina_fim,
                    texto, texto_contextual
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_chunks,
            )
            conn.executemany(
                """
                INSERT INTO chunks_fts (id, livro, autor, capitulo, questao, texto)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows_fts,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO livros_indexados (
                    hash_arquivo, arquivo_md, titulo, autor, categoria,
                    peso_doutrinario, qtd_chunks, modelo_embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (h, str(md_path), titulo, autor, categoria, peso, len(chunks), modelo_embedding),
            )

        total_chunks_novos += len(chunks)
        if idx_livro % 5 == 0 or idx_livro == total_livros:
            dt = max(0.1, time.time() - t0)
            vel_ch = total_chunks_novos / dt
            vel_lv = idx_livro / dt
            eta = (total_livros - idx_livro) / max(0.01, vel_lv)
            print(
                f"  [{idx_livro:4d}/{total_livros}] +{total_chunks_novos:,} chunks "
                f"| {vel_ch:,.0f} chunks/s | último: {titulo[:42]} ({categoria}) | ETA ~{eta:.0f}s",
                flush=True,
            )

    total_db = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    total_livros_db = conn.execute("SELECT COUNT(*) FROM livros_indexados").fetchone()[0]
    conn.close()

    print(
        f"\nIndexação concluída em {time.time() - t0:.1f}s!\n"
        f"  Novos chunks nesta execução: {total_chunks_novos:,}\n"
        f"  Total acumulado na base: {total_db:,} chunks de {total_livros_db:,} livro(s)\n"
        f"  ChromaDB: {pasta_base} (coleção '{nome_colecao}')\n"
        f"  SQLite BM25: {caminho_sqlite}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Indexador Híbrido (GPU Vetorial + SQLite FTS5 BM25) — Oráculo Espírita."
    )
    parser.add_argument(
        "--escopo",
        choices=list(ESCOPOS.keys()),
        default="nucleo",
        help="codificacao (15 livros), nucleo (222 livros) ou tudo (2.766 livros).",
    )
    parser.add_argument("--convertidos", default="./dados/convertidos")
    parser.add_argument("--base", default="./base_vetorial")
    parser.add_argument("--colecao", default="biblioteca_espirita")
    parser.add_argument("--modelo", default=MODELO_EMBEDDING_PADRAO)
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--reindexar", action="store_true")
    args = parser.parse_args()

    indexar_escopo(
        pasta_convertidos=Path(args.convertidos),
        pasta_base=Path(args.base),
        nome_colecao=args.colecao,
        escopo=args.escopo,
        modelo_embedding=args.modelo,
        tamanho_chunk=args.chunk,
        sobreposicao=args.overlap,
        batch_embed=args.batch,
        reindexar=args.reindexar,
    )


if __name__ == "__main__":
    main()
