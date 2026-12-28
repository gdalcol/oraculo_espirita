"""
Interface gráfica (PySide6) para Conversão e Indexação RAG — Oráculo Espírita.

Integra o conversor universal (PDF via pymupdf4llm, EPUB, DOCX, HTML, TXT, MD, JSON),
relatório automático de PDFs que precisam de OCR, chunking estrutural consciente de
capítulos e questões numeradas (Kardec) e indexação no ChromaDB (padrão local ou
Gemini Embedding multilíngue).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import GoogleGenaiEmbeddingFunction
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from chunking_espirita import criar_chunks_estruturais, criar_chunks_fixos
from conversor_livros import (
    EXTENSOES_SUPORTADAS,
    DocumentoConvertido,
    calcular_hash_arquivo,
    converter_arquivo,
    listar_arquivos_suportados,
    salvar_documento_convertido,
    salvar_relatorios,
    slugificar,
)


class IndexadorWorker(QThread):
    progresso = Signal(int, int)  # (atual, total)
    log = Signal(str)
    concluido = Signal(str)
    erro = Signal(str)

    def __init__(
        self,
        arquivos: list[Path],
        salvar_markdown: bool,
        pasta_convertidos: str,
        pasta_relatorios: str,
        indexar_chroma: bool,
        pasta_chroma: str,
        nome_colecao: str,
        modo_embedding: str,
        salvar_jsonl: bool,
        caminho_jsonl: str,
        modo_chunking: str,
        incluir_cabecalho_ctx: bool,
        tamanho_chunk: int,
        sobreposicao: int,
    ):
        super().__init__()
        self.arquivos = arquivos
        self.salvar_markdown = salvar_markdown
        self.pasta_convertidos = pasta_convertidos
        self.pasta_relatorios = pasta_relatorios
        self.indexar_chroma = indexar_chroma
        self.pasta_chroma = pasta_chroma
        self.nome_colecao = nome_colecao
        self.modo_embedding = modo_embedding
        self.salvar_jsonl = salvar_jsonl
        self.caminho_jsonl = caminho_jsonl
        self.modo_chunking = modo_chunking
        self.incluir_cabecalho_ctx = incluir_cabecalho_ctx
        self.tamanho_chunk = tamanho_chunk
        self.sobreposicao = sobreposicao
        self._cancelado = False

    def cancelar(self):
        self._cancelado = True

    def _criar_colecao(self):
        client = chromadb.PersistentClient(path=self.pasta_chroma)
        if self.modo_embedding == "gemini":
            if not os.environ.get("GEMINI_API_KEY"):
                raise RuntimeError(
                    "Variável de ambiente GEMINI_API_KEY não encontrada. "
                    "Defina-a antes de usar embeddings do Gemini ou selecione o modo local."
                )
            self.log.emit("Embedding selecionado: Gemini (gemini-embedding-001)")
            ef = GoogleGenaiEmbeddingFunction(model_name="gemini-embedding-001")
            return client.get_or_create_collection(
                name=self.nome_colecao,
                embedding_function=ef,
            )
        self.log.emit("Embedding selecionado: Padrão local do ChromaDB")
        return client.get_or_create_collection(name=self.nome_colecao)

    def run(self):
        try:
            collection = None
            if self.indexar_chroma:
                self.log.emit(f"Conectando ao ChromaDB em: {self.pasta_chroma}")
                collection = self._criar_colecao()

            jsonl_file = None
            if self.salvar_jsonl and self.caminho_jsonl:
                Path(self.caminho_jsonl).parent.mkdir(parents=True, exist_ok=True)
                jsonl_file = open(self.caminho_jsonl, "w", encoding="utf-8")
                self.log.emit(f"Exportando JSONL para: {self.caminho_jsonl}")

            total_arquivos = len(self.arquivos)
            total_chunks = 0
            lote_ids: list[str] = []
            lote_docs: list[str] = []
            lote_metas: list[dict] = []

            resultados_conv: list[DocumentoConvertido] = []
            duplicados: list[str] = []
            hashes_vistos: dict[str, str] = {}

            def descarregar_lote():
                if not lote_ids or collection is None:
                    lote_ids.clear()
                    lote_docs.clear()
                    lote_metas.clear()
                    return
                collection.upsert(
                    ids=lote_ids,
                    documents=lote_docs,
                    metadatas=lote_metas,
                )
                lote_ids.clear()
                lote_docs.clear()
                lote_metas.clear()

            for idx_arq, caminho in enumerate(self.arquivos, start=1):
                if self._cancelado:
                    self.log.emit("Processo cancelado pelo usuário.")
                    break

                hash_arq = calcular_hash_arquivo(caminho)
                if hash_arq in hashes_vistos:
                    duplicados.append(f"{caminho} (duplicata de {hashes_vistos[hash_arq]})")
                    self.log.emit(f"[{idx_arq}/{total_arquivos}] Duplicado ignorado: {caminho.name}")
                    self.progresso.emit(idx_arq, total_arquivos)
                    continue
                hashes_vistos[hash_arq] = str(caminho)

                self.log.emit(f"[{idx_arq}/{total_arquivos}] Convertendo: {caminho.name}")
                doc = converter_arquivo(caminho)
                resultados_conv.append(doc)

                if doc.erro:
                    self.log.emit(f"  ERRO ao converter {caminho.name}: {doc.erro}")
                    self.progresso.emit(idx_arq, total_arquivos)
                    continue

                if doc.status_ocr == "precisa_ocr":
                    self.log.emit(
                        f"  AVISO OCR: '{caminho.name}' parece escaneado "
                        f"({len(doc.paginas_sem_texto)}/{doc.paginas} págs. sem texto) — listado no relatório."
                    )
                    self.progresso.emit(idx_arq, total_arquivos)
                    continue

                if self.salvar_markdown and self.pasta_convertidos:
                    destino_md = salvar_documento_convertido(doc, Path(self.pasta_convertidos))
                    self.log.emit(
                        f"  -> Markdown salvo: {destino_md.name} "
                        f"({doc.caracteres:,} chars | cat: {doc.categoria})"
                    )

                if doc.status_ocr == "ocr_parcial":
                    self.log.emit(
                        f"  Aviso: OCR parcial recomendado ({len(doc.paginas_sem_texto)} págs. sem texto)."
                    )

                if not (self.indexar_chroma or jsonl_file):
                    self.progresso.emit(idx_arq, total_arquivos)
                    continue

                if self.modo_chunking == "estrutural":
                    chunks = criar_chunks_estruturais(
                        texto_markdown=doc.texto_markdown,
                        titulo_livro=doc.titulo,
                        autor=doc.autor,
                        tamanho_chunk=self.tamanho_chunk,
                        sobreposicao=self.sobreposicao,
                        incluir_cabecalho_contextual=self.incluir_cabecalho_ctx,
                    )
                else:
                    chunks = criar_chunks_fixos(
                        texto_markdown=doc.texto_markdown,
                        titulo_livro=doc.titulo,
                        autor=doc.autor,
                        tamanho_chunk=self.tamanho_chunk,
                        sobreposicao=self.sobreposicao,
                        incluir_cabecalho_contextual=self.incluir_cabecalho_ctx,
                    )

                slug_doc = slugificar(doc.titulo)[:40]
                for c_idx, ch in enumerate(chunks):
                    doc_id = f"{slug_doc}_{doc.hash_arquivo[:8]}_c{c_idx}"
                    meta = {
                        "livro": doc.titulo,
                        "autor": doc.autor,
                        "categoria": doc.categoria,
                        "peso_doutrinario": doc.peso_doutrinario,
                        "arquivo": doc.arquivo_origem,
                        "formato": doc.formato_origem,
                        "tipo_chunk": ch.tipo_chunk,
                        "capitulo": ch.capitulo,
                        "questao": ch.questao,
                        "pagina_inicio": ch.pagina_inicio,
                        "pagina_fim": ch.pagina_fim,
                    }
                    if collection is not None:
                        lote_ids.append(doc_id)
                        lote_docs.append(ch.texto_para_embedding)
                        lote_metas.append(meta)
                        if len(lote_ids) >= 100:
                            descarregar_lote()

                    if jsonl_file:
                        jsonl_file.write(
                            json.dumps(
                                {
                                    "id": doc_id,
                                    "texto": ch.texto,
                                    "texto_para_embedding": ch.texto_para_embedding,
                                    **meta,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    total_chunks += 1

                qtd_q = sum(1 for c in chunks if c.tipo_chunk == "questao")
                extra_q = f" ({qtd_q} questões Q&A)" if qtd_q else ""
                self.log.emit(f"  -> {len(chunks)} trecho(s) preparado(s){extra_q}.")
                self.progresso.emit(idx_arq, total_arquivos)

            descarregar_lote()
            if jsonl_file:
                jsonl_file.close()

            if self.pasta_relatorios:
                c_json, c_ocr = salvar_relatorios(
                    resultados_conv, duplicados, Path(self.pasta_relatorios)
                )
                self.log.emit(f"Relatórios salvos: {c_json} e {c_ocr}")

            convertidos_ok = sum(
                1 for r in resultados_conv if not r.erro and r.status_ocr != "precisa_ocr"
            )
            precisam_ocr = sum(
                1 for r in resultados_conv if r.status_ocr in {"precisa_ocr", "ocr_parcial"}
            )
            status = "Cancelado" if self._cancelado else "Concluído"
            partes_resumo = [
                f"{status}: {convertidos_ok} documento(s) convertido(s)",
                f"{len(duplicados)} duplicado(s)",
                f"{precisam_ocr} alerta(s) OCR",
            ]
            if self.indexar_chroma or self.salvar_jsonl:
                partes_resumo.append(f"{total_chunks} trecho(s) gerados")
            self.concluido.emit(" | ".join(partes_resumo) + ".")
        except Exception as e:
            self.erro.emit(str(e))


class JanelaIndexador(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Conversor e Indexador RAG — Biblioteca Espírita")
        self.resize(800, 680)
        self.worker: IndexadorWorker | None = None

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # --- Grupo 1: Origem dos arquivos ---
        grupo_origem = QGroupBox("1. Origem dos livros / materiais")
        layout_origem = QVBoxLayout(grupo_origem)

        linha_origem = QHBoxLayout()
        self.input_origem = QLineEdit("./dados/brutos")
        self.input_origem.setPlaceholderText(
            "Selecione um arquivo (.pdf, .epub, .docx, .html, .txt, .md, .json) ou uma pasta..."
        )
        btn_arquivo = QPushButton("Selecionar Arquivo")
        btn_pasta = QPushButton("Selecionar Pasta")
        btn_arquivo.clicked.connect(self.escolher_arquivo)
        btn_pasta.clicked.connect(self.escolher_pasta)

        linha_origem.addWidget(self.input_origem)
        linha_origem.addWidget(btn_arquivo)
        linha_origem.addWidget(btn_pasta)
        layout_origem.addLayout(linha_origem)

        self.chk_subpastas = QCheckBox(
            "Incluir subpastas (recomendado: usa 01_codificacao, 02_revista_espirita, etc. como categoria)"
        )
        self.chk_subpastas.setChecked(True)
        layout_origem.addWidget(self.chk_subpastas)
        layout.addWidget(grupo_origem)

        # --- Grupo 2: Conversão para Markdown e Relatório OCR ---
        grupo_conv = QGroupBox("2. Conversão universal (Markdown limpo + detecção de OCR)")
        form_conv = QFormLayout(grupo_conv)

        linha_md = QHBoxLayout()
        self.chk_salvar_md = QCheckBox("Salvar Markdown:")
        self.chk_salvar_md.setChecked(True)
        self.input_convertidos = QLineEdit("./dados/convertidos")
        btn_conv = QPushButton("...")
        btn_conv.setFixedWidth(40)
        btn_conv.clicked.connect(lambda: self._escolher_pasta_para(self.input_convertidos))
        self.chk_salvar_md.toggled.connect(self.input_convertidos.setEnabled)
        linha_md.addWidget(self.chk_salvar_md)
        linha_md.addWidget(self.input_convertidos)
        linha_md.addWidget(btn_conv)
        form_conv.addRow("Acervo convertido:", linha_md)

        self.input_relatorios = QLineEdit("./dados/relatorios")
        form_conv.addRow("Pasta de relatórios OCR:", self.input_relatorios)
        layout.addWidget(grupo_conv)

        # --- Grupo 3: Chunking e Indexação RAG ---
        grupo_rag = QGroupBox("3. Chunking estrutural e Indexação RAG (opcional)")
        form_rag = QFormLayout(grupo_rag)

        self.chk_indexar_chroma = QCheckBox("Indexar na base vetorial (ChromaDB)")
        self.chk_indexar_chroma.setChecked(True)
        form_rag.addRow(self.chk_indexar_chroma)

        linha_chroma = QHBoxLayout()
        self.input_chroma = QLineEdit("./base_vetorial")
        btn_chroma = QPushButton("...")
        btn_chroma.setFixedWidth(40)
        btn_chroma.clicked.connect(lambda: self._escolher_pasta_para(self.input_chroma))
        linha_chroma.addWidget(self.input_chroma)
        linha_chroma.addWidget(btn_chroma)
        form_rag.addRow("Pasta ChromaDB:", linha_chroma)

        self.input_colecao = QLineEdit("biblioteca_espirita")
        form_rag.addRow("Nome da coleção:", self.input_colecao)

        self.combo_embedding = QComboBox()
        self.combo_embedding.addItem("Padrão local ChromaDB (rápido p/ testes)", "local")
        self.combo_embedding.addItem(
            "Gemini gemini-embedding-001 (ótimo p/ português — requer GEMINI_API_KEY)",
            "gemini",
        )
        form_rag.addRow("Modelo de embedding:", self.combo_embedding)

        self.chk_indexar_chroma.toggled.connect(self.input_chroma.setEnabled)
        self.chk_indexar_chroma.toggled.connect(self.input_colecao.setEnabled)
        self.chk_indexar_chroma.toggled.connect(self.combo_embedding.setEnabled)

        linha_jsonl = QHBoxLayout()
        self.chk_jsonl = QCheckBox("Salvar JSONL:")
        self.chk_jsonl.setChecked(True)
        self.input_jsonl = QLineEdit("./dados/base_limpa.jsonl")
        self.chk_jsonl.toggled.connect(self.input_jsonl.setEnabled)
        linha_jsonl.addWidget(self.chk_jsonl)
        linha_jsonl.addWidget(self.input_jsonl)
        form_rag.addRow("Exportação JSONL:", linha_jsonl)

        self.combo_chunking = QComboBox()
        self.combo_chunking.addItem(
            "Estrutural automático (Capítulos + Questões Kardec Q&A)", "estrutural"
        )
        self.combo_chunking.addItem("Janela fixa de caracteres (clássico)", "fixo")
        form_rag.addRow("Estratégia de chunking:", self.combo_chunking)

        self.chk_cabecalho_ctx = QCheckBox(
            "Prefixar contexto ([Obra | Autor | Seção | Questão]) no texto indexado"
        )
        self.chk_cabecalho_ctx.setChecked(True)
        form_rag.addRow(self.chk_cabecalho_ctx)

        linha_chunk = QHBoxLayout()
        self.spin_chunk = QSpinBox()
        self.spin_chunk.setRange(200, 4000)
        self.spin_chunk.setValue(1000)
        self.spin_chunk.setSingleStep(100)

        self.spin_overlap = QSpinBox()
        self.spin_overlap.setRange(0, 1000)
        self.spin_overlap.setValue(150)
        self.spin_overlap.setSingleStep(50)

        linha_chunk.addWidget(QLabel("Tamanho alvo (chars):"))
        linha_chunk.addWidget(self.spin_chunk)
        linha_chunk.addSpacing(16)
        linha_chunk.addWidget(QLabel("Sobreposição:"))
        linha_chunk.addWidget(self.spin_overlap)
        linha_chunk.addStretch()
        form_rag.addRow("Parâmetros:", linha_chunk)

        layout.addWidget(grupo_rag)

        # --- Botões de ação e progresso ---
        linha_acoes = QHBoxLayout()
        self.btn_iniciar = QPushButton("Executar Pipeline (Converter / Indexar)")
        self.btn_cancelar = QPushButton("Cancelar")
        self.btn_cancelar.setEnabled(False)
        self.btn_iniciar.clicked.connect(self.iniciar_processamento)
        self.btn_cancelar.clicked.connect(self.cancelar_processamento)
        linha_acoes.addWidget(self.btn_iniciar)
        linha_acoes.addWidget(self.btn_cancelar)
        layout.addLayout(linha_acoes)

        self.barra_progresso = QProgressBar()
        self.barra_progresso.setValue(0)
        layout.addWidget(self.barra_progresso)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        layout.addWidget(self.log_view)

    def _escolher_pasta_para(self, campo: QLineEdit):
        pasta = QFileDialog.getExistingDirectory(self, "Selecionar pasta")
        if pasta:
            campo.setText(pasta)

    def escolher_arquivo(self):
        filtros = " ".join(f"*{ext}" for ext in sorted(EXTENSOES_SUPORTADAS))
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar livro ou material",
            "",
            f"Documentos suportados ({filtros});;Todos os arquivos (*.*)",
        )
        if caminho:
            self.input_origem.setText(caminho)

    def escolher_pasta(self):
        pasta = QFileDialog.getExistingDirectory(
            self, "Selecionar pasta com livros / materiais"
        )
        if pasta:
            self.input_origem.setText(pasta)

    def iniciar_processamento(self):
        origem_str = self.input_origem.text().strip()
        if not origem_str:
            QMessageBox.warning(
                self, "Atenção", "Selecione um arquivo ou diretório primeiro."
            )
            return

        origem = Path(origem_str)
        if not origem.exists():
            QMessageBox.warning(self, "Atenção", f"O caminho não existe:\n{origem}")
            return

        arquivos = listar_arquivos_suportados(origem, self.chk_subpastas.isChecked())
        if not arquivos:
            QMessageBox.information(
                self,
                "Nenhum arquivo",
                "Nenhum arquivo suportado (.pdf, .epub, .docx, .html, .txt, .md, .json) encontrado.",
            )
            return

        if self.spin_overlap.value() >= self.spin_chunk.value():
            QMessageBox.warning(
                self,
                "Parâmetro inválido",
                "A sobreposição deve ser menor que o tamanho do chunk.",
            )
            return

        if not (
            self.chk_salvar_md.isChecked()
            or self.chk_indexar_chroma.isChecked()
            or self.chk_jsonl.isChecked()
        ):
            QMessageBox.warning(
                self,
                "Nenhuma saída selecionada",
                "Marque pelo menos uma opção: Salvar Markdown, Indexar ChromaDB ou Salvar JSONL.",
            )
            return

        self.log_view.clear()
        self.log_view.appendPlainText(f"{len(arquivos)} arquivo(s) encontrado(s).")
        self.barra_progresso.setRange(0, len(arquivos))
        self.barra_progresso.setValue(0)
        self.btn_iniciar.setEnabled(False)
        self.btn_cancelar.setEnabled(True)

        self.worker = IndexadorWorker(
            arquivos=arquivos,
            salvar_markdown=self.chk_salvar_md.isChecked(),
            pasta_convertidos=self.input_convertidos.text().strip(),
            pasta_relatorios=self.input_relatorios.text().strip(),
            indexar_chroma=self.chk_indexar_chroma.isChecked(),
            pasta_chroma=self.input_chroma.text().strip() or "./base_vetorial",
            nome_colecao=self.input_colecao.text().strip() or "biblioteca_espirita",
            modo_embedding=self.combo_embedding.currentData(),
            salvar_jsonl=self.chk_jsonl.isChecked(),
            caminho_jsonl=self.input_jsonl.text().strip(),
            modo_chunking=self.combo_chunking.currentData(),
            incluir_cabecalho_ctx=self.chk_cabecalho_ctx.isChecked(),
            tamanho_chunk=self.spin_chunk.value(),
            sobreposicao=self.spin_overlap.value(),
        )
        self.worker.progresso.connect(lambda a, t: self.barra_progresso.setValue(a))
        self.worker.log.connect(self.log_view.appendPlainText)
        self.worker.concluido.connect(self.ao_concluir)
        self.worker.erro.connect(self.ao_erro)
        self.worker.start()

    def cancelar_processamento(self):
        if self.worker:
            self.worker.cancelar()
            self.btn_cancelar.setEnabled(False)

    def ao_concluir(self, mensagem: str):
        self.log_view.appendPlainText(f"\n{mensagem}")
        self.btn_iniciar.setEnabled(True)
        self.btn_cancelar.setEnabled(False)
        QMessageBox.information(self, "Finalizado", mensagem)

    def ao_erro(self, erro: str):
        self.log_view.appendPlainText(f"\nERRO: {erro}")
        self.btn_iniciar.setEnabled(True)
        self.btn_cancelar.setEnabled(False)
        QMessageBox.critical(self, "Erro no processamento", erro)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    janela = JanelaIndexador()
    janela.show()
    sys.exit(app.exec())
