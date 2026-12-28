"""
Embeddings locais multilíngues para português acelerados em GPU (CUDA FP16)
ou em modo CPU leve para produção em VPS sem GPU.

Usa por padrão `intfloat/multilingual-e5-small` (384 dimensões, excelente em
português, ~470 MB, compacto no disco e rápido tanto em GPU quanto em CPU).

Variáveis de ambiente suportadas:
  - EMBEDDING_MODEL   : nome/caminho do modelo (padrão: intfloat/multilingual-e5-small)
  - EMBEDDING_DEVICE  : "auto" (padrão), "cpu" ou "cuda"
  - FORCE_CPU         : "true"/"1" força execução em CPU mesmo se houver GPU
  - EMBEDDING_THREADS : limita threads CPU do PyTorch em VPS (ex.: "2" ou "4")

Detalhe fundamental de RAG com a família E5:
  - Documentos indexados DEVEM levar o prefixo "passage: "
  - Perguntas de busca DEVEM levar o prefixo "query: "
  - Vetores normalizados (L2) para similaridade por cosseno.
"""

from __future__ import annotations

import os
from typing import Sequence

MODELO_EMBEDDING_PADRAO = os.environ.get(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)


def _env_bool(nome: str, padrao: bool = False) -> bool:
    val = os.environ.get(nome)
    if val is None:
        return padrao
    return val.strip().lower() in {"1", "true", "yes", "sim", "on"}


def detectar_dispositivo(preferencia: str | None = None) -> str:
    if _env_bool("FORCE_CPU", False):
        return "cpu"

    pref = (preferencia or os.environ.get("EMBEDDING_DEVICE") or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"

    import torch

    if pref == "cuda":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


class EmbedderLocalE5:
    """Wrapper didático e eficiente para embeddings assimétricos E5 em GPU/CPU."""

    def __init__(
        self,
        model_name: str = MODELO_EMBEDDING_PADRAO,
        device: str | None = None,
        batch_size: int | None = None,
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self._torch = torch
        self.model_name = model_name
        self.device = detectar_dispositivo(device)
        self.usar_prefixos_e5 = "e5" in model_name.lower()
        self.batch_size = batch_size or (128 if self.device == "cuda" else 16)

        # Reduz ruído de logs de tokenizers/HF no Windows e em containers Linux
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

        # Em produção CPU (VPS), permite limitar threads para evitar contenção
        if self.device == "cpu":
            threads_env = os.environ.get("EMBEDDING_THREADS")
            if threads_env and threads_env.isdigit() and int(threads_env) > 0:
                self._torch.set_num_threads(int(threads_env))

        # Tenta carregar direto do cache local (rápido e sem acesso à rede)
        try:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                local_files_only=True,
            )
        except Exception:
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

        if self.device == "cuda":
            self.model.half()

        # 1.000 chars em português ≈ 220–260 tokens; 384 cobre 100% dos chunks com ótima folga
        self.model.max_seq_length = 384

    @property
    def dimensao(self) -> int:
        if hasattr(self.model, "get_embedding_dimension"):
            return int(self.model.get_embedding_dimension())
        return int(self.model.get_sentence_embedding_dimension())

    def embed_documentos(
        self,
        textos: Sequence[str],
        mostrar_progresso: bool = False,
    ) -> list[list[float]]:
        if not textos:
            return []
        preparados = (
            [f"passage: {t}" for t in textos] if self.usar_prefixos_e5 else list(textos)
        )
        with self._torch.inference_mode():
            vetores = self.model.encode(
                preparados,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=mostrar_progresso,
            )
        return vetores.astype("float32").tolist()

    def embed_consulta(self, consulta: str) -> list[float]:
        texto = f"query: {consulta}" if self.usar_prefixos_e5 else consulta
        with self._torch.inference_mode():
            vetor = self.model.encode(
                [texto],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return vetor[0].astype("float32").tolist()
