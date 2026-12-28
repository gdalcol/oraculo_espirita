# Oráculo Espírita — Pipeline RAG Completo + Aplicação Web

Sistema RAG educacional e de produção construído sobre uma biblioteca espírita deduplicada (**2.766 livros únicos** em `dados/convertidos/`), com busca híbrida (semântica + BM25), citações verificáveis, aplicação web FastAPI e pacote de deploy para Hostinger VPS.

## Arquitetura do Pipeline

1. **Conversão universal** ([conversor_livros.py](conversor_livros.py)) — Converte `.pdf`, `.epub`, `.docx`, `.html`, `.json`, `.txt` e `.md` em Markdown limpo com cabeçalho YAML, detecção de OCR, deduplicação SHA-256 e processamento paralelo.
2. **Deduplicação por obra** ([deduplicar_convertidos.py](deduplicar_convertidos.py)) — Mantém a melhor edição de cada livro em `dados/convertidos/` e move cópias redundantes com segurança para `dados/convertidos_duplicados/`.
3. **Chunking estrutural espírita** ([chunking_espirita.py](chunking_espirita.py)) — Preserva capítulos, intervalo exato de páginas e separa cada questão de *O Livro dos Espíritos* (ignorando anos `1800–2100` como falsos positivos).
4. **Embeddings locais (GPU FP16 / CPU)** ([embeddings_local.py](embeddings_local.py)) — `intfloat/multilingual-e5-small` (384 dims) com prefixos assimétricos `passage:` / `query:`, FP16 na GPU localmente e modo CPU leve para produção em VPS (`FORCE_CPU=true`).
5. **Indexação híbrida** ([indexar_base.py](indexar_base.py)) — Grava simultaneamente no **ChromaDB** (vetorial cosseno) e no **SQLite FTS5** (BM25 lexical com dobra de acentos em português), com retomada automática.
6. **Busca híbrida avançada** ([busca_hibrida.py](busca_hibrida.py)) — Vetorial + BM25 + *Reciprocal Rank Fusion (RRF)* + detecção exata de número de questão + boost doutrinário + query rewriting doutrinário + deduplicação textual + expansão de janela para questões longas + Cross-Encoder Reranker opcional (`USE_RERANKER=true`).
7. **Oráculo CLI + API Web FastAPI + Frontend Editorial** ([oraculo_espirita.py](oraculo_espirita.py), [api/main.py](api/main.py), [web/](web/)).

---

## Como executar localmente

### 1. Configurar variáveis de ambiente
Copie [.env.example](.env.example) para `.env` e adicione sua `GEMINI_API_KEY`.

### 2. Iniciar a aplicação Web (API FastAPI + Interface Editorial)
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Acesse no navegador: `http://127.0.0.1:8000` (e documentação OpenAPI em `http://127.0.0.1:8000/docs`).

### 3. Usar via CLI no terminal
```powershell
python oraculo_espirita.py --interativo
python oraculo_espirita.py "Os Espíritos influem em nossos pensamentos?" --estilo estudo
python oraculo_espirita.py "Como lidar com o luto?" --estilo pastoral
python oraculo_espirita.py "O que é o perispírito?" --somente-busca
```

### 4. Expandir o índice para todos os 2.766 livros (opcional)
```powershell
# A base atual contém o Núcleo Doutrinário (222 livros / 105.624 chunks).
# Para incluir os 2.544 complementares (reaproveita os 222 já indexados):
python indexar_base.py --escopo tudo
```

### 5. Testes automatizados e avaliação do RAG
```powershell
pytest tests/test_chunking_regex.py tests/test_api.py -v
python scripts/avaliar_rag.py
```

---

## Deploy na Hostinger VPS (Docker + Nginx + HTTPS)

Todos os artefatos de produção já estão prontos:
* [Dockerfile](Dockerfile) (multi-stage Python 3.12-slim + PyTorch CPU-only + cache embutido do modelo E5)
* [docker-compose.yml](docker-compose.yml) (`base_vetorial/` montado como somente leitura `:ro`, healthcheck e restart automático)
* [requirements-server.txt](requirements-server.txt) (dependências enxutas para servidor)
* [deploy/nginx.conf](deploy/nginx.conf) (proxy reverso, Gzip, timeouts para LLM e headers de segurança)
* [deploy/hostinger_deploy.md](deploy/hostinger_deploy.md) (passo a passo completo de VPS, `scp`/`rsync` de `base_vetorial/`, Certbot SSL, atualizações e rollback)
