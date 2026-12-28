"""
Oráculo Espírita — Sistema RAG completo com Busca Híbrida + Gemini.

Recursos de otimização da resposta:
  1. Busca híbrida (Vetorial E5 + SQLite FTS5 BM25 + RRF + peso doutrinário + diversidade).
  2. Prompt estruturado com fidelidade estrita às fontes recuperadas (zero alucinação de
     números de questões ou citações inexistentes).
  3. Três estilos de resposta selecionáveis:
       - estudo   (padrão): Síntese Direta + Fundamentação Doutrinária + Reflexão Prática + Referências
       - direto   : Resposta objetiva e concisa com citações inline
       - pastoral : Linguagem acolhedora e consoladora ancorada no Evangelho e na Codificação
  4. Funciona também em modo `--somente-busca` (sem precisar de GEMINI_API_KEY) exibindo os
     trechos ranqueados + o prompt montado para estudo e depuração do RAG.

Uso:
    python oraculo_espirita.py "Os Espíritos influem em nossos pensamentos?"
    python oraculo_espirita.py --interativo
    python oraculo_espirita.py "O que é o perispírito?" --somente-busca --debug
    python oraculo_espirita.py "Como lidar com o luto?" --estilo pastoral
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from busca_hibrida import BuscadorHibridoEspirita, ResultadoBusca

MODELO_GEMINI_PADRAO = "gemini-3.5-flash"
FALLBACK_MODELOS_GEMINI = [
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.1-flash-lite",
]

INSTRUCOES_SISTEMA: dict[str, str] = {
    "estudo": """Você é o Oráculo Espírita, um estudioso rigoroso, sereno e didático da Doutrina Espírita.
Responda à pergunta do usuário baseando-se EXCLUSIVAMENTE nos trechos recuperados da biblioteca fornecidos abaixo.

REGRAS INEGOCIÁVEIS DE FIDELIDADE:
1. Ancore primeiro a resposta na Codificação (Allan Kardec) sempre que houver fontes da Codificação no contexto; depois complemente com a Revista Espírita, autores clássicos e obras complementares, deixando clara a origem de cada contribuição.
2. Cite as fontes usando marcadores numéricos inline como [1], [2] correspondentes exatamente aos trechos fornecidos.
3. NUNCA invente números de questões, capítulos, páginas ou citações que não estejam explicitamente presentes nos trechos recuperados.
4. Se os trechos recuperados não forem suficientes para responder algum aspecto da pergunta, declare isso com transparência em vez de completar de memória.
5. Mantenha tom claro, respeitoso, racional e fiel à filosofia espírita (sem dogmatismo e sem proselitismo).

FORMATO OBRIGATÓRIO DA RESPOSTA:
### 1. Síntese Direta
(2 a 4 linhas respondendo diretamente à pergunta à luz da Doutrina Espírita, com citações [N].)

### 2. Fundamentação Doutrinária
(Explicação bem estruturada cruzando os trechos recuperados, diferenciando princípios da Codificação de desdobramentos em obras clássicas/complementares, sempre com citações [N].)

### 3. Aplicação Prática e Reflexão
(Um parágrafo objetivo conectando o ensinamento à vida prática, ao progresso moral ou ao consolo racional.)

### 4. Referências Consultadas
(Liste apenas as fontes [N] efetivamente usadas na resposta, copiando o título, autor e localização fornecidos no contexto.)
""",
    "direto": """Você é o Oráculo Espírita. Responda de forma objetiva, precisa e fiel EXCLUSIVAMENTE aos trechos fornecidos.
- Use citações inline [1], [2] correspondentes às fontes abaixo.
- Priorize a Codificação (Allan Kardec) quando presente no contexto.
- Nunca invente questões, capítulos ou páginas ausentes dos trechos.
- Ao final, inclua uma seção curta "**Fontes:**" listando apenas os números [N] citados.
""",
    "pastoral": """Você é o Oráculo Espírita em modo acolhedor e consolador, fiel à Doutrina Espírita (especialmente O Evangelho segundo o Espiritismo e a Codificação).
Responda com empatia, serenidade e clareza racional baseando-se EXCLUSIVAMENTE nos trechos fornecidos abaixo.
- Acolha a questão humana com delicadeza, ilumine com os ensinos das fontes citando [1], [2] e encerre com uma reflexão breve de esperança e fortalecimento moral.
- Nunca invente citações ou números de questões que não estejam no contexto.
- Liste ao final as "**Referências Consultadas**" usadas.
""",
}


def carregar_dotenv_local():
    """Carrega GEMINI_API_KEY de um arquivo .env na raiz do projeto, se existir."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for linha in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha:
            continue
        chave, valor = linha.split("=", 1)
        chave = chave.strip()
        valor = valor.strip().strip('"').strip("'")
        if chave and chave not in os.environ:
            os.environ[chave] = valor


def montar_contexto_fontes(resultados: list[ResultadoBusca]) -> str:
    blocos = []
    for i, r in enumerate(resultados, start=1):
        cab = f"[Fonte {i}] {r.formatar_citacao()} | Categoria: {r.categoria}"
        blocos.append(f"{cab}\n{r.texto}")
    return "\n\n---\n\n".join(blocos)


def montar_prompt_usuario(
    pergunta: str,
    resultados: list[ResultadoBusca],
    historico: list[dict[str, str]] | None = None,
) -> str:
    contexto = montar_contexto_fontes(resultados)
    bloco_hist = ""
    if historico:
        ultimos = historico[-6:]
        linhas_h = []
        for msg in ultimos:
            papel = "Usuário" if msg.get("role") == "user" else "Oráculo"
            conteudo = str(msg.get("content", "")).strip()
            if conteudo:
                linhas_h.append(f"- {papel}: {conteudo[:500]}")
        if linhas_h:
            bloco_hist = (
                "HISTÓRICO RECENTE DA CONVERSA (apenas contexto; responda à nova pergunta usando as fontes):\n"
                + "\n".join(linhas_h)
                + "\n\n"
            )
    return (
        f"{bloco_hist}"
        f"PERGUNTA DO USUÁRIO:\n{pergunta}\n\n"
        f"TRECHOS RECUPERADOS DA BIBLIOTECA ESPÍRITA:\n\n{contexto}"
    )


def gerar_resposta_gemini_detalhada(
    pergunta: str,
    resultados: list[ResultadoBusca],
    estilo: str = "estudo",
    modelo: str = MODELO_GEMINI_PADRAO,
    temperatura: float = 0.2,
    historico: list[dict[str, str]] | None = None,
) -> tuple[str, str]:
    """Gera resposta via Gemini com fallback automático e retorna (texto, modelo_usado)."""
    carregar_dotenv_local()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY não definida. Defina no ambiente (`$env:GEMINI_API_KEY='...'`) "
            "ou crie um arquivo `.env` com `GEMINI_API_KEY=...`, ou use `--somente-busca`."
        )

    from google import genai
    from google.genai import errors as genai_errors
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt_usuario = montar_prompt_usuario(pergunta, resultados, historico=historico)

    candidatos = list(dict.fromkeys([modelo, *FALLBACK_MODELOS_GEMINI]))
    ultimo_erro: Exception | None = None

    for mod in candidatos:
        try:
            resp = client.models.generate_content(
                model=mod,
                contents=prompt_usuario,
                config=types.GenerateContentConfig(
                    system_instruction=INSTRUCOES_SISTEMA[estilo],
                    temperature=temperatura,
                ),
            )
            if mod != modelo:
                print(f"[Fallback automático] Resposta gerada com: {mod}", flush=True)
            return (resp.text or "(Resposta vazia do modelo.)"), mod
        except genai_errors.APIError as exc:
            ultimo_erro = exc
            if exc.code in {404, 429, 503}:
                print(f"[Aviso] Modelo '{mod}' indisponível (HTTP {exc.code}); tentando próximo...", flush=True)
                continue
            raise

    raise RuntimeError(f"Nenhum modelo Gemini respondeu no momento. Último erro: {ultimo_erro}")


def gerar_resposta_gemini(
    pergunta: str,
    resultados: list[ResultadoBusca],
    estilo: str = "estudo",
    modelo: str = MODELO_GEMINI_PADRAO,
    temperatura: float = 0.2,
    historico: list[dict[str, str]] | None = None,
) -> str:
    texto, _ = gerar_resposta_gemini_detalhada(
        pergunta=pergunta,
        resultados=resultados,
        estilo=estilo,
        modelo=modelo,
        temperatura=temperatura,
        historico=historico,
    )
    return texto


def imprimir_debug_fontes(resultados: list[ResultadoBusca]):
    print("\n=== TRECHOS RECUPERADOS (BUSCA HÍBRIDA) ===")
    for i, r in enumerate(resultados, start=1):
        sim_str = f"{r.similaridade_vetorial:.3f}" if r.similaridade_vetorial is not None else "—"
        print(
            f"[{i}] score={r.score_final:.4f} | vet=#{r.rank_vetorial or '-'} (cos={sim_str}) "
            f"| bm25=#{r.rank_bm25 or '-'} | {r.categoria}"
        )
        print(f"    Fonte: {r.formatar_citacao()}")
        previa = r.texto[:260].replace("\n", " ")
        print(f"    Trecho: {previa}{'...' if len(r.texto) > 260 else ''}\n")


def executar_consulta(
    buscador: BuscadorHibridoEspirita,
    pergunta: str,
    top_k: int,
    categorias: list[str] | None,
    estilo: str,
    modelo: str,
    somente_busca: bool,
    debug: bool,
):
    resultados = buscador.buscar(
        pergunta=pergunta,
        top_k=top_k,
        categorias=categorias,
    )
    if not resultados:
        print("Nenhum trecho relevante encontrado na base indexada.")
        return

    if debug or somente_busca:
        imprimir_debug_fontes(resultados)

    if somente_busca:
        return

    try:
        resposta = gerar_resposta_gemini(
            pergunta=pergunta,
            resultados=resultados,
            estilo=estilo,
            modelo=modelo,
        )
        print("\n" + resposta + "\n")
    except RuntimeError as e:
        print(f"\n[Aviso] {e}")
        if not debug:
            imprimir_debug_fontes(resultados)


def main():
    parser = argparse.ArgumentParser(description="Oráculo Espírita (RAG Híbrido + Gemini).")
    parser.add_argument("pergunta", nargs="?", help="Pergunta a fazer ao Oráculo.")
    parser.add_argument("--interativo", action="store_true", help="Abre chat interativo no terminal.")
    parser.add_argument("--base", default="./base_vetorial")
    parser.add_argument("--colecao", default="biblioteca_espirita")
    parser.add_argument("--top-k", type=int, default=8, help="Quantidade de trechos enviados ao LLM (padrão: 8).")
    parser.add_argument(
        "--estilo",
        choices=list(INSTRUCOES_SISTEMA.keys()),
        default="estudo",
        help="Estilo da resposta: estudo (padrão), direto ou pastoral.",
    )
    parser.add_argument(
        "--so-codificacao",
        action="store_true",
        help="Restringe a busca apenas às obras de Allan Kardec (codificacao + revista_espirita).",
    )
    parser.add_argument("--modelo", default=MODELO_GEMINI_PADRAO, help="Modelo Gemini (padrão: gemini-3.5-flash).")
    parser.add_argument("--somente-busca", action="store_true", help="Mostra apenas os trechos recuperados sem chamar LLM.")
    parser.add_argument("--debug", action="store_true", help="Exibe os scores vetoriais/BM25 e trechos recuperados.")
    args = parser.parse_args()

    if not args.pergunta and not args.interativo:
        parser.print_help()
        sys.exit(0)

    categorias = ["codificacao", "revista_espirita"] if args.so_codificacao else None
    buscador = BuscadorHibridoEspirita(pasta_base=Path(args.base), nome_colecao=args.colecao)
    stats = buscador.estatisticas()
    print(
        f"Oráculo Espírita pronto | Base: {stats['total_livros']} livros ({stats['total_chunks']:,} trechos) "
        f"| Embedding: {buscador.embedder.device.upper()}"
    )

    try:
        if args.interativo:
            print("Digite sua pergunta (ou 'sair' para encerrar):\n")
            while True:
                try:
                    q = input("Você > ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not q or q.lower() in {"sair", "exit", "quit"}:
                    break
                executar_consulta(
                    buscador, q, args.top_k, categorias, args.estilo,
                    args.modelo, args.somente_busca, args.debug,
                )
        else:
            executar_consulta(
                buscador, args.pergunta, args.top_k, categorias, args.estilo,
                args.modelo, args.somente_busca, args.debug,
            )
    finally:
        buscador.fechar()


if __name__ == "__main__":
    main()
