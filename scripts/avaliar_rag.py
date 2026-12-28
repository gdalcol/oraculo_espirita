"""
Avaliação automatizada do motor de recuperação RAG do Oráculo Espírita.

Testa 10 perguntas doutrinárias canônicas contra `./base_vetorial` em modo
somente leitura, medindo:
  - Latência de busca híbrida (ms)
  - Presença de obras/questões/termos esperados no Top-K
  - Ausência de falsos positivos de anos (1800–2100) como número de questão
  - Deduplicação de passagens quase idênticas entre livros diferentes
  - Comparativo opcional com/sem Query Rewrite

Uso:
    python scripts/avaliar_rag.py
    python scripts/avaliar_rag.py --top-k 8 --json dados/relatorios/avaliacao_rag.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

# Permite rodar via `python scripts/avaliar_rag.py` a partir da raiz do projeto
RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from busca_hibrida import BuscadorHibridoEspirita, _shingles_texto, _sobreposicao_textual


def _norm(s: str) -> str:
    return (
        unicodedata.normalize("NFKD", s)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )


CASOS_CANONICOS: list[dict] = [
    {
        "id": "influencia_espiritos",
        "pergunta": "Os Espíritos influem em nossos pensamentos e atos?",
        "espera_termos": ["459", "influem", "pensamentos"],
        "espera_obras": ["livro dos espiritos"],
    },
    {
        "id": "questao_919",
        "pergunta": "O que diz a questão 919 de O Livro dos Espíritos sobre o conhecimento de si mesmo?",
        "espera_termos": ["919", "conhece-te", "si mesmo"],
        "espera_obras": ["livro dos espiritos"],
    },
    {
        "id": "perispirito",
        "pergunta": "Qual a natureza e funcao do perispirito?",
        "espera_termos": ["perispirito"],
        "espera_obras": ["livro dos espiritos", "depois da morte", "evolucao animica", "estudo e pratica"],
    },
    {
        "id": "luto_consolacao",
        "pergunta": "Como o Espiritismo consola quem perdeu um ente querido no luto?",
        "espera_termos": ["separacao", "consola", "perda", "entes queridos"],
        "espera_obras": ["livro dos espiritos", "evangelho", "sintese doutrinaria"],
    },
    {
        "id": "obsessao",
        "pergunta": "O que é obsessão espiritual e quais são seus graus?",
        "espera_termos": ["obsessao", "fascinacao", "subjugacao"],
        "espera_obras": ["livro dos mediuns", "revista espirita", "evangelho"],
    },
    {
        "id": "causa_e_efeito",
        "pergunta": "Como funciona a lei de causa e efeito e o karma no Espiritismo?",
        "espera_termos": ["causa", "expiacao", "justica", "provas"],
        "espera_obras": ["evangelho", "ceu e o inferno", "livro dos espiritos"],
    },
    {
        "id": "reencarnacao",
        "pergunta": "Qual é o objetivo da reencarnação segundo a Doutrina Espírita?",
        "espera_termos": ["reencarnacao", "expiacao", "melhoramento", "progresso"],
        "espera_obras": ["livro dos espiritos", "evangelho", "reencarnacao"],
    },
    {
        "id": "eficacia_prece",
        "pergunta": "Qual é a eficácia da prece e como devemos orar?",
        "espera_termos": ["prece", "orar", "pensamento"],
        "espera_obras": ["evangelho", "livro dos espiritos", "prece"],
    },
    {
        "id": "suicidio",
        "pergunta": "O que ensina o Espiritismo sobre o suicídio e a lei de conservação?",
        "espera_termos": ["suicidio", "vida", "conservacao"],
        "espera_obras": ["livro dos espiritos", "evangelho", "ceu e o inferno"],
    },
    {
        "id": "caridade_fora_dela",
        "pergunta": "O que significa a máxima fora da caridade não há salvação?",
        "espera_termos": ["caridade", "salvacao"],
        "espera_obras": ["evangelho", "livro dos espiritos"],
    },
]


def avaliar_resultados(
    buscador: BuscadorHibridoEspirita,
    top_k: int = 8,
    usar_query_rewrite: bool = True,
) -> dict:
    detalhes = []
    latencias: list[float] = []
    falsos_positivos_ano = 0
    pares_redundantes = 0
    casos_ok = 0

    for caso in CASOS_CANONICOS:
        t0 = time.perf_counter()
        resultados = buscador.buscar(
            pergunta=caso["pergunta"],
            top_k=top_k,
            usar_query_rewrite=usar_query_rewrite,
            deduplicar_trechos=True,
            expandir_questao=True,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        latencias.append(ms)

        texto_agregado = _norm(
            " ".join(f"{r.livro} {r.capitulo} {r.questao} {r.texto}" for r in resultados)
        )
        obras_retornadas = [_norm(r.livro) for r in resultados]

        termo_ok = any(_norm(t) in texto_agregado for t in caso["espera_termos"])
        obra_ok = any(
            any(_norm(esp) in obra for obra in obras_retornadas)
            for esp in caso["espera_obras"]
        )

        # Verifica ausência de anos 1800–2100 como número de questão
        anos_fp = []
        for r in resultados:
            if r.questao:
                m = re.match(r"^(\d+)", r.questao)
                if m and 1800 <= int(m.group(1)) <= 2100:
                    anos_fp.append(r.questao)
        falsos_positivos_ano += len(anos_fp)

        # Verifica ausência de trechos quase duplicados no Top-K
        shingles = [_shingles_texto(r.texto) for r in resultados]
        dups_caso = 0
        for i in range(len(shingles)):
            for j in range(i + 1, len(shingles)):
                if _sobreposicao_textual(shingles[i], shingles[j]) >= 0.65:
                    dups_caso += 1
        pares_redundantes += dups_caso

        passou = bool(resultados) and termo_ok and obra_ok and not anos_fp
        if passou:
            casos_ok += 1

        detalhes.append(
            {
                "id": caso["id"],
                "pergunta": caso["pergunta"],
                "passou": passou,
                "latencia_ms": round(ms, 1),
                "termo_ok": termo_ok,
                "obra_ok": obra_ok,
                "anos_falso_positivo": anos_fp,
                "pares_redundantes": dups_caso,
                "top3": [r.formatar_citacao() for r in resultados[:3]],
            }
        )

    lat_media = sum(latencias) / max(1, len(latencias))
    lat_p95 = sorted(latencias)[int(len(latencias) * 0.95) - 1] if latencias else 0.0
    return {
        "total_casos": len(CASOS_CANONICOS),
        "casos_aprovados": casos_ok,
        "taxa_aprovacao": round(casos_ok / max(1, len(CASOS_CANONICOS)), 3),
        "latencia_media_ms": round(lat_media, 1),
        "latencia_p95_ms": round(lat_p95, 1),
        "falsos_positivos_ano": falsos_positivos_ano,
        "pares_redundantes_top_k": pares_redundantes,
        "detalhes": detalhes,
    }


def main():
    parser = argparse.ArgumentParser(description="Avalia qualidade e latência do RAG espírita.")
    parser.add_argument("--base", default="./base_vetorial")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--sem-rewrite", action="store_true")
    parser.add_argument("--json", default="", help="Caminho opcional para salvar relatório JSON.")
    args = parser.parse_args()

    buscador = BuscadorHibridoEspirita(pasta_base=Path(args.base))
    try:
        # Warmup de 1 consulta para medir latência real em regime estacionário
        buscador.buscar("O que é Deus?", top_k=3)
        rel = avaliar_resultados(
            buscador,
            top_k=args.top_k,
            usar_query_rewrite=not args.sem_rewrite,
        )
    finally:
        buscador.fechar()

    print(
        f"\n=== AVALIAÇÃO RAG ({rel['casos_aprovados']}/{rel['total_casos']} aprovados | "
        f"latência média: {rel['latencia_media_ms']} ms | p95: {rel['latencia_p95_ms']} ms) ==="
    )
    print(
        f"Falsos positivos de ano (1800–2100): {rel['falsos_positivos_ano']} | "
        f"Pares redundantes no Top-{args.top_k}: {rel['pares_redundantes_top_k']}\n"
    )
    for d in rel["detalhes"]:
        status = "OK  " if d["passou"] else "FAIL"
        print(f"[{status}] {d['id']:22s} | {d['latencia_ms']:5.1f} ms | top1: {d['top3'][0] if d['top3'] else '-'}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rel, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRelatório salvo em: {out}")

    if rel["falsos_positivos_ano"] > 0 or rel["casos_aprovados"] < rel["total_casos"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
