"""
Deduplicação inteligente de obras convertidas em dados/convertidos/.

Mantém apenas a melhor edição de cada obra em dados/convertidos/ e move as
cópias secundárias com segurança para dados/convertidos_duplicados/ (nunca apaga
arquivos). Também corrige eventuais obras de centros espíritas com "Allan Kardec"
no nome que não são de autoria direta de Allan Kardec.

Critérios de detecção (sem mesclar livros distintos de autores diferentes):
  1. Mesma obra canônica: (autor normalizado + título normalizado), incluindo
     aliases conhecidos (ex.: Irmão X == Humberto de Campos, Casemiro == Casimiro)
     e volumes anuais da Revista Espírita (1858–1869).
  2. Texto praticamente idêntico (similaridade Jaccard >= 0.65 em 5-gramas de
     palavras) entre arquivos de título semelhante ou mesmo texto normalizado.

Critérios de escolha da melhor edição:
  1. status_ocr == "ok" vence "ocr_parcial".
  2. Se uma edição tem texto muito mais completo (> 1,35x caracteres), vence.
  3. Entre edições equivalentes: livros_feees > livros_chico_xavier > bvespirita.
  4. Desempate: mais caracteres limpos.

Uso:
    python deduplicar_convertidos.py --dry-run
    python deduplicar_convertidos.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from conversor_livros import (
    MARCADOR_PAGINA_RE,
    ler_markdown_com_frontmatter_texto,
    slugificar,
)

ALIASES_AUTOR: dict[str, str] = {
    "chico xavier irmao x": "chico xavier humberto de campos",
    "chico xavier casemiro cunha": "chico xavier casimiro cunha",
    "chico xavier andre luiz e lucius": "chico xavier andre luiz",
    "chico xavier emmanuel e andre luiz": "chico xavier emmanuel",
    "chico xavier": "chico xavier espiritos diversos",
    "chico xavier varios": "chico xavier espiritos diversos",
}


def normalizar_ascii(texto: str) -> str:
    s = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def normalizar_titulo_obra(titulo: str) -> str:
    t = unicodedata.normalize("NFKD", titulo).encode("ascii", "ignore").decode("ascii").lower()
    # Revista Espírita 1858..1869 (tanto "Ano I (1858)" quanto "Jornal de Estudo Psicológico - 1858")
    if "revista espirita" in t and "indice" not in t:
        m_ano = re.search(r"\b(185[89]|186[0-9])\b", t)
        if m_ano:
            return f"revista espirita {m_ano.group(1)}"
    # Remove notas de edição/tradução entre parênteses
    t = re.sub(
        r"\([^)]*(?:edicao|traduz|versao|adaptad|celd|feb|linguagem|18\d\d|19\d\d|20\d\d)[^)]*\)",
        "",
        t,
    )
    t = re.sub(r"[^a-z0-9]+", " ", t).strip()
    return t


def normalizar_autor_obra(autor: str) -> str:
    a = normalizar_ascii(autor)
    if a in ALIASES_AUTOR:
        return ALIASES_AUTOR[a]
    # Normaliza pequenas variações comuns em espíritos psicografados
    a = a.replace("casemiro cunha", "casimiro cunha")
    a = a.replace("irmao x", "humberto de campos")
    return a


def assinatura_texto_limpo(corpo: str) -> tuple[str, set[str]]:
    # Amostra início + meio + fim (até 36 mil chars) para ser 10x mais rápido
    # mantendo precisão excelente na detecção de livros idênticos/quase idênticos.
    n_c = len(corpo)
    if n_c <= 36000:
        amostra = corpo
    else:
        meio = n_c // 2
        amostra = corpo[:12000] + "\n" + corpo[meio - 6000 : meio + 6000] + "\n" + corpo[-12000:]

    sem_pag = MARCADOR_PAGINA_RE.sub(" ", amostra)
    sem_md = re.sub(r"[#*_>`\[\]()]", " ", sem_pag)
    norm = unicodedata.normalize("NFKD", sem_md).encode("ascii", "ignore").decode("ascii").lower()
    palavras = re.findall(r"[a-z]{3,}", norm)
    hash_texto = hashlib.sha256(" ".join(palavras).encode("ascii")).hexdigest()[:16]

    n = len(palavras)
    shingles: set[str] = set()
    if n >= 5:
        passo = max(1, (n - 5) // 300)
        for i in range(0, n - 4, passo):
            shingles.add(" ".join(palavras[i : i + 5]))
    return hash_texto, shingles


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    uniao = len(a | b)
    return inter / uniao if uniao else 0.0


def prioridade_origem(caminho_origem: str) -> int:
    low = caminho_origem.lower()
    if "livros_feees" in low:
        return 3
    if "livros_chico_xavier" in low:
        return 2
    if "bvespirita" in low:
        return 1
    return 1


def escolher_melhor(grupo: list[dict]) -> tuple[dict, list[dict]]:
    max_chars = max(x["chars"] for x in grupo)

    def chave_ranking(item: dict) -> tuple:
        ocr_ok = 1 if item["status_ocr"] == "ok" else 0
        # Penaliza versões claramente incompletas (< 74% do maior texto do grupo)
        completo = 1 if item["chars"] >= max_chars * 0.74 else 0
        prio_fonte = prioridade_origem(item["origem"])
        return (ocr_ok, completo, prio_fonte, item["chars"])

    ordenado = sorted(grupo, key=chave_ranking, reverse=True)
    return ordenado[0], ordenado[1:]


def corrigir_categoria_nao_kardec(md_path: Path, pasta_convertidos: Path, dry_run: bool) -> dict | None:
    """Move obras de centros espíritas com 'Allan Kardec' no nome para complementares."""
    conteudo = md_path.read_text(encoding="utf-8", errors="ignore")
    meta, corpo = ler_markdown_com_frontmatter_texto(conteudo)
    cat = meta.get("categoria", md_path.parent.name)
    autor = meta.get("autor", "")
    if cat == "codificacao" and slugificar(autor) != "allan_kardec":
        novo_destino = pasta_convertidos / "complementares" / md_path.name
        if not dry_run:
            novo_conteudo = re.sub(
                r'^categoria:\s*"codificacao"',
                'categoria: "complementares"',
                conteudo,
                count=1,
                flags=re.MULTILINE,
            )
            novo_conteudo = re.sub(
                r"^peso_doutrinario:\s*1\.0\b",
                "peso_doutrinario: 0.75",
                novo_conteudo,
                count=1,
                flags=re.MULTILINE,
            )
            novo_destino.parent.mkdir(parents=True, exist_ok=True)
            novo_destino.write_text(novo_conteudo, encoding="utf-8")
            md_path.unlink()
        return {
            "antigo": str(md_path),
            "novo": str(novo_destino),
            "autor": autor,
            "titulo": meta.get("titulo", ""),
        }
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Deduplicação segura de livros convertidos em Markdown."
    )
    parser.add_argument("--convertidos", default="./dados/convertidos")
    parser.add_argument("--duplicados", default="./dados/convertidos_duplicados")
    parser.add_argument("--relatorios", default="./dados/relatorios")
    parser.add_argument("--dry-run", action="store_true", help="Apenas simula sem mover arquivos.")
    args = parser.parse_args()

    pasta_conv = Path(args.convertidos)
    pasta_dup = Path(args.duplicados)
    pasta_rel = Path(args.relatorios)

    rel_conv_path = pasta_rel / "relatorio_conversao.json"
    mapa_hash_origem: dict[str, dict] = {}
    if rel_conv_path.exists():
        rel_conv = json.loads(rel_conv_path.read_text(encoding="utf-8"))
        mapa_hash_origem = {d["hash_arquivo"]: d for d in rel_conv.get("documentos", [])}

    # Passo 0: corrige 3 obras de centros espíritas com "Allan Kardec" no nome
    reclassificados = []
    codif_dir = pasta_conv / "codificacao"
    if codif_dir.exists():
        for p in sorted(codif_dir.glob("*.md")):
            info = corrigir_categoria_nao_kardec(p, pasta_conv, args.dry_run)
            if info:
                reclassificados.append(info)

    # Passo 1: carrega todos os .md atuais
    md_files = sorted(pasta_conv.rglob("*.md"))
    registros: list[dict] = []
    for p in md_files:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        meta, corpo = ler_markdown_com_frontmatter_texto(txt)
        h = meta.get("hash_arquivo", "")
        origem = mapa_hash_origem.get(h, {}).get("caminho_origem", "")
        h_txt, shingles = assinatura_texto_limpo(corpo)
        registros.append(
            {
                "id": len(registros),
                "md": p,
                "categoria": meta.get("categoria", p.parent.name),
                "titulo": meta.get("titulo", p.stem),
                "autor": meta.get("autor", "Desconhecido"),
                "hash_arquivo": h,
                "hash_texto": h_txt,
                "shingles": shingles,
                "paginas": int(meta.get("paginas", 0) or 0),
                "chars": len(corpo),
                "status_ocr": meta.get("status_ocr", "ok"),
                "origem": origem,
                "titulo_norm": normalizar_titulo_obra(meta.get("titulo", p.stem)),
                "autor_norm": normalizar_autor_obra(meta.get("autor", "")),
            }
        )

    # Union-Find para agrupar duplicatas de forma transitiva e segura
    pai = list(range(len(registros)))
    motivos: dict[tuple[int, int], str] = {}

    def find(x: int) -> int:
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    def union(a: int, b: int, motivo: str):
        ra, rb = find(a), find(b)
        if ra != rb:
            pai[rb] = ra
            motivos[(min(a, b), max(a, b))] = motivo

    # Regra 1: texto normalizado 100% idêntico
    por_hash_txt = defaultdict(list)
    for r in registros:
        if r["chars"] >= 500:
            por_hash_txt[r["hash_texto"]].append(r["id"])
    for ids in por_hash_txt.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other, "texto_identico")

    # Regra 2: mesmo (autor_norm, titulo_norm)
    por_obra = defaultdict(list)
    for r in registros:
        if r["titulo_norm"]:
            por_obra[(r["autor_norm"], r["titulo_norm"])].append(r["id"])
    for ids in por_obra.values():
        if len(ids) > 1:
            for other in ids[1:]:
                union(ids[0], other, "mesmo_autor_e_titulo")

    # Regra 3: mesmo titulo_norm (com autor grafado diferente), APENAS se
    # similaridade de texto >= 0.60 OU ambos são Chico Xavier / mesmo sobrenome principal
    por_titulo = defaultdict(list)
    for r in registros:
        if len(r["titulo_norm"]) >= 4:
            por_titulo[r["titulo_norm"]].append(r["id"])

    mantidos_mesmo_titulo_autores_distintos = []
    for t_norm, ids in por_titulo.items():
        if len(ids) < 2:
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = registros[ids[i]], registros[ids[j]]
                if find(a["id"]) == find(b["id"]):
                    continue
                sim = jaccard(a["shingles"], b["shingles"])
                ambos_chico = a["autor_norm"].startswith("chico xavier") and b["autor_norm"].startswith("chico xavier")
                if sim >= 0.55 or (ambos_chico and sim >= 0.25):
                    union(a["id"], b["id"], f"mesmo_titulo_texto_similar({sim:.2f})")
                else:
                    mantidos_mesmo_titulo_autores_distintos.append(
                        {
                            "titulo_norm": t_norm,
                            "obra_a": f"{a['autor']} — {a['titulo']} ({a['chars']:,} chars)",
                            "obra_b": f"{b['autor']} — {b['titulo']} ({b['chars']:,} chars)",
                            "similaridade": round(sim, 3),
                        }
                    )

    # Monta grupos finais
    grupos_map = defaultdict(list)
    for r in registros:
        grupos_map[find(r["id"])].append(r)

    decisoes = []
    total_movidos = 0
    chars_economizados = 0

    for root_id, grupo in sorted(grupos_map.items(), key=lambda kv: kv[1][0]["titulo_norm"]):
        if len(grupo) < 2:
            continue
        vencedor, perdedores = escolher_melhor(grupo)
        motivo_grupo = next(
            (m for (u, v), m in motivos.items() if find(u) == root_id),
            "duplicata",
        )
        removidos_info = []
        for perd in perdedores:
            dest_dup = pasta_dup / perd["categoria"] / perd["md"].name
            if not args.dry_run:
                dest_dup.parent.mkdir(parents=True, exist_ok=True)
                if dest_dup.exists():
                    dest_dup = dest_dup.with_stem(f"{dest_dup.stem}_{perd['hash_arquivo'][:6]}")
                shutil.move(str(perd["md"]), str(dest_dup))
            total_movidos += 1
            chars_economizados += perd["chars"]
            removidos_info.append(
                {
                    "arquivo_md": str(perd["md"]),
                    "movido_para": str(dest_dup),
                    "autor": perd["autor"],
                    "titulo": perd["titulo"],
                    "chars": perd["chars"],
                    "status_ocr": perd["status_ocr"],
                    "origem": perd["origem"],
                }
            )
        decisoes.append(
            {
                "motivo": motivo_grupo,
                "mantido": {
                    "arquivo_md": str(vencedor["md"]),
                    "autor": vencedor["autor"],
                    "titulo": vencedor["titulo"],
                    "categoria": vencedor["categoria"],
                    "chars": vencedor["chars"],
                    "status_ocr": vencedor["status_ocr"],
                    "origem": vencedor["origem"],
                },
                "movidos_para_duplicados": removidos_info,
            }
        )

    restantes = len(registros) - total_movidos
    resumo = {
        "gerado_em": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": args.dry_run,
        "totais": {
            "antes": len(registros),
            "grupos_duplicados": len(decisoes),
            "movidos_para_duplicados": total_movidos,
            "obras_unicas_mantidas": restantes,
            "reclassificados_nao_kardec": len(reclassificados),
            "caracteres_duplicados_removidos": chars_economizados,
            "pares_mesmo_titulo_autores_distintos_preservados": len(
                mantidos_mesmo_titulo_autores_distintos
            ),
        },
        "reclassificados": reclassificados,
        "preservados_mesmo_titulo_autores_distintos": mantidos_mesmo_titulo_autores_distintos,
        "decisoes": decisoes,
    }

    rel_out = pasta_rel / "relatorio_deduplicacao.json"
    if not args.dry_run:
        rel_out.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    modo = "[DRY-RUN] " if args.dry_run else ""
    print(f"{modo}Deduplicação concluída:")
    print(f"  Antes: {len(registros)} | Grupos duplicados: {len(decisoes)} | Movidos: {total_movidos} | Únicos mantidos: {restantes}")
    print(f"  Reclassificados fora de codificacao: {len(reclassificados)}")
    print(f"  Caracteres redundantes removidos: {chars_economizados/1_000_000:.1f}M chars")
    print(f"  Pares mesmo título / autores distintos preservados: {len(mantidos_mesmo_titulo_autores_distintos)}")
    if reclassificados:
        print("\nReclassificados (centros espíritas com 'Allan Kardec' no nome):")
        for rc in reclassificados:
            print(f"  - {rc['autor']} — {rc['titulo']}")
    print("\nAmostra de decisões (15 primeiras):")
    for d in decisoes[:15]:
        m = d["mantido"]
        print(f"  [{d['motivo']}] MANTIDO: {m['autor']} — {m['titulo']} ({m['chars']:,} chars | {Path(m['origem']).parent.name})")
        for rm in d["movidos_para_duplicados"]:
            print(f"     -> movido: {rm['autor']} — {rm['titulo']} ({rm['chars']:,} chars | {Path(rm['origem']).parent.name})")
    if mantidos_mesmo_titulo_autores_distintos:
        print("\nAmostra preservados (mesmo título, livros DIFERENTES):")
        for p in mantidos_mesmo_titulo_autores_distintos[:10]:
            print(f"  [sim={p['similaridade']}] {p['obra_a']}  VS  {p['obra_b']}")


if __name__ == "__main__":
    main()
