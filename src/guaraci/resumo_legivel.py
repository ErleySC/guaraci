"""Versao organizada do resumo_modelo.txt, para uma pessoa ler (resumo_modelo_legivel.md).

O resumo_modelo.txt nao muda: o programa e as versoes antigas leem aquele formato. Aqui ele e' so'
relido e reagrupado em tabelas; nenhum numero e' calculado. Uma linha que nao se encaixa em grupo
nenhum vai para "Outros", para nada sumir calado.
"""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Tuple

NOME_ARQUIVO_LEGIVEL = "resumo_modelo_legivel.md"

#: (titulo PT, titulo EN, expressao sobre o nome do campo). A primeira que casar vence.
_GRUPOS: List[Tuple[str, str, str]] = [
    ("Resultado no teste (holdout)", "Test (holdout) result", r"^Holdout(?!.*(ausentes|missing))"),
    ("Acerto por classe (validação cruzada)", "Hit rate per class (cross-validation)", r"^(Acuracia|Accuracy) (?!\()(?!balanceada)\S+$"),
    ("Diagnósticos do modelo", "Model diagnostics", r"(?i)outlier|hotelling|q-res|res[ií]duo q|dmodx|conformal"),
    ("Limpeza dos dados", "Data cleaning", r"(?i)\bNaN\b|\bInf\b|constant|duplicat"),
    ("Validação cruzada", "Cross-validation",
     r"(?i)acur|accuracy|balanced|\bF1\b|kappa|^R2[XY]|^Q2|AUC|BCa|permuta|p.?valor|p.?value"),
    ("Dados e configuração", "Data and settings",
     r"(?i)modo|mode\b|total|m[eé]th?od|process|faixa|range|t[eé]cnic|techni|vari[aá]|VLs|LVs|valida|grup|group|garantia|"
     r"n[ií]vel|level|^tag|etiqueta|unidade|unit|classe|class|desbalanc|imbalance"),
]
_ORDEM = [0, 4, 1, 5, 2, 3]     # ordem de leitura no arquivo
_MARCAS_OK = ("OK", "INFO")
#: codigo da checagem de auditoria -> (PT, EN); codigo novo sai como esta'.
_CHECAGENS = {
    "agrupamento": ("agrupamento", "grouping"),
    "confundimento_classe_sessao": ("classe x sessão", "class x session"),
    "grupo_em_varias_classes": ("grupo em várias classes", "group in several classes"),
    "classe_unica": ("classe única", "single class"),
    "unidade_independente": ("unidade independente", "independent unit"),
    "duplicatas": ("duplicatas", "duplicates"),
    "n_insuficiente": ("poucas unidades", "too few units"),
    "sinal_suspeito": ("sinal suspeito", "suspicious signal"),
    "faixa_validacao_uso": ("faixa validada x uso", "validated range x use"),
    "validacao_externa": ("validação externa", "external validation"),
}


def _celula(v: str) -> str:
    return v.replace("|", "/")


def _partes(txt: str) -> Tuple[List[str], List[Tuple[str, str]], List[Tuple[str, str, str]]]:
    """(linhas do "leia primeiro", [(campo, valor)], [(marca, checagem, mensagem)])."""
    leia: List[str] = []
    campos: List[Tuple[str, str]] = []
    auditoria: List[Tuple[str, str, str]] = []
    estado = "topo"
    for ln in txt.splitlines():
        s = ln.strip()
        if s in ("LEIA PRIMEIRO", "READ FIRST"):
            estado = "leia"
            continue
        if re.match(r"(Auditoria de delineamento|Design audit)\b", s):
            estado = "auditoria"
            continue
        if re.match(r"(Parametros efetivos|Effective parameters|Notas metodol|Methodological notes)", s):
            estado = "fim"
        if estado == "leia":
            if s and not re.match(r"^\s{2}\S.{1,45}?\s+: ", ln):
                leia.append(s)
                continue
            if not s:
                estado = "campos"
                continue
            estado = "campos"
        if estado == "auditoria":
            m = re.match(r"\[([^\]]+)\]\s+`([^`]+)`:\s*(.*)", s)
            if m:
                auditoria.append((m.group(1), m.group(2), m.group(3)))
            continue
        if estado in ("campos", "topo"):
            m = re.match(r"^\s{2,6}(\S.*?)\s+:\s+(\S.*)$", ln)
            if m and not m.group(1).startswith("---"):
                campos.append((m.group(1).strip(), m.group(2).strip()))
    return leia, campos, auditoria


def _regressao(canonico: str, txt: str, pt: bool) -> List[str]:
    from guaraci.resumo_parse import parse_regressao
    reg = parse_regressao(canonico)
    pooled, hold, especies = reg.get("pooled") or {}, reg.get("holdout"), reg.get("especies") or []
    if not (pooled or hold or especies):
        return []

    def n(v: Optional[float]) -> str:
        return "-" if v is None else (f"{v:g}" if isinstance(v, (int, float)) else str(v))

    L: List[str] = []
    if hold:
        L += ["## " + ("Quantificação: resultado no teste (holdout)" if pt else "Quantification: test (holdout) result"), "",
              "| RMSEP | R² | bias | n |", "|---|---|---|---|",
              f"| {n(hold.get('rmsep'))} | {n(hold.get('r2'))} | {n(hold.get('bias'))} | {hold.get('n')} |", ""]
    alertas = [s.strip() for s in txt.splitlines() if re.search(r"\[(ALERTA|ALERT|!)\]", s)]
    L += [f"- {a}" for a in alertas] + ([""] if alertas else [])
    nomes = [("r2cal", "R2cal"), ("r2val", "R2val"), ("r2cv", "R2cv"), ("rmsec", "RMSEC"), ("rmsecv", "RMSECV"),
             ("rmsep", "RMSEP (interno)" if pt else "RMSEP (internal)"), ("bias", "Bias")]
    linhas = [f"| {rot} | {n(pooled.get(k))} |" for k, rot in nomes if pooled.get(k) is not None]
    if linhas:
        L += ["## " + ("Regressão: modelo único (validação interna)" if pt else "Regression: single model (internal validation)"), "",
              "| Métrica | Valor |" if pt else "| Metric | Value |", "|---|---|", *linhas, ""]
    if especies:
        L += ["## " + ("Por espécie" if pt else "Per species"), "",
              "| Espécie | VLs | RMSEP | R²val | LOD | LOQ | Faixa validada |" if pt else
              "| Species | LVs | RMSEP | R²val | LOD | LOQ | Validated range |", "|---|---|---|---|---|---|---|"]
        for e in especies:
            faixa = e.get("faixa_validacao")
            f_txt = (_celula(faixa) if isinstance(faixa, str) else f"{n(faixa[0])} – {n(faixa[1])}") if faixa else "-"
            L.append(f"| {_celula(str(e.get('especie')))} | {e.get('lvs')} | {n(e.get('rmsep'))} | {n(e.get('r2val'))} | "
                     f"{n(e.get('lod'))} | {n(e.get('loq'))} | {f_txt} |")
        L.append("")
    return L


def formatar_resumo_legivel(txt: str, canonico: str = "", lang: str = "PT") -> str:
    """O markdown organizado a partir do texto do resumo_modelo.txt."""
    pt = str(lang).upper() != "EN"
    leia, campos, auditoria = _partes(txt)
    notas: List[str] = []

    def curto(v: str) -> str:
        m = re.match(r"^(\S+)\s+\[(.{40,})\]$", v)
        if not m:
            return _celula(v)
        if m.group(2) not in notas:
            notas.append(m.group(2))
        return f"{m.group(1)} [{notas.index(m.group(2)) + 1}]"

    grupos: Dict[int, List[str]] = {}
    for campo, valor in campos:
        i = next((k for k, g in enumerate(_GRUPOS) if re.search(g[2], campo)), len(_GRUPOS))
        grupos.setdefault(i, []).append(f"| {_celula(campo)} | {curto(valor)} |")
    cab = ["| Campo | Valor |" if pt else "| Field | Value |", "|---|---|"]
    def nome_de(codigo: str) -> str:
        return _CHECAGENS.get(codigo, (codigo.replace("_", " "),) * 2)[0 if pt else 1]

    L = ["# " + ("Resumo do modelo" if pt else "Model summary"), ""]
    if leia:
        L += ["## " + ("Leia primeiro" if pt else "Read first"), "", " ".join(leia), ""]
    serios = [a for a in auditoria if a[0].upper() not in _MARCAS_OK]
    if serios:
        L += ["## " + ("Avisos sobre o delineamento" if pt else "Design warnings"), ""]
        L += [f"- **{marca}** ({nome_de(nome)}): {msg}" for marca, nome, msg in serios] + [""]
    L += _regressao(canonico or txt, txt, pt)
    for i in [*_ORDEM, len(_GRUPOS)]:
        if i in grupos:
            titulo = _GRUPOS[i][0 if pt else 1] if i < len(_GRUPOS) else ("Outros" if pt else "Other")
            L += [f"## {titulo}", "", *cab, *grupos[i], ""]
    passou = [nome_de(a[1]) for a in auditoria if a[0].upper() in _MARCAS_OK]
    if passou:
        L += [("Checagens do delineamento sem aviso: " if pt else "Design checks with no warning: ") + ", ".join(passou) + ".", ""]
    if notas:
        L += ["## " + ("Notas das tabelas" if pt else "Table notes"), ""] + [f"[{n}] {t}" for n, t in enumerate(notas, 1)] + [""]
    if pt:   # o .txt original vem sem acentos
        from guaraci.pre_interpretacao import _acentos
        L = [_acentos(ln) for ln in L]
    L += ["---", "",
          "Notas metodológicas, parâmetros usados e demais detalhes continuam em `resumo_modelo.txt`, nesta pasta." if pt else
          "Methodological notes, settings used and other details remain in `resumo_modelo.txt`, in this folder."]
    return "\n".join(L) + "\n"


def gravar_resumo_legivel(pasta_relatorios: str, lang: str = "PT") -> Optional[str]:
    """Grava resumo_modelo_legivel.md ao lado do resumo_modelo.txt; None se nao houver resumo."""
    origem = os.path.join(pasta_relatorios, "resumo_modelo.txt")
    if not os.path.isfile(origem):
        return None
    from guaraci.resumo_parse import ler_resumo_canonico
    with open(origem, encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    destino = os.path.join(pasta_relatorios, NOME_ARQUIVO_LEGIVEL)
    conteudo = formatar_resumo_legivel(txt, ler_resumo_canonico(origem) or "", lang)
    with open(destino, "w", encoding="utf-8") as fh:
        fh.write(conteudo)
    return destino
