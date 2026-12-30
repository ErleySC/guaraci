# -*- coding: utf-8 -*-
"""desempenho_classes.py -- `guaraci sensibilidade`: sensibilidade e especificidade por classe, contando
AMOSTRAS fisicas e com intervalo de Wilson (1927), a partir de uma tabela com classe real e classe atribuida.

Para cada classe: sensibilidade = amostras dela atribuidas a ela / amostras dela; especificidade = amostras de
outras classes NAO atribuidas a ela / amostras de outras classes. A amostra e' atribuida a uma classe quando mais
da metade das suas leituras diz essa classe. Empate nao favorece o modelo: nao conta como acerto na
sensibilidade nem como recusa na especificidade.

O que NAO e': nao e' validacao. O programa nao tem como saber se as amostras ficaram fora do treino, e o
intervalo cobre so' o sorteio das amostras, nao a troca de instrumento, lote ou dia.
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from guaraci.validacao_metodo import intervalo_wilson

__all__ = ["avaliar_classes", "executar"]

N_POUCAS = 10


def avaliar_classes(tabela: pd.DataFrame, real: str, pred: str, amostra: str,
                    positiva: Optional[str] = None, alfa: float = 0.05) -> List[Dict[str, Any]]:
    """Uma linha por classe real (ou so' `positiva`)."""
    t = tabela[[amostra, real, pred]]
    if t.isna().any().any() or (t.astype(str).apply(lambda c: c.str.strip()) == "").any().any():
        raise ValueError("ha' valor vazio em amostra, classe real ou classe predita")
    t = t.astype(str).apply(lambda c: c.str.strip())
    conflito = t.groupby(amostra)[real].nunique()
    if (conflito > 1).any():
        nomes = ", ".join(str(x) for x in conflito[conflito > 1].index[:5])
        raise ValueError(f"a mesma amostra com classes reais diferentes: {nomes}")
    reais = t.groupby(amostra, sort=False)[real].first()
    classes = [positiva] if positiva is not None else sorted(reais.unique())
    if positiva is not None and positiva not in set(reais):
        raise ValueError(f"nenhuma amostra da classe {positiva}; classes: {', '.join(sorted(reais.unique()))}")
    saida: List[Dict[str, Any]] = []
    for c in classes:
        # fracao das leituras de cada amostra que dizem c
        fracao = (t[pred] == c).groupby(t[amostra], sort=False).mean().reindex(reais.index)
        dela = reais == c
        n_pos, n_neg = int(dela.sum()), int((~dela).sum())
        vp = int((fracao[dela] > 0.5).sum())
        vn = int((fracao[~dela] < 0.5).sum())
        saida.append({
            "classe": c, "n_pos": n_pos, "vp": vp, "n_neg": n_neg, "vn": vn,
            "empates": int((fracao == 0.5).sum()),
            "sensibilidade": vp / n_pos if n_pos else None,
            "ic_sensibilidade": intervalo_wilson(vp, n_pos, alfa) if n_pos else None,
            "especificidade": vn / n_neg if n_neg else None,
            "ic_especificidade": intervalo_wilson(vn, n_neg, alfa) if n_neg else None,
        })
    return saida


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


def _celula(k: int, n: int, ic: Optional[tuple]) -> str:
    if ic is None:
        return "-"
    return f"{k}/{n} = {100 * k / n:.0f} % ({100 * ic[0]:.0f}-{100 * ic[1]:.0f} %)"


def _imprimir(linhas: List[Dict[str, Any]], n_amostras: int, n_leituras: int) -> None:
    print(_pt(f"Sensibilidade e especificidade por amostra fisica: {n_amostras} amostra(s), {n_leituras} leitura(s); "
              "intervalo de Wilson de 95 %",
              f"Sensitivity and specificity per physical sample: {n_amostras} sample(s), {n_leituras} reading(s); "
              "95 % Wilson interval"))
    cab = [_pt("classe", "class"), _pt("sensibilidade", "sensitivity"), _pt("especificidade", "specificity")]
    corpo = [[str(r["classe"]), _celula(r["vp"], r["n_pos"], r["ic_sensibilidade"]),
              _celula(r["vn"], r["n_neg"], r["ic_especificidade"])] for r in linhas]
    larg = [max(len(x[i]) for x in [cab] + corpo) for i in range(3)]
    for c in [cab] + corpo:
        print("  " + "  ".join(v.ljust(w) for v, w in zip(c, larg)))
    avisos = []
    poucas = [str(r["classe"]) for r in linhas if r["n_pos"] < N_POUCAS or 0 < r["n_neg"] < N_POUCAS]
    if poucas:
        avisos.append(_pt(f"menos de {N_POUCAS} amostras de um dos lados em: {', '.join(poucas)}. Leia o intervalo, "
                          "nao a porcentagem.",
                          f"fewer than {N_POUCAS} samples on one side for: {', '.join(poucas)}. Read the interval, "
                          "not the percentage."))
    if any(r["n_neg"] == 0 for r in linhas):
        avisos.append(_pt("so' ha' uma classe real: sem amostra de fora nao existe especificidade.",
                          "there is a single true class: without outside samples there is no specificity."))
    if any(r["empates"] for r in linhas):
        avisos.append(_pt("houve amostra com metade das leituras para cada lado: contada contra o modelo.",
                          "some sample had half its readings each way: counted against the model."))
    for a in avisos:
        print(_pt("  [ATENCAO] ", "  [WARNING] ") + a)
    print(_pt("As amostras precisam ser independentes do treino; isto o programa nao verifica.",
              "The samples must be independent of training; the program cannot check that."))


def executar(args: Sequence[str]) -> int:
    """0 calculado, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci sensibilidade", exit_on_error=False, description=_pt(
        "Sensibilidade e especificidade por classe, contando amostras fisicas, com intervalo.",
        "Sensitivity and specificity per class, counting physical samples, with intervals."))
    p.add_argument("tabela", nargs="?", help=_pt("CSV com uma linha por leitura", "CSV with one row per reading"))
    p.add_argument("--real", default="", help=_pt("coluna da classe verdadeira", "true class column"))
    p.add_argument("--pred", default="", help=_pt("coluna da classe atribuida", "assigned class column"))
    p.add_argument("--amostra", default="", help=_pt("coluna da amostra fisica", "physical sample column"))
    p.add_argument("--classe", default=None, help=_pt(
        "avalia so' esta classe (autenticacao: tudo que nao for ela conta como recusado)",
        "evaluates only this class (authentication: anything else counts as rejected)"))
    p.add_argument("--saida", default="", help=_pt("grava a tabela em CSV", "writes the table to CSV"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci sensibilidade: {e}", file=sys.stderr)
        return 2
    if not (a.tabela and a.real and a.pred and a.amostra):
        p.print_help()
        return 2
    from guaraci.csv_robusto import ler_csv
    try:
        t = ler_csv(a.tabela, dtype=str)    # "01" e "1" sao amostras diferentes
        faltam = [c for c in (a.real, a.pred, a.amostra) if c not in t.columns]
        if faltam:
            cols = ", ".join(str(c) for c in t.columns)
            raise ValueError(_pt(f"coluna(s) {', '.join(faltam)} nao existe(m). Colunas: {cols}",
                                 f"column(s) {', '.join(faltam)} not found. Columns: {cols}"))
        classe = None if a.classe is None else a.classe.strip()
        linhas = avaliar_classes(t, a.real, a.pred, a.amostra, classe)
        _imprimir(linhas, int(t[a.amostra].str.strip().nunique()), len(t))
        if a.saida:
            pd.DataFrame(linhas).to_csv(a.saida, index=False)
    except (ValueError, OSError, csv.Error) as e:
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
    return 0
