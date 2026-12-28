# -*- coding: utf-8 -*-
"""validacao_metodo.py -- `guaraci validar-metodo`: desempenho de um metodo multivariado, nivel a nivel, na
unidade do teor, a partir das predicoes de amostras com valor de referencia.

Por nivel (valor de referencia):
- exatidao: vies medio por AMOSTRA (predito - referencia), intervalo t e recuperacao;
- precisao: repetibilidade (leituras da mesma amostra na mesma sessao) e precisao intermediaria (acrescenta a
  variacao entre sessoes), por componentes de variancia da ANOVA de um fator, agregados entre as amostras do nivel;
- erro total estimado: raiz(vies^2 + s_intermediaria^2);
- deteccao: fracao de amostras com predicao acima de um limite declarado, com intervalo de Wilson.

O que NAO e': nao e' incerteza de medicao no sentido do GUM (falta a incerteza do metodo de referencia), nao e'
perfil de exatidao com intervalo de tolerancia, e nao aprova nada: os criterios de aceitacao sao do usuario.
As amostras precisam ser independentes da calibracao; o programa nao tem como verificar isso.
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["componentes_de_precisao", "avaliar", "intervalo_wilson", "executar"]


def componentes_de_precisao(valores: Sequence[float], amostras: Sequence[Any],
                            sessoes: Sequence[Any]) -> Dict[str, Any]:
    """Repetibilidade e precisao intermediaria das predicoes. Cada amostra e' um estudo de um fator (sessao);
    as somas de quadrados e os graus de liberdade sao somados entre amostras. `None` onde o delineamento nao
    permite estimar (sem replica na sessao, ou uma sessao so')."""
    t = pd.DataFrame({"y": np.asarray(valores, dtype=float), "a": list(amostras), "s": list(sessoes)})
    sq_dentro = sq_entre = n0_num = 0.0
    gl_dentro = gl_entre = 0
    for _a, g in t.groupby("a", sort=False):
        por_sessao = g.groupby("s", sort=False)["y"]
        n = por_sessao.size().to_numpy(dtype=float)
        medias = por_sessao.mean().to_numpy()
        sq_dentro += float(((g["y"] - por_sessao.transform("mean")) ** 2).sum())
        gl_dentro += int(n.sum() - n.size)
        if n.size > 1:
            sq_entre += float(np.sum(n * (medias - g["y"].mean()) ** 2))
            gl_entre += n.size - 1
            n0_num += float(n.sum() - np.sum(n ** 2) / n.sum())
    res: Dict[str, Any] = {"s_r": None, "s_ip": None, "gl_r": gl_dentro, "gl_entre": gl_entre}
    if gl_dentro:
        msw = sq_dentro / gl_dentro
        res["s_r"] = float(np.sqrt(msw))
        if gl_entre:
            var_sessao = max(0.0, (sq_entre / gl_entre - msw) / (n0_num / gl_entre))
            res["s_ip"] = float(np.sqrt(msw + var_sessao))
    return res


def intervalo_wilson(acertos: int, n: int, alfa: float = 0.05) -> tuple:
    """Intervalo de Wilson para uma proporcao."""
    z = float(stats.norm.ppf(1 - alfa / 2))
    p = acertos / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    m = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (float(max(0.0, c - m)), float(min(1.0, c + m)))


def avaliar(tabela: pd.DataFrame, ref: str, pred: str, amostra: str, sessao: str = "",
            limite: Optional[float] = None, alfa: float = 0.05) -> List[Dict[str, Any]]:
    """Uma linha por nivel de referencia. A unidade para vies e deteccao e' a amostra (media das leituras)."""
    if tabela[[ref, pred]].isna().any().any() or tabela[amostra].isna().any():
        raise ValueError("ha' valor vazio em referencia, predito ou amostra")
    conflito = tabela.groupby(amostra)[ref].nunique()
    if (conflito > 1).any():
        nomes = ", ".join(str(x) for x in conflito[conflito > 1].index[:5])
        raise ValueError(f"a mesma amostra com valores de referencia diferentes: {nomes}")
    saida: List[Dict[str, Any]] = []
    for nivel, g in tabela.groupby(tabela[ref].round(9), sort=True):
        medias = g.groupby(amostra, sort=False)[pred].mean().to_numpy(dtype=float)
        n = medias.size
        vies = float(medias.mean() - nivel)
        ic = None
        if n > 1:
            meia = float(stats.t.ppf(1 - alfa / 2, n - 1) * medias.std(ddof=1) / np.sqrt(n))
            ic = (vies - meia, vies + meia)
        prec = componentes_de_precisao(g[pred].tolist(), g[amostra].tolist(), g[sessao].tolist() if sessao else [0] * len(g))
        linha: Dict[str, Any] = {
            "nivel": float(nivel), "n_amostras": int(n), "n_leituras": int(len(g)), "vies": vies, "ic_vies": ic,
            "recuperacao": float(100 * medias.mean() / nivel) if nivel != 0 else None,
            "s_r": prec["s_r"], "s_ip": prec["s_ip"],
            "erro_total": float(np.sqrt(vies ** 2 + prec["s_ip"] ** 2)) if prec["s_ip"] is not None else None,
        }
        if limite is not None:
            acima = int(np.sum(medias > limite))
            linha.update(acima=acima, taxa=acima / n, ic_taxa=intervalo_wilson(acima, n, alfa))
        saida.append(linha)
    return saida


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


def _n(v: Optional[float]) -> str:
    return "-" if v is None else f"{v:.4g}"


def _imprimir(linhas: List[Dict[str, Any]], a: argparse.Namespace) -> int:
    print(_pt(f"Validacao por nivel ({len(linhas)} nivel(is); unidade: a do teor)",
              f"Validation by level ({len(linhas)} level(s); unit: that of the content)"))
    cab = [_pt("nivel", "level"), _pt("amostras", "samples"), _pt("leituras", "readings"), _pt("vies", "bias"),
           _pt("rec. %", "rec. %"), "s_r", "s_ip", _pt("erro total", "total error")]
    if a.limite_deteccao is not None:
        cab.append(_pt("detectadas (IC 95 %)", "detected (95 % CI)"))
    corpo = []
    for r in linhas:
        c = [_n(r["nivel"]), str(r["n_amostras"]), str(r["n_leituras"]), _n(r["vies"]), _n(r["recuperacao"]),
             _n(r["s_r"]), _n(r["s_ip"]), _n(r["erro_total"])]
        if a.limite_deteccao is not None:
            c.append(f"{r['acima']}/{r['n_amostras']} ({100 * r['ic_taxa'][0]:.0f}-{100 * r['ic_taxa'][1]:.0f} %)")
        corpo.append(c)
    larg = [max(len(x[i]) for x in [cab] + corpo) for i in range(len(cab))]
    for c in [cab] + corpo:
        print("  " + "  ".join(v.rjust(w) for v, w in zip(c, larg)))

    if a.figura_csv:
        pd.DataFrame(linhas).to_csv(a.figura_csv, index=False)
    avisos = []
    if any(r["n_amostras"] < 3 for r in linhas):
        avisos.append(_pt("ha' nivel com menos de 3 amostras: o vies dele nao tem peso.",
                          "some level has fewer than 3 samples: its bias carries little weight."))
    if any(r["s_r"] is None for r in linhas):
        avisos.append(_pt("sem leituras repetidas da mesma amostra na mesma sessao, a repetibilidade (s_r) nao existe.",
                          "without repeated readings of a sample in one session there is no repeatability (s_r)."))
    if not a.sessao:
        avisos.append(_pt("sem --sessao nao ha' precisao intermediaria (s_ip) nem erro total.",
                          "without --sessao there is no intermediate precision (s_ip) nor total error."))
    elif any(r["s_ip"] is None for r in linhas):
        avisos.append(_pt("ha' nivel medido em uma sessao so': sem precisao intermediaria.",
                          "some level was measured in a single session: no intermediate precision."))
    for x in avisos:
        print(_pt("  [ATENCAO] ", "  [WARNING] ") + x)

    reprovados = []
    for r in linhas:
        for chave, limite, nome in (("vies", a.aceite_vies, _pt("vies", "bias")),
                                    ("erro_total", a.aceite_erro, _pt("erro total", "total error"))):
            if limite is None:
                continue
            if r[chave] is None:
                reprovados.append(f"{nome} @ {_n(r['nivel'])}: {_pt('nao estimavel', 'not estimable')}")
            elif abs(r[chave]) > limite:
                reprovados.append(f"{nome} @ {_n(r['nivel'])}: {_n(r[chave])} > {_n(limite)}")
    if a.aceite_vies is None and a.aceite_erro is None:
        print(_pt("Sem criterio de aceitacao declarado (--aceite-vies, --aceite-erro): o programa nao julga.",
                  "No acceptance criterion given (--aceite-vies, --aceite-erro): the program does not judge."))
        codigo = 0
    elif reprovados:
        print(_pt("Fora do criterio que voce declarou:", "Outside the criterion you gave:"))
        for x in reprovados:
            print("  " + x)
        codigo = 1
    else:
        print(_pt("Todos os niveis dentro do criterio que voce declarou.", "All levels within your criterion."))
        codigo = 0
    print(_pt("As amostras precisam ser independentes da calibracao; isto o programa nao verifica.",
              "The samples must be independent of the calibration; the program cannot check that."))
    return codigo


def executar(args: Sequence[str]) -> int:
    """0 sem reprovacao, 1 fora do criterio declarado, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci validar-metodo", exit_on_error=False, description=_pt(
        "Vies, precisao, erro total e taxa de deteccao por nivel, na unidade do teor.",
        "Bias, precision, total error and detection rate by level, in content units."))
    p.add_argument("tabela", nargs="?", help=_pt("CSV com uma linha por leitura", "CSV with one row per reading"))
    p.add_argument("--ref", default="", help=_pt("coluna do valor de referencia", "reference value column"))
    p.add_argument("--pred", default="", help=_pt("coluna do valor predito", "predicted value column"))
    p.add_argument("--amostra", default="", help=_pt("coluna da amostra fisica", "physical sample column"))
    p.add_argument("--sessao", default="", help=_pt("coluna do dia ou sessao", "day or session column"))
    p.add_argument("--limite-deteccao", type=float, default=None,
                   help=_pt("predicao acima disto conta como detectada", "predictions above this count as detected"))
    p.add_argument("--aceite-vies", type=float, default=None, help=_pt("maior vies aceito", "largest accepted bias"))
    p.add_argument("--aceite-erro", type=float, default=None,
                   help=_pt("maior erro total aceito", "largest accepted total error"))
    p.add_argument("--saida", dest="figura_csv", default="", help=_pt("grava a tabela em CSV", "writes the table to CSV"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci validar-metodo: {e}", file=sys.stderr)
        return 2
    if not (a.tabela and a.ref and a.pred and a.amostra):
        p.print_help()
        return 2
    from guaraci.controle_resultados import _ler
    try:
        from guaraci.csv_robusto import ler_csv
        colunas = list(ler_csv(a.tabela, nrows=1).columns)
        if a.sessao and a.sessao not in colunas:
            raise ValueError(_pt(f"coluna {a.sessao} nao existe", f"column {a.sessao} not found"))
        t = _ler(a.tabela, a.ref, a.pred, "", a.amostra)     # ordenar pela amostra tambem confere que ela existe
        return _imprimir(avaliar(t, a.ref, a.pred, a.amostra, a.sessao, a.limite_deteccao), a)
    except (ValueError, OSError, csv.Error) as e:   # csv.Error: arquivo vazio
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
