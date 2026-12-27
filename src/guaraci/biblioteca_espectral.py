# -*- coding: utf-8 -*-
"""biblioteca_espectral.py -- `guaraci biblioteca`: com que material de uma biblioteca este espectro se parece,
ou com nenhum.

Metodo: 1a derivada de Savitzky-Golay seguida de SNV; semelhanca = correlacao de Pearson; a pontuacao de um
material e' a maior entre os espectros dele. O limite de aceitacao sai da propria biblioteca: cada espectro e'
retirado e comparado com os demais do mesmo material, e o limite e' o quantil baixo dessas pontuacoes.

A biblioteca mede o proprio erro e o programa o mostra antes das respostas:
- reconhecidos: espectro retirado que volta ao seu material, acima do limite;
- falsos conhecidos: retirando o material INTEIRO, a fracao dos seus espectros que ainda passa do limite com
  outro material. E' a chance de um composto ausente ser chamado pelo nome de um presente.

Nao e' identificacao confirmatoria: semelhanca alta nao prova identidade (misturas, polimorfos e grupos
quimicos parecidos passam). Material com um espectro so' nao contribui para o limite.
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

__all__ = ["preparar", "semelhanca", "avaliar_biblioteca", "identificar", "executar"]


def preparar(X: np.ndarray, janela: int = 11) -> np.ndarray:
    """1a derivada (Savitzky-Golay, grau 2) e SNV, linha a linha. Devolve linhas de norma 1, centradas."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if not np.isfinite(X).all():
        raise ValueError("ha' valor vazio ou nao numerico nos espectros")
    if X.shape[1] <= janela:
        raise ValueError(f"o espectro precisa de mais de {janela} pontos")
    D = savgol_filter(X, janela, 2, deriv=1, axis=1)
    D = D - D.mean(axis=1, keepdims=True)
    norma = np.linalg.norm(D, axis=1, keepdims=True)
    if (norma == 0).any():
        raise ValueError("ha' espectro sem nenhuma variacao (linha reta)")
    return D / norma


def semelhanca(consulta: np.ndarray, biblioteca: np.ndarray) -> np.ndarray:
    """Correlacao de Pearson entre cada linha preparada de `consulta` e de `biblioteca`."""
    return np.clip(consulta @ biblioteca.T, -1.0, 1.0)


def avaliar_biblioteca(P: np.ndarray, materiais: np.ndarray, *, quantil: float = 0.05) -> Dict[str, Any]:
    """Limite de aceitacao e taxas de erro estimadas so' com a biblioteca (`P` ja' preparada)."""
    S = semelhanca(P, P)
    np.fill_diagonal(S, -np.inf)
    mesmo = materiais[:, None] == materiais[None, :]
    intra = np.where(mesmo, S, -np.inf).max(axis=1)          # melhor vizinho do proprio material
    outro = np.where(mesmo, -np.inf, S)
    com_replica = np.isfinite(intra)
    res: Dict[str, Any] = {"n_espectros": int(materiais.size), "n_materiais": int(np.unique(materiais).size),
                           "n_com_replica": int(com_replica.sum()), "limite": None,
                           "reconhecidos": None, "falsos_conhecidos": None}
    if not com_replica.any():
        return res
    limite = float(np.quantile(intra[com_replica], quantil, method="lower"))
    res["limite"] = limite
    certos = (intra >= limite) & (intra > outro.max(axis=1))
    res["reconhecidos"] = float(certos[com_replica].mean())
    if res["n_materiais"] > 1:
        res["falsos_conhecidos"] = float((outro.max(axis=1) >= limite).mean())
    return res


def identificar(Pq: np.ndarray, P: np.ndarray, materiais: np.ndarray, limite: Optional[float],
                quantos: int = 3) -> List[Dict[str, Any]]:
    """Os `quantos` materiais mais parecidos com cada consulta. `aceito` e' None quando nao ha' limite."""
    S = semelhanca(Pq, P)
    nomes = np.unique(materiais)
    por_material = np.stack([S[:, materiais == m].max(axis=1) for m in nomes], axis=1)
    saida = []
    for linha in por_material:
        ordem = np.argsort(linha)[::-1][:quantos]
        saida.append({"candidatos": [(str(nomes[i]), float(linha[i])) for i in ordem],
                      "aceito": None if limite is None else bool(linha[ordem[0]] >= limite)})
    return saida


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


def _ler_espectros(caminho: str, classe: str) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """CSV do mesmo formato do modo `csv`: uma linha por espectro, colunas de cabecalho numerico = eixo."""
    from guaraci.csv_robusto import ler_csv
    t = ler_csv(caminho)
    colunas, eixo = [], []
    for c in t.columns:
        if c == classe:
            continue
        try:
            eixo.append(float(str(c).strip().replace(",", ".")))
            colunas.append(c)
        except ValueError:
            continue
    if len(colunas) < 2:
        raise ValueError(_pt(f"{caminho}: nao achei colunas espectrais (cabecalhos numericos)",
                             f"{caminho}: no spectral columns found (numeric headers)"))
    ordem = np.argsort(eixo)
    x = np.asarray(eixo, dtype=float)[ordem]
    if np.any(np.diff(x) == 0):
        raise ValueError(_pt(f"{caminho}: eixo com valores repetidos", f"{caminho}: repeated axis values"))
    cru = t[[colunas[i] for i in ordem]].apply(lambda s: s.astype(str).str.strip().str.replace(",", ".", regex=False))
    X = cru.to_numpy(dtype=float)     # planilha em pt-BR escreve 0,027
    if not np.isfinite(X).all():
        raise ValueError(_pt(f"{caminho}: ha' valor vazio no espectro", f"{caminho}: empty value in a spectrum"))
    return t, x, X


def executar(args: Sequence[str]) -> int:
    """0 todos aceitos, 1 algum recusado (ou sem limite), 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci biblioteca", exit_on_error=False, description=_pt(
        "Compara espectros com uma biblioteca e recusa o que nao se parece com nada.",
        "Compares spectra with a library and rejects what resembles nothing."))
    p.add_argument("biblioteca", nargs="?", help=_pt("CSV de referencia", "reference CSV"))
    p.add_argument("amostras", nargs="?", help=_pt("CSV dos espectros a identificar", "CSV of spectra to identify"))
    p.add_argument("--material", default="", help=_pt("coluna com o nome do material", "material name column"))
    p.add_argument("--quantil", type=float, default=0.05,
                   help=_pt("fracao de espectros da propria biblioteca que o limite deixa de fora (padrao 0.05)",
                            "fraction of the library's own spectra the threshold leaves out (default 0.05)"))
    p.add_argument("--saida", default="", help=_pt("grava as respostas em CSV", "writes the answers to CSV"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci biblioteca: {e}", file=sys.stderr)
        return 2
    if not (a.biblioteca and a.amostras and a.material):
        p.print_help()
        return 2
    try:
        if not 0 <= a.quantil < 0.5:
            raise ValueError(_pt("--quantil precisa estar entre 0 e 0,5", "--quantil must be between 0 and 0.5"))
        tb, xb, Xb = _ler_espectros(a.biblioteca, a.material)
        if a.material not in tb.columns:
            raise ValueError(_pt(f"coluna {a.material} nao existe na biblioteca",
                                 f"column {a.material} not found in the library"))
        if tb[a.material].isna().any():
            raise ValueError(_pt("ha' espectro da biblioteca sem nome de material",
                                 "a library spectrum has no material name"))
        _ta, xa, Xa = _ler_espectros(a.amostras, a.material)
        passo = float(np.median(np.diff(xb)))
        if xa[0] > xb[0] + passo or xa[-1] < xb[-1] - passo:
            raise ValueError(_pt(f"as amostras cobrem {xa[0]:g} a {xa[-1]:g} e a biblioteca {xb[0]:g} a {xb[-1]:g}; "
                                 "as amostras precisam cobrir a faixa toda da biblioteca",
                                 f"samples cover {xa[0]:g} to {xa[-1]:g} and the library {xb[0]:g} to {xb[-1]:g}; "
                                 "samples must cover the whole library range"))
        interpolado = xa.shape != xb.shape or not np.allclose(xa, xb)
        if interpolado:
            Xa = np.stack([np.interp(xb, xa, linha) for linha in Xa])
        materiais = tb[a.material].astype(str).to_numpy()
        P = preparar(Xb)
        aval = avaliar_biblioteca(P, materiais, quantil=a.quantil)
        respostas = identificar(preparar(Xa), P, materiais, aval["limite"])
        _imprimir(aval, respostas, interpolado)
        if a.saida:
            pd.DataFrame([{"espectro": i + 1, "aceito": r["aceito"],
                           **{f"material_{j + 1}": m for j, (m, _s) in enumerate(r["candidatos"])},
                           **{f"semelhanca_{j + 1}": s for j, (_m, s) in enumerate(r["candidatos"])}}
                          for i, r in enumerate(respostas)]).to_csv(a.saida, index=False)
    except (ValueError, OSError, csv.Error) as e:   # csv.Error: arquivo vazio
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
    return 0 if all(r["aceito"] for r in respostas) else 1


def _imprimir(aval: Dict[str, Any], respostas: List[Dict[str, Any]], interpolado: bool) -> None:
    print(_pt(f"Biblioteca: {aval['n_espectros']} espectros, {aval['n_materiais']} materiais.",
              f"Library: {aval['n_espectros']} spectra, {aval['n_materiais']} materials."))
    if aval["limite"] is None:
        print(_pt("  [ATENCAO] nenhum material tem replica: nao ha' como fixar um limite. Os nomes abaixo sao so' os "
                  "mais parecidos; NADA e' recusado, e um composto ausente tambem recebe um nome.",
                  "  [WARNING] no material has replicates: no threshold can be set. The names below are only the "
                  "closest ones; NOTHING is rejected, and an absent compound also gets a name."))
    else:
        print(_pt(f"  limite de aceitacao: {aval['limite']:.4f} (de {aval['n_com_replica']} espectros com replica)",
                  f"  acceptance threshold: {aval['limite']:.4f} (from {aval['n_com_replica']} replicated spectra)"))
        print(_pt(f"  reconhecidos na propria biblioteca: {100 * aval['reconhecidos']:.0f} %",
                  f"  recognised within the library: {100 * aval['reconhecidos']:.0f} %"))
        if aval["falsos_conhecidos"] is not None:
            print(_pt(f"  composto AUSENTE que ainda assim passaria: {100 * aval['falsos_conhecidos']:.0f} % "
                      "(estimado retirando um material por vez)",
                      f"  ABSENT compound that would still pass: {100 * aval['falsos_conhecidos']:.0f} % "
                      "(estimated by removing one material at a time)"))
    if interpolado:
        print(_pt("  as amostras foram interpoladas para o eixo da biblioteca.",
                  "  samples were interpolated onto the library axis."))
    for i, r in enumerate(respostas, 1):
        cand = "; ".join(f"{m} ({s:.4f})" for m, s in r["candidatos"])
        if r["aceito"]:
            print(_pt(f"  {i}: parece {r['candidatos'][0][0]}  |  {cand}", f"  {i}: resembles {r['candidatos'][0][0]}  |  {cand}"))
        elif r["aceito"] is None:
            print(f"  {i}: {cand}")
        else:
            print(_pt(f"  {i}: NENHUM acima do limite  |  mais proximos: {cand}",
                      f"  {i}: NONE above the threshold  |  closest: {cand}"))
    print(_pt("Semelhanca alta nao confirma identidade: confirme por outro metodo.",
              "High similarity does not confirm identity: confirm with another method."))
