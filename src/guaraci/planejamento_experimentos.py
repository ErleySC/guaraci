# -*- coding: utf-8 -*-
"""planejamento_experimentos.py -- `guaraci doe`: gerar um planejamento de experimentos e analisar as respostas.

Planejamentos: fatorial completo de dois niveis (com pontos centrais) e composto central (Box e Wilson), de face
centrada (padrao: nenhum ensaio sai da faixa declarada) ou rotacional. A ordem dos ensaios sai sorteada.

Analise: minimos quadrados nos fatores codificados (-1 a +1), modelo linear, com interacoes ou quadratico;
erro padrao e teste t de cada coeficiente; R2, R2 ajustado e R2 de predicao (PRESS); falta de ajuste (teste F)
quando ha' ensaios repetidos; no quadratico, o ponto estacionario e a sua natureza.

Limites: supoe erros independentes, de variancia constante e aproximadamente normais, e nao testa isso sozinho;
fatorial fracionado e planejamento de misturas nao estao aqui; um otimo fora da regiao ensaiada e' extrapolacao.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["fatorial_completo", "composto_central", "matriz_do_modelo", "ajustar", "executar"]

MODELOS = ("linear", "interacoes", "quadratico")


def fatorial_completo(k: int, centrais: int = 3) -> np.ndarray:
    """2^k pontos codificados mais `centrais` repeticoes do centro."""
    if not 2 <= k <= 7:
        raise ValueError("o fatorial completo aqui aceita de 2 a 7 fatores")
    cantos = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
    return np.vstack([cantos, np.zeros((centrais, k))])


def composto_central(k: int, centrais: int = 4, alfa: str = "face") -> np.ndarray:
    """Fatorial + 2k pontos axiais + centro. `alfa`: "face" (1) ou "rotacional" ((2^k)^(1/4))."""
    if alfa not in ("face", "rotacional"):
        raise ValueError("alfa precisa ser 'face' ou 'rotacional'")
    a = 1.0 if alfa == "face" else float((2 ** k) ** 0.25)
    axiais = np.zeros((2 * k, k))
    for i in range(k):
        axiais[2 * i, i], axiais[2 * i + 1, i] = -a, a
    return np.vstack([fatorial_completo(k, 0), axiais, np.zeros((centrais, k))])


def matriz_do_modelo(C: np.ndarray, nomes: Sequence[str], modelo: str) -> Tuple[np.ndarray, List[str]]:
    if modelo not in MODELOS:
        raise ValueError(f"modelo precisa ser um de {', '.join(MODELOS)}")
    k = C.shape[1]
    colunas, termos = [np.ones(len(C))], ["intercepto"]
    for i in range(k):
        colunas.append(C[:, i])
        termos.append(nomes[i])
    if modelo != "linear":
        for i, j in itertools.combinations(range(k), 2):
            colunas.append(C[:, i] * C[:, j])
            termos.append(f"{nomes[i]}*{nomes[j]}")
    if modelo == "quadratico":
        for i in range(k):
            colunas.append(C[:, i] ** 2)
            termos.append(f"{nomes[i]}^2")
    return np.column_stack(colunas), termos


def ajustar(C: np.ndarray, y: "np.ndarray | Sequence[float]", nomes: Sequence[str], modelo: str = "quadratico") -> Dict[str, Any]:
    """Ajuste nos fatores codificados. Recusa delineamento que nao estima todos os termos."""
    C = np.asarray(C, dtype=float)
    y = np.asarray(y, dtype=float)
    X, termos = matriz_do_modelo(C, nomes, modelo)
    n, p = X.shape
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("ha' valor vazio ou nao numerico")
    if n <= p:
        raise ValueError(f"o modelo tem {p} termos e so' ha' {n} ensaios: sobra nada para estimar o erro")
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("este planejamento nao separa todos os termos do modelo (faltam niveis); "
                         "use um modelo mais simples ou um planejamento composto central")
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    res = y - X @ b
    gl = n - p
    sqr = float(res @ res)
    s2 = sqr / gl
    ep = np.sqrt(np.clip(np.diag(XtXi) * s2, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(ep > 0, b / ep, np.inf)
    sqt = float(np.sum((y - y.mean()) ** 2))
    h = np.sum((X @ XtXi) * X, axis=1)
    press = float(np.sum((res / (1 - h)) ** 2)) if np.all(h < 1 - 1e-10) else None
    out: Dict[str, Any] = {
        "termos": termos, "coeficientes": b, "erro_padrao": ep, "p": 2 * stats.t.sf(np.abs(t), gl), "gl": gl,
        "r2": 1 - sqr / sqt if sqt > 0 else None,
        "r2_ajustado": 1 - s2 / (sqt / (n - 1)) if sqt > 0 else None,
        "r2_predicao": 1 - press / sqt if press is not None and sqt > 0 else None,
        "s": float(np.sqrt(s2)), "falta_de_ajuste": None, "estacionario": None,
    }
    # falta de ajuste: separa o residuo em erro puro (entre ensaios iguais) e o resto
    _, grupo = np.unique(np.round(C, 9), axis=0, return_inverse=True)
    medias = pd.Series(y).groupby(grupo).transform("mean").to_numpy()
    n_pontos = int(np.max(grupo)) + 1
    gl_puro, gl_falta = n - n_pontos, n_pontos - p
    sq_puro = float(np.sum((y - medias) ** 2))
    if gl_puro > 0 and gl_falta > 0 and sq_puro > 0:
        f = ((sqr - sq_puro) / gl_falta) / (sq_puro / gl_puro)
        out["falta_de_ajuste"] = {"F": float(f), "p": float(stats.f.sf(f, gl_falta, gl_puro)),
                                  "gl": (gl_falta, gl_puro)}
    if modelo == "quadratico":
        k = C.shape[1]
        B = np.zeros((k, k))
        idx = 1 + k
        for i, j in itertools.combinations(range(k), 2):
            B[i, j] = B[j, i] = b[idx] / 2
            idx += 1
        for i in range(k):
            B[i, i] = b[idx + i]
        autovalores = np.linalg.eigvalsh(B)
        if np.min(np.abs(autovalores)) > 1e-9 * max(1.0, float(np.max(np.abs(autovalores)))):
            x = np.linalg.solve(B, -b[1:1 + k] / 2)
            natureza = ("maximo" if np.max(autovalores) < 0 else "minimo" if np.min(autovalores) > 0 else "sela")
            out["estacionario"] = {"codificado": x, "natureza": natureza,
                                   "resposta": float(matriz_do_modelo(x[None, :], nomes, modelo)[0][0] @ b),
                                   "dentro": bool(np.all(np.abs(x) <= np.max(np.abs(C), axis=0) + 1e-9))}
    return out


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


def _fatores(texto: str) -> List[Tuple[str, float, float]]:
    """ "temperatura:20:60,tempo:5:30" -> [(nome, baixo, alto)]."""
    saida = []
    for parte in texto.split(","):
        pedacos = [x.strip() for x in parte.split(":")]
        try:
            nome, baixo, alto = pedacos[0], float(pedacos[1]), float(pedacos[2])
            ok = len(pedacos) == 3 and nome and alto > baixo
        except (IndexError, ValueError):
            ok = False
        if not ok:
            raise ValueError(_pt(f"fator mal escrito: {parte!r}. Use nome:minimo:maximo (ex.: temperatura:20:60)",
                                 f"bad factor: {parte!r}. Use name:low:high (e.g. temperature:20:60)"))
        saida.append((nome, baixo, alto))
    if len({n for n, _b, _a in saida}) != len(saida):
        raise ValueError(_pt("ha' fator repetido", "a factor is repeated"))
    return saida


def _gerar(a: argparse.Namespace) -> int:
    fatores = _fatores(a.fatores)
    k = len(fatores)
    centrais = a.centrais if a.centrais is not None else (4 if a.tipo == "ccd" else 3)
    C = composto_central(k, centrais, a.alfa) if a.tipo == "ccd" else fatorial_completo(k, centrais)
    ordem = np.random.default_rng(a.semente).permutation(len(C)) + 1
    t = pd.DataFrame({"ordem": ordem})
    for i, (nome, baixo, alto) in enumerate(fatores):
        t[nome] = np.round((baixo + alto) / 2 + C[:, i] * (alto - baixo) / 2, 6)
    t[a.resposta or "resposta"] = ""
    t = t.sort_values("ordem")
    t.to_csv(a.saida or "planejamento.csv", index=False)
    print(t.to_string(index=False))
    print(_pt(f"\n{len(t)} ensaios gravados em {a.saida or 'planejamento.csv'}. Faca na ordem da coluna 'ordem' e "
              "preencha a resposta.",
              f"\n{len(t)} runs written to {a.saida or 'planejamento.csv'}. Run them in the order of column 'ordem' "
              "and fill in the response."))
    if a.tipo == "ccd" and a.alfa == "rotacional":
        print(_pt("Atencao: o rotacional tem ensaios FORA da faixa declarada; confira se sao possiveis e seguros.",
                  "Note: the rotatable design has runs OUTSIDE the declared range; check they are possible and safe."))
    return 0


def _fmt3(v: Any) -> str:
    return "-" if v is None else f"{v:.3f}"


def _analisar(a: argparse.Namespace) -> int:
    from guaraci.csv_robusto import ler_csv
    fatores = _fatores(a.fatores)
    t = ler_csv(a.tabela)
    faltam = [c for c in [n for n, _b, _a in fatores] + [a.resposta] if c not in t.columns]
    if faltam:
        raise ValueError(_pt(f"coluna(s) ausente(s): {', '.join(faltam)}", f"missing column(s): {', '.join(faltam)}"))
    def num(c: str) -> np.ndarray:
        return t[c].astype(str).str.strip().str.replace(",", ".", regex=False).astype(float).to_numpy()
    C = np.column_stack([(num(n) - (b + al) / 2) / ((al - b) / 2) for n, b, al in fatores])
    nomes = [n for n, _b, _a in fatores]
    r = ajustar(C, num(a.resposta), nomes, a.modelo)
    print(_pt(f"Modelo {a.modelo}, {len(t)} ensaios, {r['gl']} graus de liberdade no residuo (fatores codificados -1 a +1)",
              f"{a.modelo} model, {len(t)} runs, {r['gl']} residual degrees of freedom (factors coded -1 to +1)"))
    larg = max(len(x) for x in r["termos"])
    for nome, b, ep, p in zip(r["termos"], r["coeficientes"], r["erro_padrao"], r["p"]):
        print(f"  {nome.ljust(larg)}  {b:+11.4g}  +/- {ep:.3g}  p = {p:.3g}")
    print(f"  R2 = {_fmt3(r['r2'])}   {_pt('ajustado', 'adjusted')} = {_fmt3(r['r2_ajustado'])}   "
          f"{_pt('de predicao', 'predicted')} = {_fmt3(r['r2_predicao'])}   s = {r['s']:.4g}")
    fa = r["falta_de_ajuste"]
    if fa is None:
        print(_pt("  falta de ajuste: nao testavel (sem ensaios repetidos).",
                  "  lack of fit: not testable (no repeated runs)."))
    else:
        print(_pt(f"  falta de ajuste: F = {fa['F']:.3g}, p = {fa['p']:.3g}", f"  lack of fit: F = {fa['F']:.3g}, p = {fa['p']:.3g}"))
        if fa["p"] < 0.05:
            print(_pt("  [ALERTA] o modelo nao acompanha os dados: nao use o otimo abaixo.",
                      "  [ALERT] the model does not follow the data: do not use the optimum below."))
    e = r["estacionario"]
    if e is not None:
        reais = ", ".join(f"{n} = {(b + al) / 2 + x * (al - b) / 2:.4g}" for (n, b, al), x in zip(fatores, e["codificado"]))
        nat = {"maximo": "maximum", "minimo": "minimum", "sela": "saddle"}[e["natureza"]]
        print(_pt(f"  ponto estacionario ({e['natureza']}): {reais}; resposta prevista {e['resposta']:.4g}",
                  f"  stationary point ({nat}): {reais}; predicted response {e['resposta']:.4g}"))
        if not e["dentro"]:
            print(_pt("  [ATENCAO] esta FORA da regiao ensaiada: e' extrapolacao; ensaie la' antes de acreditar.",
                      "  [WARNING] it is OUTSIDE the tested region: extrapolation; test there before trusting it."))
    print(_pt("Confirme o otimo com um ensaio novo. Os residuos nao sao testados aqui: olhe-os.",
              "Confirm the optimum with a new run. Residuals are not tested here: look at them."))
    return 0


def executar(args: Sequence[str]) -> int:
    """`guaraci doe gerar|analisar`: 0 certo, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci doe", exit_on_error=False, description=_pt(
        "Gera um planejamento (fatorial ou composto central) e analisa as respostas.",
        "Creates a design (factorial or central composite) and analyses the responses."))
    p.add_argument("acao", nargs="?", choices=("gerar", "analisar"), help="gerar | analisar")
    p.add_argument("tabela", nargs="?", help=_pt("CSV preenchido (analisar)", "filled CSV (analisar)"))
    p.add_argument("--fatores", default="", help=_pt('"nome:min:max,nome:min:max"', '"name:low:high,name:low:high"'))
    p.add_argument("--tipo", choices=("fatorial", "ccd"), default="ccd")
    p.add_argument("--alfa", choices=("face", "rotacional"), default="face")
    p.add_argument("--centrais", type=int, default=None, help=_pt("repeticoes do centro", "centre replicates"))
    p.add_argument("--semente", type=int, default=42, help=_pt("semente do sorteio da ordem", "run-order seed"))
    p.add_argument("--resposta", default="", help=_pt("coluna da resposta", "response column"))
    p.add_argument("--modelo", choices=MODELOS, default="quadratico")
    p.add_argument("--saida", default="", help=_pt("CSV do planejamento", "design CSV"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci doe: {e}", file=sys.stderr)
        return 2
    if not (a.acao and a.fatores) or (a.acao == "analisar" and not (a.tabela and a.resposta)):
        p.print_help()
        return 2
    try:
        if a.centrais is not None and not 0 <= a.centrais <= 50:
            raise ValueError(_pt("--centrais precisa estar entre 0 e 50", "--centrais must be between 0 and 50"))
        return _gerar(a) if a.acao == "gerar" else _analisar(a)
    except (ValueError, OSError, csv.Error) as e:   # csv.Error: arquivo vazio
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
