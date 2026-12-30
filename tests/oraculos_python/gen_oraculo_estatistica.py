# -*- coding: utf-8 -*-
"""Gera oraculo_estatistica.json: Kruskal/Dunn, ANOVA/Welch/Tukey/Games-Howell, falta de ajuste,
ASCA (somas de quadrados), SPXY/Kennard-Stone e MCR-ALS com bibliotecas independentes.

Fora da CI. Uso:
    pip install -r tests/oraculos_python/requirements-oraculos.txt
    python tests/oraculos_python/gen_oraculo_estatistica.py
"""
from __future__ import annotations

import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
import statsmodels.formula.api as smf
from astartes.samplers.interpolation import SPXY, KennardStone
from pymcr.constraints import ConstraintNorm
from pymcr.mcr import McrAR
from pymcr.regressors import NNLS
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.oneway import anova_oneway

from guaraci.mcr_als import _init_variaveis_puras     # mesma partida para os dois

SAIDA = Path(__file__).with_name("oraculo_estatistica.json")


def grupos(seed):
    rng = np.random.default_rng(seed)
    k = int(rng.integers(3, 5))
    ns = rng.integers(4, 10, k)
    g = np.repeat([f"g{i}" for i in range(k)], ns)
    y = rng.normal(np.repeat(rng.normal(0, 1, k), ns), np.repeat(rng.uniform(.5, 3, k), ns))
    y = np.round(y) if seed % 2 else y                 # metade com empates
    df = pd.DataFrame({"y": y, "g": g})
    pares = [(a, b) for i, a in enumerate(sorted(set(g))) for b in sorted(set(g))[i + 1:]]
    caso = {"y": y.tolist(), "g": g.tolist(), "pares": pares}
    for aj, nome in (("holm", "holm"), ("bh", "fdr_bh")):
        tab = sp.posthoc_dunn(df, val_col="y", group_col="g", p_adjust=nome)
        caso[f"dunn_{aj}"] = [float(tab.loc[a, b]) for a, b in pares]
    for var, uso, pos in (("iguais", "equal", pg.pairwise_tukey), ("desiguais", "unequal", pg.pairwise_gameshowell)):
        ref = anova_oneway([y[g == n] for n in sorted(set(g))], use_var=uso, welch_correction=True)
        tab = pos(df, dv="y", between="g")
        col = [c for c in tab.columns if c.startswith("p")][-1]
        caso[var] = {"F": float(ref.statistic), "p": float(ref.pvalue),
                     "p_pares": [float(tab[(tab.A == a) & (tab.B == b)][col].iloc[0]) for a, b in pares]}
    return caso


def falta_de_ajuste(seed):
    rng = np.random.default_rng(seed)
    x = np.repeat([1, 2, 4, 6, 9.0], 3)
    y = x * rng.uniform(.8, 1.2) + rng.normal(0, .3, len(x)) + (seed % 2) * 0.03 * x ** 2
    d = pd.DataFrame({"x": x, "y": y})
    tab = anova_lm(smf.ols("y~x", d).fit(), smf.ols("y~C(x)", d).fit())
    return {"x": x.tolist(), "y": y.tolist(), "F": float(tab.F.iloc[1]), "p": float(tab["Pr(>F)"].iloc[1])}


def asca(seed):
    rng = np.random.default_rng(seed)
    n = 30
    a, b = rng.choice(["a", "b", "c"], n), rng.choice(["x", "y"], n)    # desbalanceado
    X = rng.normal(size=(n, 4)) + (a == "a")[:, None] + 0.5 * (b == "x")[:, None]
    ss = {"a": 0.0, "b": 0.0}
    for j in range(X.shape[1]):
        tab = anova_lm(smf.ols("y~C(a,Sum)+C(b,Sum)", pd.DataFrame({"y": X[:, j], "a": a, "b": b})).fit(), typ=3)
        ss["a"] += float(tab.sum_sq["C(a, Sum)"])
        ss["b"] += float(tab.sum_sq["C(b, Sum)"])
    return {"X": X.tolist(), "a": a.tolist(), "b": b.tolist(), "ss": ss}


def amostras(seed):
    rng = np.random.default_rng(seed)
    n, p = int(rng.integers(8, 40)), int(rng.integers(1, 8))
    X, y = rng.normal(size=(n, p)), rng.normal(size=n)
    k = int(round(.7 * n))
    out = {"X": X.tolist(), "y": y.tolist()}
    for nome, amostrador in (("spxy", SPXY(X, y, None, {})), ("ks", KennardStone(X, None, None, {}))):
        out[nome] = sorted(int(i) for i in amostrador._samples_idxs[:k])
    return out


def mcr(seed):
    rng = np.random.default_rng(seed)
    k = 2 + seed % 2
    x = np.linspace(0, 1, 40)
    S = np.array([np.exp(-((x - c) / .09) ** 2) for c in [.2, .5, .8][:k]])
    D = rng.uniform(0, 1, (15, k)) @ S + rng.normal(0, .005, (15, 40))
    m = McrAR(c_regr=NNLS(), st_regr=NNLS(), c_constraints=[], st_constraints=[ConstraintNorm()],
              max_iter=500, tol_increase=10, tol_n_increase=100, tol_err_change=1e-12)
    m.fit(D, C=_init_variaveis_puras(D, k))
    return {"D": D.tolist(), "k": k, "S": m.ST_opt_.tolist(),
            "lof": float(100 * np.linalg.norm(D - m.C_opt_ @ m.ST_opt_) / np.linalg.norm(D))}


versoes = {p: md.version(p) for p in ("scikit-posthocs", "pingouin", "statsmodels", "astartes", "pyMCR", "numpy")}
SAIDA.write_text(json.dumps({"versoes": versoes, "grupos": [grupos(s) for s in (0, 1, 2, 3, 4, 6)],
                             "falta_de_ajuste": [falta_de_ajuste(s) for s in range(4)],
                             "asca": [asca(s) for s in range(3)], "amostras": [amostras(s) for s in range(8)],
                             "mcr": [mcr(s) for s in range(3)]}), encoding="utf-8")
