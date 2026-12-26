# -*- coding: utf-8 -*-
"""Gera tests/oraculos_python/oraculo_conformal.json com `crepes` e `MAPIE` (split conformal).

Fora da CI. Uso:
    pip install -r tests/oraculos_python/requirements-oraculos.txt
    python tests/oraculos_python/gen_oraculo_conformal.py

Tres familias de caso, todas sem agrupamento (o agrupamento por replica e' do Guaraci e nao tem
equivalente direto nas duas bibliotecas):
  - regressao: residuos de calibracao -> meia-largura do intervalo (crepes `ConformalRegressor`,
    MAPIE `SplitConformalRegressor` com `prefit=True` e escore "absolute");
  - classificacao: probabilidades de calibracao -> conjunto de classes por objeto (MAPIE
    `SplitConformalClassifier` com escore "lac"; crepes `ConformalClassifier` com escore 1 - p, sem
    suavizacao);
  - one-class: escores de nao-conformidade de calibracao -> valor-p e decisao de cada escore novo
    (crepes `ConformalClassifier`, sem suavizacao).
"""
from __future__ import annotations

import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
from crepes import ConformalClassifier, ConformalRegressor
from mapie.classification import SplitConformalClassifier
from mapie.regression import SplitConformalRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

SAIDA = Path(__file__).with_name("oraculo_conformal.json")


def regressao(id_, seed, n_cal, alphas):
    rng = np.random.default_rng(seed)
    p = 5
    beta = rng.normal(size=p)
    def amostra(n):
        X = rng.normal(size=(n, p))
        return X, X @ beta + rng.standard_t(4, n) * 0.5     # cauda pesada: residuos nao gaussianos
    Xtr, ytr = amostra(80)
    Xcal, ycal = amostra(n_cal)
    Xte, _ = amostra(10)
    est = LinearRegression().fit(Xtr, ytr)
    yhat_cal, yhat_te = est.predict(Xcal), est.predict(Xte)
    res = []
    for a in alphas:
        cr = ConformalRegressor().fit(np.abs(ycal - yhat_cal))
        iv = cr.predict_int(yhat_te, confidence=1 - a)
        try:   # o MAPIE recusa n_cal <= 1/alpha (ValueError); fica gravado como recusa, com a mensagem
            mp = SplitConformalRegressor(est, confidence_level=1 - a, prefit=True).conformalize(Xcal, ycal)
            _, ivm = mp.predict_interval(Xte)
            mapie, recusa = float((ivm[0, 1, 0] - ivm[0, 0, 0]) / 2), None
        except ValueError as e:
            mapie, recusa = None, " ".join(str(e).split())
        meia = float((iv[0, 1] - iv[0, 0]) / 2)
        res.append({"alpha": a, "crepes_meia_largura": meia if np.isfinite(meia) else None,
                    "mapie_meia_largura": mapie, "mapie_recusa": recusa})
    return {"id": id_, "y_cal": ycal.tolist(), "yhat_cal": yhat_cal.tolist(), "resultados": res}


def classificacao(id_, seed, n_cal, alphas):
    rng = np.random.default_rng(seed)
    k, p = 3, 4
    centros = rng.normal(scale=1.2, size=(k, p))
    def amostra(n):
        y = rng.integers(0, k, n)
        return centros[y] + rng.normal(size=(n, p)), y
    Xtr, ytr = amostra(120)
    Xcal, ycal = amostra(n_cal)
    Xte, _ = amostra(25)
    est = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    Pcal, Pte = est.predict_proba(Xcal), est.predict_proba(Xte)
    res = []
    for a in alphas:
        mp = SplitConformalClassifier(est, confidence_level=1 - a, conformity_score="lac",
                                      prefit=True).conformalize(Xcal, ycal)
        _, conj = mp.predict_set(Xte)
        cc = ConformalClassifier().fit(1 - Pcal[np.arange(n_cal), ycal])
        conj_cr = cc.predict_set(1 - Pte, confidence=1 - a, smoothing=False)
        res.append({"alpha": a,
                    "mapie_conjuntos": conj[:, :, 0].astype(int).tolist(),
                    "crepes_conjuntos": np.asarray(conj_cr).astype(int).tolist()})
    return {"id": id_, "classes": list(range(k)), "y_cal": ycal.tolist(), "P_cal": Pcal.tolist(),
            "P_teste": Pte.tolist(), "resultados": res}


def one_class(id_, seed, n_cal, alphas):
    rng = np.random.default_rng(seed)
    s_cal = rng.chisquare(4, n_cal)
    s_te = np.concatenate([rng.chisquare(4, 20), np.sort(s_cal)[[0, n_cal // 2, n_cal - 1]]])  # inclui empates
    cc = ConformalClassifier().fit(s_cal)
    pv = cc.predict_p(s_te, smoothing=False)
    return {"id": id_, "escores_cal": s_cal.tolist(), "escores_teste": s_te.tolist(),
            "crepes_p": np.asarray(pv).ravel().tolist(), "alphas": alphas}


def main():
    alphas = [0.05, 0.1, 0.2]
    out = {"_doc": __doc__.strip().splitlines()[0],
           "versoes": {"crepes": md.version("crepes"), "mapie": md.version("mapie"),
                       "scikit-learn": md.version("scikit-learn"), "numpy": np.__version__},
           "regressao": [regressao("n19", 201, 19, alphas), regressao("n50", 202, 50, alphas),
                         regressao("n10_inalcancavel", 203, 10, [0.05, 0.2])],
           "classificacao": [classificacao("n30", 301, 30, alphas), classificacao("n100", 302, 100, alphas)],
           "one_class": [one_class("n25", 401, 25, alphas), one_class("n9", 402, 9, alphas)]}
    SAIDA.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("gravado", SAIDA, SAIDA.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
