# -*- coding: utf-8 -*-
"""Mede o ganho de tempo de metodos_opcionais.cv_pls_rapida (ikpls) sobre o laco ingenuo do sklearn
(PLSRegression(scale=False), um ajuste por dobra e por numero de VLs) num caso medio sintetico.

Uso: OMP_NUM_THREADS=2 PYTHONPATH=src python tests/oraculos_metodos/medir_tempo_cv_pls_rapida.py
Nao e' teste (o tempo depende da maquina); o resultado registrado esta em docs/cientifico/metodos_opcionais.md."""
from __future__ import annotations

import time

import numpy as np
from sklearn.cross_decomposition import PLSRegression

from guaraci.metodos_opcionais import cv_pls_rapida


def main(n: int = 300, p: int = 700, n_grupos: int = 60, n_dobras: int = 10, A: int = 20, repet: int = 3) -> None:
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(n_grupos), n // n_grupos)
    X = rng.normal(size=(n, p)).cumsum(1) / 10 + rng.normal(size=(n_grupos, p))[g]
    y = X[:, 100] - 0.5 * X[:, 400] + rng.normal(size=n) * 0.1
    t_ik, t_sk = [], []
    for _ in range(repet):
        t0 = time.perf_counter()
        r = cv_pls_rapida(X, y, A, grupos=g, n_dobras=n_dobras, algoritmo=1)
        t_ik.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        pred = np.empty((A, n))
        for k in range(n_dobras):
            tr, te = r.dobras != k, r.dobras == k
            for a in range(1, A + 1):
                pred[a - 1, te] = PLSRegression(a, scale=False).fit(X[tr], y[tr]).predict(X[te]).ravel()
        t_sk.append(time.perf_counter() - t0)
    ik, sk = float(np.median(t_ik)), float(np.median(t_sk))
    print(f"n={n} p={p} grupos={n_grupos} dobras={n_dobras} VLs=1..{A}")
    print(f"ikpls: {ik:.3f} s | sklearn: {sk:.3f} s | razao: {sk / ik:.0f}x | "
          f"maior |dif| nas predicoes: {np.abs(pred - r.predicoes).max():.1e}")


if __name__ == "__main__":
    main()
