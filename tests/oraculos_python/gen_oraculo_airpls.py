# -*- coding: utf-8 -*-
"""Gera oraculo_airpls.json com o airPLS.py dos AUTORES (Zhang, Chen & Liang, 2010).

Fora da CI. Uso (o codigo dos autores e' LGPL e nao entra no repositorio):
    git clone https://github.com/zmzhang/airPLS /caminho/airPLS
    python tests/oraculos_python/gen_oraculo_airpls.py /caminho/airPLS/airPLS.py
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("airpls_autores", sys.argv[1])
autores = importlib.util.module_from_spec(spec)
spec.loader.exec_module(autores)

rng = np.random.default_rng(1)
x = np.linspace(0, 1, 120)


def espectro():
    picos = sum(rng.uniform(.5, 2) * np.exp(-((x - c) / w) ** 2) for c, w in ((.3, .03), (.55, .05), (.8, .02)))
    fundo = rng.uniform(0, 1) + rng.uniform(-1, 1) * x + rng.uniform(-1, 1) * x ** 2
    return picos + fundo + rng.normal(0, .005, len(x))


X = np.array([espectro() for _ in range(4)])
casos = []
for lam, ordem in ((100, 1), (1e4, 1), (1e5, 2)):
    with contextlib.redirect_stdout(io.StringIO()):
        base = [autores.airPLS(r, lambda_=lam, porder=ordem).tolist() for r in X]
    casos.append({"lam": lam, "porder": ordem, "linha_de_base": base})
sha = hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest()
Path(__file__).with_name("oraculo_airpls.json").write_text(
    json.dumps({"airPLS.py_sha256": sha, "X": X.tolist(), "casos": casos}), encoding="utf-8")
