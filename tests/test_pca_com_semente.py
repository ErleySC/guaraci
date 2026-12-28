"""Duas rodadas iguais tem que dar o mesmo dominio: toda PCA do pacote fixa a semente (o sklearn sorteia no
solver randomizado, usado em matrizes grandes)."""
import ast
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

import guaraci


def test_toda_pca_do_pacote_fixa_a_semente():
    sem = []
    for arq in Path(guaraci.__file__).parent.rglob("*.py"):
        for no in ast.walk(ast.parse(arq.read_text(encoding="utf-8"))):
            if (isinstance(no, ast.Call) and getattr(no.func, "id", "") == "PCA"
                    and not any(k.arg == "random_state" for k in no.keywords)):
                sem.append(f"{arq.name}:{no.lineno}")
    assert not sem, sem


def test_semente_torna_o_solver_randomizado_reproduzivel():
    X = np.random.default_rng(0).normal(size=(600, 700))
    a, b = (PCA(10, random_state=42).fit(X) for _ in range(2))
    assert a._fit_svd_solver == "randomized"
    assert np.array_equal(a.components_, b.components_)
