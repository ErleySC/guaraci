"""Gera tests/oraculos_metodos/oraculo_opls_pyopls.json: filtro ortogonal do pacote pyopls (Foose 2019, MIT).

Uso: python tests/oraculos_metodos/gen_oraculo_opls_pyopls.py   (exige `pip install pyopls`)
"""
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from pyopls import OPLS


def dados(seed, n, p, k_ort):
    rng = np.random.default_rng(seed)
    t = rng.normal(size=n)
    To = rng.normal(size=(n, k_ort)) * 3.0
    X = np.outer(t, rng.normal(size=p)) + To @ rng.normal(size=(k_ort, p)) + 0.05 * rng.normal(size=(n, p))
    y = 2.0 * t + 0.1 * rng.normal(size=n) + 5.0
    return np.round(X, 6), np.round(y, 6)


casos = []
for cid, seed, n, p, k, nort, esc in [("um_ortogonal", 1, 30, 40, 1, 1, False), ("tres_ortogonais", 2, 40, 60, 3, 3, False),
                                      ("autoescala", 3, 35, 25, 2, 2, True), ("p_maior_n", 4, 20, 90, 2, 4, False)]:
    X, y = dados(seed, n, p, k)
    m = OPLS(n_components=nort, scale=esc).fit(X, y)
    casos.append({"id": cid, "n_ortogonais": nort, "escala": esc, "seed": seed, "n": n, "p": p, "k": k, "soma_X": float(X.sum()),
                  "W_ort": m.W_ortho_.tolist(), "P_ort": m.P_ortho_.tolist(), "T_ort": m.T_ortho_.tolist(),
                  "X_filtrado_5": m.transform(X)[:5].tolist(), "r2x_restante": float(m.score(X))})
# X e y sao recriados no teste por `dados` (numpy default_rng e' reprodutivel); soma_X confere isso.
saida = {"versoes": {"pyopls": version("pyopls"), "numpy": np.__version__}, "casos": casos}
Path(__file__).with_name("oraculo_opls_pyopls.json").write_text(json.dumps(saida), encoding="utf-8")
