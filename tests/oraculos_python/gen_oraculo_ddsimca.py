# -*- coding: utf-8 -*-
"""Gera tests/oraculos_python/oraculo_ddsimca.json com o pacote `ddsimca` (MIT, de
Kucheryavskiy, autor do metodo; o mesmo grupo do tutorial de 2024 citado em
`classificadores.DDSimca`).

Fora da CI. Uso:
    pip install -r tests/oraculos_python/requirements-oraculos.txt
    python tests/oraculos_python/gen_oraculo_ddsimca.py

Os dados sinteticos sao gravados no proprio JSON (o teste nao depende do gerador
de numeros aleatorios). Para cada caso e cada numero de componentes o JSON guarda,
do `ddsimca`: H e Q (distancia de escore e ortogonal) do treino e do teste, os
parametros classicos (h0, Nh, q0, Nq), o valor critico da distancia combinada e a
decisao (dentro/fora) de cada objeto de teste.
"""
from __future__ import annotations

import importlib.metadata as md
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ddsimca import DDSIMCA

ALPHA = 0.05
SAIDA = Path(__file__).with_name("oraculo_ddsimca.json")


def espectros(rng, n, p, centro, largura=0.08, intensidade=(0.2, 0.4)):
    eixo = np.linspace(0, 1, p)
    base = np.exp(-((eixo - 0.5) / 0.3) ** 2)
    pico = np.exp(-((eixo - centro) / largura) ** 2)
    return (np.outer(rng.uniform(0.8, 1.2, n), base)
            + np.outer(rng.uniform(*intensidade, n), pico)
            + np.outer(rng.normal(0, 0.05, n), eixo)          # inclinacao de linha de base
            + rng.normal(0, 0.01, (n, p)))


def caso(id_, seed, n_treino, p, ncomps):
    rng = np.random.default_rng(seed)
    Xtr = espectros(rng, n_treino, p, 0.35)
    Xmembros = espectros(rng, 15, p, 0.35)
    Xestranhos = np.vstack([espectros(rng, 8, p, 0.40),                      # pico deslocado
                            espectros(rng, 7, p, 0.35, intensidade=(0.5, 0.7))])  # pico mais intenso
    Xte = np.vstack([Xmembros, Xestranhos])
    rotulo_te = ["alvo"] * 15 + ["outra"] * 15
    cols = [f"v{j}" for j in range(p)]
    dtr = pd.DataFrame(Xtr, columns=cols)
    dtr.insert(0, "classe", "alvo")
    dte = pd.DataFrame(Xte, columns=cols)
    dte.insert(0, "classe", rotulo_te)
    resultados = []
    for a in ncomps:
        m = DDSIMCA("alvo")
        m.train(dtr, a, center=True, scale=False)
        H_tr, Q_tr, *_ = m._project(Xtr)
        r = m.predict(dte, lim_type="classic", alpha=ALPHA)
        h0, Nh = m.hParams["classic"]
        q0, Nq = m.qParams["classic"]
        f0, Nf = m.fParams["classic"]
        resultados.append({
            "ncomp": a,
            "H_treino": H_tr[:, a - 1].tolist(), "Q_treino": Q_tr[:, a - 1].tolist(),
            "H_teste": r.H[:, a - 1].tolist(), "Q_teste": r.Q[:, a - 1].tolist(),
            "h0": float(h0[a - 1]), "Nh": float(Nh[a - 1]),
            "q0": float(q0[a - 1]), "Nq": float(Nq[a - 1]),
            "Nf": float(Nf[a - 1]),
            "f_teste": r.F[:, a - 1].tolist(),
            "f_crit": float(r.outcomes["eCrit"].iloc[a - 1]),
            "dentro_teste": [bool(v) for v in r.D[:, a - 1]],
        })
    return {"id": id_, "seed": seed, "X_treino": Xtr.tolist(), "X_teste": Xte.tolist(),
            "rotulo_teste": rotulo_te, "resultados": resultados}


def main():
    casos = [caso("n30_p40", 101, 30, 40, [1, 2, 3]),
             caso("n20_p200", 102, 20, 200, [2, 3, 4]),     # p >> n, o regime espectral
             caso("n60_p60", 103, 60, 60, [2, 4])]
    out = {"_doc": __doc__.strip().splitlines()[0],
           "versoes": {"ddsimca": md.version("ddsimca"), "numpy": np.__version__,
                       "pandas": pd.__version__},
           "alpha": ALPHA, "casos": casos}
    SAIDA.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print("gravado", SAIDA, SAIDA.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
