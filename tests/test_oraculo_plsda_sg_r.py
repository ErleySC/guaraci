# -*- coding: utf-8 -*-
"""Oraculo externo em R para PLS-DA e Savitzky-Golay (limitacoes.md, secao 8: "oraculos externos em R").

Referencias gravadas por `tests/oraculos_r/gen_oraculo_plsda_sg_r.R` (versoes no proprio JSON); a CI so' le o JSON.
- PLS-DA: PLS2 do pacote `pls` (NIPALS `oscorespls`) sobre a matriz indicadora das classes. O PLS-DA do Guaraci e'
  o `PLSRegression(scale=False)` do scikit-learn com os parametros padrao (NIPALS com tol=1e-6): coeficientes e Y
  predito batem com o R ate' ~1e-5 (a diferenca e' o criterio de parada do NIPALS, conferida: com tol=1e-15 dos
  dois lados a diferenca cai para ~1e-10) e a classe atribuida e' identica em todas as amostras.
- Savitzky-Golay: escrito do zero em R base (minimos quadrados do polinomio em cada janela, bordas pelo polinomio
  da primeira/ultima janela). Bate com `SavGol` ate' a precisao de maquina, incluindo as bordas."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci.preprocessamento import SavGol

ORACULO = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_plsda_sg_r.json").read_text(encoding="utf-8"))
CASOS = ORACULO["casos"]


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_plsda_igual_ao_pls2_do_pacote_pls(c):
    X, y = np.asarray(c["X"], float), np.asarray(c["y"], int)
    Y = np.eye(int(y.max()) + 1)[y]
    m = PLSRegression(n_components=c["ncomp"], scale=False).fit(X, Y)
    Yhat_r = np.asarray(c["Yhat"], float)
    np.testing.assert_allclose(m.predict(X), Yhat_r, atol=1e-5)
    np.testing.assert_allclose(m.coef_.T, np.asarray(c["coef"], float), atol=1e-4 * np.abs(c["coef"]).max())
    assert np.array_equal(m.predict(X).argmax(axis=1), np.asarray(c["classe"], int))
    # com o NIPALS levado a' convergencia a diferenca e' so' de arredondamento
    m2 = PLSRegression(n_components=c["ncomp"], scale=False, max_iter=10000, tol=1e-15).fit(X, Y)
    np.testing.assert_allclose(m2.predict(X), Yhat_r, atol=1e-9)


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_savitzky_golay_igual_ao_r_inclusive_nas_bordas(c):
    X = np.asarray(c["X"], float)[:3]
    for s in c["sg"]:
        out = SavGol(s["janela"], s["ordem"], s["derivada"]).fit(X).transform(X)
        np.testing.assert_allclose(out, np.asarray(s["saida"], float), atol=1e-12)


def test_versoes_registradas():
    assert set(ORACULO["versoes"]) == {"R", "pls"} and len(CASOS) == 3
