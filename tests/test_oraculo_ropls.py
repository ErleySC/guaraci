# -*- coding: utf-8 -*-
"""Oraculo externo em R para OPLS-DA e VIP: pacote `ropls` (Bioconductor), carregado do espelho no GitHub.

Referencias gravadas por `tests/oraculos_r/gen_oraculo_ropls.R` (versao e commit no JSON); a CI so' le o JSON.
- OPLS-DA binario (`OPLSDAWrapper`, X so' centrado, 1 componente preditivo + 1 a 3 ortogonais): escore
  preditivo, escores ortogonais e Y ajustado batem com o `ropls` ate' ~1e-14 (o sinal de cada escore e'
  arbitrario nos dois e e' alinhado antes de comparar).
- VIP de PLS-DA binario com 2 variaveis latentes (`chemometric_stats.vip_scores`): bate ate' ~1e-12.
O VIP de OPLS do `ropls` (preditivo e ortogonal) fica gravado no JSON, mas o Guaraci nao calcula VIP de
OPLS, entao nao ha' o que comparar."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci.chemometric_stats import vip_scores
from guaraci.classificadores import OPLSDAWrapper

ORACULO = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_ropls.json").read_text(encoding="utf-8"))
CASOS = ORACULO["casos"]


def _alinhar(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return a * (1.0 if float(a @ ref) >= 0 else -1.0)


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_opls_da_igual_ao_ropls(c):
    X, y = np.asarray(c["X"], float), np.asarray(c["y"], float)
    m = OPLSDAWrapper(n_ortho=c["n_orto"]).fit(X, y.reshape(-1, 1))
    assert m.n_ortho_fitted_ == c["n_orto"]
    t_pred, t_orto = m.transform(X)
    ref = c["opls"]
    escala = np.abs(ref["t_pred"]).max()
    np.testing.assert_allclose(_alinhar(t_pred, np.asarray(ref["t_pred"])), ref["t_pred"], atol=1e-12 * escala)
    T_ref = np.asarray(ref["t_orto"], float).reshape(len(y), -1)
    assert t_orto.shape == T_ref.shape
    for j in range(T_ref.shape[1]):
        np.testing.assert_allclose(_alinhar(t_orto[:, j], T_ref[:, j]), T_ref[:, j],
                                   atol=1e-12 * np.abs(T_ref[:, j]).max())
    np.testing.assert_allclose(m.predict(X).ravel(), ref["yhat"], atol=1e-12)


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_vip_de_pls_da_igual_ao_ropls(c):
    X, y = np.asarray(c["X"], float), np.asarray(c["y"], float)
    pls = PLSRegression(n_components=2, scale=False).fit(X, y)
    np.testing.assert_allclose(pls.predict(X).ravel(), c["pls2lv"]["yhat"], atol=1e-10)
    np.testing.assert_allclose(vip_scores(pls), c["pls2lv"]["vip"], rtol=1e-9, atol=1e-10)


def test_versoes_registradas():
    v = ORACULO["versoes"]
    assert v["ropls"] == "1.47.0" and len(v["ropls_commit"]) == 40 and len(CASOS) == 3
