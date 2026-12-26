# -*- coding: utf-8 -*-
"""Oraculo externo em R: pacote `mdatools` 0.16.0 (CRAN, MIT), carregado do espelho no GitHub.

Referencias gravadas por `tests/oraculos_r/gen_oraculo_mdatools.R` (versao e commit no JSON); a CI so' le o JSON.
- Selectivity Ratio (`chemometric_stats.compute_selectivity_ratio`, PLS1 com X centrado, y continuo e
  binario, 1 a 3 VLs): bate com o `selratio` ate' ~1e-15 relativo. Ate' aqui o SR so' tinha formula
  fechada como oraculo.
- DD-SIMCA (`simca`, lim.type="ddmoments"): segunda implementacao de referencia, alem do pacote Python
  `ddsimca` (tests/test_oraculo_ddsimca.py). T2 e Q de objeto novo sao identicos aos do mdatools; com as
  duas convencoes da referencia (Q de treino in-sample, N arredondado) a decisao bate objeto a objeto.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci import classificadores
from guaraci.chemometric_stats import compute_selectivity_ratio, mean_and_dof_moments
from guaraci.classificadores import DDSimca

ORACULO = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_mdatools.json").read_text(encoding="utf-8"))
SR = [(c, a) for c in ORACULO["sr"] for a in (1, 2, 3)]
DD = [(c, r) for c in ORACULO["ddsimca"] for r in c["resultados"]]


@pytest.mark.parametrize("c,a", SR, ids=[f"{c['id']}-{a}vl" for c, a in SR])
def test_selectivity_ratio_igual_ao_selratio(c, a):
    X, y = np.asarray(c["X"], float), np.asarray(c["y"], float)
    sr = compute_selectivity_ratio(PLSRegression(n_components=a, scale=False).fit(X, y), X)
    ref = np.asarray(c["sr"][a - 1], float)
    np.testing.assert_allclose(sr, ref, rtol=0, atol=1e-12 * np.abs(ref).max())


def _momentos_como_referencia(valores):
    media, n = mean_and_dof_moments(valores)
    return media, float(min(max(np.round(n), 1.0), 250.0))


def _q_in_sample(Xc, n_comp, groups=None):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_comp).fit(Xc)
    return np.sum((Xc - pca.inverse_transform(pca.transform(Xc))) ** 2, axis=1)


@pytest.mark.parametrize("c,r", DD, ids=[f"{c['id']}-a{r['ncomp']}" for c, r in DD])
def test_ddsimca_igual_ao_mdatools_com_as_convencoes_da_referencia(c, r, monkeypatch):
    Xtr, Xte = np.asarray(c["X_treino"], float), np.asarray(c["X_teste"], float)
    m0 = DDSimca(n_components=r["ncomp"], alpha=ORACULO["alpha"])
    m0.avisar = False
    m0.fit(Xtr, np.array(["alvo"] * len(Xtr)))
    T2, Q = m0._t2_q(Xte, "alvo")
    np.testing.assert_allclose(T2, r["h_teste"], rtol=1e-8)
    np.testing.assert_allclose(Q, r["q_teste"], rtol=1e-8)

    monkeypatch.setattr(classificadores, "mean_and_dof_moments", _momentos_como_referencia)
    monkeypatch.setattr(DDSimca, "_q_residuals_loo", staticmethod(_q_in_sample))
    m = DDSimca(n_components=r["ncomp"], alpha=ORACULO["alpha"])
    m.avisar = False
    m.fit(Xtr, np.array(["alvo"] * len(Xtr)))
    mod = m._modelos["alvo"]
    assert mod["h0"] == pytest.approx(r["h0"], rel=1e-8) and mod["q0"] == pytest.approx(r["q0"], rel=1e-8)
    assert (mod["Nh"], mod["Nq"]) == (r["Nh"], r["Nq"])
    assert (m.predict(Xte) == "alvo").tolist() == r["dentro_teste"]


def test_versoes_registradas():
    v = ORACULO["versoes"]
    assert v["mdatools"] == "0.16.0" and len(v["mdatools_commit"]) == 40 and len(SR) == 6 and len(DD) == 4
