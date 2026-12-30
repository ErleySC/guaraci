"""Estatistica, selecao de amostras e MCR-ALS contra bibliotecas independentes (JSON gravado fora da
CI por `tests/oraculos_python/gen_oraculo_estatistica.py`)."""
import json
import os

import numpy as np
import pytest

from guaraci.anova_grupos import anova_uma_via, kruskal_dunn
from guaraci.asca import asca_decompose
from guaraci.dados_io import kennard_stone_split, spxy_split
from guaraci.linearity import lack_of_fit_test
from guaraci.mcr_als import mcr_als

with open(os.path.join(os.path.dirname(__file__), "oraculos_python", "oraculo_estatistica.json"), encoding="utf-8") as f:
    REF = json.load(f)


@pytest.mark.parametrize("caso", REF["grupos"])
@pytest.mark.parametrize("ajuste", ["holm", "bh"])
def test_dunn_igual_ao_scikit_posthocs(caso, ajuste):
    r = kruskal_dunn(caso["y"], caso["g"], np.arange(len(caso["y"])), ajuste=ajuste)
    obtido = {(c["a"], c["b"]): c["p_ajustado"] for c in r.comparacoes}
    np.testing.assert_allclose([obtido[tuple(p)] for p in caso["pares"]], caso[f"dunn_{ajuste}"], atol=1e-10)


@pytest.mark.parametrize("caso", REF["grupos"])
@pytest.mark.parametrize("variancias", ["iguais", "desiguais"])
def test_anova_e_pos_teste_iguais_ao_statsmodels_e_pingouin(caso, variancias):
    r = anova_uma_via(caso["y"], caso["g"], np.arange(len(caso["y"])), variancias=variancias, n_boot=10)
    ref = caso[variancias]
    assert r.F == pytest.approx(ref["F"], rel=1e-9)
    assert r.p == pytest.approx(ref["p"], abs=1e-10)
    obtido = {(c["a"], c["b"]): c["p_ajustado"] for c in r.comparacoes}
    np.testing.assert_allclose([obtido[tuple(p)] for p in caso["pares"]], ref["p_pares"], atol=1e-8)


@pytest.mark.parametrize("caso", REF["falta_de_ajuste"])
def test_falta_de_ajuste_igual_ao_anova_lm(caso):
    r = lack_of_fit_test(np.array(caso["x"]), np.array(caso["y"]), np.array(caso["x"]).astype(str))
    assert r.F == pytest.approx(caso["F"], rel=1e-9)
    assert r.p_value == pytest.approx(caso["p"], abs=1e-10)


@pytest.mark.parametrize("caso", REF["asca"])
def test_asca_somas_de_quadrados_tipo_3(caso):
    r = asca_decompose(np.array(caso["X"]), {"a": np.array(caso["a"]), "b": np.array(caso["b"])})
    for nome, ref in caso["ss"].items():
        assert r["efeitos"][nome]["soma_quadrados"] == pytest.approx(ref, rel=1e-9)


@pytest.mark.parametrize("caso", REF["amostras"])
def test_spxy_e_kennard_stone_iguais_ao_astartes(caso):
    X, y = np.array(caso["X"]), np.array(caso["y"])
    assert spxy_split(X, y, 0.7)[0].tolist() == caso["spxy"]
    assert kennard_stone_split(X, 0.7)[0].tolist() == caso["ks"]


@pytest.mark.parametrize("caso", REF["mcr"])
def test_mcr_als_chega_a_mesma_solucao_que_o_pymcr(caso):
    r = mcr_als(np.array(caso["D"]), caso["k"], max_iter=500, tol=1e-10)
    assert r.lof_percent == pytest.approx(caso["lof"], rel=1e-4)
    cc = np.corrcoef(r.S, np.array(caso["S"]))[:caso["k"], caso["k"]:]
    assert cc.max(axis=1).min() > 0.9999
