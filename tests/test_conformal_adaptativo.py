"""Testes de guaraci.conformal_adaptativo.

Oraculos: tests/oraculos_metodos/oraculo_conformal_adaptativo.json, gerado por gen_oraculo_conformal_adaptativo.py com
crepes 0.9.1 e MAPIE 1.6.0 (dados SEM grupos). Os testes offline leem o JSON (rodam sem crepes/mapie no CI); os
testes `*_ao_vivo` recalculam a referencia com o pacote instalado (pytest.importorskip).
Com grupos nao ha' referencia externa: a validade e' conferida por simulacao de cobertura.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from guaraci.conformal import conformal_margin_regression, conformal_threshold
from guaraci.conformal_adaptativo import (
    ConformalMondrianClasse,
    ConformalRegressaoNormalizada,
    DificuldadeKnnResiduos,
    cv_plus_agrupado,
    limites_bins_por_quantis,
)

_DIR = Path(__file__).parent / "oraculos_metodos"
_ORACULO = json.loads((_DIR / "oraculo_conformal_adaptativo.json").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location("gen_oraculo_conformal_adaptativo",
                                               _DIR / "gen_oraculo_conformal_adaptativo.py")
assert _spec is not None and _spec.loader is not None
GEN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GEN)

TOL = 1e-12


@pytest.fixture(autouse=True)
def _silenciar_aviso_sem_grupos():
    lg = logging.getLogger("guaraci.conformal_adaptativo")
    antes = lg.level
    lg.setLevel(logging.ERROR)
    yield
    lg.setLevel(antes)


# -- calculos do Guaraci sobre as entradas do JSON ---------------------------
def _guaraci_regressao(c):
    m = ConformalRegressaoNormalizada(c["alpha"], beta=c["beta"], limites_bins=c["limites"])
    m.fit(np.array(c["y"]), np.array(c["yhat"]), np.array(c["sigma"]))
    return m.predict_int(np.array(c["yhat_novo"]), np.array(c["sigma_novo"]))


def _guaraci_classe(c):
    m = ConformalMondrianClasse(c["alpha"]).fit(c["y"], np.array(c["P"]), c["classes"])
    return m.predict_set(np.array(c["P_novo"]))


def _guaraci_cv_plus(c):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import PredefinedSplit
    X = np.array(c["X"])
    return cv_plus_agrupado(Ridge(c["ridge_alpha"]), X, np.array(c["y"]), np.arange(len(X)), c["alpha"],
                            np.array(c["X_novo"]), cv=PredefinedSplit(np.array(c["dobra"])))


# -- 1. oraculos offline (JSON) ----------------------------------------------
@pytest.mark.parametrize("c", _ORACULO["regressao"], ids=lambda c: c["id"])
def test_regressao_normalizada_bate_com_crepes_json(c):
    r = _guaraci_regressao(c)
    assert r["alcancavel"].all()
    np.testing.assert_allclose(r["inferior"], c["crepes"]["inferior"], rtol=0, atol=TOL)
    np.testing.assert_allclose(r["superior"], c["crepes"]["superior"], rtol=0, atol=TOL)


@pytest.mark.parametrize("c", _ORACULO["classe"], ids=lambda c: c["id"])
def test_mondrian_classe_bate_com_crepes_json(c):
    r = _guaraci_classe(c)
    assert r["classes_sem_garantia"] == []
    assert (r["incluidas"] == np.array(c["crepes"]["incluidas"], dtype=bool)).all()


@pytest.mark.parametrize("c", _ORACULO["cv_plus"], ids=lambda c: c["id"])
def test_cv_plus_bate_com_mapie_json(c):
    r = _guaraci_cv_plus(c)
    assert r["alcancavel"]
    np.testing.assert_allclose(r["inferior"], c["mapie"]["inferior"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(r["superior"], c["mapie"]["superior"], rtol=0, atol=1e-10)


def test_versoes_da_referencia_registradas():
    assert _ORACULO["versoes"]["crepes"] == "0.9.1"
    assert _ORACULO["versoes"]["mapie"] == "1.6.0"


# -- 2. oraculos ao vivo (pulados sem o pacote) ------------------------------
@pytest.mark.parametrize("c", _ORACULO["regressao"], ids=lambda c: c["id"])
def test_regressao_normalizada_bate_com_crepes_ao_vivo(c):
    pytest.importorskip("crepes")
    ref = GEN.referencia_crepes_regressao(c)
    r = _guaraci_regressao(c)
    np.testing.assert_allclose(r["inferior"], ref["inferior"], rtol=0, atol=TOL)
    np.testing.assert_allclose(r["superior"], ref["superior"], rtol=0, atol=TOL)


@pytest.mark.parametrize("c", _ORACULO["classe"], ids=lambda c: c["id"])
def test_mondrian_classe_bate_com_crepes_ao_vivo(c):
    pytest.importorskip("crepes")
    ref = GEN.referencia_crepes_classe(c)
    assert (_guaraci_classe(c)["incluidas"] == np.array(ref["incluidas"], dtype=bool)).all()


@pytest.mark.parametrize("c", _ORACULO["cv_plus"], ids=lambda c: c["id"])
def test_cv_plus_bate_com_mapie_ao_vivo(c):
    pytest.importorskip("mapie")
    ref = GEN.referencia_mapie_cv_plus(c)
    r = _guaraci_cv_plus(c)
    np.testing.assert_allclose(r["inferior"], ref["inferior"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(r["superior"], ref["superior"], rtol=0, atol=1e-10)


def test_fronteira_do_quantil_crepes_um_a_mais_quando_alpha_n_mais_1_inteiro():
    """Onde alpha(n+1) e' inteiro, o crepes 0.9.1 calcula 1-confidence em ponto flutuante
    (1-0.9 = 0.0999...) e trunca com int(): usa k+1 (mais conservador). O k do Guaraci e' o exato."""
    pytest.importorskip("crepes")
    fr = _ORACULO["fronteira_quantil"]
    assert fr, "esperava discordancias na fronteira"
    for d in fr:
        assert d["k_guaraci"] == d["k_exato"]
        assert d["k_crepes"] == d["k_exato"] + 1
        assert (Fraction(str(d["alpha"])) * (d["n"] + 1)).denominator == 1
    assert GEN.grade_fronteira() == fr


def test_k_do_guaraci_e_o_exato_na_grade():
    for alpha in (0.01, 0.05, 0.1, 0.2, 0.25, 0.3):
        for n in range(1, 401):
            k = conformal_threshold(np.arange(float(n)), alpha)["k"]
            exato = math.ceil((n + 1) * (1 - Fraction(str(alpha))))
            assert k == exato, (n, alpha)


# -- 3. agrupamento e recusa -------------------------------------------------
def test_sem_sigma_e_com_grupos_reproduz_conformal_margin_regression():
    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(25), 3)
    y = rng.normal(size=75)
    yh = y + rng.normal(size=75)
    ref = conformal_margin_regression(y, yh, groups=g, alpha=0.1)
    m = ConformalRegressaoNormalizada(0.1).fit(y, yh, grupos=g)
    assert m.por_faixa_[0]["n_grupos"] == 25 == ref["n_grupos"]
    assert m.por_faixa_[0]["limiar"] == pytest.approx(ref["limiar"], abs=0)
    p = m.predict_int(np.array([1.0, 2.0]))
    np.testing.assert_allclose(p["superior"] - p["inferior"], 2 * ref["limiar"])


def test_escore_do_grupo_e_o_maximo_das_replicas_normalizadas():
    y = np.zeros(6)
    yh = np.array([1.0, 2.0, 0.5, 0.1, 3.0, 0.2])
    sig = np.array([1.0, 4.0, 1.0, 1.0, 1.0, 2.0])
    g = np.array([0, 0, 1, 1, 2, 2])
    m = ConformalRegressaoNormalizada(0.25, beta=0.0).fit(y, yh, sig, g)
    np.testing.assert_allclose(m.escores_grupo_, [1.0, 0.5, 3.0])


def test_alpha_inalcancavel_nao_inventa_intervalo():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(10), 4)                    # 40 espectros, 10 grupos: alpha=0.05 exige 19 grupos
    y = rng.normal(size=40)
    m = ConformalRegressaoNormalizada(0.05, beta=0.1).fit(y, y + rng.normal(size=40), np.ones(40), g)
    p = m.predict_int(np.zeros(3), np.ones(3))
    assert not p["alcancavel"].any()
    assert np.isnan(p["inferior"]).all() and np.isnan(p["superior"]).all()
    assert m.por_faixa_[0]["n_grupos"] == 10
    # os mesmos 40 espectros SEM grupos dariam numero (n inflado): e' isso que o agrupamento impede
    m2 = ConformalRegressaoNormalizada(0.05, beta=0.1).fit(y, y + rng.normal(size=40), np.ones(40))
    assert m2.predict_int(np.zeros(1), np.ones(1))["alcancavel"].all()


def test_mondrian_por_faixa_alcancavel_por_faixa_e_faixa_do_grupo_pela_media():
    rng = np.random.default_rng(2)
    yh = np.concatenate([rng.uniform(-3, -1, 60), rng.uniform(1, 3, 6)])
    y = yh + rng.normal(size=66)
    m = ConformalRegressaoNormalizada(0.1, limites_bins=[0.0]).fit(y, yh)
    assert m.por_faixa_[0]["alcancavel"] and not m.por_faixa_[1]["alcancavel"]
    p = m.predict_int(np.array([-2.0, 2.0]))
    assert p["alcancavel"].tolist() == [True, False]
    assert np.isfinite(p["inferior"][0]) and np.isnan(p["inferior"][1])
    # grupo novo com replicas dos dois lados do corte: faixa = a da media do grupo
    m3 = ConformalRegressaoNormalizada(0.1, limites_bins=[0.0]).fit(y, yh)
    p3 = m3.predict_int(np.array([-0.1, 0.3, -2.0]), grupos_novo=["a", "a", "b"])
    assert p3["faixa"].tolist() == [1, 1, 0]


def test_limites_bins_por_quantis():
    lim = limites_bins_por_quantis(np.arange(100.0), 4)
    assert len(lim) == 3 and np.all(np.diff(lim) > 0)
    with pytest.raises(ValueError):
        limites_bins_por_quantis(np.arange(10.0), 1)


def test_sigma_mais_beta_precisa_ser_positivo():
    with pytest.raises(ValueError, match="beta"):
        ConformalRegressaoNormalizada(0.1).fit(np.zeros(20), np.ones(20), np.zeros(20))


def test_mondrian_classe_alcancavel_por_classe():
    rng = np.random.default_rng(3)
    cls = ["a", "b"]
    y = ["a"] * 30 + ["b"] * 6                         # classe b: 6 grupos, alpha=0.1 exige 9
    P = rng.dirichlet([1, 1], size=36)
    m = ConformalMondrianClasse(0.1).fit(y, P, cls)
    r = m.predict_set(rng.dirichlet([1, 1], size=5))
    assert m.por_classe_["a"]["alcancavel"] and not m.por_classe_["b"]["alcancavel"]
    assert r["classes_sem_garantia"] == ["b"]
    assert not r["incluidas"][:, 1].any()
    assert all("b" not in s for s in r["conjuntos"])
    assert math.isnan(r["limiares"]["b"])


def test_mondrian_classe_grupo_com_duas_classes_e_erro():
    with pytest.raises(ValueError, match="mais de uma classe"):
        ConformalMondrianClasse(0.2).fit(["a", "b"], np.array([[0.5, 0.5], [0.4, 0.6]]), ["a", "b"], [1, 1])


def test_mondrian_classe_usa_maximo_e_conta_grupos():
    P = np.array([[0.9, 0.1], [0.6, 0.4], [0.8, 0.2], [0.7, 0.3]])
    m = ConformalMondrianClasse(0.4).fit(["a"] * 4, P, ["a", "b"], grupos=[0, 0, 1, 1])
    assert m.por_classe_["a"]["n_grupos"] == 2
    # escores dos grupos: max(0.1, 0.4)=0.4 e max(0.2, 0.3)=0.3; k=ceil(3*0.6)=2 -> 0.4
    assert m.por_classe_["a"]["limiar"] == pytest.approx(0.4)


def test_cv_plus_recusa_dobra_que_separa_replicas():
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    with pytest.raises(ValueError, match="separou replicas"):
        cv_plus_agrupado(Ridge(), X, y, np.repeat(np.arange(10), 3), 0.2, X[:2], cv=KFold(5, shuffle=True,
                                                                                         random_state=0))


def test_cv_plus_inalcancavel_e_jackknife_plus():
    from sklearn.linear_model import Ridge
    rng = np.random.default_rng(5)
    X = rng.normal(size=(24, 2))
    y = X[:, 0] + rng.normal(size=24)
    g = np.repeat(np.arange(8), 3)
    r = cv_plus_agrupado(Ridge(), X, y, g, 0.05, X[:3])      # 8 grupos: alpha=0.05 impossivel
    assert r["alcancavel"] is False and np.isnan(r["superior"]).all() and r["n_grupos"] == 8
    j = cv_plus_agrupado(lambda: Ridge(), X, y, g, 0.2, X[:3], n_dobras=100)   # jackknife+ por grupo
    assert j["n_dobras"] == 8 and j["alcancavel"]
    assert np.all(j["inferior"] <= j["superior"])
    assert "1-2*alpha" in j["garantia_teorica"]


def test_dificuldade_knn_usa_dobras_agrupadas_e_acompanha_o_ruido():
    from sklearn.neighbors import KNeighborsRegressor
    rng = np.random.default_rng(6)
    X, y, g = GEN.dados_agrupados(rng, 60)
    dif = DificuldadeKnnResiduos(KNeighborsRegressor(5), n_vizinhos=15).fit(X, y, g)
    s = dif.predict(np.array([[0.0, 0.0], [1.9, 0.0], [-1.9, 0.0]]))
    assert np.all(s > 0)
    assert s[1] > s[0] and s[2] > s[0]                # escala do ruido = 0,3 + |x1|
    # residuo fora-da-dobra por GRUPO e' maior que por espectro (a replica irma no treino esconde o erro)
    dif_esp = DificuldadeKnnResiduos(KNeighborsRegressor(5)).fit(X, y)
    assert dif.residuos_oof_.mean() > 1.5 * dif_esp.residuos_oof_.mean()


# -- 4. cobertura simulada com replicas correlacionadas ----------------------
def _abaixo(d, alvo, n_ep=3.0):
    return d["cobertura_grupo"] < alvo - n_ep * d["ep_grupo"]


def test_simulacao_normalizado_agrupado_cobre_e_por_espectro_subcobre():
    r = GEN.sim_normalizado(n_rep=150, semente=21)
    alvo = 1 - r["alpha"]
    assert not _abaixo(r["agrupado"], alvo)
    assert _abaixo(r["espectro"], alvo)


def test_simulacao_cv_plus_agrupado_cobre_e_dobra_por_espectro_subcobre():
    r = GEN.sim_cv_plus(n_rep=150, semente=22)
    alvo = 1 - r["alpha"]
    assert not _abaixo(r["agrupado"], alvo)
    assert _abaixo(r["espectro"], 1 - 2 * r["alpha"])     # abaixo ate' da garantia fraca 1-2*alpha


def test_simulacao_mondrian_classe():
    r = GEN.sim_mondrian_classe(n_rep=100, semente=23)
    alvo = 1 - r["alpha"]
    assert not _abaixo(r["agrupado"], alvo)
    assert _abaixo(r["espectro"], alvo)


def test_numeros_da_simulacao_de_300_repeticoes_no_json():
    s = _ORACULO["simulacao"]
    for chave in ("normalizado", "cv_plus", "mondrian_classe"):
        assert s[chave]["n_rep"] == 300
        assert s[chave]["espectro"]["cobertura_grupo"] < s[chave]["agrupado"]["cobertura_grupo"]
