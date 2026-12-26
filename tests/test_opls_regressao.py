"""OPLS para regressao, RPD/RPIQ e VL por parcimonia (guaraci.opls_regressao).

Referencias externas (fixtures em tests/oraculos_metodos/, rodam sem os pacotes):
  * oraculo_opls_pyopls.json -- filtro ortogonal do pyopls (gen_oraculo_opls_pyopls.py);
  * oraculo_opls_regressao_r.json -- pacote R pls (`plsr` com segmentos fixos, `selectNcomp`) e
    `stats::quantile(type = 7)` (gen_oraculo_opls_regressao.R).
Equivalencia OPLS(k ortogonais) == PLS1(k + 1 VLs) conferida contra sklearn PLSRegression.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci import opls_regressao as O

_DIR = Path(__file__).parent / "oraculos_metodos"
_PY = json.loads((_DIR / "oraculo_opls_pyopls.json").read_text(encoding="utf-8"))
_R = json.loads((_DIR / "oraculo_opls_regressao_r.json").read_text(encoding="utf-8"))


def _dados(seed, n, p, k_ort):
    """Mesma receita de gen_oraculo_opls_pyopls.py."""
    rng = np.random.default_rng(seed)
    t = rng.normal(size=n)
    To = rng.normal(size=(n, k_ort)) * 3.0
    X = np.outer(t, rng.normal(size=p)) + To @ rng.normal(size=(k_ort, p)) + 0.05 * rng.normal(size=(n, p))
    y = 2.0 * t + 0.1 * rng.normal(size=n) + 5.0
    return np.round(X, 6), np.round(y, 6)


def _sinal(a, b):
    """Alinha o sinal de cada coluna de a ao de b."""
    s = np.sign(np.sum(a * b, axis=0))
    s[s == 0] = 1
    return a * s


@pytest.mark.parametrize("caso", _PY["casos"], ids=[c["id"] for c in _PY["casos"]])
def test_filtro_ortogonal_igual_ao_pyopls(caso):
    X, y = _dados(caso["seed"], caso["n"], caso["p"], caso["k"])
    assert abs(X.sum() - caso["soma_X"]) < 1e-6
    m = O.OPLSRegressao(n_ortogonais=caso["n_ortogonais"], escala=caso["escala"]).fit(X, y)
    assert m.n_ortogonais_ajustados_ == caso["n_ortogonais"]
    for nosso, deles in ((m.W_ort_, caso["W_ort"]), (m.P_ort_, caso["P_ort"]), (m.T_ort_, caso["T_ort"])):
        deles = np.asarray(deles)
        np.testing.assert_allclose(_sinal(nosso, deles), deles, atol=1e-8)
    np.testing.assert_allclose(m.filtrar(X)[:5], np.asarray(caso["X_filtrado_5"]), atol=1e-8)
    # pyopls.score = SS(X filtrado)/SS(X centrado), sem escala no denominador; compara so' no caso sem escala
    if not caso["escala"]:
        assert abs((1.0 - m.r2x_ortogonal_) - caso["r2x_restante"]) < 1e-8


@pytest.mark.parametrize("n_ort", [0, 1, 2, 4])
def test_predicao_igual_a_pls1_com_k_mais_1_vls(n_ort):
    X, y = _dados(7, 30, 50, 3)
    Xn, _ = _dados(8, 10, 50, 3)
    m = O.OPLSRegressao(n_ortogonais=n_ort).fit(X, y)
    pls = PLSRegression(n_components=n_ort + 1, scale=False).fit(X, y)
    np.testing.assert_allclose(m.predict(Xn), pls.predict(Xn).ravel(), atol=1e-8)
    np.testing.assert_allclose(m.predict(X), pls.predict(X).ravel(), atol=1e-8)


def test_escores_ortogonais_sao_ortogonais_a_y_e_ao_preditivo():
    X, y = _dados(9, 40, 30, 2)
    m = O.OPLSRegressao(n_ortogonais=2).fit(X, y)
    T = m.transform(X)
    np.testing.assert_allclose(T[:, 0], m.t_pred_, atol=1e-10)
    np.testing.assert_allclose(T[:, 1:], m.T_ort_, atol=1e-10)
    yc = y - y.mean()
    assert np.max(np.abs(m.T_ort_.T @ yc)) < 1e-8 * np.linalg.norm(yc) * np.linalg.norm(m.T_ort_)
    assert np.max(np.abs(m.T_ort_.T @ m.t_pred_)) < 1e-8 * np.linalg.norm(m.t_pred_) * np.linalg.norm(m.T_ort_)
    assert 0 < m.r2x_ortogonal_ < 1 and 0 < m.r2x_preditivo_ < 1


def test_entradas_invalidas():
    X, y = _dados(1, 10, 5, 1)
    with pytest.raises(ValueError):
        O.OPLSRegressao().fit(X, np.column_stack([y, y]))
    with pytest.raises(ValueError):
        O.OPLSRegressao(n_ortogonais=-1).fit(X, y)


@pytest.mark.parametrize("caso", _R["casos"], ids=[c["id"] for c in _R["casos"]])
def test_rpd_rpiq_quartis_iguais_ao_r(caso):
    y = np.asarray(caso["y"])
    pred = np.asarray(caso["pred_cv"])[:, 1]
    met = O.metricas_rpd_rpiq(y, pred)
    assert abs(met["q1"] - caso["q"][0]) < 1e-10 and abs(met["q3"] - caso["q"][1]) < 1e-10
    assert abs(met["dp_ref"] - caso["dp"]) < 1e-10
    rmsep = np.sqrt(np.mean((pred - y) ** 2))
    assert abs(met["rpiq"] - caso["iqr"] / rmsep) < 1e-10
    assert abs(met["rpd"] - caso["dp"] / rmsep) < 1e-10


def _dobras(caso):
    return [np.asarray(s, dtype=int) - 1 for s in caso["segmentos"].values()]


@pytest.mark.parametrize("caso", _R["casos"], ids=[c["id"] for c in _R["casos"]])
def test_predicoes_cv_iguais_ao_pls_do_r(caso):
    X, y = np.asarray(caso["X"]), np.asarray(caso["y"])
    pred = O.predicoes_cv_por_vl(X, y, max_vl=8, dobras=_dobras(caso))
    np.testing.assert_allclose(pred[:, 1:], np.asarray(caso["pred_cv"]), atol=1e-8)
    rm = np.sqrt(np.mean((pred - y[:, None]) ** 2, axis=0))
    np.testing.assert_allclose(rm[1:], np.asarray(caso["rmsep_cv"])[1:], atol=1e-8)
    # 0 componentes: o pls usa a media leave-one-out em qualquer esquema de CV; aqui e' a media do treino
    # da dobra (coerente com a CV agrupada). Diferenca documentada, nao conferida.
    n = y.size
    assert abs(np.sqrt(np.mean((y - y.mean()) ** 2)) * n / (n - 1) - caso["rmsep_cv"][0]) < 1e-8


@pytest.mark.parametrize("caso", _R["casos"], ids=[c["id"] for c in _R["casos"]])
def test_um_sigma_igual_ao_selectNcomp(caso):
    X, y = np.asarray(caso["X"]), np.asarray(caso["y"])
    pred = O.predicoes_cv_por_vl(X, y, max_vl=8, dobras=_dobras(caso))
    with pytest.warns(UserWarning) if caso["um_sigma"] == 0 and np.argmin(caso["rmsep_cv"]) == 0 else _nada():
        r = O.escolher_vl_parcimonia(y, pred, regra="um_sigma")
    assert r.n_vl == caso["um_sigma"]
    assert r.n_vl_minimo == int(np.argmin(caso["rmsep_cv"]))


class _nada:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.mark.parametrize("caso", [c for c in _R["casos"] if c["p_valores"]], ids=lambda c: c["id"])
def test_aleatorizacao_p_valores_e_escolha_iguais_ao_pls(caso):
    X, y = np.asarray(caso["X"]), np.asarray(caso["y"])
    pred = O.predicoes_cv_por_vl(X, y, max_vl=8, dobras=_dobras(caso))
    r = O.escolher_vl_parcimonia(y, pred, regra="aleatorizacao", n_perm=40000, alpha=0.01, seed=3)
    pv_r = np.asarray(caso["p_valores"])
    # erro de Monte Carlo: 4 desvios-padrao binomiais das duas estimativas somadas
    tol = 4 * np.sqrt(pv_r * (1 - pv_r) * (1 / 40000 + 1 / 200000)) + 2e-5
    # a = 0: o pls compara contra a media leave-one-out, aqui contra a media do treino da dobra (ver acima)
    assert np.all(np.abs(r.detalhe["p_valores"] - pv_r)[1:] <= tol[1:])
    assert r.n_vl == caso["aleatorizacao"]


def test_wold_regra_da_razao_press():
    y = np.arange(10.0)
    # PRESS: col0 100, col1 40, col2 39 (razao 0.975 >= 0.95 -> para em 1), col3 10
    R = np.zeros((10, 4))
    R[0] = [10.0, np.sqrt(40), np.sqrt(39), np.sqrt(10)]
    r = O.escolher_vl_parcimonia(y, y[:, None] + R, regra="wold")
    assert r.n_vl == 1 and r.n_vl_minimo == 3


def test_grupos_usam_o_grupo_como_unidade():
    """Com replicas identicas, agrupar nao muda o RMSECV mas aumenta o EP (n efetivo = grupos)."""
    rng = np.random.default_rng(0)
    n_g, rep = 15, 3
    X0 = rng.normal(size=(n_g, 20)) @ np.diag(np.linspace(3, 0.1, 20))
    y0 = X0[:, 0] + 0.5 * X0[:, 1] + 0.3 * rng.normal(size=n_g)
    X = np.repeat(X0, rep, axis=0) + 0.01 * rng.normal(size=(n_g * rep, 20))
    y = np.repeat(y0, rep)
    g = np.repeat(np.arange(n_g), rep)
    pred = O.predicoes_cv_por_vl(X, y, max_vl=6, grupos=g)
    sem = O.escolher_vl_parcimonia(y, pred, regra="um_sigma")
    com = O.escolher_vl_parcimonia(y, pred, regra="um_sigma", grupos=g)
    assert np.all(com.detalhe["ep"] >= sem.detalhe["ep"] - 1e-12)
    assert com.n_vl <= sem.n_vl


def test_cv_sem_grupos_avisa_e_cv_agrupada_nao_separa_replicas():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 8))
    y = X[:, 0] + 0.1 * rng.normal(size=30)
    with pytest.warns(UserWarning):
        O.predicoes_cv_por_vl(X, y, max_vl=3)
    g = np.repeat(np.arange(10), 3)
    pred = O.predicoes_cv_por_vl(X, y, max_vl=3, grupos=g)
    # dentro de um grupo a coluna 0 (media do treino) e' a mesma: as replicas cairam na mesma dobra
    for k in range(10):
        assert np.ptp(pred[g == k, 0]) == 0.0
