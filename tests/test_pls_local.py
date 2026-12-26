"""PLS local kNN-LWPLSR (guaraci.pls_local): comparacao com `rchemo::lwplsr` 0.1-4 e checagens internas.

Os fixtures vem de `tests/oraculos_metodos/gen_oraculo_pls_local.R` (rodado offline; o R nao existe no CI).
A selecao (k, n_vl) por CV agrupada NAO tem referencia externa: aqui se confere que ela nao vaza (vizinhos so'
do treino da dobra, grupos inteiros numa dobra) e, num cenario nao linear simulado, que o local supera o global.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression

from guaraci import pls_local as L

_ORACULO = json.loads((Path(__file__).parent / "oraculos_metodos" / "oraculo_pls_local.json").read_text(encoding="utf-8"))
_CASOS = {c["id"]: c for c in _ORACULO["casos"]}
_DIST = {"eucl": "euclidiana", "mahal": "mahalanobis"}


def _modelo(c):
    nlv = np.atleast_1d(c["nlv"])
    m = L.PLSLocal(n_vizinhos=c["k"], n_vl=int(nlv.max()), n_vl_global=c["nlvdis"], distancia=_DIST[c["diss"]],
                   h=c["h"], cri=c["cri"])
    return m.fit(np.array(c["Xtrain"]), np.array(c["Ytrain"])), np.array(c["Xtest"]), nlv


def test_fixture_tem_versoes():
    assert _ORACULO["versoes"]["rchemo"] == "0.1-4" and len(_CASOS) == 9


@pytest.mark.parametrize("cid", sorted(_CASOS))
def test_igual_ao_rchemo_lwplsr(cid):
    c = _CASOS[cid]
    m, Xt, nlv = _modelo(c)
    idx, dist, w = m.vizinhos(Xt)
    np.testing.assert_array_equal(idx, np.array(c["nn"]).reshape(idx.shape) - 1)
    np.testing.assert_allclose(dist, np.array(c["d"]).reshape(dist.shape), rtol=0, atol=1e-8)
    np.testing.assert_allclose(w, np.array(c["w"]).reshape(w.shape), rtol=0, atol=1e-8)
    P = m.predizer_por_vl(Xt, nlv)
    np.testing.assert_allclose(P, np.array(c["pred"]).reshape(P.shape), rtol=0, atol=1e-8)


def test_fixture_cobre_corte_e_vizinhanca_constante():
    w3 = np.array(_CASOS["L3_eucl_scores_h_pequeno"]["w"])
    assert np.any(w3 == 1e-5)                             # vizinhos cortados entram com o piso 1e-5
    c = _CASOS["L8_y_discreto_vizinhos_iguais"]
    Y = np.array(c["Ytrain"]).ravel()
    nn = np.array(c["nn"]) - 1
    assert any(len(set(Y[s])) == 1 for s in nn)            # regra "vizinhos com o mesmo y" exercitada


def test_formas_e_predict():
    c = _CASOS["L5_pls2"]
    m, Xt, _ = _modelo(c)
    assert m.predict(Xt).shape == (Xt.shape[0], 2)
    c1 = _CASOS["L1_eucl_X_bruto"]
    m1 = L.PLSLocal(n_vizinhos=25, n_vl=3, n_vl_global=0, distancia="euclidiana", h=2).fit(
        np.array(c1["Xtrain"]), np.array(c1["Ytrain"]).ravel())
    p = m1.predict(np.array(c1["Xtest"]))
    assert p.shape == (len(c1["Xtest"]),)
    np.testing.assert_allclose(p, np.array(c1["pred"][2]).ravel(), atol=1e-8)


def test_get_params_e_clone():
    m = L.PLSLocal(n_vizinhos=7, n_vl=2, n_vl_global=0, distancia="euclidiana", h=1.5, cri=3)
    assert clone(m).get_params() == m.get_params()
    assert m.get_params()["n_vizinhos"] == 7


def test_k_igual_n_e_pesos_uniformes_e_o_pls_global():
    """Caso-limite: k = n, h = cri = inf => pesos 1 => PLS global (sklearn, NIPALS, sem escalonar)."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((35, 9))
    y = X @ rng.standard_normal(9) + 0.3 * np.sin(2 * X[:, 0]) + 0.05 * rng.standard_normal(35)
    Xt = rng.standard_normal((10, 9))
    for a in (1, 2, 4):
        loc = L.PLSLocal(n_vizinhos=35, n_vl=a, n_vl_global=3, h=np.inf, cri=np.inf).fit(X, y)
        assert np.all(loc.vizinhos(Xt)[2] == 1.0)
        ref = PLSRegression(n_components=a, scale=False).fit(X, y).predict(Xt).ravel()
        np.testing.assert_allclose(loc.predict(Xt), ref, atol=1e-10)


def _pls1_ponderado_nipals(X, y, w, a):
    """PLS1 ponderado escrito de outro jeito: NIPALS nos dados centrados (medias ponderadas) vezes sqrt(w)."""
    w = w / w.sum()
    mx, my = w @ X, w @ y
    E = np.sqrt(w)[:, None] * (X - mx)
    f = np.sqrt(w) * (y - my)
    Ws, Ps, qs = [], [], []
    for _ in range(a):
        wa = E.T @ f
        wa /= np.linalg.norm(wa)
        t = E @ wa
        pa = E.T @ t / (t @ t)
        qa = f @ t / (t @ t)
        E = E - np.outer(t, pa)
        f = f - qa * t
        Ws.append(wa), Ps.append(pa), qs.append(qa)
    W, P = np.array(Ws).T, np.array(Ps).T
    b = W @ np.linalg.solve(P.T @ W, np.array(qs))
    return mx, my, b


def test_pls_ponderado_igual_a_nipals_independente():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((25, 12))
    y = X[:, :3].sum(1) + np.cos(X[:, 3]) + 0.1 * rng.standard_normal(25)
    w = rng.uniform(1e-3, 1, 25)
    x0 = rng.standard_normal(12)
    for a in (1, 3, 6):
        mx, my, R, C = L.pls_kernel_ponderado(X, y, w, a)
        mx2, my2, b = _pls1_ponderado_nipals(X, y, w, a)
        np.testing.assert_allclose(my[0] + (x0 - mx) @ R @ C.T[:, 0], my2 + (x0 - mx2) @ b, atol=1e-10)


def test_wdist_mad_zero_da_pesos_um_e_degeneracao_finita():
    np.testing.assert_array_equal(L.pesos_wdist(np.array([0.0, 0.0, 1.0]), h=2), np.ones(3))
    np.testing.assert_array_equal(L.pesos_wdist(np.array([0.4]), h=2), np.ones(1))
    rng = np.random.default_rng(1)
    X, y = rng.standard_normal((20, 5)), rng.standard_normal(20)
    p = L.PLSLocal(n_vizinhos=3, n_vl=6, n_vl_global=2).fit(X, y).predict(rng.standard_normal((4, 5)))
    assert np.all(np.isfinite(p))                          # n_vl > k-1: componentes degenerados ignorados


def test_erros_de_entrada():
    X = np.zeros((5, 3))
    with pytest.raises(ValueError):
        L.PLSLocal(distancia="cosseno").fit(X, np.arange(5.0))
    with pytest.raises(ValueError):
        L.PLSLocal().fit(X, np.arange(4.0))


# ------------------------------------------------------------------------------- selecao por CV agrupada
def _dados_nao_lineares(seed=0, n_am=50, n_rep=3, p=40):
    """50 amostras fisicas x 3 replicas; y nao linear em fatores latentes que geram bandas gaussianas."""
    rng = np.random.default_rng(seed)
    Z = rng.uniform(-1, 1, (n_am, 2))
    eixo = np.linspace(0, 1, p)
    bandas = np.array([np.exp(-((eixo - c) / 0.12) ** 2) for c in (0.25, 0.5, 0.75)])
    base = np.column_stack([Z[:, 0], Z[:, 1], Z[:, 0] * Z[:, 1]]) @ bandas
    y = np.sin(3 * Z[:, 0]) + Z[:, 1] ** 2
    X = np.repeat(base, n_rep, 0) + 0.01 * rng.standard_normal((n_am * n_rep, p))
    return X, np.repeat(y, n_rep) + 0.02 * rng.standard_normal(n_am * n_rep), np.repeat(np.arange(n_am), n_rep)


_GRADE = dict(grade_k=(15, 30, 60), grade_vl=range(1, 7), n_dobras=5, n_vl_global=3, h=2.0)


def test_local_supera_global_na_cv_agrupada():
    """Numeros registrados (seed 0, 150 espectros = 50 amostras x 3 replicas, GroupKFold 5):
    local k=15, n_vl=1: RMSECV 0.2256; PLS global (melhor n_vl=2): 0.5485. Sem grupos (KFold): local 0.0781
    (otimista: o vizinho mais proximo e' a propria replica) e global 0.5225."""
    X, y, g = _dados_nao_lineares()
    r = L.selecionar_pls_local(X, y, grupos=g, **_GRADE)
    assert r.agrupada and (r.n_vizinhos, r.n_vl) == (15, 1)
    assert r.rmsecv.min() == pytest.approx(0.2256, abs=5e-4)
    assert r.rmsecv_global.min() == pytest.approx(0.5485, abs=5e-4)
    assert r.rmsecv.min() < 0.5 * r.rmsecv_global.min()
    with pytest.warns(UserWarning, match="sem grupos"):
        r2 = L.selecionar_pls_local(X, y, **_GRADE)
    assert not r2.agrupada
    assert r2.rmsecv.min() < 0.5 * r.rmsecv.min()          # sem agrupar, a CV do local fica muito otimista


def test_cv_nao_vaza_e_grupos_inteiros():
    X, y, g = _dados_nao_lineares(seed=1, n_am=20, n_rep=2, p=15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # com grupos nao deve avisar
        r = L.selecionar_pls_local(X, y, grupos=g, grade_k=(8, 30), grade_vl=(1, 3), n_dobras=4, n_vl_global=2)
    for gr in np.unique(g):
        assert np.unique(r.dobras[g == gr]).size == 1       # replicas de um grupo na mesma dobra
    for f in np.unique(r.dobras):
        te, tr = r.dobras == f, r.dobras != f
        m = L.PLSLocal(n_vizinhos=8, n_vl=3, n_vl_global=2).fit(X[tr], y[tr])
        np.testing.assert_allclose(r.predicoes[(8, 3)][te, 0], m.predict(X[te]), atol=1e-12)
        idx = m.vizinhos(X[te])[0]
        assert not np.intersect1d(g[tr][idx.ravel()], g[te]).size   # nenhum vizinho do mesmo grupo
    with pytest.raises(ValueError):
        L.selecionar_pls_local(X, y, grupos=np.arange(len(y)) % 3, n_dobras=5)
