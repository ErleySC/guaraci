# -*- coding: utf-8 -*-
"""Conferencia dos envoltorios de metodos_opcionais (pybaselines, ikpls, diPLSlib).

Cada bloco pula sozinho (pytest.importorskip) se o pacote opcional nao esta instalado."""
from __future__ import annotations

import importlib

import numpy as np
import pytest

from guaraci import metodos_opcionais as mo


# ---------------------------------------------------------------------------------------------------------- dados
def _espectros(n=6, m=300, semente=0):
    rng = np.random.default_rng(semente)
    w = np.arange(m)
    pico = lambda c, s, a: a * np.exp(-0.5 * ((w - c) / s) ** 2)  # noqa: E731
    base = 2 + 1e-3 * w + 0.5 * np.sin(w / 90)
    X = np.vstack([base * (1 + 0.1 * k) + pico(70, 4, 3) + pico(160, 6, 2) + pico(230, 3, 4) + rng.normal(0, 0.02, m)
                   for k in range(n)])
    return X


def test_pacote_ausente_da_mensagem_clara(monkeypatch):
    real = importlib.import_module

    def falso(nome, *a, **k):
        if nome.split(".")[0] in ("pybaselines", "ikpls", "diPLSlib"):
            raise ImportError(nome)
        return real(nome, *a, **k)
    monkeypatch.setattr(importlib, "import_module", falso)
    X = np.ones((3, 10))
    with pytest.raises(ImportError, match=r"pybaselines.*pip install"):
        mo.LinhaDeBasePybaselines("asls").fit(X)
    with pytest.raises(ImportError, match=r"ikpls.*pip install"):
        mo.cv_pls_rapida(X, np.arange(3.0), 1, grupos=[0, 1, 2], n_dobras=3)
    with pytest.raises(ImportError, match=r"diPLSlib.*pip install"):
        mo.transferir_sem_padroes(X, np.arange(3.0), X, 1, 0.0)


# ---------------------------------------------------------------------------------------------------- pybaselines
@pytest.mark.parametrize("metodo, params", [
    ("asls", {"lam": 1e5, "p": 0.01}),
    ("airpls", {}),
    ("arpls", {"lam": 1e5}),
    ("modpoly", {"poly_order": 3}),
])
def test_pybaselines_identico_a_chamada_direta(metodo, params):
    pyb = pytest.importorskip("pybaselines")
    X = _espectros()
    t = mo.LinhaDeBasePybaselines(metodo, **params)
    Z = t.fit(X).transform(X)
    direto = np.vstack([x - getattr(pyb.Baseline(), metodo)(x, **params)[0] for x in X])
    np.testing.assert_array_equal(Z, direto)


def test_pybaselines_fit_nao_aprende_e_clona():
    pytest.importorskip("pybaselines")
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline
    X = _espectros()
    t = mo.LinhaDeBasePybaselines("arpls", lam=1e4)
    a = t.fit(X[:3]).transform(X[3:])
    b = mo.LinhaDeBasePybaselines("arpls", lam=1e4).fit(_espectros(semente=9)).transform(X[3:])
    np.testing.assert_array_equal(a, b)
    c = clone(t)
    assert c.get_params() == {"metodo": "arpls", "eixo": None, "lam": 1e4}
    c.set_params(lam=1e6)
    assert c.parametros["lam"] == 1e6 and t.parametros["lam"] == 1e4
    assert make_pipeline(t).fit_transform(X).shape == X.shape
    with pytest.raises(ValueError, match="nao existe"):
        mo.LinhaDeBasePybaselines("nao_existe").fit(X)
    with pytest.raises(ValueError, match="variaveis"):
        t.fit(X).transform(X[:, :-1])


def test_airpls_do_pybaselines_contra_o_proprio():
    """Diferenca registrada em docs/cientifico/metodos_opcionais.md: padroes diferentes; com os mesmos
    parametros, so' o peso das pontas (o proprio fixa w[0] = w[-1]; o pybaselines nao)."""
    pyb = pytest.importorskip("pybaselines")
    from guaraci.preprocessamento import AirPLS, _whittaker_smooth
    X = _espectros()
    proprio = X - AirPLS(lam=100, porder=1, itermax=15, tol=1e-3).fit(X).transform(X)
    # padroes de cada um (lam 1e6/diff 2/50 iter x lam 100/porder 1/15 iter): linhas de base bem diferentes
    padrao = mo.LinhaDeBasePybaselines("airpls").fit(X).linha_de_base(X)
    assert np.abs(padrao - proprio).max() > 1e-2
    # mesmos parametros: itermax=15 do proprio = 15 solucoes = max_iter=14 do pybaselines
    igual = mo.LinhaDeBasePybaselines("airpls", lam=100, diff_order=1, max_iter=14, tol=1e-3).fit(X).linha_de_base(X)
    dif = np.abs(igual - proprio).max()
    assert 1e-6 < dif < 1e-2                       # pequena, mas nao zero
    # explicacao: o laco do proprio SEM o peso das pontas reproduz o pybaselines
    def sem_ponta(x, lam=100.0, porder=1, itermax=15, tol=1e-3):
        w = np.ones(x.size)
        sx = np.abs(x).sum()
        for i in range(1, itermax + 1):
            z = _whittaker_smooth(x, w, lam, porder)
            d = x - z
            neg = d[d < 0]
            dssn = abs(neg.sum())
            if dssn < tol * sx or i == itermax:
                break
            w[d >= 0] = 0.0
            w[d < 0] = np.exp(i * np.abs(neg) / dssn)
        return z
    np.testing.assert_allclose(np.vstack([sem_ponta(x) for x in X]), igual, rtol=0, atol=1e-10)
    assert pyb is not None


# --------------------------------------------------------------------------------------------------------- ikpls
def _dados_pls(n=120, p=150, ng=30, semente=0, m=1):
    rng = np.random.default_rng(semente)
    g = np.repeat(np.arange(ng), n // ng)
    X = rng.normal(size=(n, p)).cumsum(1) / 10 + rng.normal(size=(ng, p))[g]
    Y = np.column_stack([X[:, 20 + 30 * j] - 0.5 * X[:, 90 - 10 * j] + rng.normal(size=n) * 0.1 for j in range(m)])
    return X, (Y[:, 0] if m == 1 else Y), g


def _referencia_sklearn(X, Y, dobras, A):
    from sklearn.cross_decomposition import PLSRegression
    Y2 = Y.reshape(len(Y), -1)
    pred = np.empty((A,) + Y2.shape)
    for k in np.unique(dobras):
        tr, te = dobras != k, dobras == k
        for a in range(1, A + 1):
            pred[a - 1][te] = PLSRegression(a, scale=False).fit(X[tr], Y2[tr]).predict(X[te]).reshape(-1, Y2.shape[1])
    return pred


@pytest.mark.parametrize("algoritmo", [1, 2])
def test_cv_pls_rapida_bate_com_sklearn_nas_mesmas_dobras(algoritmo):
    pytest.importorskip("ikpls")
    X, y, g = _dados_pls()
    A = 12
    r = mo.cv_pls_rapida(X, y, A, grupos=g, n_dobras=5, algoritmo=algoritmo)
    ref = _referencia_sklearn(X, y, r.dobras, A)[:, :, 0]
    assert np.abs(r.predicoes - ref).max() < 1e-8
    np.testing.assert_allclose(r.rmsecv, np.sqrt(((ref - y) ** 2).mean(axis=1)), rtol=1e-10)
    # dobras agrupadas: nenhum grupo dividido entre dobras
    for grupo in np.unique(g):
        assert np.unique(r.dobras[g == grupo]).size == 1
    assert r.agrupado and r.rmsecv.shape == (A,)


def _nipals_exato(X, Y, A, Xte):
    """PLS2 NIPALS com o peso w = 1o vetor singular de E'F (sem iteracao interna): predicoes para 1..A VLs."""
    mx, my = X.mean(0), Y.mean(0)
    E, F = X - mx, Y - my
    W, P, Q, saida = [], [], [], []
    for _ in range(A):
        w = np.linalg.svd(E.T @ F, full_matrices=False)[0][:, 0]
        t = E @ w
        tt = t @ t
        p, q = E.T @ t / tt, F.T @ t / tt
        E, F = E - np.outer(t, p), F - np.outer(t, q)
        W.append(w), P.append(p), Q.append(q)
        Wm, Pm, Qm = np.array(W), np.array(P), np.array(Q)
        saida.append((Xte - mx) @ (Wm.T @ np.linalg.solve(Pm @ Wm.T, Qm)) + my)
    return saida


def test_cv_pls_rapida_y_multicoluna():
    """Com Y de varias colunas o NIPALS do sklearn itera o peso ate' uma tolerancia (para quando |dw|^2 < tol):
    mesmo com tol=1e-15 fica ~4e-7 do exato. A conferencia a 1e-8 e' contra um NIPALS exato (SVD) escrito aqui."""
    pytest.importorskip("ikpls")
    from sklearn.cross_decomposition import PLSRegression
    X, Y, g = _dados_pls(m=2, semente=3)
    A = 6
    r = mo.cv_pls_rapida(X, Y, A, grupos=g, n_dobras=4)
    assert r.predicoes.shape == (A, X.shape[0], 2) and r.rmsecv.shape == (A, 2)
    exato = np.empty_like(r.predicoes)
    sk = np.empty_like(r.predicoes)
    for k in np.unique(r.dobras):
        tr, te = r.dobras != k, r.dobras == k
        for a, v in enumerate(_nipals_exato(X[tr], Y[tr], A, X[te])):
            exato[a][te] = v
            sk[a][te] = PLSRegression(a + 1, scale=False, tol=1e-15, max_iter=100000).fit(X[tr], Y[tr]).predict(X[te])
    assert np.abs(r.predicoes - exato).max() < 1e-8
    assert np.abs(r.predicoes - sk).max() < 1e-5


def test_cv_pls_rapida_sem_grupos_avisa_e_valida_entrada():
    pytest.importorskip("ikpls")
    X, y, g = _dados_pls()
    with pytest.warns(UserWarning, match="sem `grupos`"):
        r = mo.cv_pls_rapida(X, y, 3, n_dobras=5)
    assert not r.agrupado
    with pytest.raises(ValueError, match="n_dobras"):
        mo.cv_pls_rapida(X, y, 3, grupos=g, n_dobras=31)
    with pytest.raises(ValueError, match="n_vl"):
        mo.cv_pls_rapida(X, y, 500, grupos=g)


# ------------------------------------------------------------------------------------------------------ diPLSlib
def _dominios(semente=1, n=80, p=100):
    rng = np.random.default_rng(semente)
    w = np.arange(p)
    banda = lambda c, s: np.exp(-0.5 * ((w - c) / s) ** 2)  # noqa: E731
    S = np.vstack([banda(30, 5), banda(50, 6), banda(70, 5)])

    def gera(interferente):
        C = rng.uniform(0, 1, (n, 3))
        X = C @ S + rng.normal(0, 0.01, (n, p))
        if interferente:   # deslocamento de dominio: banda nova, sobreposta ao analito, so' no alvo
            X += rng.uniform(0, 3, (n, 1)) * banda(35, 8)
        return X, C[:, 0]
    Xs, ys = gera(False)
    Xt, yt = gera(True)
    return Xs, ys, Xt, yt


def _check_compat(f):
    """A classe DIPLS 2.5.0 passa `force_all_finite` (removido no sklearn >= 1.8): traduz so' para o teste."""
    def g(*a, **k):
        if "force_all_finite" in k:
            k["ensure_all_finite"] = k.pop("force_all_finite")
        return f(*a, **k)
    return g


@pytest.mark.parametrize("l", [0.0, 100.0, 1e4, (1e3, 10.0, 1.0)])
def test_dipls_reproduz_a_classe_e_a_funcao_dos_autores(monkeypatch, l):
    pytest.importorskip("diPLSlib")
    import diPLSlib.models as dm
    from diPLSlib.functions import dipals
    monkeypatch.setattr(dm, "check_X_y", _check_compat(dm.check_X_y))
    monkeypatch.setattr(dm, "check_array", _check_compat(dm.check_array))
    Xs, ys, Xt, _ = _dominios()
    r = mo.transferir_sem_padroes(Xs, ys, Xt, 3, l)
    m = dm.DIPLS(A=3, l=l, centering=True, rescale="Target").fit(Xs, ys, Xs, Xt)
    np.testing.assert_allclose(r.predicoes_alvo, m.predict(Xt), rtol=0, atol=1e-10)
    np.testing.assert_allclose(r.b, np.ravel(m.b_), rtol=0, atol=1e-12)
    np.testing.assert_allclose(r.prever(Xt[:5]), r.predicoes_alvo[:5], rtol=0, atol=1e-12)
    b = dipals(Xs - Xs.mean(0), (ys - ys.mean())[:, None], Xs - Xs.mean(0), Xt - Xt.mean(0), 3, l)[0]
    np.testing.assert_array_equal(r.b, np.ravel(b))


def test_dipls_l_zero_e_o_pls_comum_com_o_alvo_centrado():
    """Limite l=0 contra referencia independente (sklearn): b do di-PLS = coeficientes do PLS comum."""
    pytest.importorskip("diPLSlib")
    from sklearn.cross_decomposition import PLSRegression
    Xs, ys, Xt, _ = _dominios()
    r = mo.transferir_sem_padroes(Xs, ys, Xt, 3, 0.0)
    pls = PLSRegression(3, scale=False).fit(Xs, ys)
    esperado = pls.predict(Xt - Xt.mean(0) + Xs.mean(0)).ravel()
    np.testing.assert_allclose(r.predicoes_alvo, esperado, rtol=0, atol=1e-8)


def test_dipls_reduz_o_erro_no_alvo_com_deslocamento_simulado():
    pytest.importorskip("diPLSlib")
    from sklearn.cross_decomposition import PLSRegression
    Xs, ys, Xt, yt = _dominios()
    rmse = lambda a: float(np.sqrt(np.mean((a - yt) ** 2)))  # noqa: E731
    pls = rmse(PLSRegression(3, scale=False).fit(Xs, ys).predict(Xt).ravel())
    so_media = rmse(mo.transferir_sem_padroes(Xs, ys, Xt, 3, 0.0).predicoes_alvo)
    dipls = rmse(mo.transferir_sem_padroes(Xs, ys, Xt, 3, 1e4).predicoes_alvo)
    # valores medidos (semente 1): PLS ~1.93, so' centrar no alvo ~0.92, di-PLS l=1e4 ~0.065
    assert dipls < 0.1 * pls and dipls < 0.2 * so_media


def test_dipls_valida_entrada():
    pytest.importorskip("diPLSlib")
    Xs, ys, Xt, _ = _dominios()
    with pytest.raises(ValueError, match="mesmo numero"):
        mo.transferir_sem_padroes(Xs, ys, Xt[:, :-1], 2, 1.0)
    with pytest.raises(ValueError, match="um valor por VL"):
        mo.transferir_sem_padroes(Xs, ys, Xt, 3, (1.0, 2.0))
    with pytest.raises(ValueError, match=">= 0"):
        mo.transferir_sem_padroes(Xs, ys, Xt, 2, -1.0)
