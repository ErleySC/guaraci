"""SO-PLS (guaraci.sopls): comparacao com o pacote R multiblock e propriedades conhecidas.

Os fixtures vem de `tests/oraculos_metodos/gen_oraculo_sopls.R` (R 4.3.3, multiblock 0.8.11, pls 2.8-3). Isto
mostra que a implementacao faz o mesmo que o multiblock nesses casos (predicoes, coeficientes e RMSECV de toda
a grade de VLs); nao e' prova de que o multiblock esteja certo. As propriedades abaixo (a2 = 0 da' o PLS do
bloco 1; blocos ortogonais dao a soma de PLS separados; definicao explicita com ortogonalizacao) sao conferidas
contra o PLSRegression do scikit-learn.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold

from guaraci.fusao_multibloco import BlockMismatchError
from guaraci.sopls import SOPLS, combinacoes_vl, sopls_cv_agrupada, tabela_mage

_ARQ = Path(__file__).parent / "oraculos_metodos" / "oraculo_sopls.json"
_ORACULO = json.loads(_ARQ.read_text(encoding="utf-8"))
_CASOS = {c["id"]: c for c in _ORACULO["casos"]}


def _blocos(c, chave):
    return [np.array(x) for x in c[chave]]


def test_fixture_tem_versoes():
    v = _ORACULO["versoes"]
    assert v["multiblock"] == "0.8.11" and v["R"] == "4.3.3" and len(_CASOS) == 6


@pytest.mark.parametrize("cid", sorted(_CASOS))
def test_igual_ao_multiblock_predicoes_e_coeficientes(cid):
    c = _CASOS[cid]
    X, Xt, Y = _blocos(c, "X"), _blocos(c, "Xteste"), np.array(c["Y"])
    cl = np.array(c["compList"])
    np.testing.assert_array_equal(combinacoes_vl(c["ncomp"], c["max_comps"]), cl)
    P, B = np.array(c["pred_teste"]), np.array(c["B"])
    escala = "variavel" if c["scale"] else None
    for k in range(1, cl.shape[0]):
        m = SOPLS(tuple(int(a) for a in cl[k]), escala=escala).fit(X, Y)
        np.testing.assert_allclose(m.predict(Xt), P[k], atol=1e-8, rtol=0)
        np.testing.assert_allclose(m.coef_, B[k], atol=1e-8, rtol=0)


@pytest.mark.parametrize("cid", sorted(k for k, c in _CASOS.items() if c["cv"]))
def test_rmsecv_igual_ao_multiblock(cid):
    c = _CASOS[cid]
    r = sopls_cv_agrupada(_blocos(c, "X"), np.array(c["Y"]), c["ncomp"], grupos=c["cv"]["grupos"],
                          n_segmentos=10_000, max_total=c["max_comps"])
    assert r.agrupada
    np.testing.assert_allclose(r.rmsecv, c["cv"]["RMSECV"], atol=1e-8, rtol=0)


def _dados(seed=0, n=30, ps=(8, 6, 5), nr=1):
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 3))
    Xs = [z @ r.normal(size=(3, p)) + 0.4 * r.normal(size=(n, p)) + r.normal(size=p) for p in ps]
    Y = z @ r.normal(size=(3, nr)) + 0.2 * r.normal(size=(n, nr)) + 1.0
    return Xs, (Y[:, 0] if nr == 1 else Y)


@pytest.mark.parametrize("nr", [1, 2])
def test_a2_zero_e_pls_do_bloco1(nr):
    Xs, y = _dados(1, nr=nr)
    m = SOPLS((3, 0)).fit(Xs[:2], y)
    pls = PLSRegression(3, scale=False, tol=1e-15, max_iter=100_000).fit(Xs[0], y)  # PLS2 do sklearn e' iterativo
    ref = pls.predict(Xs[0])
    np.testing.assert_allclose(m.predict(Xs[:2]), ref.reshape(m.predict(Xs[:2]).shape), atol=1e-9)
    assert np.all(m.coef_[Xs[0].shape[1]:] == 0)


def test_blocos_ortogonais_somam_pls_separados():
    r = np.random.default_rng(2)
    n = 25
    X1 = r.normal(size=(n, 6))
    X1 -= X1.mean(0)
    Z = r.normal(size=(n, 5))
    base = np.column_stack([np.ones(n), X1])
    X2 = Z - base @ np.linalg.lstsq(base, Z, rcond=None)[0]   # centrado e ortogonal a X1
    y = X1[:, 0] + 3 * X2[:, 1] + 0.1 * r.normal(size=n)
    m = SOPLS((2, 2)).fit([X1, X2], y)
    p1 = PLSRegression(2, scale=False).fit(X1, y).predict(X1).ravel()
    p2 = PLSRegression(2, scale=False).fit(X2, y).predict(X2).ravel()
    np.testing.assert_allclose(m.predict([X1, X2]), p1 + p2 - y.mean(), atol=1e-9)


def test_definicao_explicita_com_ortogonalizacao():
    """PLS no bloco 1; bloco 2 ortogonalizado a T1 com PLS sobre o residuo; bloco 3 ortogonalizado a [T1 T2]."""
    Xs, y = _dados(3)
    a = (2, 2, 1)
    Xc = [X - X.mean(0) for X in Xs]
    res, Tacum, ajuste = y.copy(), np.zeros((len(y), 0)), np.full(len(y), y.mean())
    for X, ab in zip(Xc, a):
        Xo = X - Tacum @ np.linalg.lstsq(Tacum, X, rcond=None)[0] if Tacum.shape[1] else X
        pls = PLSRegression(ab, scale=False).fit(Xo, res)
        yh = pls.predict(Xo).ravel() - res.mean()
        ajuste, res = ajuste + yh, res - yh
        Tacum = np.column_stack([Tacum, pls.x_scores_])
    np.testing.assert_allclose(SOPLS(a).fit(Xs, y).predict(Xs), ajuste, atol=1e-9)


def test_escala_de_bloco_nao_muda_predicao_e_coef_original():
    Xs, y = _dados(4)
    Xt, _ = _dados(5)
    p0 = SOPLS((2, 1, 2)).fit(Xs, y).predict(Xt)
    mb = SOPLS((2, 1, 2), escala="bloco").fit(Xs, y)
    np.testing.assert_allclose(mb.predict(Xt), p0, atol=1e-9)
    mv = SOPLS((2, 1, 2), escala="variavel").fit(Xs, y)
    np.testing.assert_allclose(np.hstack(Xt) @ mv.coef_original_[:, 0] + mv.intercept_[0], mv.predict(Xt), atol=1e-9)
    assert not np.allclose(mv.predict(Xt), p0)


def test_cv_sem_grupos_avisa_e_com_grupos_nao_separa_replicas():
    Xs, y = _dados(6, n=40)
    with pytest.warns(UserWarning, match="sem `grupos`"):
        r0 = sopls_cv_agrupada(Xs[:2], y, (2, 2))
    assert not r0.agrupada
    g = np.repeat(np.arange(20), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sopls_cv_agrupada(Xs[:2], y, (2, 2), grupos=g, n_segmentos=4)
    assert r.agrupada and len(set(r.segmento)) == 4
    for gg in range(20):
        assert len(set(r.segmento[g == gg])) == 1


def test_cv_grade_igual_a_ajustes_por_segmento():
    """O atalho da grade (um ajuste por prefixo) da' o mesmo que ajustar cada combinacao em cada segmento,
    com centragem/escala aprendida so' no treino."""
    Xs, y = _dados(7, n=36)
    g = np.repeat(np.arange(12), 3)
    r = sopls_cv_agrupada(Xs, y, (2, 1, 2), grupos=g, n_segmentos=4, max_total=4, escala="variavel")
    for comb in [(1, 0, 0), (2, 1, 1), (0, 1, 2), (1, 1, 2)]:
        p = np.zeros_like(y)
        for tr, te in GroupKFold(4).split(Xs[0], y, g):
            m = SOPLS(comb, escala="variavel").fit([X[tr] for X in Xs], y[tr])
            p[te] = m.predict([X[te] for X in Xs])
        i = int(np.flatnonzero((r.combinacoes == comb).all(1))[0])
        assert r.rmsecv[i] == pytest.approx(np.sqrt(np.mean((p - y) ** 2)), abs=1e-10)
    assert not (r.combinacoes.sum(1) > 4).any()


def test_tabela_mage():
    Xs, y = _dados(8, n=30)
    r = sopls_cv_agrupada(Xs[:2], y, (3, 2), grupos=np.repeat(np.arange(15), 2))
    t = tabela_mage(r)
    assert len(t) == 12 and set(t.columns) >= {"combinacao", "vl_total", "rmsecv", "envoltoria", "vl_bloco1", "vl_bloco2"}
    assert t["envoltoria"].sum() == 6        # uma por total de VLs (0..5)
    env = t[t["envoltoria"]].set_index("vl_total")["rmsecv"]
    assert np.allclose(env.to_numpy(), t.groupby("vl_total")["rmsecv"].min().to_numpy())
    i = int(np.argmin(r.rmsecv))
    assert r.melhor == tuple(r.combinacoes[i])


def test_erros_de_entrada():
    Xs, y = _dados(9)
    with pytest.raises(BlockMismatchError):
        SOPLS((1, 1)).fit([Xs[0], Xs[1][:-1]], y)
    with pytest.raises(ValueError, match="entradas"):
        SOPLS((1,)).fit(Xs[:2], y)
    with pytest.raises(ValueError, match="escala"):
        SOPLS((1, 1), escala="xx").fit(Xs[:2], y)
    with pytest.raises(ValueError, match="LISTA"):
        SOPLS((1, 1)).fit(np.hstack(Xs[:2]), y)
    with pytest.raises(RuntimeError):
        SOPLS((1, 1)).predict(Xs[:2])
    # bloco 2 = copia do bloco 1 com 1 coluna: nao sobra variacao depois de ortogonalizar
    X1 = Xs[0][:, :1]
    with pytest.raises(ValueError, match="degenerou"):
        SOPLS((1, 1)).fit([X1, 2 * X1], y)


def _sintetico(seed=7, n_am=40, rep=2):
    """Dois blocos com informacao complementar: y = z1 + z2; o bloco 1 ve z1 sob interferentes de variancia
    grande, o bloco 2 ve z2 mas tem magnitude 20 vezes menor."""
    r = np.random.default_rng(seed)
    z = r.normal(size=(n_am, 2))
    I1 = r.normal(size=(n_am, 3)) * np.array([5, 4, 3])
    I2 = r.normal(size=(n_am, 2)) * np.array([4, 3])
    L1, M1, L2, M2 = r.normal(size=(1, 30)), r.normal(size=(3, 30)), r.normal(size=(1, 20)), r.normal(size=(2, 20))
    X1 = z[:, [0]] @ L1 + I1 @ M1
    X2 = (z[:, [1]] @ L2 + I2 @ M2) * 0.05
    y = z[:, 0] + z[:, 1] + r.normal(size=n_am) * 0.1
    g = np.repeat(np.arange(n_am), rep)
    X1 = X1[g] + r.normal(size=(n_am * rep, 30)) * 0.3
    X2 = X2[g] + r.normal(size=(n_am * rep, 20)) * 0.3 * 0.05
    return X1, X2, y[g] + r.normal(size=n_am * rep) * 0.05, g


def _rmsecv_concat(Xc, y, g, max_vl):
    out = []
    for a in range(1, max_vl + 1):
        p = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(Xc, y, g):
            p[te] = PLSRegression(a, scale=False).fit(Xc[tr], y[tr]).predict(Xc[te]).ravel()
        out.append(np.sqrt(np.mean((p - y) ** 2)))
    return np.array(out)


def test_sintetico_sopls_vs_concatenacao_rmsecv_agrupada():
    """Numeros registrados em docs/cientifico/metodo_sopls.md (UM cenario; nao e' superioridade geral).
    Mesmo orcamento de VLs (ate' 12) e os mesmos 5 segmentos GroupKFold (replicas juntas)."""
    X1, X2, y, g = _sintetico()
    r = sopls_cv_agrupada([X1, X2], y, (6, 6), grupos=g, n_segmentos=5)
    assert r.melhor == (4, 3)
    assert r.rmsecv.min() == pytest.approx(0.16114, rel=1e-3)
    c = _rmsecv_concat(np.hstack([X1, X2]), y, g, 12)
    assert int(np.argmin(c)) + 1 == 12 and c.min() == pytest.approx(0.30516, rel=1e-3)
    s1, s2 = np.sqrt(X1.var(0, ddof=1).sum()), np.sqrt(X2.var(0, ddof=1).sum())
    cb = _rmsecv_concat(np.hstack([X1 / s1, X2 / s2]), y, g, 12)
    assert int(np.argmin(cb)) + 1 == 7 and cb.min() == pytest.approx(0.15993, rel=1e-3)
    # neste cenario: SO-PLS << concatenacao sem escala de bloco; ~ igual a' concatenacao com escala de bloco
    assert r.rmsecv.min() < 0.6 * c.min()
    assert abs(r.rmsecv.min() - cb.min()) < 0.01
