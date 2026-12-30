"""OSC (Fearn, 2000) e N-PLS (Bro, 1996): propriedades que os definem e referencias independentes."""
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci.hsi_multiway import NPLS
from guaraci.preprocessamento import OSC


def _espectros(semente):
    rng = np.random.default_rng(semente)
    y = rng.normal(size=30)
    x = np.linspace(0, 1, 80)

    def banda(c):
        return np.exp(-((x - c) / 0.1) ** 2)

    X = np.outer(y, banda(0.3)) + np.outer(rng.normal(size=30) * 3, banda(0.35)) + rng.normal(0, 0.05, (30, 80))
    return X, y


@pytest.mark.parametrize("n_comp", [1, 2, 3])
def test_osc_remove_so_variacao_ortogonal_a_y(n_comp):
    for semente in range(10):
        X, y = _espectros(semente)
        removido = (X - X.mean(axis=0)) - OSC(n_componentes=n_comp).fit(X, y).transform(X)
        assert np.linalg.norm(removido) > 1.0                       # removeu alguma coisa
        assert np.abs((y - y.mean()) @ removido).max() < 1e-9       # sem covariancia com y


def test_osc_varios_alvos():
    X, y = _espectros(0)
    Y = np.column_stack([y, np.random.default_rng(1).normal(size=30)])
    removido = (X - X.mean(axis=0)) - OSC(n_componentes=2).fit(X, Y).transform(X)
    assert np.abs((Y - Y.mean(axis=0)).T @ removido).max() < 1e-9


@pytest.mark.parametrize("n_comp", [1, 2, 4])
def test_npls_com_um_canal_e_igual_ao_pls1(n_comp):
    for semente in range(10):
        rng = np.random.default_rng(semente)
        A, b, B = rng.normal(size=(20, 10)), rng.normal(size=20), rng.normal(size=(7, 10))
        nosso = NPLS(n_comp).fit(A[:, :, None], b).predict(B[:, :, None]).ravel()
        ref = PLSRegression(n_comp, scale=False).fit(A, b).predict(B).ravel()
        np.testing.assert_allclose(nosso, ref, atol=1e-8)


def test_npls_residuo_de_treino_e_ortogonal_aos_escores():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(25, 6, 8))
    Y = rng.normal(size=(25, 2))
    m = NPLS(4).fit(X, Y)
    np.testing.assert_allclose(m.T_.T @ (Y - m.predict(X)), 0.0, atol=1e-8)
    np.testing.assert_allclose(m.transform(X), m.T_, atol=1e-10)
