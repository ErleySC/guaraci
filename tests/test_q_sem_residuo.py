"""Sem espaco de residuo (componentes = variaveis, ou posto dos dados) o Q e' so' arredondamento e nao decide nada."""
import numpy as np
from sklearn.decomposition import PCA

from guaraci.chemometric_stats import (applicability_domain_new_samples, q_residuals, q_residuals_loo,
                                       q_residuals_pls_loo, sem_ruido_numerico, training_applicability_domain)


def _dados(n=60, p=10, semente=0):
    r = np.random.default_rng(semente)
    return r.normal(10.0, 1.0, (n, p)) @ r.normal(0.0, 1.0, (p, p))


def test_componentes_iguais_as_variaveis_zeram_o_q_e_tiram_o_termo():
    X = _dados()
    pca = PCA(10).fit(X[:40])
    a = training_applicability_domain(pca, X[:40])
    assert a["Nq"] == 0.0
    res = applicability_domain_new_samples(pca, X[40:], a["var_t"], a["h0"], a["q0"], a["Nh"], a["Nq"], a["f_crit"])
    assert np.all(res["q"] == 0.0)
    assert np.allclose(res["f"], res["t2"] / a["h0"] * a["Nh"])


def test_posto_deficiente_tambem_zera():
    X = _dados(p=6)
    X[:, -1] = 100.0 - X[:, :-1].sum(axis=1)          # composicional: posto p-1
    assert np.all(q_residuals_loo(X, 5) == 0.0)
    y = np.eye(2)[np.arange(len(X)) % 2]
    assert np.all(q_residuals_pls_loo(X, y, 5) == 0.0)


def test_residuo_de_verdade_nao_e_zerado():
    X = _dados(p=30)
    pca = PCA(3).fit(X)
    Xc = X - pca.mean_
    assert np.all(q_residuals(Xc, pca.transform(X), pca.components_) > 0)
    assert list(sem_ruido_numerico(np.array([1e-12]), np.ones((1, 4)))) == [1e-12]
