"""PLS-LDA, EPO, PQN, SPA, figuras de erro e BCa contra implementacoes escritas aqui ou do SciPy."""
import numpy as np
import pytest
from scipy.stats import bootstrap
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from guaraci.chemometric_stats import rpd_rer
from guaraci.classificadores import PLSLDAClassifier
from guaraci.epo_glsw import EPO
from guaraci.preprocessamento import PQN
from guaraci.selecao_variaveis import _spa_cadeia
from guaraci.validacao_estatistica import bootstrap_bca_ci


def test_pls_lda_e_pls_seguido_de_lda_nos_escores():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 20)
    X = rng.normal(size=(60, 30)) + np.eye(3)[y] @ rng.normal(size=(3, 30))
    Y = np.eye(3)[y]
    novo = X + rng.normal(0, 0.3, X.shape)
    pls = PLSRegression(4).fit(X, Y)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(pls.transform(X), y)
    np.testing.assert_allclose(PLSLDAClassifier(n_components=4).fit(X, Y).predict(novo),
                               lda.predict_proba(pls.transform(novo)), atol=1e-10)


def test_epo_e_a_projecao_ortogonal_de_roger_2003():
    rng = np.random.default_rng(1)
    D, X = rng.normal(size=(8, 20)), rng.normal(size=(5, 20))
    autovetores = np.linalg.eigh(D.T @ D)[1][:, ::-1][:, :3]          # caminho diferente do SVD do modulo
    np.testing.assert_allclose(EPO(3).fit(D).transform(X), X - (X @ autovetores) @ autovetores.T, atol=1e-10)


def test_pqn_de_dieterle_2006():
    rng = np.random.default_rng(2)
    X = rng.uniform(0.5, 2.0, size=(9, 50))
    referencia = np.median(X, axis=0)
    esperado = np.array([x / np.median(x / referencia) for x in X])
    np.testing.assert_allclose(PQN().fit_transform(X), esperado, rtol=1e-12)


@pytest.mark.parametrize("inicio", [0, 3, 11])
def test_spa_escolhe_a_coluna_de_maior_projecao_ortogonal(inicio):
    # Araujo et al. (2001): cada passo pega a coluna com maior norma no complemento das ja' escolhidas.
    X = np.random.default_rng(3).normal(size=(15, 12))
    escolhidas = [inicio]
    for _ in range(5):
        Q = np.linalg.qr(X[:, escolhidas])[0]
        normas = np.linalg.norm(X - Q @ (Q.T @ X), axis=0)
        normas[escolhidas] = -1
        escolhidas.append(int(np.argmax(normas)))
    assert _spa_cadeia(X, inicio, 6).tolist() == escolhidas


def test_rpd_rer_sep():
    y = np.array([1.0, 2, 3, 4, 5, 6])
    p = y + np.array([0.3, -0.1, 0.2, -0.2, 0.4, 0.0])
    r = y - p
    sep = np.std(r, ddof=1)
    m = rpd_rer(y, p)
    assert m["sep"] == pytest.approx(sep)
    assert m["bias"] == pytest.approx(-r.mean())
    assert m["rpd"] == pytest.approx(np.std(y, ddof=1) / sep)
    assert m["rer"] == pytest.approx(5 / sep)


def test_bca_perto_do_scipy():
    # uma classe so': a reamostragem estratificada vira a comum, a mesma do scipy. Geradores diferentes.
    # Empates: o Guaraci usa a proporcao estritamente menor (Efron & Tibshirani, 1993) e o scipy a media de
    # "menor" e "menor ou igual"; com acertos 0/1 isso desloca os limites em ate' dois passos de 1/n.
    certo = (np.random.default_rng(4).random(80) < 0.8).astype(float)
    y, previsto = np.ones(80), certo
    baixo, alto, observado = bootstrap_bca_ci(y, previsto, lambda a, b: float(np.mean(a == b)), n_boot=20000)
    ref = bootstrap((certo,), np.mean, method="BCa", n_resamples=20000, random_state=0).confidence_interval
    assert observado == pytest.approx(certo.mean())
    assert baixo == pytest.approx(ref.low, abs=2.5 / 80)
    assert alto == pytest.approx(ref.high, abs=2.5 / 80)
