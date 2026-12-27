"""No PLS-LDA, R2Y/Q2 vêm da regressão PLS, não da probabilidade da LDA (que satura em 0/1)."""
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from guaraci.classificadores import PLSLDAClassifier
from guaraci.pipeline import _resposta_pls
from guaraci.resultados_io import pls_model_metrics


def _separavel():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 12)
    X = rng.normal(0, 0.3, (36, 8))
    X[np.arange(36), y] += 4.0
    return X, np.eye(3)[y]


def test_r2y_e_q2_do_plslda_sao_os_da_regressao():
    X, Y = _separavel()
    pipe = Pipeline([("preproc", StandardScaler(with_std=False)),
                     ("pls", PLSLDAClassifier(n_components=2, scale=False))]).fit(X, Y)
    Xp = pipe[:-1].transform(X)
    modelo = pipe.steps[-1][1]
    prob = pipe.predict(X)
    reg = _resposta_pls(pipe, X)
    assert np.allclose(reg, modelo.predict_pls(Xp))
    assert np.abs(prob - Y).max() < 1e-3          # a LDA satura em dado separável
    _, r2y, q2 = pls_model_metrics(modelo, Xp, Y, reg)
    esperado = 1.0 - np.sum((Y - reg) ** 2) / np.sum((Y - Y.mean(axis=0)) ** 2)
    assert np.isclose(r2y, esperado) and np.isclose(q2, esperado)
    assert r2y < 0.999
