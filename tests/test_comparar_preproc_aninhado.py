"""Comparacao aninhada de pre-processamentos (guaraci.comparar_preproc_aninhado).

Referencia independente: GridSearchCV (preset como parametro do Pipeline + n_components) dentro de
cross_validate / cross_val_predict, com o mesmo divisor e os mesmos grupos. Teste de vies com y aleatorio.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from guaraci import comparar_preproc_aninhado as M
from guaraci.validacao_estatistica import StableStratifiedGroupKFold

MAX_VL = 4
SG = dict(sg_janela=11, sg_ordem=2, sg_derivada=1)


def _espectros(rng, n_grupos, rep, p, n_classes=None):
    """Espectros com 2 picos, espalhamento multiplicativo/aditivo e replicas por grupo."""
    eixo = np.linspace(0, 1, p)
    picos = np.vstack([np.exp(-((eixo - c) / 0.06) ** 2) for c in (0.3, 0.65)])
    if n_classes:
        cls = np.arange(n_grupos) % n_classes
        conc = np.column_stack([1.0 + 0.6 * cls + 0.3 * rng.standard_normal(n_grupos),
                                1.0 + 0.5 * rng.standard_normal(n_grupos)])
    else:
        conc = rng.uniform(0.5, 2.0, size=(n_grupos, 2))
    X, y, g = [], [], []
    for i in range(n_grupos):
        for _ in range(rep):
            s = conc[i] @ picos
            s = rng.uniform(0.8, 1.2) * s + rng.uniform(-0.2, 0.2) + 0.3 * eixo + 0.02 * rng.standard_normal(p)
            X.append(s)
            y.append(cls[i] if n_classes else conc[i, 0])
            g.append(i)
    return np.array(X), np.array(y), np.array(g)


class _PresetsComoParam:
    """Pipelines de pre-processamento (um por preset) para usar como valor de parametro no GridSearchCV."""

    @staticmethod
    def grade():
        presets = M.presets_padrao(**SG)
        return [{"pre": [Pipeline(f())], "pls__n_components": list(range(1, MAX_VL + 1))} for f in presets.values()], \
            list(presets)


class _PLSDA(ClassifierMixin, BaseEstimator):
    """PLS-DA de referencia, escrito no teste: codificacao 0/1 das classes do treino, classe = argmax."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Y = (np.asarray(y)[:, None] == self.classes_[None, :]).astype(float)
        self.pls_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, Y)
        return self

    def decision_function(self, X):
        return self.pls_.predict(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def _score_plsda(est, X, y):
    Y = (np.asarray(y)[:, None] == est.classes_[None, :]).astype(float)
    return -mean_squared_error(Y, est.decision_function(X))


def _escolha_ref(gs, nomes_presets, grade):
    bp = gs.best_params_
    # o valor de "pre" e' um clone; identifica o preset pela posicao do best_index_ na grade
    i_preset = gs.best_index_ // MAX_VL
    assert bp["pls__n_components"] == gs.best_index_ % MAX_VL + 1
    return nomes_presets[i_preset], bp["pls__n_components"]


def test_regressao_igual_gridsearchcv():
    rng = np.random.default_rng(1)
    X, y, g = _espectros(rng, n_grupos=18, rep=3, p=60)
    r = M.comparar_pre_processamentos_aninhado(X, y, g, "regressao", max_vl=MAX_VL, n_dobras_externas=4,
                                               n_dobras_internas=3, **SG)
    grade, nomes = _PresetsComoParam.grade()
    base = Pipeline([("pre", "passthrough"), ("pls", PLSRegression(scale=False))])
    gs = GridSearchCV(base, grade, cv=GroupKFold(3), scoring="neg_mean_squared_error")
    cvx = GroupKFold(4)
    out = cross_validate(gs, X, y, groups=g, cv=cvx, params={"groups": g}, return_estimator=True,
                         return_indices=True)
    pred_ref = cross_val_predict(gs, X, y, groups=g, cv=cvx, params={"groups": g})
    for i, est in enumerate(out["estimator"]):
        np.testing.assert_array_equal(np.sort(out["indices"]["test"][i]), np.sort(r.dobras_externas[i][1]))
        assert _escolha_ref(est, nomes, grade) == (r.escolhas[i]["preset"], r.escolhas[i]["n_vl"])
        assert np.isclose(-est.best_score_, r.escolhas[i]["erro_quadratico_interno"], rtol=1e-10, atol=0)
    dif = float(np.max(np.abs(np.ravel(pred_ref) - r.y_pred_externo)))
    assert dif < 1e-10, dif
    q2_ref = 1 - np.sum((y - np.ravel(pred_ref)) ** 2) / np.sum((y - y.mean()) ** 2)
    assert abs(q2_ref - r.metricas_aninhadas["q2"]) < 1e-12
    assert abs(sum(r.frequencia_presets.values()) - 1) < 1e-12
    # os dados tem sinal: a procedura deve prever bem
    assert r.metricas_aninhadas["q2"] > 0.8


def test_classificacao_igual_gridsearchcv():
    rng = np.random.default_rng(2)
    X, y, g = _espectros(rng, n_grupos=24, rep=2, p=50, n_classes=3)
    r = M.comparar_pre_processamentos_aninhado(X, y, g, "classificacao", max_vl=MAX_VL, n_dobras_externas=4,
                                               n_dobras_internas=3, seed=7, **SG)
    grade, nomes = _PresetsComoParam.grade()
    base = Pipeline([("pre", "passthrough"), ("pls", _PLSDA())])
    gs = GridSearchCV(base, grade, cv=StableStratifiedGroupKFold(3, seed=7), scoring=_score_plsda)
    cvx = StableStratifiedGroupKFold(4, seed=7)
    out = cross_validate(gs, X, y, groups=g, cv=cvx, params={"groups": g}, return_estimator=True,
                         return_indices=True)
    for i, est in enumerate(out["estimator"]):
        np.testing.assert_array_equal(np.sort(out["indices"]["test"][i]), np.sort(r.dobras_externas[i][1]))
        assert _escolha_ref(est, nomes, grade) == (r.escolhas[i]["preset"], r.escolhas[i]["n_vl"])
        assert np.isclose(-est.best_score_, r.escolhas[i]["erro_quadratico_interno"], rtol=1e-10, atol=0)
        te = out["indices"]["test"][i]
        dif = float(np.max(np.abs(est.best_estimator_.decision_function(X[te]) - _decisao_externa(r, X, y, i))))
        assert dif < 1e-10, dif
    pred_ref = cross_val_predict(gs, X, y, groups=g, cv=cvx, params={"groups": g})
    np.testing.assert_array_equal(pred_ref, r.y_pred_externo)
    from sklearn.metrics import balanced_accuracy_score
    assert abs(balanced_accuracy_score(y, pred_ref) - r.metricas_aninhadas["acuracia_balanceada"]) < 1e-12
    assert r.metricas_aninhadas["acuracia_balanceada"] > 0.6


def _decisao_externa(r, X, y, i):
    """Saida continua do modelo escolhido na dobra externa i (refeita com a funcao interna do modulo)."""
    tr, te = r.dobras_externas[i]
    e = r.escolhas[i]
    presets = M.presets_padrao(**SG)
    _Y, preds, _c = M._predicoes_por_dobra(X, y, "classificacao", [(tr, te)], presets[e["preset"]], e["n_vl"])[0]
    return preds[e["n_vl"] - 1]


def test_y_aleatorio_aninhado_no_acaso_nao_aninhado_otimista():
    """Vies de selecao: y sem relacao com X. Numeros registrados no doc do metodo."""
    q2_an, q2_ot = [], []
    for rep in range(8):
        rng = np.random.default_rng(100 + rep)
        X, _y, g = _espectros(rng, n_grupos=16, rep=2, p=40)
        y = np.repeat(rng.standard_normal(16), 2)          # y aleatorio, por grupo
        r = M.comparar_pre_processamentos_aninhado(X, y, g, "regressao", max_vl=3, n_dobras_externas=4,
                                                   n_dobras_internas=3, sg_janela=9, sg_ordem=2, sg_derivada=1)
        q2_an.append(r.metricas_aninhadas["q2"])
        q2_ot.append(r.melhor_otimista["q2"])
    q2_an, q2_ot = np.array(q2_an), np.array(q2_ot)
    print(f"Q2 aninhado: media {q2_an.mean():.3f} [{q2_an.min():.3f}, {q2_an.max():.3f}]; "
          f"Q2 otimista: media {q2_ot.mean():.3f} [{q2_ot.min():.3f}, {q2_ot.max():.3f}]")
    assert q2_an.mean() <= 0.0
    assert q2_ot.mean() > q2_an.mean() + 0.05
    assert (q2_ot > q2_an).mean() >= 0.75


def test_sem_grupos_avisa_e_presets_padrao():
    rng = np.random.default_rng(3)
    X, y, _g = _espectros(rng, n_grupos=20, rep=1, p=40)
    with pytest.warns(UserWarning, match="sem `grupos`"):
        r = M.comparar_pre_processamentos_aninhado(X, y, None, max_vl=2, n_dobras_externas=3, n_dobras_internas=3,
                                                   presets={"MC": M.presets_padrao()["MC"]})
    assert r.avisos and r.escolhas[0]["preset"] == "MC"
    assert len(M.presets_padrao()) == 8
    with pytest.raises(ValueError):
        M.comparar_pre_processamentos_aninhado(X, y, None, tarefa="outra")

