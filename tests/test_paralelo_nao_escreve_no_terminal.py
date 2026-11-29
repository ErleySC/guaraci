"""Bug do painel duplicado (relato de 2026-11-28): durante a classificacao o painel ao vivo do CLI aparecia
repetido varias vezes em vez de se atualizar no lugar.

Causa reproduzida: as permutacoes em paralelo rodam em processos do loky, que herdam o stdout/stderr do
SISTEMA. O `redirect_stdout` do CLI nao os alcanca; um aviso do sklearn/numpy dentro de uma permutacao saia
direto na tela, uma vez por processo, e o Live do Rich redesenhava o painel abaixo da linha intrusa.
O teste olha o descritor de arquivo (capfd), que e' o que o terminal ve.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from guaraci import validacao_estatistica as ve


class _AvisaSempre(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        warnings.warn("aviso de teste vindo do processo paralelo", UserWarning)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return X


def _fabrica():
    return Pipeline([("avisa", _AvisaSempre()), ("pls", PLSRegression(2, scale=False))])


def _linhas_cruas(texto):
    """Linhas com o aviso que NAO vieram do log (o log pode estar ligado ao stdout por outro teste; e' a saida que o
    CLI redireciona para o painel). O aviso cru do processo filho tem o formato do `warnings` (arquivo:linha)."""
    return [lin for lin in texto.splitlines() if "aviso de teste" in lin and "processos paralelos" not in lin]


def _dados():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 15)
    X = rng.normal(size=(30, 12)) + y[:, None] * 0.5
    return X, np.eye(2)[y], y


def test_avisos_dos_processos_paralelos_nao_chegam_ao_terminal_e_vao_para_o_log(capfd, caplog):
    X, Y, y = _dados()
    with caplog.at_level(logging.INFO, logger="guaraci"):
        r = ve.permutation_test(_fabrica, X, Y, y, StratifiedKFold(3, shuffle=True, random_state=0),
                                n_perm=8, seed=0, n_jobs=2)
    out, err = capfd.readouterr()
    assert _linhas_cruas(out) == [] and _linhas_cruas(err) == []
    assert r["n_validos"] == 8
    linhas = [m for m in caplog.messages if "aviso de teste" in m]
    assert len(linhas) == 1 and "processos paralelos" in linhas[0]


def test_wold_em_paralelo_tambem_nao_escreve_no_terminal(capfd):
    X, Y, y = _dados()
    ve.wold_test(_fabrica, X, Y, y, StratifiedKFold(3, shuffle=True, random_state=0), n_perm=6, seed=0,
                 n_jobs=2)
    out, err = capfd.readouterr()
    assert _linhas_cruas(out) == [] and _linhas_cruas(err) == []


def test_resultado_em_paralelo_igual_ao_sequencial():
    X, Y, y = _dados()
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    a = ve.permutation_test(_fabrica, X, Y, y, cv, n_perm=6, seed=1, n_jobs=1)
    b = ve.permutation_test(_fabrica, X, Y, y, cv, n_perm=6, seed=1, n_jobs=2)
    np.testing.assert_allclose(a["accs_permutadas"], b["accs_permutadas"])
