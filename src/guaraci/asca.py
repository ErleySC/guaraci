# -*- coding: utf-8 -*-
"""asca.py — ASCA (ANOVA-Simultaneous Component Analysis), Smilde, Jansen,
Hoefsloot, Lamers, van der Greef & Timmerman (2005), *Bioinformatics*
21:3043-3048, DOI 10.1093/bioinformatics/bti476.

Proposta T3 da rodada multiagente de 2026-09-10: formaliza como FUNÇÃO DE
PRODUTO o que até então só existia como script de medição pontual
(simulacao do mantenedor, script nao versionado, R² one-way,
UM fator por vez). ASCA decompõe a matriz espectral SIMULTANEAMENTE pelos
fatores do delineamento (ex.: espécie, adulterante, sessão) e testa a
significância de cada um por permutação — por UNIDADE EXPERIMENTAL (grupo
de réplica física), nunca por espectro individual (pseudo-replicação).

DELINEAMENTO DESBALANCEADO (ASCA+, Thiel, Féraud & Govaerts, 2017,
*J. Chemometrics* 31:e2895, DOI 10.1002/cem.2895). Os efeitos saem de um
modelo linear com todos os fatores ao mesmo tempo (codificação por soma
zero), e a soma de quadrados de cada fator é a PARCIAL (tipo III): o que se
perde ao tirar só aquele fator do modelo. A versão anterior usava a média
marginal de cada nível e, em delineamento desbalanceado, marcava como
significativo um fator sem efeito. Em delineamento balanceado as duas formas
dão o mesmo resultado. O teste permuta os resíduos do modelo sem o fator
testado (Freedman & Lane, 1983).

LIMITES. Só efeitos principais: não há termo de interação, e uma interação
real vai para o resíduo (ou, desbalanceado, pode aparecer em parte nos
fatores). Fatores totalmente confundidos não têm efeito separável e saem sem
p-valor. Com réplicas, o teste usa a média de cada unidade experimental, e
o fator precisa ser constante dentro da unidade.

Referências adicionais:
    Zwanenburg G., Hoefsloot H.C.J., Westerhuis J.A., Jansen J.J. & Smilde
    A.K. (2011). ANOVA-principal component analysis and ANOVA-simultaneous
    component analysis: a comparison. *J. Chemometrics* 25(10):561-567,
    DOI 10.1002/cem.1400.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

__all__ = [
    "asca_decompose",
    "asca_permutation_test",
]


def _colunas_soma_zero(niveis: np.ndarray) -> np.ndarray:
    """Colunas de desenho (n, L-1) com codificação por soma zero."""
    valores, idx = np.unique(niveis, return_inverse=True)
    idx = np.asarray(idx).ravel()
    L = valores.size
    D = np.zeros((idx.size, max(L - 1, 0)))
    for j in range(L - 1):
        D[idx == j, j] = 1.0
        D[idx == L - 1, j] = -1.0
    return D


def _base(M: np.ndarray, posto: Optional[int] = None) -> np.ndarray:
    """Base ortonormal das colunas de `M` (aceita posto deficiente), pela
    autodecomposição de M'M: o desenho tem poucas colunas, de -1, 0 e 1."""
    w, V = np.linalg.eigh(M.T @ M)
    ordem = np.argsort(w)[::-1]
    w, V = w[ordem], V[:, ordem]
    if posto is None:
        posto = int(np.sum(w > w.max(initial=0.0) * max(M.shape) * 1e-12))
    return (M @ V[:, :posto]) / np.sqrt(w[:posto])


def _modelo(desenhos: Dict[str, np.ndarray], n: int):
    """(M completo, fatias por fator, base completa, {fator: base reduzida},
    {fator: base do que só ele explica})."""
    um = np.ones((n, 1))
    M = np.hstack([um] + list(desenhos.values()))
    fatias, ini = {}, 1
    for nome, D in desenhos.items():
        fatias[nome] = slice(ini, ini + D.shape[1])
        ini += D.shape[1]
    Qf = _base(M)
    reduzidas, proprias = {}, {}
    for nome in desenhos:
        Qr = _base(np.hstack([um] + [D for k, D in desenhos.items() if k != nome]))
        gl = Qf.shape[1] - Qr.shape[1]
        sobra = Qf - Qr @ (Qr.T @ Qf)
        reduzidas[nome] = Qr
        proprias[nome] = _base(sobra, gl)
    return M, fatias, Qf, reduzidas, proprias


def asca_decompose(X: np.ndarray, fatores: Dict[str, np.ndarray],
                    n_componentes: int = 2) -> Dict[str, Any]:
    """Decompõe `X` (n amostras × p variáveis) em efeitos principais por
    fator do delineamento (`fatores`: `{nome: array de rótulos (n,)}`), por
    modelo linear com todos os fatores juntos (ASCA+; ver o módulo).

    Returns
    -------
    dict com:
        media_geral       : (p,) termo constante do modelo (igual à média de X
                            quando o delineamento é balanceado)
        efeitos[nome]     : dict por fator, com
            matriz            : (n, p) efeito estimado do fator
            soma_quadrados    : soma de quadrados parcial (tipo III)
            fracao_ss_total   : soma_quadrados / ss_total
            gl                : graus de liberdade separáveis (0 = confundido)
            scores, var_explicada : PCA (SVD) do efeito, `n_componentes`
        residuo, ss_residuo, ss_total
        ss_desbalanco     : ss_total - soma dos efeitos - resíduo (zero quando
                            balanceado; é a variação que os fatores dividem)
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X precisa ser 2D (n, p), recebido shape {X.shape}")
    if not fatores:
        raise ValueError("`fatores` nao pode ser vazio -- nada a decompor.")

    n = X.shape[0]
    desenhos = {}
    for nome, niveis in fatores.items():
        niveis = np.asarray(niveis)
        if len(niveis) != n:
            raise ValueError(
                f"fator {nome!r}: {len(niveis)} rótulos, esperado {n} "
                f"(mesmo n de amostras de X).")
        desenhos[nome] = _colunas_soma_zero(niveis)

    M, fatias, Qf, _reduzidas, proprias = _modelo(desenhos, n)
    B = np.linalg.pinv(M) @ X
    ss_total = float(np.sum((X - X.mean(axis=0)) ** 2))

    efeitos: Dict[str, Any] = {}
    for nome in fatores:
        X_f = M[:, fatias[nome]] @ B[fatias[nome]]
        ss_f = float(np.sum((proprias[nome].T @ X) ** 2))

        k = max(1, min(n_componentes, min(X_f.shape) - 1)) if min(X_f.shape) > 1 else 1
        try:
            U, S, _Vt = np.linalg.svd(X_f, full_matrices=False)
            k = min(k, S.size)
            scores = U[:, :k] * S[:k]
            ss_svd = float(np.sum(S ** 2))
            var_explicada = (S[:k] ** 2) / ss_svd if ss_svd > 1e-300 else np.zeros(k)
        except np.linalg.LinAlgError:
            scores = np.zeros((n, k))
            var_explicada = np.zeros(k)

        efeitos[nome] = {
            "matriz": X_f,
            "soma_quadrados": ss_f,
            "fracao_ss_total": ss_f / ss_total if ss_total > 1e-300 else float("nan"),
            "gl": proprias[nome].shape[1],
            "scores": scores,
            "var_explicada": var_explicada,
        }

    residuo = X - Qf @ (Qf.T @ X)
    ss_residuo = float(np.sum(residuo ** 2))
    ss_desbalanco = ss_total - sum(e["soma_quadrados"] for e in efeitos.values()) - ss_residuo

    return {
        "media_geral": B[0],
        "efeitos": efeitos,
        "residuo": residuo,
        "ss_residuo": ss_residuo,
        "ss_total": ss_total,
        "ss_desbalanco": ss_desbalanco,
    }


def asca_permutation_test(X: np.ndarray, fatores: Dict[str, np.ndarray],
                           unidade_permutacao: Optional[np.ndarray] = None,
                           n_perm: int = 200, seed: int = 42
                           ) -> Dict[str, Any]:
    """Testa o efeito de CADA fator, ajustado pelos demais, por permutação dos
    resíduos do modelo sem ele (Freedman & Lane, 1983). A estatística é a
    razão entre a soma de quadrados parcial do fator e a do resíduo.

    Com `unidade_permutacao` (ex.: `mae_id`), o teste é feito sobre a média de
    cada unidade: réplicas da mesma unidade não contam como independentes.
    Sem ela, cada linha conta como uma unidade (réplicas inflam a
    significância). Fator que muda dentro de uma unidade é recusado.

    Returns: `{fator: {"ss_observado", "ss_permutado" (n_perm), "p_value"}}`.
    As somas de quadrados são do modelo testado, na escala de `n` espectros.
    `p_value` é NaN quando o fator não é separável (confundido) ou não sobra
    resíduo para comparar.
    """
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)

    if not fatores:
        raise ValueError("`fatores` nao pode ser vazio -- nada a testar.")
    niveis = {nome: np.asarray(v) for nome, v in fatores.items()}
    for nome, v in niveis.items():
        if len(v) != n:
            raise ValueError(f"fator {nome!r}: {len(v)} rótulos, esperado {n} "
                             f"(mesmo n de amostras de X).")

    escala = 1.0
    if unidade_permutacao is not None:
        unidade_permutacao = np.asarray(unidade_permutacao)
        if len(unidade_permutacao) != n:
            raise ValueError(
                f"unidade_permutacao: {len(unidade_permutacao)} rótulos, "
                f"esperado {n}.")
        _u, primeira, idx = np.unique(unidade_permutacao, return_index=True,
                                      return_inverse=True)
        idx = np.asarray(idx).ravel()
        for nome, v in niveis.items():
            if np.any(v != v[primeira][idx]):
                raise ValueError(
                    f"O fator {nome!r} muda dentro de uma mesma unidade "
                    f"experimental (réplicas com níveis diferentes). Este teste "
                    f"não cobre esse delineamento.")
        soma = np.zeros((primeira.size, X.shape[1]))
        np.add.at(soma, idx, X)
        X = soma / np.bincount(idx)[:, None]
        niveis = {nome: v[primeira] for nome, v in niveis.items()}
        escala = n / primeira.size
    m = X.shape[0]

    desenhos = {nome: _colunas_soma_zero(v) for nome, v in niveis.items()}
    _M, _fatias, Qf, reduzidas, proprias = _modelo(desenhos, m)

    resultado: Dict[str, Any] = {}
    for nome in niveis:
        Qr, Qe = reduzidas[nome], proprias[nome]
        E = X - Qr @ (Qr.T @ X)      # residuo do modelo sem o fator
        total = float(np.sum(E ** 2))

        def _somas(R):
            num = float(np.sum((Qe.T @ R) ** 2))
            den = float(np.sum((R - Qf @ (Qf.T @ R)) ** 2))
            return num, den

        num_obs, den_obs = _somas(E)
        ss_perm = np.empty(n_perm)
        acima = 0
        for p in range(n_perm):
            num, den = _somas(E[rng.permutation(m)])
            ss_perm[p] = num * escala
            # razao num/den >= num_obs/den_obs, sem dividir por zero
            acima += num * den_obs >= num_obs * den - 1e-12 * total ** 2

        testavel = Qe.shape[1] > 0 and Qf.shape[1] < m
        resultado[nome] = {
            "ss_observado": num_obs * escala,
            "ss_permutado": ss_perm,
            "p_value": float((acima + 1) / (n_perm + 1)) if testavel else float("nan"),
        }
    return resultado
