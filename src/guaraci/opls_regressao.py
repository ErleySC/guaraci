# -*- coding: utf-8 -*-
"""opls_regressao.py -- OPLS para regressao, RPD/RPIQ e escolha de variaveis latentes por parcimonia.

POR QUE ESTE MODULO EXISTE
--------------------------
O ROADMAP (docs/projeto/ROADMAP.md, "Tecnicas e metricas") lista tres lacunas baratas da regressao:
  * OPLS para regressao (hoje so' ha' OPLS-DA, `classificadores.OPLSDAWrapper`);
  * RPIQ junto de RPD e RMSEP;
  * numero de variaveis latentes (VL) por parcimonia (hoje e' o minimo global da curva de RMSECV).
Este modulo e' uma OPCAO de biblioteca: nao esta ligado ao pipeline nem ao CLI e nao muda nenhum resultado padrao.

OPLS (Trygg & Wold 2002, J. Chemometrics 16:119-128, DOI 10.1002/cem.695)
--------------------------------------------------------------------------
Para y de UMA coluna: remove de X (centrado) `n_ortogonais` componentes cujos escores sao ortogonais a y e
ajusta 1 componente preditivo PLS no X filtrado. As predicoes sao IGUAIS as de um PLS1 com `n_ortogonais + 1`
VLs (Trygg & Wold 2002, sec. 3): o OPLS muda a INTERPRETACAO (separa variacao preditiva da ortogonal), nao a
capacidade preditiva. Escolher o OPLS por "prever melhor" que o PLS com o mesmo total de VLs e' um engano.
Conferido contra o pacote pyopls (filtro ortogonal) e contra `sklearn.cross_decomposition.PLSRegression`
(equivalencia das predicoes); ver tests/test_opls_regressao.py e docs/cientifico/metodo_opls_regressao.md.

RPD e RPIQ
----------
`RMSEP = sqrt(media((y - yhat)^2))`; `RPD = DP(y_ref, ddof=1) / RMSEP`; `RPIQ = (Q3 - Q1)(y_ref) / RMSEP`
(Bellon-Maurel et al. 2010, TrAC 29:1073-1081, DOI 10.1016/j.trac.2010.05.006), com quartis pela regra
linear do numpy, que e' a regra padrao do R (`quantile(type = 7)`). Alguns autores usam SEP (desvio-padrao dos
residuos, corrigido do vies) no lugar do RMSEP; aqui e' o RMSEP. Limiares de RPD/RPIQ ("RPD > 3 e' bom")
NAO sao universais: dependem da faixa de y e do uso. O modulo devolve os numeros, sem veredito.

VL POR PARCIMONIA
-----------------
A partir de predicoes de validacao cruzada por numero de VL (coluna 0 = modelo so' com a media):
  * "um_sigma": a regra `selectNcomp(method = "onesigma")` do pacote R pls (Mevik & Wehrens): menor `a` com
    `RMSECV(a) - EP(a) < RMSECV(melhor)`, EP(a) = DP dos residuos de `a` / sqrt(n).
  * "aleatorizacao": teste de aleatorizacao de van der Voet (1994, Chemom. Intell. Lab. Syst. 25:313) como
    em `selectNcomp(method = "randomization")`: menor `a` cujo p-valor contra o melhor passa de `alpha`.
  * "wold": criterio R de Wold: para no primeiro `a` em que PRESS(a+1)/PRESS(a) >= 0,95.
COM GRUPOS (replicas), a unidade independente e' o GRUPO: o EP de "um_sigma" e o sorteio de sinais da
aleatorizacao sao feitos sobre o residuo medio (ou a diferenca media) de cada grupo. Sem grupos, o resultado e'
o do pacote pls. A CV que gera as predicoes (`predicoes_cv_por_vl`) e' agrupada (GroupKFold) quando ha grupos.
A versao com grupos e' adaptacao deste modulo, sem referencia externa.

ASCII por convencao do projeto.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, KFold

__all__ = [
    "OPLSRegressao",
    "metricas_rpd_rpiq",
    "predicoes_cv_por_vl",
    "escolher_vl_parcimonia",
    "ResultadoParcimonia",
]


class OPLSRegressao(BaseEstimator, RegressorMixin):
    """OPLS para y de uma coluna (Trygg & Wold 2002), estilo sklearn.

    Parametros
    ----------
    n_ortogonais : numero de componentes Y-ortogonais removidos (>= 0).
    escala : False (so' centrar, padrao do Guaraci) ou True (autoescala de X com DP ddof=1 aprendido no treino).

    Atributos apos `fit`
    --------------------
    x_media_, x_dp_, y_media_ : centragem/escala aprendidas no treino.
    W_ort_, P_ort_, T_ort_ : pesos, cargas e escores ortogonais (colunas = componentes).
    w_pred_, p_pred_, t_pred_ , q_pred_ : componente preditivo (peso unitario, carga, escore, carga de y).
    r2x_ortogonal_, r2x_preditivo_ : fracao da soma de quadrados de X (centrado/escalado) em cada parte.
    n_ortogonais_ajustados_ : pode ser menor que o pedido se X ficar sem variacao ortogonal.
    """

    def __init__(self, n_ortogonais: int = 1, escala: bool = False):
        self.n_ortogonais = n_ortogonais
        self.escala = escala

    def _preparar_x(self, X: np.ndarray) -> np.ndarray:
        Z = np.asarray(X, dtype=float) - self.x_media_
        return Z / self.x_dp_

    def fit(self, X: Any, y: Any) -> "OPLSRegressao":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 2:
            if y.shape[1] != 1:
                raise ValueError("OPLSRegressao aceita so' y de uma coluna (para Y multivariado use O2PLS).")
            y = y[:, 0]
        if X.ndim != 2 or X.shape[0] != y.shape[0] or X.shape[0] < 3:
            raise ValueError("X deve ser (n, p) com n >= 3 e o mesmo n de y.")
        if int(self.n_ortogonais) < 0:
            raise ValueError("n_ortogonais deve ser >= 0.")
        self.x_media_ = X.mean(axis=0)
        if self.escala:
            dp = X.std(axis=0, ddof=1)
            dp[dp == 0.0] = 1.0
            self.x_dp_ = dp
        else:
            self.x_dp_ = np.ones(X.shape[1])
        self.y_media_ = float(y.mean())
        Z = self._preparar_x(X)
        yc = y - self.y_media_
        ss_x = float(np.sum(Z ** 2))
        w = Z.T @ yc
        nw = float(np.linalg.norm(w))
        if nw < 1e-14:
            raise ValueError("X nao tem covariancia com y (X^T y = 0).")
        w = w / nw
        W: List[np.ndarray] = []
        P: List[np.ndarray] = []
        T: List[np.ndarray] = []
        for _ in range(int(self.n_ortogonais)):
            t = Z @ w
            p = Z.T @ t / float(t @ t)
            w_o = p - float(w @ p) * w
            no = float(np.linalg.norm(w_o))
            if no < 1e-12:
                break
            w_o = w_o / no
            t_o = Z @ w_o
            nto = float(t_o @ t_o)
            if nto < 1e-14:
                break
            p_o = Z.T @ t_o / nto
            Z = Z - np.outer(t_o, p_o)
            W.append(w_o)
            P.append(p_o)
            T.append(t_o)
        p_dim, n = X.shape[1], X.shape[0]
        self.W_ort_ = np.column_stack(W) if W else np.zeros((p_dim, 0))
        self.P_ort_ = np.column_stack(P) if P else np.zeros((p_dim, 0))
        self.T_ort_ = np.column_stack(T) if T else np.zeros((n, 0))
        self.n_ortogonais_ajustados_ = len(W)
        # componente preditivo: PLS1 de 1 VL no X filtrado. X_f^T y = X^T y (t_o ortogonal a y), entao o peso
        # preditivo e' o mesmo `w` inicial; recalculado aqui por clareza.
        wp = Z.T @ yc
        wp = wp / float(np.linalg.norm(wp))
        tp = Z @ wp
        ntp = float(tp @ tp)
        self.w_pred_ = wp
        self.t_pred_ = tp
        self.p_pred_ = Z.T @ tp / ntp
        self.q_pred_ = float(yc @ tp) / ntp
        ss_ort = sum(float(np.sum(np.outer(t, p) ** 2)) for t, p in zip(T, P))
        self.r2x_ortogonal_ = ss_ort / ss_x if ss_x > 0 else float("nan")
        self.r2x_preditivo_ = float(np.sum(np.outer(tp, self.p_pred_) ** 2)) / ss_x if ss_x > 0 else float("nan")
        return self

    def filtrar(self, X: Any) -> np.ndarray:
        """X centrado (e escalado) sem os componentes ortogonais, como no treino."""
        Z = self._preparar_x(X)
        for i in range(self.n_ortogonais_ajustados_):
            t_o = Z @ self.W_ort_[:, i]
            Z = Z - np.outer(t_o, self.P_ort_[:, i])
        return Z

    def transform(self, X: Any) -> np.ndarray:
        """Escores (t_pred, t_ort_1, ..., t_ort_k) de amostras novas: coluna 0 preditiva, demais ortogonais."""
        Z = self._preparar_x(X)
        cols = []
        for i in range(self.n_ortogonais_ajustados_):
            t_o = Z @ self.W_ort_[:, i]
            cols.append(t_o)
            Z = Z - np.outer(t_o, self.P_ort_[:, i])
        return np.column_stack([Z @ self.w_pred_] + cols)

    def predict(self, X: Any) -> np.ndarray:
        """yhat (1-D). Igual ao PLS1 (mesma centragem/escala) com n_ortogonais_ajustados_ + 1 VLs."""
        return self.y_media_ + (self.filtrar(X) @ self.w_pred_) * self.q_pred_


def metricas_rpd_rpiq(y_ref: Any, y_prev: Any) -> Dict[str, float]:
    """RMSEP, vies, SEP, RPD e RPIQ de um conjunto de teste (ou de predicoes de CV).

    `y_ref` sao os valores de referencia DO MESMO conjunto em que o erro foi medido. Devolve tambem `q1`, `q3`
    e `dp_ref`. Quartis: regra linear (= R `quantile(type = 7)`)."""
    yr = np.asarray(y_ref, dtype=float).ravel()
    yp = np.asarray(y_prev, dtype=float).ravel()
    if yr.shape != yp.shape or yr.size < 3:
        raise ValueError("y_ref e y_prev devem ter o mesmo tamanho (>= 3).")
    res = yp - yr
    rmsep = float(np.sqrt(np.mean(res ** 2)))
    q1, q3 = (float(v) for v in np.quantile(yr, [0.25, 0.75]))
    dp = float(np.std(yr, ddof=1))
    nan = float("nan")
    return {"rmsep": rmsep, "vies": float(np.mean(res)), "sep": float(np.std(res, ddof=1)), "dp_ref": dp,
            "q1": q1, "q3": q3, "rpd": dp / rmsep if rmsep > 0 else nan,
            "rpiq": (q3 - q1) / rmsep if rmsep > 0 else nan}


def predicoes_cv_por_vl(X: Any, y: Any, max_vl: int, grupos: Optional[Any] = None, n_dobras: int = 5,
                        dobras: Optional[Sequence[np.ndarray]] = None, seed: int = 0) -> np.ndarray:
    """Predicoes de validacao cruzada de PLS (scale=False) para 0..max_vl VLs; matriz (n, max_vl + 1).

    Coluna 0 = media de y no treino da dobra. Dobras: `dobras` (lista de indices de TESTE) se dada; senao
    GroupKFold com `grupos`; sem grupos, KFold embaralhado com aviso (replicas cairiam em dobras diferentes)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n = X.shape[0]
    if dobras is None:
        if grupos is not None:
            splits = list(GroupKFold(n_splits=n_dobras).split(X, y, np.asarray(grupos)))
        else:
            warnings.warn("predicoes_cv_por_vl sem grupos: cada espectro e' tratado como amostra independente; "
                          "com replicas, o erro de CV fica otimista.", UserWarning, stacklevel=2)
            splits = list(KFold(n_splits=n_dobras, shuffle=True, random_state=seed).split(X))
    else:
        todos = np.arange(n)
        splits = [(np.setdiff1d(todos, np.asarray(te)), np.asarray(te)) for te in dobras]
    pred = np.full((n, int(max_vl) + 1), np.nan)
    for tr, te in splits:
        pred[te, 0] = y[tr].mean()
        lim = min(int(max_vl), len(tr) - 1, X.shape[1])
        if lim < 1:
            continue
        pls = PLSRegression(n_components=lim, scale=False).fit(X[tr], y[tr])
        xm = X[tr].mean(axis=0)
        ym = y[tr].mean()
        R = np.asarray(pls.x_rotations_)
        Q = np.asarray(pls.y_loadings_)[0]
        T = (X[te] - xm) @ R
        for a in range(1, lim + 1):
            pred[te, a] = ym + T[:, :a] @ Q[:a]
    return pred


@dataclass
class ResultadoParcimonia:
    """Escolha de VL. `n_vl` = escolha pela regra; `n_vl_minimo` = minimo global (o criterio de hoje)."""
    regra: str
    n_vl: int
    n_vl_minimo: int
    rmsecv: np.ndarray
    detalhe: Dict[str, Any] = field(default_factory=dict)


def _unidades(n: int, grupos: Optional[Any]) -> np.ndarray:
    if grupos is None:
        return np.arange(n)
    _, inv = np.unique(np.asarray(grupos), return_inverse=True)
    return inv


def _media_por_unidade(v: np.ndarray, inv: np.ndarray) -> np.ndarray:
    soma = np.bincount(inv, weights=v)
    return soma / np.bincount(inv)


def escolher_vl_parcimonia(y: Any, pred_cv: Any, regra: str = "um_sigma", grupos: Optional[Any] = None,
                           alpha: float = 0.01, n_perm: int = 999, limiar_wold: float = 0.95,
                           seed: int = 0) -> ResultadoParcimonia:
    """Escolhe o numero de VL por parcimonia a partir de `pred_cv` (n, max_vl + 1; coluna 0 = modelo so' com a
    media), como devolvido por `predicoes_cv_por_vl`. Ver a docstring do modulo para as regras.

    Sem `grupos` reproduz `pls::selectNcomp` ("um_sigma" e "aleatorizacao"; a aleatorizacao e' estocastica:
    o p-valor bate com o do R a menos do erro de Monte Carlo). Com `grupos`, a unidade e' o grupo."""
    y = np.asarray(y, dtype=float).ravel()
    P = np.asarray(pred_cv, dtype=float)
    if P.ndim != 2 or P.shape[0] != y.size or P.shape[1] < 2:
        raise ValueError("pred_cv deve ser (n, max_vl + 1) com a coluna 0 = modelo so' com a media.")
    R = P - y[:, None]
    rmsecv = np.sqrt(np.mean(R ** 2, axis=0))
    melhor = int(np.argmin(rmsecv))
    det: Dict[str, Any] = {}
    if regra == "wold":
        press = np.sum(R ** 2, axis=0)
        razao = press[1:] / press[:-1]
        det["razao_press"] = razao
        acima = np.where(razao >= limiar_wold)[0]
        escolha = int(acima[0]) if acima.size else P.shape[1] - 1
        return ResultadoParcimonia(regra, escolha, melhor, rmsecv, det)
    if melhor == 0:
        warnings.warn("O menor erro de CV e' o do modelo so' com a media (0 VL): nada a escolher.",
                      UserWarning, stacklevel=2)
        return ResultadoParcimonia(regra, 0, 0, rmsecv, det)
    inv = _unidades(y.size, grupos)
    if regra == "um_sigma":
        Ru = np.column_stack([_media_por_unidade(R[:, j], inv) for j in range(R.shape[1])])
        ep = Ru.std(axis=0, ddof=1) / np.sqrt(Ru.shape[0])
        det["ep"] = ep
        escolha = int(np.min(np.where(rmsecv - ep < rmsecv[melhor])[0]))
        return ResultadoParcimonia(regra, escolha, melhor, rmsecv, det)
    if regra == "aleatorizacao":
        rng = np.random.default_rng(seed)
        n_u = int(inv.max()) + 1
        pvals = []
        for a in range(melhor):
            d = _media_por_unidade(R[:, a] ** 2 - R[:, melhor] ** 2, inv)
            md = float(d.mean())
            sinais = rng.integers(0, 2, size=(n_u, int(n_perm))) * 2 - 1
            md_perm = (d[:, None] * sinais).mean(axis=0)
            pvals.append((float(np.sum(md_perm >= md)) + 0.5) / (n_perm + 1))
        det["p_valores"] = np.array(pvals)
        idx = [a for a, p in enumerate(pvals) if p > alpha]
        escolha = int(min(idx + [melhor]))
        return ResultadoParcimonia(regra, escolha, melhor, rmsecv, det)
    raise ValueError("regra deve ser 'um_sigma', 'aleatorizacao' ou 'wold'.")
