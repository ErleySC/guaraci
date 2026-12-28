"""pls_local.py -- PLS local kNN-LWPLSR (PLS ponderado pelos k vizinhos mais proximos), modulo isolado.

Referencias:
  * M. Lesnoff, M. Metz, J.-M. Roger, "Comparison of locally weighted PLS strategies for regression and
    discrimination on agronomic NIR data", J. Chemometrics 34 (2020) e3209
    (titulo e autores copiados de `man/lwplsr.Rd` do pacote R `rchemo`; o artigo nao foi lido aqui e o
    DOI fica fora do repositorio ate ser conferido no Crossref, que esta' bloqueado nesta rede).
  * Implementacao de referencia: funcao `lwplsr` do pacote R `rchemo` 0.1-4 (espelho github.com/cran/rchemo),
    dos mesmos autores; arquivos `R/lwplsr.R`, `getknn.R`, `wdist.R`, `locw.R`, `plskern.R`.

O que faz, para cada amostra nova x:
  1. distancia de x a todas as amostras de calibracao: euclidiana ou de Mahalanobis, nos dados X brutos
     (`n_vl_global=0`) ou nos scores de um PLS GLOBAL com `n_vl_global` variaveis latentes (como no rchemo:
     covariancia dos scores com divisor n; Mahalanobis = euclidiana apos multiplicar pela inversa do fator de
     Cholesky; se Cholesky falhar, soma 1e-5 na diagonal);
  2. os `n_vizinhos` (k) mais proximos;
  3. pesos `wdist` do rchemo sobre as k distancias d: w = exp(-d / (h * mad(d))) se d < mediana(d) + cri * mad(d),
     senao 0; depois w / max(w); NaN vira 1; por fim pesos < `peso_minimo` (1e-5) sobem para 1e-5 (como em
     `predict.Lwplsr`; logo os vizinhos cortados por `cri` ainda entram com peso 1e-5). `mad` e' o do R
     (1.4826 * mediana dos desvios absolutos). `h=inf` e `cri=inf` dao pesos uniformes;
  4. PLS ponderado (algoritmo kernel "improved #1" de Dayal & MacGregor, com pesos, = `plskern` do rchemo),
     centrado pelas medias ponderadas, com `n_vl` variaveis latentes, ajustado so' nos k vizinhos;
  5. predicao de x por esse modelo local. Se a resposta for unica e os k vizinhos tiverem todos o mesmo y, a
     predicao e' esse y (regra de `locwlv` do rchemo).

STATUS DE VALIDACAO:
  * Referencia independente: `rchemo::lwplsr` 0.1-4 (R; arquivos lidos com `source()`, sem instalar o pacote;
    `tests/oraculos_metodos/gen_oraculo_pls_local.R`). Nove conjuntos sinteticos (distancia euclidiana e de
    Mahalanobis, em X bruto e nos scores; h pequeno e grande; k = n; k = 1; PLS2; p > n; y discreto com
    vizinhancas de y constante). `tests/test_pls_local.py` exige vizinhos identicos e diferenca <= 1e-8 em
    distancias, pesos e predicoes para todos os numeros de variaveis latentes pedidos.
  * NAO conferido contra referencia: a escolha de (k, n_vl) por validacao cruzada AGRUPADA
    (`selecionar_pls_local`) -- o rchemo tem `gridcv`, mas sem grupos; aqui se confere so' que cada predicao
    de uma dobra e' a de um `PLSLocal` ajustado apenas no treino daquela dobra.
  * Diferenca deliberada em relacao ao rchemo: quando o PLS local degenera (componente com variancia
    ponderada nula, por exemplo n_vl >= numero efetivo de vizinhos), o rchemo devolve NaN; aqui os
    componentes degenerados sao ignorados (a predicao fica a do ultimo componente valido). Nos casos do
    fixture isso nao acontece.
  * Empates de distancia sao desfeitos pela ordem da amostra na calibracao (ordenacao estavel); o FNN do R
    pode desempatar de outro jeito. Com dados continuos nao ha' empates.
  * Nao implementado: discriminacao (`lwplsrda`, `lwplsprobda`), agregacao de modelos (`lwplsr_agg`),
    escalonamento de X/Y dentro do modelo local.

Nao ha' ligacao com o pipeline: nada em guaraci importa este modulo.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupKFold, KFold

__all__ = [
    "PLSLocal",
    "ResultadoSelecaoPLSLocal",
    "pesos_wdist",
    "pls_kernel_ponderado",
    "selecionar_pls_local",
]

_MAD_R = 1.4826  # constante de stats::mad do R


# ------------------------------------------------------------------------------------------- pecas basicas
def pesos_wdist(d: np.ndarray, h: float, cri: float = 4.0) -> np.ndarray:
    """Pesos `rchemo::wdist` (sem a elevacao ao quadrado): exp(-d/(h*mad)) dentro de mediana + cri*mad, senao 0.

    Normaliza pelo maximo; NaN (por exemplo mad = 0) vira 1. Com h = inf os pesos dentro do corte valem 1.
    """
    d = np.asarray(d, dtype=float).ravel()
    zmed = float(np.median(d))
    zmad = _MAD_R * float(np.median(np.abs(d - zmed)))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lim = zmed + cri * zmad if np.isfinite(cri) else np.inf
        dentro = d < lim
        w = np.where(dentro, np.exp(-d / (h * zmad)), 0.0)
        w = w / np.max(w)
    w[np.isnan(w)] = 1.0
    return w


def pls_kernel_ponderado(X: np.ndarray, Y: np.ndarray, pesos: Optional[np.ndarray], n_vl: int
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PLS kernel ponderado (= `rchemo::plskern` sem escalonamento). Devolve (media_x, media_y, R, C).

    Predicao com a variaveis latentes: media_y + (x - media_x) @ R[:, :a] @ C[:, :a].T. Componentes que
    degeneram (variancia ponderada do score ~ 0) e os seguintes ficam com colunas zero em R e C.
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]
    n, p = X.shape
    q = Y.shape[1]
    w = np.ones(n) if pesos is None else np.asarray(pesos, dtype=float).ravel()
    w = w / w.sum()
    mx = w @ X
    my = w @ Y
    Xc = X - mx
    Yc = Y - my
    Xd = w[:, None] * Xc
    tXY = Xd.T @ Yc
    R = np.zeros((p, n_vl))
    P = np.zeros((p, n_vl))
    C = np.zeros((q, n_vl))
    tt0 = None
    for a in range(n_vl):
        if q == 1:
            wa = tXY[:, 0].copy()
        else:
            u = np.linalg.svd(tXY.T, full_matrices=False)[0][:, 0]
            wa = tXY @ u
        nw = np.sqrt(wa @ wa)
        if not np.isfinite(nw) or nw <= 0:
            break
        wa = wa / nw
        r = wa.copy()
        for j in range(a):
            r = r - (P[:, j] @ wa) * R[:, j]
        t = Xc @ r
        tt = float(np.sum(w * t * t))
        if tt0 is None:
            tt0 = tt
        if not np.isfinite(tt) or tt <= 1e-12 * max(tt0, np.finfo(float).tiny):
            break
        c = (tXY.T @ r) / tt
        zp = (Xd.T @ t) / tt
        tXY = tXY - np.outer(zp, c) * tt
        R[:, a] = r
        P[:, a] = zp
        C[:, a] = c
    return mx, my, R, C


def _como_2d(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, dtype=float)
    return Y[:, None] if Y.ndim == 1 else Y


# ------------------------------------------------------------------------------------------------ estimador
class PLSLocal(BaseEstimator, RegressorMixin):
    """PLS local kNN-LWPLSR (Lesnoff, Metz & Roger 2020; = `rchemo::lwplsr`).

    Parametros
    ----------
    n_vizinhos : int
        k, numero de vizinhos usados em cada modelo local (limitado a n de calibracao).
    n_vl : int
        variaveis latentes de cada PLS local.
    n_vl_global : int
        variaveis latentes do PLS global (nao ponderado) em cujos scores se mede a distancia; 0 = X bruto.
    distancia : {"mahalanobis", "euclidiana"}
    h : float
        largura da funcao de pesos `wdist` (menor = pesos caem mais rapido; inf = uniforme).
    cri : float
        corte: vizinhos com d >= mediana + cri * mad recebem peso 0 (depois `peso_minimo`).
    peso_minimo : float
        piso dos pesos, 1e-5 como no rchemo.

    `fit(X, y)` guarda a calibracao e o PLS global da distancia; `predict(X)` faz um PLS por amostra nova.
    """

    def __init__(self, n_vizinhos: int = 50, n_vl: int = 5, n_vl_global: int = 5, distancia: str = "mahalanobis",
                 h: float = 2.0, cri: float = 4.0, peso_minimo: float = 1e-5):
        self.n_vizinhos = n_vizinhos
        self.n_vl = n_vl
        self.n_vl_global = n_vl_global
        self.distancia = distancia
        self.h = h
        self.cri = cri
        self.peso_minimo = peso_minimo

    # ---------------------------------------------------------------- ajuste
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X.ndim != 2:
            raise ValueError("X deve ser uma matriz (amostras x variaveis)")
        Y = _como_2d(y_arr)
        if Y.shape[0] != X.shape[0]:
            raise ValueError("X e y com numero de amostras diferente")
        if self.distancia not in ("mahalanobis", "euclidiana"):
            raise ValueError("distancia deve ser 'mahalanobis' ou 'euclidiana'")
        if int(self.n_vizinhos) < 1 or int(self.n_vl) < 1 or int(self.n_vl_global) < 0:
            raise ValueError("n_vizinhos e n_vl devem ser >= 1 e n_vl_global >= 0")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
            raise ValueError("X e y nao podem ter valores ausentes ou infinitos")
        self.X_ = X
        self.Y_ = Y
        self.y_1d_ = y_arr.ndim == 1
        self.n_features_in_ = X.shape[1]
        if int(self.n_vl_global) > 0:
            self.global_ = pls_kernel_ponderado(X, Y, None, int(self.n_vl_global))
            Z = self._para_espaco(X)
        else:
            self.global_ = None
            Z = X
        self.U_inv_ = None
        if self.distancia == "mahalanobis":
            n, pz = Z.shape
            sigma = np.cov(Z, rowvar=False, ddof=0).reshape(pz, pz)
            try:
                L = np.linalg.cholesky(sigma)
            except np.linalg.LinAlgError:
                L = np.asarray(np.linalg.cholesky(sigma + 1e-5 * np.eye(pz)), dtype=float)
            # R: U = chol(sigma) (triangular superior, sigma = U'U) e Z %*% solve(U); aqui U = L'
            self.U_inv_ = solve_triangular(L.T, np.eye(pz), lower=False)
            Z = Z @ self.U_inv_
        self.Z_ = Z
        return self

    def _para_espaco(self, X: np.ndarray) -> np.ndarray:
        if self.global_ is None:
            return X
        mx, _, R, _ = self.global_
        return (X - mx) @ R

    # ---------------------------------------------------------------- vizinhos e pesos
    def vizinhos(self, X) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(indices base 0, distancias, pesos) dos k vizinhos de cada linha de X, em ordem de distancia."""
        if not hasattr(self, "Z_"):
            raise RuntimeError("chame fit antes")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        Z = self._para_espaco(X)
        if self.U_inv_ is not None:
            Z = Z @ self.U_inv_
        k = min(int(self.n_vizinhos), self.Z_.shape[0])
        m = Z.shape[0]
        idx = np.empty((m, k), dtype=int)
        dist = np.empty((m, k))
        pes = np.empty((m, k))
        for i in range(m):
            d = np.sqrt(np.sum((self.Z_ - Z[i]) ** 2, axis=1))
            o = np.argsort(d, kind="stable")[:k]
            idx[i] = o
            dist[i] = d[o]
            w = pesos_wdist(d[o], float(self.h), float(self.cri))
            pes[i] = np.maximum(w, float(self.peso_minimo))
        return idx, dist, pes

    # ---------------------------------------------------------------- predicao
    def predizer_por_vl(self, X, n_vl: Optional[Sequence[int]] = None) -> np.ndarray:
        """Predicoes para varios numeros de variaveis latentes: array (len(n_vl), m, q).

        Um unico PLS local por amostra (com max(n_vl) variaveis latentes) serve todos os valores pedidos;
        um valor acima do que o modelo local suporta repete a predicao do ultimo componente valido.
        """
        lista = [int(self.n_vl)] if n_vl is None else [int(a) for a in n_vl]
        if min(lista) < 1:
            raise ValueError("n_vl deve ser >= 1")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X tem {X.shape[1]} variaveis; o modelo foi ajustado com {self.n_features_in_}")
        idx, _, pes = self.vizinhos(X)
        amax = max(lista)
        q = self.Y_.shape[1]
        saida = np.empty((len(lista), X.shape[0], q))
        for i in range(X.shape[0]):
            s = idx[i]
            Ys = self.Y_[s]
            if q == 1 and np.all(Ys == Ys[0]):
                saida[:, i, :] = Ys[0]
                continue
            mx, my, R, C = pls_kernel_ponderado(self.X_[s], Ys, pes[i], amax)
            t = (X[i] - mx) @ R                      # scores da amostra nova, um por componente
            contrib = t[:, None] * C.T               # amax x q
            acum = my + np.cumsum(contrib, axis=0)
            for j, a in enumerate(lista):
                saida[j, i, :] = acum[a - 1]
        return saida

    def predict(self, X):
        pred = self.predizer_por_vl(X)[0]
        return pred[:, 0] if self.y_1d_ else pred


# ------------------------------------------------------------------------------------- selecao por CV agrupada
@dataclass
class ResultadoSelecaoPLSLocal:
    n_vizinhos: int                      # k escolhido (menor RMSECV)
    n_vl: int                            # n_vl escolhido
    rmsecv: np.ndarray                   # len(grade_k) x len(grade_vl), RMSECV do PLS local
    grade_k: np.ndarray
    grade_vl: np.ndarray
    rmsecv_global: np.ndarray            # len(grade_vl), PLS global (nao ponderado) com as MESMAS dobras
    dobras: np.ndarray                   # n, indice da dobra de teste de cada amostra
    agrupada: bool                       # True se usou grupos (GroupKFold)
    predicoes: Dict[Tuple[int, int], np.ndarray] = field(repr=False, default_factory=dict)  # (k, n_vl) -> n x q


def selecionar_pls_local(X, y, grupos: Optional[Union[Sequence, np.ndarray]] = None,
                         grade_k: Sequence[int] = (20, 40, 80), grade_vl: Sequence[int] = (1, 2, 3, 4, 5, 6),
                         n_dobras: int = 5, n_vl_global: int = 5, distancia: str = "mahalanobis",
                         h: float = 2.0, cri: float = 4.0, semente: int = 0) -> ResultadoSelecaoPLSLocal:
    """Escolhe (k, n_vl) do `PLSLocal` pelo menor RMSECV numa validacao cruzada AGRUPADA.

    Com `grupos` (ex.: identificador da amostra fisica de cada replica) usa GroupKFold: todas as replicas de
    um grupo caem na mesma dobra, e a amostra de teste nunca encontra replica sua entre os vizinhos. Sem
    grupos, usa KFold embaralhado e AVISA: se houver replicas, o RMSECV sai otimista (o vizinho mais proximo
    tende a ser a propria replica).

    Em cada dobra, o PLS global da distancia, os vizinhos e os modelos locais vem SO' do treino daquela dobra.
    Para comparacao, `rmsecv_global` traz o PLS global com as mesmas dobras e a mesma grade de n_vl.
    RMSECV = raiz da media, sobre amostras e respostas, do erro quadratico.
    """
    X = np.asarray(X, dtype=float)
    Y = _como_2d(np.asarray(y, dtype=float))
    n = X.shape[0]
    gk = np.array(sorted({int(k) for k in grade_k}))
    gv = np.array(sorted({int(a) for a in grade_vl}))
    if gk.size == 0 or gv.size == 0 or gk.min() < 1 or gv.min() < 1:
        raise ValueError("grades de k e n_vl devem ter valores >= 1")
    if grupos is None:
        warnings.warn("selecionar_pls_local sem grupos: validacao cruzada NAO agrupada (KFold). Se houver "
                      "replicas da mesma amostra, o RMSECV fica otimista; passe `grupos`.", UserWarning, stacklevel=2)
        divisor = KFold(n_splits=n_dobras, shuffle=True, random_state=semente)
        dobras_iter = list(divisor.split(X))
    else:
        g = np.asarray(grupos)
        if g.shape[0] != n:
            raise ValueError("grupos deve ter um valor por amostra")
        if np.unique(g).size < n_dobras:
            raise ValueError(f"ha' menos grupos ({np.unique(g).size}) que dobras ({n_dobras})")
        dobras_iter = list(GroupKFold(n_splits=n_dobras).split(X, groups=g))
    dobras = np.empty(n, dtype=int)
    pred = {(int(k), int(a)): np.full(Y.shape, np.nan) for k in gk for a in gv}
    pred_glob = np.full((gv.size,) + Y.shape, np.nan)
    for f, (itr, ite) in enumerate(dobras_iter):
        dobras[ite] = f
        for k in gk:
            mod = PLSLocal(n_vizinhos=int(k), n_vl=int(gv.max()), n_vl_global=n_vl_global, distancia=distancia,
                           h=h, cri=cri).fit(X[itr], Y[itr])
            pk = mod.predizer_por_vl(X[ite], gv)
            for j, a in enumerate(gv):
                pred[(int(k), int(a))][ite] = pk[j]
        mx, my, R, C = pls_kernel_ponderado(X[itr], Y[itr], None, int(gv.max()))
        t = (X[ite] - mx) @ R
        for j, a in enumerate(gv):
            pred_glob[j, ite] = my + t[:, :a] @ C[:, :a].T
    rmse = np.array([[float(np.sqrt(np.mean((pred[(int(k), int(a))] - Y) ** 2))) for a in gv] for k in gk])
    rmse_g = np.array([float(np.sqrt(np.mean((pred_glob[j] - Y) ** 2))) for j in range(gv.size)])
    ik, ia = np.unravel_index(int(np.nanargmin(rmse)), rmse.shape)
    return ResultadoSelecaoPLSLocal(n_vizinhos=int(gk[ik]), n_vl=int(gv[ia]), rmsecv=rmse, grade_k=gk, grade_vl=gv,
                                    rmsecv_global=rmse_g, dobras=dobras, agrupada=grupos is not None,
                                    predicoes=pred)
