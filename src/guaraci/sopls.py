# -*- coding: utf-8 -*-
"""sopls.py -- SO-PLS (Sequential and Orthogonalized PLS) para regressao com 2 ou mais blocos, modulo isolado.

Referencias:
  * K. Jorgensen, B.-H. Mevik, T. Naes, "Combining designed experiments with several blocks of spectroscopic
    data", Chemometr. Intell. Lab. Syst. 88(2) (2007) 154-166 (metodo original; referencia citada no pacote
    R `multiblock`).
  * T. Naes, O. Tomic, B.-H. Mevik, H. Martens, "Path modelling by sequential PLS regression",
    J. Chemometrics 25 (2011) 28-40.
  * A. K. Smilde, T. Naes, K. H. Liland, "Multiblock Data Fusion in Statistics and Machine Learning",
    Wiley (2022), capitulo de metodos supervisionados sequenciais (SO-PLS e o grafico de Mage).
  (Titulos/paginas transcritos da tarefa e da documentacao do pacote; os artigos nao foram lidos aqui.)

O que faz, com os blocos X1, X2, ... na ORDEM dada:
  1. PLS de y em X1 com a1 variaveis latentes (VLs) -> escores T1;
  2. X2 e' ortogonalizado em relacao a T1 (X2_ort = X2 - T1 (T1'T1)^-1 T1' X2) e um PLS de X2_ort sobre o
     residuo de y (y - previsao do passo 1) da' a2 VLs -> T2;
  3. o bloco 3 e' ortogonalizado em relacao a [T1 T2], e assim por diante.
  A predicao e' a soma das contribuicoes; o modelo final e' linear, `y = media(y) + sum_b Xb_proc Bb`.
  Cada bloco e' centrado com a media do TREINO (aprendida no `fit`). Escala opcional por bloco:
  `escala=None` (so' centrar), `"variavel"` (autoescala, desvio-padrao com n-1, como `scale=TRUE` do
  `multiblock`) ou `"bloco"` (cada bloco centrado e dividido por sqrt(soma das variancias das colunas)).
  Propriedade conhecida: no SO-PLS a escala POR BLOCO (um escalar por bloco) NAO muda as predicoes -- cada
  PLS e cada ortogonalizacao sao invariantes a multiplicar o bloco por uma constante. Ela existe para que os
  pesos/escores fiquem comparaveis entre blocos; o teste confere a invariancia.

Implementacao: forma "primal" equivalente ao algoritmo kernel (PKPLS) do pacote `multiblock`: so' y e'
deflacionado; o escore de cada novo componente do bloco b e' t = Xb w (w = Xb' y_atual, ou Xb' Y_atual c
com c o autovetor dominante de Y_atual' Xb Xb' Y_atual quando y e' multivariado), ortogonalizado em relacao a
TODOS os escores anteriores (de todos os blocos) e normalizado. Coeficientes: B = W (T' X W)^-1 Q', com W
nulo fora do bloco de cada componente.

Escolha das VLs: `sopls_cv_agrupada` faz validacao cruzada AGRUPADA (GroupKFold; replicas da mesma amostra
fisica ficam sempre no mesmo segmento; sem `grupos` emite aviso) sobre TODA a grade de combinacoes
(a1, a2, ...) com 0 <= ab <= max_b e soma <= `max_total`, e `tabela_mage` devolve a tabela do grafico de
Mage (RMSECV de cada combinacao contra o total de VLs, com a envoltoria inferior marcada). A centragem/escala
e' reaprendida no treino de cada segmento.

STATUS DE VALIDACAO:
  * Referencia independente: pacote R `multiblock` 0.8.11 (K. H. Liland, um dos autores do livro), funcao
    `sopls` e seu motor interno `sopls_worker`, instalado do espelho github.com/cran/multiblock.
    `tests/oraculos_metodos/gen_oraculo_sopls.R` gera 6 casos (2 e 3 blocos, y uni e bivariado, p > n,
    com e sem autoescala, limite de VLs totais); `tests/test_sopls.py` confere, para TODAS as combinacoes de
    VLs da grade, predicoes de teste e coeficientes (1e-8) e o RMSECV com segmentos = grupos (1e-8).
  * Achado na referencia: `predict.sopls(..., ncomp=c(a1, a2))` e `coef.sopls` do multiblock 0.8.11 nao
    reproduzem os valores ajustados do proprio pacote quando mais de um bloco tem componentes; a comparacao
    usa por isso o caminho de `sopls_worker` (o mesmo de `$fitted` e da CV do pacote). Ver o gerador.
  * Com `escala="variavel"` a CV do `multiblock` padroniza com o desvio-padrao de todas as amostras; aqui a
    escala e' aprendida so' no treino de cada segmento. A CV so' foi conferida sem escala.
  * Nao implementado: SO-PLS para classificacao, escolha sequencial de VLs ("sequential=TRUE" do pacote),
    teste chi-quadrado de VLs, PO-PLS/ROSA, interpretacao por blocos (graficos de escores/cargas).

Nao ha' ligacao com o pipeline nem com o CLI: nada em guaraci importa este modulo.
"""
from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import GroupKFold, KFold

from guaraci.fusao_multibloco import BlockMismatchError

__all__ = ["SOPLS", "ResultadoCVSOPLS", "sopls_cv_agrupada", "tabela_mage", "combinacoes_vl"]

_ESCALAS = (None, "variavel", "bloco")
_TOL_REL = 1e-12


def _validar_blocos(blocos: Sequence[Any]) -> List[np.ndarray]:
    if isinstance(blocos, np.ndarray) or len(blocos) < 1:
        raise ValueError("blocos deve ser uma LISTA de matrizes (n_amostras x p_bloco), uma por bloco, na ordem do SO-PLS")
    Xs = []
    for i, X in enumerate(blocos):
        A = np.asarray(X, dtype=float)
        if A.ndim != 2:
            raise ValueError(f"bloco {i + 1} deve ser 2-D (n_amostras x p_bloco)")
        if not np.all(np.isfinite(A)):
            raise ValueError(f"bloco {i + 1} tem valores ausentes ou infinitos")
        Xs.append(A)
    ns = {X.shape[0] for X in Xs}
    if len(ns) > 1:
        raise BlockMismatchError(f"blocos com numero de amostras diferente: {[X.shape[0] for X in Xs]}")
    return Xs


def _centro_escala(X: np.ndarray, escala: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    m = X.mean(axis=0)
    if escala is None:
        s = np.ones(X.shape[1])
    elif escala == "variavel":
        s = X.std(axis=0, ddof=1) if X.shape[0] > 1 else np.ones(X.shape[1])
        s = np.where(s > 0, s, 1.0)
    else:  # "bloco"
        tot = float(np.sqrt(np.sum(X.var(axis=0, ddof=1)))) if X.shape[0] > 1 else 0.0
        s = np.full(X.shape[1], tot if tot > 0 else 1.0)
    return m, s


def _componentes(Xs: List[np.ndarray], Yc: np.ndarray, n_vl: Sequence[int]
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Extrai os componentes SO-PLS em ordem (bloco 1 primeiro). Xs ja' centrados/escalados, Yc centrado.

    Devolve (W, T, U, Q, bloco, n_ok): W (p_tot x A) pesos nulos fora do bloco, T (n x A) escores ortonormais,
    U = X W (n x A) escores antes da ortogonalizacao, Q (m x A), bloco (A,) indice do bloco de cada componente
    e n_ok, o numero de componentes validos (menor que A se um componente degenerar).
    """
    n = Yc.shape[0]
    ps = [X.shape[1] for X in Xs]
    inicio = np.concatenate([[0], np.cumsum(ps)])
    A = int(sum(n_vl))
    W = np.zeros((int(inicio[-1]), A))
    T = np.zeros((n, A))
    U = np.zeros((n, A))
    Q = np.zeros((Yc.shape[1], A))
    bloco = np.zeros(A, dtype=int)
    Y = Yc.copy()
    a = 0
    for b, (X, nb) in enumerate(zip(Xs, n_vl)):
        escala_b = float(np.linalg.norm(X)) or 1.0
        for _ in range(int(nb)):
            XtY = X.T @ Y
            if Y.shape[1] == 1:
                w = XtY[:, 0]
            else:
                M = XtY.T @ XtY
                _, vecs = np.linalg.eigh((M + M.T) / 2)
                w = XtY @ vecs[:, -1]
            u = X @ w
            t = u - T[:, :a] @ (T[:, :a].T @ u)
            nt = float(np.linalg.norm(t))
            nw = float(np.linalg.norm(w))
            if nw == 0.0 or nt <= _TOL_REL * escala_b * nw:
                return W, T, U, Q, bloco, a
            t = t / nt
            q = Y.T @ t
            Y = Y - np.outer(t, q)
            W[inicio[b]:inicio[b + 1], a] = w
            T[:, a], U[:, a], Q[:, a], bloco[a] = t, u, q, b
            a += 1
    return W, T, U, Q, bloco, a


def _coef_prefixo(W: np.ndarray, T: np.ndarray, U: np.ndarray, Q: np.ndarray, k: int) -> np.ndarray:
    """B (p_tot x m) do modelo com os k primeiros componentes. T' U e' triangular superior, entao o modelo com
    menos componentes do ULTIMO bloco e' exatamente um prefixo."""
    if k == 0:
        return np.zeros((W.shape[0], Q.shape[0]))
    R = W[:, :k] @ np.linalg.solve(T[:, :k].T @ U[:, :k], np.eye(k))
    return R @ Q[:, :k].T


class SOPLS(BaseEstimator, RegressorMixin):
    """SO-PLS de regressao (ver docstring do modulo).

    Parametros
    ----------
    n_vl_por_bloco: VLs de cada bloco, na ordem dos blocos (ex.: (3, 2)); 0 e' permitido.
    escala: None (so' centrar), "variavel" (autoescala) ou "bloco" (escala de bloco; nao muda predicoes).

    Atributos apos `fit`: `coef_` (p_tot x m, sobre os blocos JA centrados/escalados), `coef_original_`
    (p_tot x m, sobre os blocos brutos concatenados), `intercept_` (m, escala original), `medias_`, `escalas_`
    (listas por bloco), `fatias_` (colunas de cada bloco em `coef_`), `escores_` (n x A, ortonormais),
    `pesos_` (p_tot x A), `cargas_y_` (m x A), `bloco_do_componente_` (A,).
    """

    def __init__(self, n_vl_por_bloco: Sequence[int] = (2, 2), escala: Optional[str] = None) -> None:
        self.n_vl_por_bloco = n_vl_por_bloco
        self.escala = escala

    def fit(self, blocos: Sequence[Any], y: Any) -> "SOPLS":
        Xs = _validar_blocos(blocos)
        n_vl = [int(a) for a in self.n_vl_por_bloco]
        if len(n_vl) != len(Xs):
            raise ValueError(f"n_vl_por_bloco tem {len(n_vl)} entradas para {len(Xs)} blocos")
        if any(a < 0 for a in n_vl):
            raise ValueError("n_vl_por_bloco nao pode ter valores negativos")
        if self.escala not in _ESCALAS:
            raise ValueError(f"escala deve ser uma de {_ESCALAS}")
        Y = np.asarray(y, dtype=float)
        self._y_1d = Y.ndim == 1
        Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
        if Y.shape[0] != Xs[0].shape[0]:
            raise ValueError("y e os blocos tem numero de amostras diferente")
        if not np.all(np.isfinite(Y)):
            raise ValueError("y tem valores ausentes ou infinitos")
        if sum(n_vl) >= Xs[0].shape[0]:
            raise ValueError("total de VLs deve ser menor que o numero de amostras")
        self.medias_, self.escalas_, Xp = [], [], []
        for X in Xs:
            m, s = _centro_escala(X, self.escala)
            self.medias_.append(m)
            self.escalas_.append(s)
            Xp.append((X - m) / s)
        self.media_y_ = Y.mean(axis=0)
        W, T, U, Q, bloco, n_ok = _componentes(Xp, Y - self.media_y_, n_vl)
        if n_ok < sum(n_vl):
            raise ValueError(f"componente {n_ok + 1} degenerou (bloco {int(np.searchsorted(np.cumsum(n_vl), n_ok, 'right')) + 1} "
                             "sem variacao nova depois da ortogonalizacao); use menos VLs")
        self.pesos_, self.escores_, self.cargas_y_, self.bloco_do_componente_ = W, T, Q, bloco
        self._U = U
        self.coef_ = _coef_prefixo(W, T, U, Q, sum(n_vl))
        ps = np.cumsum([0] + [X.shape[1] for X in Xs])
        self.fatias_ = [(int(ps[i]), int(ps[i + 1])) for i in range(len(Xs))]
        s_tot = np.concatenate(self.escalas_)
        m_tot = np.concatenate(self.medias_)
        self.coef_original_ = self.coef_ / s_tot[:, None]
        self.intercept_ = self.media_y_ - m_tot @ self.coef_original_
        self.n_features_in_ = int(ps[-1])
        return self

    def _transformar(self, blocos: Sequence[Any]) -> np.ndarray:
        Xs = _validar_blocos(blocos)
        if len(Xs) != len(self.medias_) or any(X.shape[1] != m.size for X, m in zip(Xs, self.medias_)):
            raise ValueError("blocos novos devem ter o mesmo numero de blocos e de colunas do treino")
        return np.hstack([(X - m) / s for X, m, s in zip(Xs, self.medias_, self.escalas_)])

    def predict(self, blocos: Sequence[Any]) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("SOPLS nao ajustado: chame fit antes de predict")
        Yh = self._transformar(blocos) @ self.coef_ + self.media_y_
        return Yh[:, 0] if self._y_1d else Yh


def combinacoes_vl(max_vl_por_bloco: Sequence[int], max_total: Optional[int] = None) -> np.ndarray:
    """Grade de combinacoes (a1, ..., aB), 0 <= ab <= max_b, soma <= max_total, na ordem lexicografica do
    `multiblock` (ultimo bloco varia mais rapido). A primeira linha e' (0, ..., 0) (so' a media)."""
    mx = [int(a) for a in max_vl_por_bloco]
    lim = sum(mx) if max_total is None else int(max_total)
    combs = [c for c in itertools.product(*[range(a + 1) for a in mx]) if sum(c) <= lim]
    return np.array(combs, dtype=int).reshape(-1, len(mx))


@dataclass
class ResultadoCVSOPLS:
    combinacoes: np.ndarray          # ncomb x nblocos
    rmsecv: np.ndarray               # ncomb, sqrt(media das MSE das respostas)
    rmsecv_por_resposta: np.ndarray  # ncomb x m
    predicoes_cv: np.ndarray         # ncomb x n x m
    segmento: np.ndarray             # n, segmento de validacao de cada amostra (0..k-1)
    agrupada: bool
    melhor: Tuple[int, ...]          # combinacao de menor RMSECV (empate: menos VLs no total)


def _predicoes_grade(Xtr: List[np.ndarray], Ytr: np.ndarray, Xte: List[np.ndarray], combs: np.ndarray,
                     escala: Optional[str]) -> np.ndarray:
    """Predicoes (ncomb x n_teste x m) de todas as combinacoes, ajustando uma vez por prefixo (blocos 1..B-1)
    e cortando os componentes do ultimo bloco."""
    Xp, Xq = [], []
    for X, Z in zip(Xtr, Xte):
        m, s = _centro_escala(X, escala)
        Xp.append((X - m) / s)
        Xq.append((Z - m) / s)
    my = Ytr.mean(axis=0)
    Xq_cat = np.hstack(Xq)
    out = np.full((combs.shape[0], Xq_cat.shape[0], Ytr.shape[1]), np.nan)
    prefixos: dict = {}
    for i, c in enumerate(combs):
        prefixos.setdefault(tuple(c[:-1]), []).append(i)
    for pref, idx in prefixos.items():
        a_ult = int(max(combs[i, -1] for i in idx))
        n_vl = list(pref) + [a_ult]
        if sum(n_vl) >= Ytr.shape[0]:
            n_vl[-1] = max(0, Ytr.shape[0] - 1 - sum(pref))
        W, T, U, Q, _, n_ok = _componentes(Xp, Ytr - my, n_vl)
        for i in idx:
            k = int(sum(pref)) + int(combs[i, -1])
            if k <= n_ok:
                out[i] = Xq_cat @ _coef_prefixo(W, T, U, Q, k) + my
    return out


def sopls_cv_agrupada(blocos: Sequence[Any], y: Any, max_vl_por_bloco: Sequence[int],
                      grupos: Optional[Any] = None, n_segmentos: int = 5, max_total: Optional[int] = None,
                      escala: Optional[str] = None, random_state: Optional[int] = 0) -> ResultadoCVSOPLS:
    """RMSECV de SO-PLS em toda a grade de combinacoes de VLs.

    Com `grupos` (ex.: `mae_id`, uma etiqueta por linha; replicas da mesma amostra fisica tem o mesmo grupo)
    usa GroupKFold com min(n_segmentos, n_grupos) segmentos -- `n_segmentos >= n_grupos` da' deixa-um-grupo-fora.
    Sem `grupos` emite aviso e usa KFold embaralhado (cada linha tratada como amostra independente).
    A centragem/escala de cada bloco e de y e' aprendida so' no treino de cada segmento.
    """
    Xs = _validar_blocos(blocos)
    if escala not in _ESCALAS:
        raise ValueError(f"escala deve ser uma de {_ESCALAS}")
    Y = np.asarray(y, dtype=float)
    Y = Y.reshape(-1, 1) if Y.ndim == 1 else Y
    n = Xs[0].shape[0]
    if Y.shape[0] != n:
        raise ValueError("y e os blocos tem numero de amostras diferente")
    if len(max_vl_por_bloco) != len(Xs):
        raise ValueError(f"max_vl_por_bloco tem {len(max_vl_por_bloco)} entradas para {len(Xs)} blocos")
    combs = combinacoes_vl(max_vl_por_bloco, max_total)
    if grupos is None:
        warnings.warn("sopls_cv_agrupada sem `grupos`: cada linha e' tratada como amostra independente; se houver "
                      "replicas da mesma amostra fisica, o RMSECV sai otimista (passe grupos/mae_id).",
                      UserWarning, stacklevel=2)
        k = min(int(n_segmentos), n)
        div = KFold(n_splits=k, shuffle=True, random_state=random_state).split(np.zeros(n))
        agrupada = False
    else:
        g = np.asarray(grupos)
        if g.shape != (n,):
            raise ValueError("grupos deve ter uma etiqueta por amostra")
        k = min(int(n_segmentos), len(np.unique(g)))
        if k < 2:
            raise ValueError("sao necessarios pelo menos 2 grupos distintos")
        div = GroupKFold(n_splits=k).split(np.zeros(n), groups=g)
        agrupada = True
    pred = np.full((combs.shape[0], n, Y.shape[1]), np.nan)
    seg = np.full(n, -1, dtype=int)
    for s, (tr, te) in enumerate(div):
        seg[te] = s
        pred[:, te, :] = _predicoes_grade([X[tr] for X in Xs], Y[tr], [X[te] for X in Xs], combs, escala)
    mse = np.mean((pred - Y[None]) ** 2, axis=1)
    rm_resp = np.sqrt(mse)
    rm = np.sqrt(np.mean(mse, axis=1))
    if np.any(~np.isfinite(rm)):
        warnings.warn("algumas combinacoes nao puderam ser ajustadas em todos os segmentos (componente degenerado "
                      "ou VLs demais para o treino); RMSECV = nan nelas.", UserWarning, stacklevel=2)
    ordem = np.lexsort((combs.sum(axis=1), np.where(np.isfinite(rm), rm, np.inf)))
    melhor = tuple(int(a) for a in combs[ordem[0]])
    return ResultadoCVSOPLS(combinacoes=combs, rmsecv=rm, rmsecv_por_resposta=rm_resp, predicoes_cv=pred,
                            segmento=seg, agrupada=agrupada, melhor=melhor)


def tabela_mage(resultado: ResultadoCVSOPLS) -> Any:
    """Tabela do grafico de Mage (pandas.DataFrame): uma linha por combinacao, com `combinacao` ("a1,a2,..."),
    `vl_total`, `rmsecv` e `envoltoria` (True na combinacao de menor RMSECV para cada total de VLs -- a
    "linha de baixo" do grafico). Ordenada por total de VLs e RMSECV."""
    import pandas as pd

    combs = resultado.combinacoes
    df = pd.DataFrame({
        "combinacao": [",".join(str(int(a)) for a in c) for c in combs],
        "vl_total": combs.sum(axis=1).astype(int),
        "rmsecv": resultado.rmsecv,
    })
    for b in range(combs.shape[1]):
        df[f"vl_bloco{b + 1}"] = combs[:, b]
    df = df.sort_values(["vl_total", "rmsecv"], kind="mergesort").reset_index(drop=True)
    df["envoltoria"] = ~df.duplicated("vl_total", keep="first") & np.isfinite(df["rmsecv"].to_numpy())
    return df
