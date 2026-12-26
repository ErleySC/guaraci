# -*- coding: utf-8 -*-
"""metodos_opcionais.py -- envoltorios finos para tres pacotes opcionais de metodos.

Cada envoltorio so' importa o pacote quando e' USADO (importar este modulo nao exige nenhum deles) e, se o
pacote falta, levanta ImportError dizendo qual pacote, para que serve e como instalar.

  * `LinhaDeBasePybaselines` -- correcao de linha de base pelo pybaselines (D. Erb; licenca BSD-3), como
    transformador sklearn aplicado espectro a espectro. Sem estado: `fit` nao aprende nada.
  * `cv_pls_rapida` -- validacao cruzada exata e rapida de PLS por numero de VLs com dobras AGRUPADAS, pelo
    ikpls (O.-C. G. Engstrom et al., J. Open Source Softw., doi 10.21105/joss.06533 -- referencia copiada dos
    metadados do pacote, nao conferida no Crossref; licenca Apache-2.0).
  * `transferir_sem_padroes` -- transferencia de calibracao SEM amostras-padrao (di-PLS) pelo diPLSlib
    (R. Nikzad-Langerodi et al., "Domain-Invariant Partial Least Squares Regression", Anal. Chem. 90(11),
    6693-6701 (2018), doi 10.1021/acs.analchem.8b00498, dos metadados do pacote; licenca GPLv3, compativel com a GPLv3 do Guaraci).

STATUS DE VALIDACAO (detalhes e numeros em docs/cientifico/metodos_opcionais.md):
  * pybaselines: o envoltorio reproduz a chamada direta ao pybaselines (igualdade exata, teste). Comparado ao
    `guaraci.preprocessamento.AirPLS` proprio, o airpls do pybaselines difere por PADROES (lam 1e6 x 100,
    ordem da diferenca 2 x 1, iteracoes 50 x 15) e, com os mesmos parametros, SO' pelo peso das duas pontas
    do espectro (o proprio fixa w[0] = w[-1] = exp(i*max(d_neg)/|soma d_neg|), como o codigo original do
    airPLS; o pybaselines nao). O teste mostra que, sem esse peso de ponta, o laco do proprio bate com o
    pybaselines a ~1e-13. O AirPLS proprio NAO foi alterado.
  * ikpls: referencia INDEPENDENTE = sklearn `PLSRegression(scale=False)` ajustado nas mesmas dobras
    (GroupKFold), um ajuste por numero de VLs. As predicoes de validacao batem a < 1e-8 (teste).
  * diPLSlib: NAO HA' REFERENCIA INDEPENDENTE (so' existe a implementacao dos autores). O que se confere: o
    envoltorio reproduz a classe `diPLSlib.models.DIPLS` dos autores e a funcao `diPLSlib.functions.dipals`
    (teste), e um caso sintetico com deslocamento de dominio conhecido em que o erro no alvo cai em relacao
    ao PLS comum. Isso NAO e' validacao do metodo; e' conferencia de que o envoltorio chama o pacote certo.

Nada no pipeline nem no CLI importa este modulo; nenhum resultado padrao muda. ASCII por convencao.
"""
from __future__ import annotations

import importlib
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = ["LinhaDeBasePybaselines", "cv_pls_rapida", "ResultadoCVPLS", "transferir_sem_padroes",
           "ResultadoDiPLS", "PACOTES_METODOS"]

#: modulo -> (nome no pip, requisito minimo, licenca, para que serve). Fonte das mensagens de "pacote faltando".
PACOTES_METODOS: Dict[str, Tuple[str, str, str, str]] = {
    "pybaselines": ("pybaselines", "pybaselines>=1.0", "BSD-3-Clause",
                    "correcao de linha de base (LinhaDeBasePybaselines)"),
    "ikpls": ("ikpls", "ikpls>=6.0", "Apache-2.0",
              "validacao cruzada rapida de PLS (cv_pls_rapida)"),
    "diPLSlib": ("diPLSlib", "diPLSlib>=2.5", "GPL-3.0",
                 "transferencia de calibracao sem padroes, di-PLS (transferir_sem_padroes)"),
}


def _importar(modulo: str) -> Any:
    """Importa `modulo` (ou submodulo) na hora do uso; ImportError com instrucao clara se faltar."""
    raiz = modulo.split(".")[0]
    try:
        return importlib.import_module(modulo)
    except ImportError as erro:
        pacote, req, licenca, uso = PACOTES_METODOS[raiz]
        raise ImportError(
            f"Pacote opcional '{pacote}' ({licenca}) nao instalado; ele e' necessario para {uso}. "
            f"Instale com: pip install \"{req}\"") from erro


# --------------------------------------------------------------------------------------------------------------------
# 1. pybaselines
# --------------------------------------------------------------------------------------------------------------------

class LinhaDeBasePybaselines(BaseEstimator, TransformerMixin):
    """Correcao de linha de base pelo pybaselines, espectro a espectro: devolve `X - linha_de_base`.

    `metodo` e' o nome de um metodo da classe `pybaselines.Baseline` ("asls", "airpls", "arpls", "modpoly",
    "imodpoly", "iarpls", "drpls", "snip", ...); `**parametros` vao direto para esse metodo (lam, p,
    diff_order, poly_order, max_iter, tol...). `eixo` (opcional) e' o eixo x passado a `Baseline(x_data=...)`.

    SEM ESTADO: `fit` NAO aprende nada dos dados (so' confere o metodo e guarda o numero de variaveis); cada
    espectro e' corrigido sozinho, entao nao ha' vazamento entre dobras. Os padroes de cada metodo sao os do
    pybaselines (ex.: airpls lam=1e6, diff_order=2), DIFERENTES dos do `AirPLS` proprio do Guaraci (lam=100,
    porder=1). Ver docs/cientifico/metodos_opcionais.md."""

    def __init__(self, metodo: str = "asls", eixo: Optional[Any] = None, **parametros: Any):
        self.metodo = metodo
        self.eixo = eixo
        self.parametros = dict(parametros)

    # **parametros nao sao argumentos nomeados: get/set_params sob medida para clone/GridSearch funcionarem.
    def get_params(self, deep: bool = True) -> Dict[str, Any]:
        return {"metodo": self.metodo, "eixo": self.eixo, **self.parametros}

    def set_params(self, **params: Any) -> "LinhaDeBasePybaselines":
        for k, v in params.items():
            if k in ("metodo", "eixo"):
                setattr(self, k, v)
            else:
                self.parametros[k] = v
        return self

    def _funcao(self) -> Any:
        mod = _importar("pybaselines")
        metodo = str(self.metodo)
        if metodo.startswith("_") or not callable(getattr(mod.Baseline, metodo, None)):
            raise ValueError(f"metodo '{metodo}' nao existe em pybaselines.Baseline")
        eixo = None if self.eixo is None else np.asarray(self.eixo, dtype=float)
        return getattr(mod.Baseline(x_data=eixo), metodo)

    def fit(self, X: Any, y: Any = None) -> "LinhaDeBasePybaselines":
        """Nao aprende nada: confere o metodo e registra `n_features_in_`."""
        self._funcao()
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def linha_de_base(self, X: Any) -> np.ndarray:
        """Linhas de base (n x p), uma por espectro."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X deve ser 2D (amostras x variaveis)")
        if hasattr(self, "n_features_in_") and X.shape[1] != self.n_features_in_:
            raise ValueError(f"X tem {X.shape[1]} variaveis; o ajuste viu {self.n_features_in_}")
        f = self._funcao()
        return np.vstack([np.asarray(f(x, **self.parametros)[0], dtype=float) for x in X])

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return X - self.linha_de_base(X)


# --------------------------------------------------------------------------------------------------------------------
# 2. ikpls
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class ResultadoCVPLS:
    rmsecv: np.ndarray         # (n_vl,) para y 1D ou (n_vl, m) para Y com m colunas; linha a-1 = a VLs
    predicoes: np.ndarray      # (n_vl, n) ou (n_vl, n, m): predicao de validacao de cada amostra por VL
    dobras: np.ndarray         # (n,) indice da dobra de validacao de cada amostra (0..n_dobras-1)
    n_vl: int
    agrupado: bool             # False se `grupos` nao foi dado (cada amostra virou o proprio grupo)


def cv_pls_rapida(X: Any, y: Any, n_vl: int, grupos: Optional[Sequence[Any]] = None, n_dobras: int = 5,
                  algoritmo: int = 1, n_jobs: int = 1) -> ResultadoCVPLS:
    """RMSECV de PLS para 1..n_vl VLs, exato e rapido (ikpls, fast cross-validation), com dobras AGRUPADAS.

    As dobras sao as de `sklearn.model_selection.GroupKFold(n_dobras)` sobre `grupos` (replicas da mesma
    amostra fisica caem sempre na mesma dobra). Sem `grupos`, avisa e trata cada amostra como grupo proprio.
    Centragem de X e Y pela media do TREINO de cada dobra, sem escalonamento -- o mesmo que
    `PLSRegression(scale=False)` do sklearn (referencia independente do teste). `algoritmo` 1 ou 2 (IKPLS #1
    costuma ser mais rapido com poucas amostras e muitas variaveis). `n_jobs` <= 2 recomendado."""
    from sklearn.model_selection import GroupKFold

    fcv = _importar("ikpls.fast_cross_validation.numpy")
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X deve ser 2D (amostras x variaveis)")
    y_1d = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if y_1d else Y
    n, p = X.shape
    if Y2.shape[0] != n:
        raise ValueError("X e y com numero de amostras diferente")
    if not (np.isfinite(X).all() and np.isfinite(Y2).all()):
        raise ValueError("X e y nao podem ter NaN/Inf")
    agrupado = grupos is not None
    if agrupado:
        g = np.asarray(grupos)
        if g.shape[0] != n:
            raise ValueError("`grupos` deve ter uma entrada por amostra")
    else:
        warnings.warn("cv_pls_rapida sem `grupos`: cada amostra vira o proprio grupo. Com replicas da mesma "
                      "amostra fisica isso vaza informacao entre treino e validacao e o RMSECV sai otimista.",
                      UserWarning, stacklevel=2)
        g = np.arange(n)
    n_grupos = np.unique(g).size
    if not 2 <= int(n_dobras) <= n_grupos:
        raise ValueError(f"n_dobras={n_dobras} invalido: precisa de 2 <= n_dobras <= numero de grupos ({n_grupos})")
    dobras = np.empty(n, dtype=int)
    for k, (_tr, te) in enumerate(GroupKFold(n_splits=int(n_dobras)).split(X, Y2, g)):
        dobras[te] = k
    n_treino_min = int(n - np.bincount(dobras).max())
    limite = min(n_treino_min - 1, p)
    if not 1 <= int(n_vl) <= limite:
        raise ValueError(f"n_vl={n_vl} invalido: precisa de 1 <= n_vl <= min(menor treino - 1, variaveis) = {limite}")
    A = int(n_vl)

    pls = fcv.PLS(algorithm=int(algoritmo), center_X=True, center_Y=True, scale_X=False, scale_Y=False,
                  dtype=np.float64)
    saida = pls.cross_validate(X, Y2, A, dobras, lambda y_val, y_pred: (np.asarray(y_val), np.asarray(y_pred)),
                               n_jobs=int(n_jobs), verbose=0)
    pred = np.empty((A, n, Y2.shape[1]))
    for k, (y_val, y_pred) in saida.items():
        idx = np.flatnonzero(dobras == k)
        if not np.array_equal(y_val, Y2[idx]):                 # garante que a ordem das amostras foi a esperada
            raise RuntimeError("ikpls devolveu a dobra em ordem inesperada")
        pred[:, idx, :] = y_pred
    rmse = np.sqrt(np.mean((pred - Y2[None, :, :]) ** 2, axis=1))
    if y_1d:
        return ResultadoCVPLS(rmse[:, 0], pred[:, :, 0], dobras, A, agrupado)
    return ResultadoCVPLS(rmse, pred, dobras, A, agrupado)


# --------------------------------------------------------------------------------------------------------------------
# 3. diPLSlib
# --------------------------------------------------------------------------------------------------------------------

@dataclass
class ResultadoDiPLS:
    b: np.ndarray              # (p,) coeficientes
    b0: float                  # intercepto = media de ys
    media_alvo: np.ndarray     # (p,) media de Xt: os dados do alvo sao centrados nela antes de b
    n_vl: int
    l: Union[float, Tuple[float, ...]]
    predicoes_alvo: np.ndarray  # predicao para Xt
    discrepancia: np.ndarray   # (n_vl,) discrepancia de variancia entre escores de fonte e alvo (diPLSlib)

    def prever(self, X: Any) -> np.ndarray:
        """Predicao para dados do DOMINIO ALVO (centrados na media de Xt, como `rescale='Target'`)."""
        X = np.asarray(X, dtype=float)
        return np.asarray((X - self.media_alvo) @ self.b + self.b0, dtype=float).ravel()


def transferir_sem_padroes(Xs: Any, ys: Any, Xt: Any, n_vl: int,
                           l: Union[float, Sequence[float]]) -> ResultadoDiPLS:
    """di-PLS (Nikzad-Langerodi et al. 2018): PLS calibrado na FONTE (Xs, ys) cujos escores sao penalizados
    para terem a mesma variancia na fonte e no ALVO (Xt, sem y). Nao precisa de amostras-padrao medidas
    nos dois instrumentos/condicoes.

    `l` (>= 0, um valor ou um por VL) pesa o alinhamento: 0 = PLS comum com o alvo centrado na propria media.
    NAO ha' escolha automatica de `l` nem de `n_vl`: escolher exige y de algumas amostras do alvo, validadas
    em grupos. Reproduz `diPLSlib.models.DIPLS(A=n_vl, l=l, centering=True, rescale='Target')` com
    `fit(Xs, ys, Xs, Xt)` e `predict(Xt)`; chama `diPLSlib.functions.dipals` diretamente porque a classe
    `DIPLS` 2.5.0 usa `force_all_finite`, removido do sklearn >= 1.8. NAO ha' referencia independente."""
    fun = _importar("diPLSlib.functions")
    Xs = np.asarray(Xs, dtype=np.float64)
    Xt = np.asarray(Xt, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64).ravel()
    if Xs.ndim != 2 or Xt.ndim != 2 or Xs.shape[1] != Xt.shape[1]:
        raise ValueError("Xs e Xt devem ser 2D com o mesmo numero de variaveis")
    if ys.shape[0] != Xs.shape[0]:
        raise ValueError("ys deve ter uma entrada por linha de Xs")
    if not (np.isfinite(Xs).all() and np.isfinite(Xt).all() and np.isfinite(ys).all()):
        raise ValueError("Xs, ys e Xt nao podem ter NaN/Inf")
    A = int(n_vl)
    if not 1 <= A <= min(Xs.shape[0] - 1, Xs.shape[1]):
        raise ValueError("n_vl fora de 1..min(n_fonte - 1, variaveis)")
    l_uso: Union[float, Tuple[float, ...]]
    if np.ndim(l) == 0:
        l_uso = float(l)  # type: ignore[arg-type]
        lista = [l_uso]
    else:
        l_uso = tuple(float(v) for v in l)  # type: ignore[union-attr]
        lista = list(l_uso)
        if len(lista) != A:
            raise ValueError("`l` em lista precisa de um valor por VL")
    if any(v < 0 for v in lista):
        raise ValueError("`l` deve ser >= 0")
    mu_s = Xs.mean(axis=0)
    mu_t = Xt.mean(axis=0)
    b0 = float(ys.mean())
    res = fun.dipals(Xs - mu_s, (ys - b0).reshape(-1, 1), Xs - mu_s, Xt - mu_t, A, l_uso)
    b = np.asarray(res[0], dtype=float).ravel()
    pred = np.asarray((Xt - mu_t) @ b + b0, dtype=float)
    return ResultadoDiPLS(b, b0, mu_t, A, l_uso, pred, np.asarray(res[14], dtype=float).ravel())
