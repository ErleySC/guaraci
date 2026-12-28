"""conformal_adaptativo.py -- Predicao conformal ADAPTATIVA, agrupada por replica (modulo isolado).

POR QUE EXISTE
--------------
`conformal.conformal_margin_regression` da' a MESMA margem para toda amostra: o intervalo e' `yhat +- q`, com `q`
o quantil conformal do residuo absoluto. Amostras faceis e dificeis recebem a mesma largura. Este modulo junta
tres variantes conhecidas da literatura, todas mantendo a regra central do Guaraci: replicas da mesma amostra
fisica NAO sao permutaveis entre si; a unidade permutavel e' o GRUPO, e o `n` que sustenta a garantia e' o numero
de grupos (`achievable_alpha(n_grupos)`). Alpha inalcancavel devolve `alcancavel=False` e limites `nan`, nunca um
intervalo inventado nem "+-infinito" disfarcado de numero.

1. `ConformalRegressaoNormalizada` -- split conformal com escore NORMALIZADO (locally weighted):
   escore = |y - yhat| / (sigma(x) + beta); intervalo `yhat +- q * (sigma + beta)`.
   Papadopoulos H., Gammerman A. & Vovk V. (2008), "Normalized nonconformity measures for regression conformal
   prediction", Proc. IASTED AIA 2008, 64-69; Lei J., G'Sell M., Rinaldo A., Tibshirani R. J. & Wasserman L. (2018),
   J. Am. Stat. Assoc. 113:1094-1111 (secao "locally weighted"). `sigma` vem de um modelo de dificuldade ajustado
   SEM o conjunto de calibracao (ex.: `DificuldadeKnnResiduos`, kNN sobre residuos fora-da-dobra do TREINO). Com
   `limites_bins`, faz Mondrian por faixa de `yhat` (um limiar por faixa; Vovk et al. 2005).
   Calibracao agrupada: escore do grupo = MAXIMO das replicas (mesma regra de `conformal_margin_regression`); a
   faixa de um grupo e' a da MEDIA de `yhat` das suas replicas.
2. `ConformalMondrianClasse` -- classificacao, escore LAC `1 - p(classe verdadeira)` (Sadinle, Lei & Wasserman
   2019, J. Am. Stat. Assoc. 114:223-234), um limiar POR CLASSE (Mondrian / class-conditional; Vovk et al. 2005),
   cada classe com seu `alcancavel` (n = grupos daquela classe).
3. `cv_plus_agrupado` -- CV+ / jackknife+ (Barber R. F., Candes E. J., Ramdas A. & Tibshirani R. J. (2021),
   "Predictive inference with the jackknife+", Ann. Statist. 49(1):486-507) com dobras AGRUPADAS (GroupKFold).
   Para n pequeno: nao gasta amostras num conjunto de calibracao separado.

GARANTIAS (o que cada uma promete, sob permutabilidade dos GRUPOS)
-----------------------------------------------------------------
* Split normalizado / Mondrian: P(todas as replicas do grupo novo cobertas) >= 1-alpha, marginal (e, no Mondrian,
  condicional a faixa ou a classe). Por ser o maximo das replicas, a cobertura POR ESPECTRO tambem e' >= 1-alpha.
  O `sigma` nao precisa estar certo: ele so' muda a forma do intervalo, nao a validade (a validade vem da ordem
  dos escores). O que quebra a garantia e' `sigma` ajustado COM o conjunto de calibracao.
* CV+: a garantia teorica e' 1-2*alpha (jackknife+, Barber et al. 2021, Teorema 1), e para K dobras ha' ainda um
  termo de amostra finita (Teorema 4 do mesmo artigo, que supoe dobras de tamanho igual). Na pratica a cobertura
  costuma ficar perto de 1-alpha, mas isso NAO e' garantido; o resultado informa `garantia_teorica`.

QUANTIL DE AMOSTRA FINITA
-------------------------
Limiar = k-esimo menor escore, k = ceil((n+1)(1-alpha)) (o mesmo de `conformal.conformal_threshold`, que e'
reusado aqui). CV+: limite superior = k-esimo menor de {yhat_-k(g)(x) + R_g}; limite inferior = (n+1-k)-esimo
menor de {yhat_-k(g)(x) - R_g}, que e' floor(alpha(n+1)) em aritmetica exata (Barber et al. 2021, eq. do CV+).

STATUS DE VALIDACAO
-------------------
Sem grupos (cada amostra o seu grupo) conferido contra referencias independentes: crepes 0.9.1
(`ConformalRegressor` com `sigmas` e `bins`; `ConformalClassifier` Mondrian por classe, p-valores sem suavizacao)
e MAPIE 1.6.0 (`CrossConformalRegressor(method="plus")`). Ver `tests/test_conformal_adaptativo.py` e
`tests/oraculos_metodos/oraculo_conformal_adaptativo.json`. COM grupos nao ha' referencia externa (nenhum dos dois
pacotes colapsa replicas no maximo do grupo); o agrupamento foi conferido so' por simulacao de cobertura.
Ver docs/cientifico/metodo_conformal_adaptativo.md.

Nao ha' ligacao com o pipeline nem com o CLI: nada em guaraci importa este modulo.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from guaraci.conformal import achievable_alpha, conformal_threshold

log = logging.getLogger(__name__)

__all__ = [
    "DificuldadeKnnResiduos",
    "ConformalRegressaoNormalizada",
    "ConformalMondrianClasse",
    "limites_bins_por_quantis",
    "cv_plus_agrupado",
]


# -- utilitarios -------------------------------------------------------------
def _codigos_grupo(grupos: Optional[Sequence[Any]], n: int, contexto: str) -> np.ndarray:
    """Codigos inteiros 0..G-1 por amostra. Sem grupos, cada amostra e' o seu grupo (com aviso)."""
    if grupos is None:
        log.warning("[%s] grupos ausentes: cada espectro sera' tratado como amostra INDEPENDENTE. Com replicas "
                    "tecnicas a garantia de cobertura nao vale e o n esta' inflado.", contexto)
        return np.arange(n)
    g = np.asarray(grupos)
    if g.shape[0] != n:
        raise ValueError(f"grupos tem {g.shape[0]} entradas, esperado {n}")
    _, cod = np.unique(g.astype(str), return_inverse=True)
    return np.asarray(cod).ravel()


def _max_por_grupo(valores: np.ndarray, cod: np.ndarray) -> np.ndarray:
    """Maximo de `valores` em cada grupo (indice = codigo do grupo)."""
    out = np.full(int(cod.max()) + 1, -np.inf)
    np.maximum.at(out, cod, valores)
    return out


def _media_por_grupo(valores: np.ndarray, cod: np.ndarray) -> np.ndarray:
    soma = np.bincount(cod, weights=valores)
    return soma / np.bincount(cod)


def _clonar(fabrica: Any) -> Any:
    """Estimador novo, nao ajustado: `fabrica()` se for chamavel sem `fit`, `sklearn.clone` se for estimador."""
    if hasattr(fabrica, "fit"):
        from sklearn.base import clone
        return clone(fabrica)
    return fabrica()


def limites_bins_por_quantis(yhat_treino: np.ndarray, n_bins: int) -> np.ndarray:
    """Pontos de corte internos (n_bins-1) para Mondrian por faixa de yhat.

    Use predicoes do TREINO (ou de dados que nao sao a calibracao): os cortes precisam ser fixados sem olhar
    a calibracao, senao a taxonomia depende dela e a permutabilidade dentro da faixa deixa de ser exata.
    """
    if n_bins < 2:
        raise ValueError("n_bins deve ser >= 2")
    q = np.quantile(np.asarray(yhat_treino, dtype=float), np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(q)


# -- modelo de dificuldade ---------------------------------------------------
class DificuldadeKnnResiduos:
    """sigma(x) = media dos |residuos fora-da-dobra| dos `n_vizinhos` vizinhos mais proximos no TREINO.

    Os residuos fora-da-dobra vem de GroupKFold sobre `grupos_treino` (replicas da mesma amostra nunca ficam
    dos dois lados da dobra); sem grupos cada espectro e' o seu grupo (com aviso). Ajuste SO' com o treino:
    usar a calibracao aqui quebra a garantia conformal. `X` pode ser o espectro ou, de preferencia, os scores
    de um PLS ajustado no treino (distancia euclidiana em espaco de baixa dimensao).
    """

    def __init__(self, fabrica: Any, n_vizinhos: int = 5, n_dobras: int = 5):
        self.fabrica = fabrica
        self.n_vizinhos = int(n_vizinhos)
        self.n_dobras = int(n_dobras)
        self.residuos_oof_: np.ndarray = np.empty(0)
        self._knn: Any = None

    def fit(self, X_treino: np.ndarray, y_treino: np.ndarray,
            grupos_treino: Optional[Sequence[Any]] = None) -> "DificuldadeKnnResiduos":
        from sklearn.model_selection import GroupKFold
        from sklearn.neighbors import KNeighborsRegressor
        X = np.asarray(X_treino, dtype=float)
        y = np.asarray(y_treino, dtype=float).ravel()
        cod = _codigos_grupo(grupos_treino, len(y), "DificuldadeKnnResiduos")
        n_g = int(cod.max()) + 1
        if n_g < 2:
            raise ValueError("precisa de pelo menos 2 grupos no treino")
        oof = np.empty_like(y)
        for tr, te in GroupKFold(n_splits=min(self.n_dobras, n_g)).split(X, y, cod):
            est = _clonar(self.fabrica).fit(X[tr], y[tr])
            oof[te] = np.asarray(est.predict(X[te]), dtype=float).ravel()
        self.residuos_oof_ = np.abs(y - oof)
        self._knn = KNeighborsRegressor(n_neighbors=min(self.n_vizinhos, len(y))).fit(X, self.residuos_oof_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._knn is None:
            raise RuntimeError("chame fit antes de predict")
        return np.asarray(self._knn.predict(np.asarray(X, dtype=float)), dtype=float).ravel()


# -- regressao: split conformal normalizado (+ Mondrian por faixa) -----------
class ConformalRegressaoNormalizada:
    """Split conformal de regressao com escore normalizado e calibracao agrupada.

    escore_i = |y_i - yhat_i| / (sigma_i + beta); escore do grupo = maximo das replicas; limiar por faixa de
    yhat (uma faixa so' se `limites_bins` for None). Intervalo: `yhat +- q_faixa * (sigma + beta)`.
    Sem `sigma` (None), e' o conformal padrao (`sigma=1`, `beta=0`): mesma margem de `conformal_margin_regression`.

    `beta` (>= 0) evita divisao por sigma ~ 0 e limita a razao entre a maior e a menor largura; esta na unidade
    de y. `limites_bins`: cortes internos de yhat (ver `limites_bins_por_quantis`, a partir do TREINO).
    """

    def __init__(self, alpha: float = 0.05, beta: float = 0.0,
                 limites_bins: Optional[Sequence[float]] = None):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha deve estar em (0,1), recebido {alpha}")
        if beta < 0:
            raise ValueError("beta deve ser >= 0")
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.limites_bins = None if limites_bins is None else np.sort(np.asarray(limites_bins, dtype=float))
        self.normalizado_ = False
        self.por_faixa_: Dict[int, Dict[str, Any]] = {}
        self.escores_grupo_: np.ndarray = np.empty(0)
        self.faixa_grupo_: np.ndarray = np.empty(0, dtype=int)

    def _faixa(self, yhat: np.ndarray) -> np.ndarray:
        if self.limites_bins is None:
            return np.zeros(len(yhat), dtype=int)
        return np.digitize(yhat, self.limites_bins).astype(int)

    def _denominador(self, sigma: Optional[np.ndarray], n: int) -> np.ndarray:
        if sigma is None:
            if self.normalizado_:
                raise ValueError("modelo calibrado com sigma: passe sigma_novo")
            return np.ones(n)
        den = np.asarray(sigma, dtype=float).ravel() + self.beta
        if den.shape[0] != n:
            raise ValueError("sigma com tamanho diferente de yhat")
        if not np.all(np.isfinite(den)) or np.any(den <= 0):
            raise ValueError("sigma + beta precisa ser finito e > 0 em toda amostra (aumente beta)")
        return den

    def fit(self, y_cal: np.ndarray, yhat_cal: np.ndarray, sigma_cal: Optional[np.ndarray] = None,
            grupos: Optional[Sequence[Any]] = None) -> "ConformalRegressaoNormalizada":
        """Calibra. `yhat_cal` e `sigma_cal` vem de modelos ajustados SEM este conjunto."""
        y = np.asarray(y_cal, dtype=float).ravel()
        yh = np.asarray(yhat_cal, dtype=float).ravel()
        if y.shape != yh.shape:
            raise ValueError("y_cal e yhat_cal com tamanhos diferentes")
        self.normalizado_ = sigma_cal is not None
        den = self._denominador(sigma_cal, len(y))
        cod = _codigos_grupo(grupos, len(y), "ConformalRegressaoNormalizada")
        esc_g = _max_por_grupo(np.abs(y - yh) / den, cod)
        faixa_g = self._faixa(_media_por_grupo(yh, cod))
        self.escores_grupo_, self.faixa_grupo_ = esc_g, faixa_g
        n_faixas = 1 if self.limites_bins is None else len(self.limites_bins) + 1
        self.por_faixa_ = {}
        for b in range(n_faixas):
            r = conformal_threshold(esc_g[faixa_g == b], self.alpha)
            r["n_grupos"] = r["n_calibracao"]
            self.por_faixa_[b] = r
            if not r["alcancavel"]:
                log.warning("[ConformalRegressaoNormalizada] faixa %d: %s", b, r["aviso"])
        return self

    def predict_int(self, yhat_novo: np.ndarray, sigma_novo: Optional[np.ndarray] = None,
                    grupos_novo: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
        """Intervalos por amostra. Com `grupos_novo`, a faixa de cada espectro e' a da media de yhat do seu
        grupo (a mesma regra da calibracao); sem, cada espectro define a sua faixa.

        Returns dict: inferior, superior (nan onde o alpha nao e' alcancavel na faixa), alcancavel (bool por
        amostra), q (limiar da faixa por amostra), faixa, largura.
        """
        yh = np.asarray(yhat_novo, dtype=float).ravel()
        if not self.por_faixa_:
            raise RuntimeError("chame fit antes de predict_int")
        den = self._denominador(sigma_novo, len(yh))
        if grupos_novo is not None and self.limites_bins is not None:
            cod = _codigos_grupo(grupos_novo, len(yh), "ConformalRegressaoNormalizada")
            faixa = self._faixa(_media_por_grupo(yh, cod))[cod]
        else:
            faixa = self._faixa(yh)
        q = np.array([self.por_faixa_[int(b)]["limiar"] for b in faixa], dtype=float)
        alc = np.array([bool(self.por_faixa_[int(b)]["alcancavel"]) for b in faixa], dtype=bool)
        meia = q * den
        return {"inferior": yh - meia, "superior": yh + meia, "alcancavel": alc, "q": q,
                "faixa": faixa, "largura": 2 * meia}


# -- classificacao: Mondrian por classe, escore LAC --------------------------
class ConformalMondrianClasse:
    """Conjunto de classes com limiar POR CLASSE (class-conditional), escore LAC `1 - p(classe)`.

    Calibracao: para cada grupo, escore = maximo, entre as replicas, de `1 - P[i, classe verdadeira]`; o grupo
    precisa ter UMA classe. Para cada classe c, `conformal_threshold` com os grupos da classe c (n = grupos de c).
    Predicao: c entra no conjunto sse `1 - P_novo[:, c] <= q_c`. Garantia: para um grupo novo da classe c, todas
    as replicas tem c no conjunto com prob. >= 1-alpha.

    Classe com alpha inalcancavel (poucos grupos): `q_c = nan`; ela NAO entra em `conjuntos` e aparece em
    `classes_sem_garantia` -- a decisao sobre ela fica em aberto, nao e' "aceita" nem "rejeitada" com garantia.
    (O crepes, nesse caso, inclui a classe sempre; para reproduzir isso some `classes_sem_garantia` ao conjunto.)
    """

    def __init__(self, alpha: float = 0.05):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha deve estar em (0,1), recebido {alpha}")
        self.alpha = float(alpha)
        self.classes_: np.ndarray = np.empty(0)
        self.por_classe_: Dict[str, Dict[str, Any]] = {}

    def fit(self, y_cal: Sequence[Any], P_cal: np.ndarray, classes: Sequence[Any],
            grupos: Optional[Sequence[Any]] = None) -> "ConformalMondrianClasse":
        """`P_cal` (n x C): probabilidades (ou escores normalizados por linha) na ordem de `classes`."""
        P = np.asarray(P_cal, dtype=float)
        cls = np.asarray(classes).astype(str)
        y = np.asarray(y_cal).astype(str)
        if P.shape != (len(y), len(cls)):
            raise ValueError("P_cal deve ser n_amostras x n_classes")
        pos = {c: i for i, c in enumerate(cls)}
        falt = sorted(set(y) - set(pos))
        if falt:
            raise ValueError(f"classes em y_cal ausentes de `classes`: {falt}")
        idx = np.array([pos[v] for v in y])
        esc = 1.0 - P[np.arange(len(y)), idx]
        cod = _codigos_grupo(grupos, len(y), "ConformalMondrianClasse")
        esc_g = _max_por_grupo(esc, cod)
        classe_g = np.full(len(esc_g), -1)
        for gi in range(len(esc_g)):
            cs = np.unique(idx[cod == gi])
            if len(cs) != 1:
                raise ValueError("um grupo de replicas tem mais de uma classe verdadeira")
            classe_g[gi] = cs[0]
        self.classes_ = cls
        self.por_classe_ = {}
        for ci, c in enumerate(cls):
            r = conformal_threshold(esc_g[classe_g == ci], self.alpha)
            r["n_grupos"] = r["n_calibracao"]
            self.por_classe_[str(c)] = r
            if not r["alcancavel"]:
                log.warning("[ConformalMondrianClasse] classe %s: %s", c, r["aviso"])
        return self

    @property
    def limiares_(self) -> np.ndarray:
        return np.array([self.por_classe_[str(c)]["limiar"] for c in self.classes_], dtype=float)

    def predict_set(self, P_novo: np.ndarray) -> Dict[str, Any]:
        """Returns dict: conjuntos (lista de listas de classes), incluidas (bool n x C, False nas classes sem
        garantia), classes_sem_garantia (lista), limiares (dict classe -> q_c)."""
        P = np.asarray(P_novo, dtype=float)
        if P.ndim != 2 or P.shape[1] != len(self.classes_):
            raise ValueError("P_novo deve ser n x n_classes, na ordem de `classes` do fit")
        q = self.limiares_
        ok = np.isfinite(q)
        incl = np.zeros(P.shape, dtype=bool)
        incl[:, ok] = (1.0 - P[:, ok]) <= q[ok]
        return {"conjuntos": [[str(c) for c in self.classes_[linha]] for linha in incl],
                "incluidas": incl,
                "classes_sem_garantia": [str(c) for c in self.classes_[~ok]],
                "limiares": {str(c): float(v) for c, v in zip(self.classes_, q)}}


# -- CV+ / jackknife+ com dobras agrupadas -----------------------------------
def cv_plus_agrupado(fabrica: Any, X: np.ndarray, y: np.ndarray, grupos: Optional[Sequence[Any]],
                     alpha: float, X_novo: np.ndarray, n_dobras: int = 5,
                     cv: Any = None) -> Dict[str, Any]:
    """Intervalos CV+ (Barber et al. 2021) com dobras agrupadas.

    Para cada dobra k ajusta `fabrica` sem a dobra (yhat_-k). Para cada GRUPO g (todas as replicas na mesma
    dobra k(g)): R_g = max_j |y_j - yhat_-k(g)(x_j)|. Para x novo, com n = numero de grupos e
    k = ceil((n+1)(1-alpha)):

        superior(x) = k-esimo menor de { yhat_-k(g)(x) + R_g }
        inferior(x) = (n+1-k)-esimo menor de { yhat_-k(g)(x) - R_g }   [= floor(alpha(n+1)) exato]

    Com k > n o alpha nao e' alcancavel: `alcancavel=False` e limites nan. Garantia teorica: 1-2*alpha
    (jackknife+, com n_dobras = n grupos), menos um termo de amostra finita para K < n dobras (Barber et al.
    2021, Teoremas 1 e 4). NAO e' 1-alpha.

    Parameters
    ----------
    fabrica : estimador sklearn (clonado a cada dobra) ou chamavel sem argumentos que devolve um.
    grupos : identificador da amostra fisica; None = cada espectro e' um grupo (com aviso).
    n_dobras : usado quando `cv` e' None: GroupKFold(min(n_dobras, n_grupos)); n_dobras >= n_grupos da' o
        jackknife+ (deixa-um-grupo-fora).
    cv : divisor sklearn opcional (`split(X, y, grupos)`); precisa respeitar os grupos (conferido).

    Returns dict: inferior, superior, yhat (media das predicoes das dobras), alcancavel, n_grupos, n_dobras, k,
    alpha_nominal, achievable_alpha, garantia_teorica, R_grupo, dobra_grupo, aviso.
    """
    from sklearn.model_selection import GroupKFold
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha deve estar em (0,1), recebido {alpha}")
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float).ravel()
    Xn = np.asarray(X_novo, dtype=float)
    cod = _codigos_grupo(grupos, len(ya), "cv_plus_agrupado")
    n_g = int(cod.max()) + 1
    if n_g < 2:
        raise ValueError("precisa de pelo menos 2 grupos")
    divisor = cv if cv is not None else GroupKFold(n_splits=min(int(n_dobras), n_g))
    oof = np.full(len(ya), np.nan)
    dobra = np.full(len(ya), -1)
    pred_novo: List[np.ndarray] = []
    for k, (tr, te) in enumerate(divisor.split(Xa, ya, cod)):
        if np.intersect1d(cod[tr], cod[te]).size:
            raise ValueError("o divisor `cv` separou replicas de um mesmo grupo entre treino e teste")
        est = _clonar(fabrica).fit(Xa[tr], ya[tr])
        oof[te] = np.asarray(est.predict(Xa[te]), dtype=float).ravel()
        dobra[te] = k
        pred_novo.append(np.asarray(est.predict(Xn), dtype=float).ravel())
    if np.any(dobra < 0):
        raise ValueError("o divisor `cv` deixou amostras fora de todas as dobras de teste")
    P = np.vstack(pred_novo)                       # K x m
    R_g = _max_por_grupo(np.abs(ya - oof), cod)    # G
    dobra_g = np.zeros(n_g, dtype=int)
    dobra_g[cod] = dobra
    k_sup = int(math.ceil((n_g + 1) * (1.0 - alpha)))
    res: Dict[str, Any] = {
        "yhat": P.mean(axis=0), "n_grupos": n_g, "n_dobras": int(P.shape[0]), "k": k_sup,
        "alpha_nominal": float(alpha), "achievable_alpha": achievable_alpha(n_g),
        "garantia_teorica": (f"cobertura >= 1-2*alpha = {1 - 2 * alpha:.3g} (jackknife+/CV+, Barber et al. 2021;"
                             " com K < n dobras ha' ainda um termo de amostra finita)"),
        "R_grupo": R_g, "dobra_grupo": dobra_g, "aviso": None}
    m = Xn.shape[0]
    if k_sup > n_g:
        res.update(inferior=np.full(m, np.nan), superior=np.full(m, np.nan), alcancavel=False)
        res["aviso"] = (f"alpha={alpha:.3g} NAO e' alcancavel com {n_g} grupo(s): exigiria k={k_sup}. Menor alpha "
                        f"garantivel: {achievable_alpha(n_g):.3g}. Intervalo NAO definido.")
        log.warning("[cv_plus_agrupado] %s", res["aviso"])
        return res
    base = P[dobra_g, :]                           # G x m: yhat_-k(g)(x)
    sup = np.sort(base + R_g[:, None], axis=0)[k_sup - 1]
    inf = np.sort(base - R_g[:, None], axis=0)[n_g - k_sup]
    res.update(inferior=inf, superior=sup, alcancavel=True)
    return res

