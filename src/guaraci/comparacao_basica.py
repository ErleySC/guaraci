# -*- coding: utf-8 -*-
"""comparacao_basica.py -- `guaraci basicos`: os metodos de comparacao que um leitor de quimiometria pede ao lado
do PLS -- PCR (regressao por componentes principais), kNN (vizinhos mais proximos) e SIMCA classico --, com escala
centrada, autoescala ou de Pareto, avaliados nas MESMAS dobras que o PLS / PLS-DA.

SIMCA classico (Wold): um PCA por classe; a amostra e' aceita pela classe se o T2 (Hotelling) e o residuo Q
ficam os dois dentro do limite de 95 % (regra retangular). Os limites sao os do nucleo do Guaraci. Uma amostra
pode ser aceita por mais de uma classe, ou por nenhuma; por isso o resultado e' sensibilidade e especificidade por
classe, e nao um acerto unico. Para autenticacao o metodo recomendado do Guaraci continua sendo o DD-SIMCA.

Como e' avaliado: validacao cruzada aninhada com a amostra fisica inteira na mesma dobra. O numero de componentes
ou de vizinhos e' escolhido so' com o treino de cada dobra, e a escala tambem e' ajustada so' nele. O resultado e'
por amostra (media das leituras na regressao; maioria das leituras na classificacao).

O que NAO e': nao grava modelo para uso, nao faz o pre-processamento do fluxo principal (so' SNV, opcional) e nao
diz qual metodo e' melhor quando a diferenca e' pequena.
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier

from guaraci.chemometric_stats import hotelling_t2_limit, q_residuals, q_residuals_limit
from guaraci.desempenho_classes import avaliar_classes
from guaraci.validacao_metodo import intervalo_wilson

__all__ = ["Escala", "ajustar_e_prever", "avaliar_basicos", "simca_aceita", "avaliar_simca", "executar"]

ESCALAS = ("centrar", "autoescalar", "pareto")
VIZINHOS = (1, 3, 5, 7, 9)
AMOSTRAS_MINIMAS = 10


class Escala(BaseEstimator, TransformerMixin):
    """Centra cada variavel; `autoescalar` divide pelo desvio-padrao e `pareto` pela raiz dele (van den Berg et
    al., 2006). Desvio amostral (n-1); variavel constante fica so' centrada."""

    def __init__(self, modo: str = "centrar") -> None:
        self.modo = modo

    def fit(self, X: Any, y: Any = None) -> "Escala":
        if self.modo not in ESCALAS:
            raise ValueError(f"escala desconhecida: {self.modo}")
        X = np.asarray(X, dtype=float)
        self.media_ = X.mean(axis=0)
        s = X.std(axis=0, ddof=1)
        s = np.where(s > 0, s, 1.0)
        self.divisor_ = {"centrar": np.ones_like(s), "autoescalar": s, "pareto": np.sqrt(s)}[self.modo]
        return self

    def transform(self, X: Any) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.media_) / self.divisor_


def ajustar_e_prever(metodo: str, X: np.ndarray, y: np.ndarray, Xn: np.ndarray, parametro: int,
                     escala: str) -> np.ndarray:
    """Um ajuste e uma predicao. `metodo`: "pcr", "pls" (teor), "knn", "plsda" (classe)."""
    e = Escala(escala).fit(X)
    Z, Zn = e.transform(X), e.transform(Xn)
    if metodo == "pcr":
        p = PCA(n_components=parametro, svd_solver="full", random_state=42).fit(Z)
        return LinearRegression().fit(p.transform(Z), y).predict(p.transform(Zn))
    if metodo == "pls":
        return PLSRegression(parametro, scale=False).fit(Z, y.astype(float)).predict(Zn).ravel()
    if metodo == "knn":
        return KNeighborsClassifier(n_neighbors=parametro).fit(Z, y).predict(Zn)
    if metodo == "plsda":
        classes = np.unique(y)
        Y = (y[:, None] == classes[None, :]).astype(float)
        P = PLSRegression(parametro, scale=False).fit(Z, Y).predict(Zn)
        return classes[np.argmax(P, axis=1)]
    raise ValueError(metodo)


def simca_distancias(X_classe: np.ndarray, Xn: np.ndarray, componentes: int, escala: str,
                     alfa: float = 0.05) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """(T2, Q, limite de T2, limite de Q) de cada linha de `Xn` no modelo PCA de uma classe."""
    e = Escala(escala).fit(X_classe)
    Z, Zn = e.transform(X_classe), e.transform(Xn)
    pca = PCA(n_components=componentes, svd_solver="full", random_state=42).fit(Z)
    T, Tn, P, m = pca.transform(Z), pca.transform(Zn), pca.components_, pca.mean_
    var = pca.explained_variance_
    t2 = np.sum(Tn ** 2 / np.where(var > 0, var, 1.0), axis=1)
    q = q_residuals(Zn - m, Tn, P)
    limite_q = q_residuals_limit(q_residuals(Z - m, T, P), alfa)
    # o nucleo avisa "n < 3k" a cada dobra e numero de componentes: centenas de linhas iguais. O aviso sai uma vez, no
    # resumo do SIMCA (_imprimir_simca).
    registro = logging.getLogger("guaraci.chemometric_stats")
    nivel = registro.level
    registro.setLevel(logging.ERROR)
    try:
        limite_t2 = hotelling_t2_limit(len(Z), componentes, alfa)
    finally:
        registro.setLevel(nivel)
    return t2, q, float(limite_t2), float(limite_q)


def simca_aceita(X_classe: np.ndarray, Xn: np.ndarray, componentes: int, escala: str,
                 alfa: float = 0.05) -> np.ndarray:
    """SIMCA classico de uma classe: True para cada linha de `Xn` aceita (T2 e Q dentro dos limites)."""
    t2, q, limite_t2, limite_q = simca_distancias(X_classe, Xn, componentes, escala, alfa)
    return (t2 <= limite_t2) & (q <= limite_q)


def _componentes_simca(y: np.ndarray, grupos: np.ndarray, classes: np.ndarray, max_componentes: int,
                       p: int) -> List[int]:
    menor = min(int(np.sum(y == c)) for c in classes)        # leituras da menor classe no treino
    amostras = min(np.unique(grupos[y == c]).size for c in classes)
    return list(range(1, min(max_componentes, menor - 2, amostras - 1, p) + 1))


def _matriz_simca(Xt: np.ndarray, yt: np.ndarray, Xv: np.ndarray, classes: np.ndarray, a: int,
                  escala: str) -> np.ndarray:
    return np.column_stack([simca_aceita(Xt[yt == c], Xv, a, escala) for c in classes])


def _acerto_simca(aceita: np.ndarray, y: np.ndarray, grupos: np.ndarray,
                  classes: np.ndarray) -> List[Dict[str, Any]]:
    """Sensibilidade e especificidade por classe, por amostra (maioria das leituras)."""
    reais = pd.Series(y).groupby(grupos, sort=False).first().to_numpy()
    saida = []
    for j, c in enumerate(classes):
        fracao = _por_amostra(grupos, aceita[:, j].astype(float))
        dela = reais == c
        saida.append({"classe": c, "n_pos": int(dela.sum()), "vp": int(np.sum(fracao[dela] > 0.5)),
                      "n_neg": int((~dela).sum()), "vn": int(np.sum(fracao[~dela] < 0.5))})
    return saida


def avaliar_simca(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, escala: str = "centrar",
                  max_componentes: int = 10, dobras: int = 5, semente: int = 42) -> Dict[str, Any]:
    """SIMCA classico fora da dobra, com o numero de componentes escolhido so' no treino (media de sensibilidade e
    especificidade; empate fica com o menor)."""
    classes = np.unique(y)
    aceita = np.zeros((y.size, classes.size), dtype=bool)
    escolhidos: List[int] = []
    for treino, teste in _dobras(y, grupos, True, dobras, semente):
        Xt, yt, gt = X[treino], y[treino], grupos[treino]
        internas = _dobras(yt, gt, True, dobras, semente + 1)
        candidatos = _componentes_simca(yt, gt, classes, max_componentes, X.shape[1])
        for i, _v in internas:
            ok = _componentes_simca(yt[i], gt[i], classes, max_componentes, X.shape[1])
            candidatos = [c for c in candidatos if c in ok]
        if not candidatos:
            raise ValueError("amostras por classe insuficientes para o SIMCA")
        melhor: Optional[Tuple[float, int]] = None
        for a in candidatos:
            interno = np.zeros((yt.size, classes.size), dtype=bool)
            for i, v in internas:
                interno[v] = _matriz_simca(Xt[i], yt[i], Xt[v], classes, a, escala)
            nota = float(np.mean([(r["vp"] / r["n_pos"] + r["vn"] / r["n_neg"]) / 2
                                  for r in _acerto_simca(interno, yt, gt, classes)]))
            if melhor is None or nota > melhor[0] + 1e-12:
                melhor = (nota, a)
        assert melhor is not None
        escolhidos.append(melhor[1])
        aceita[teste] = _matriz_simca(Xt, yt, X[teste], classes, melhor[1], escala)
    return {"aceita": aceita, "classes": classes, "parametros": escolhidos,
            "por_classe": _acerto_simca(aceita, y, grupos, classes)}


def _imprimir_simca(r: Dict[str, Any]) -> None:
    par = ", ".join(str(v) for v in r["parametros"])
    print(_pt(f"  SIMCA classico (aceita ou recusa por classe); componentes por dobra: {par}",
              f"  Classical SIMCA (accepts or rejects per class); components per fold: {par}"))
    for linha in r["por_classe"]:
        partes = []
        for nome, k, n in ((_pt("sensibilidade", "sensitivity"), linha["vp"], linha["n_pos"]),
                           (_pt("especificidade", "specificity"), linha["vn"], linha["n_neg"])):
            lo, hi = intervalo_wilson(k, n)
            partes.append(f"{nome} {k}/{n} ({100 * lo:.0f}-{100 * hi:.0f} %)")
        print(f"      {linha['classe']}: " + ", ".join(partes))
    print(_pt("      O limite e' teorico (5 %): com poucas amostras por classe o SIMCA costuma recusar mais amostras da "
              "propria classe do que isso. Olhe a sensibilidade medida, nao a nominal.",
              "      The limit is theoretical (5 %): with few samples per class SIMCA often rejects more own-class "
              "samples than that. Read the measured sensitivity, not the nominal one."))


def _dobras(y: np.ndarray, grupos: np.ndarray, classe: bool, k: int,
            semente: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    n = np.unique(grupos).size
    if classe:
        por_classe = pd.DataFrame({"y": y, "g": grupos}).drop_duplicates().groupby("y").size()
        k = max(2, min(k, n, int(por_classe.min())))
        sep: Any = StratifiedGroupKFold(k, shuffle=True, random_state=semente)
    else:
        sep = GroupKFold(max(2, min(k, n)), shuffle=True, random_state=semente)
    return list(sep.split(y, y, grupos))


def _por_amostra(grupos: np.ndarray, valores: np.ndarray) -> np.ndarray:
    return pd.Series(valores).groupby(grupos, sort=False).mean().to_numpy(dtype=float)


def _perda(y: np.ndarray, pred: np.ndarray, grupos: np.ndarray, classe: bool) -> float:
    if not classe:
        return float(np.sqrt(np.mean((_por_amostra(grupos, pred) - _por_amostra(grupos, y)) ** 2)))
    certo = _por_amostra(grupos, (pred == y).astype(float)) > 0.5
    reais = pd.Series(y).groupby(grupos, sort=False).first().to_numpy()
    return 1.0 - float(np.mean([certo[reais == c].mean() for c in np.unique(reais)]))


def _candidatos(metodo: str, n_treino: int, p: int, max_componentes: int) -> List[int]:
    if metodo == "knn":
        return [k for k in VIZINHOS if k <= n_treino]
    return list(range(1, min(max_componentes, n_treino - 1, p) + 1))


def avaliar_basicos(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, classe: bool, escala: str = "centrar",
                    max_componentes: int = 10, dobras: int = 5, semente: int = 42) -> Dict[str, Dict[str, Any]]:
    """Predicao fora da dobra de cada metodo e os parametros escolhidos em cada dobra externa."""
    metodos = ("plsda", "knn") if classe else ("pls", "pcr")
    externas = _dobras(y, grupos, classe, dobras, semente)
    saida: Dict[str, Dict[str, Any]] = {}
    for m in metodos:
        pred = np.empty(y.shape, dtype=y.dtype if classe else float)
        escolhidos: List[int] = []
        for treino, teste in externas:
            Xt, yt, gt = X[treino], y[treino], grupos[treino]
            internas = _dobras(yt, gt, classe, dobras, semente + 1)
            menor = min(len(i) for i, _ in internas)
            melhor: Optional[Tuple[float, int]] = None
            for c in _candidatos(m, menor, X.shape[1], max_componentes):
                interno = np.empty(yt.shape, dtype=pred.dtype)
                for i, v in internas:
                    interno[v] = ajustar_e_prever(m, Xt[i], yt[i], Xt[v], c, escala)
                perda = _perda(yt, interno, gt, classe)
                if melhor is None or perda < melhor[0] - 1e-12:     # empate: o modelo mais simples
                    melhor = (perda, c)
            if melhor is None:
                raise ValueError("amostras de treino insuficientes para ajustar o modelo")
            escolhidos.append(melhor[1])
            pred[teste] = ajustar_e_prever(m, Xt, yt, X[teste], melhor[1], escala)
        saida[m] = {"predito": pred, "parametros": escolhidos, "teto": max_componentes}
    return saida


def validar_externo(X: np.ndarray, y: np.ndarray, grupos: np.ndarray, Xt: np.ndarray, classe: bool,
                    escala: str = "centrar", max_componentes: int = 10, dobras: int = 5,
                    semente: int = 42) -> Dict[str, Dict[str, Any]]:
    """Calibra em (X, y) e preve um conjunto separado. O parametro de cada metodo e' escolhido por validacao
    cruzada so' na calibracao; o conjunto de teste nao participa de nenhuma escolha."""
    saida: Dict[str, Dict[str, Any]] = {}
    for m in ("plsda", "knn") if classe else ("pls", "pcr"):
        internas = _dobras(y, grupos, classe, dobras, semente)
        menor = min(len(i) for i, _ in internas)
        melhor: Optional[Tuple[float, int]] = None
        for c in _candidatos(m, menor, X.shape[1], max_componentes):
            interno = np.empty(y.shape, dtype=y.dtype if classe else float)
            for i, v in internas:
                interno[v] = ajustar_e_prever(m, X[i], y[i], X[v], c, escala)
            perda = _perda(y, interno, grupos, classe)
            if melhor is None or perda < melhor[0] - 1e-12:
                melhor = (perda, c)
        if melhor is None:
            raise ValueError("amostras de calibracao insuficientes para ajustar o modelo")
        saida[m] = {"predito": ajustar_e_prever(m, X, y, Xt, melhor[1], escala), "parametros": [melhor[1]], "teto": max_componentes}
    return saida


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


NOMES = {"pls": "PLS", "pcr": "PCR", "plsda": "PLS-DA", "knn": "kNN"}


def _imprimir(res: Dict[str, Dict[str, Any]], y: np.ndarray, grupos: np.ndarray, classe: bool, escala: str,
              externo: bool = False) -> None:
    n = np.unique(grupos).size
    if externo:
        print(_pt(f"Conjunto de teste separado: {n} amostra(s), {y.size} leitura(s), escala {escala}",
                  f"Separate test set: {n} sample(s), {y.size} reading(s), scaling {escala}"))
    else:
        print(_pt(f"Comparacao por validacao cruzada aninhada: {n} amostra(s), {y.size} leitura(s), escala {escala}",
                  f"Comparison by nested cross-validation: {n} sample(s), {y.size} reading(s), scaling {escala}"))
    for m, r in res.items():
        par = ", ".join(str(v) for v in r["parametros"])
        rotulo = _pt("vizinhos", "neighbours") if m == "knn" else _pt("componentes", "components")
        dobra = "" if externo else _pt(" por dobra", " per fold")
        if classe:
            tab = pd.DataFrame({"a": grupos, "r": y, "p": r["predito"]})
            certo = _por_amostra(grupos, (r["predito"] == y).astype(float)) > 0.5
            k = int(certo.sum())
            lo, hi = intervalo_wilson(k, n)
            print(f"  {NOMES[m]}: " + _pt(f"{k}/{n} amostras certas = {100 * k / n:.0f} % (IC 95 % {100 * lo:.0f}-"
                                           f"{100 * hi:.0f} %); {rotulo}{dobra}: {par}",
                                           f"{k}/{n} samples right = {100 * k / n:.0f} % (95 % CI {100 * lo:.0f}-"
                                           f"{100 * hi:.0f} %); {rotulo}{dobra}: {par}"))
            for linha in avaliar_classes(tab, "r", "p", "a"):
                print(_pt(f"      {linha['classe']}: sensibilidade {linha['vp']}/{linha['n_pos']}, especificidade "
                          f"{linha['vn']}/{linha['n_neg']}",
                          f"      {linha['classe']}: sensitivity {linha['vp']}/{linha['n_pos']}, specificity "
                          f"{linha['vn']}/{linha['n_neg']}"))
        else:
            obs, pre = _por_amostra(grupos, y), _por_amostra(grupos, r["predito"])
            sq = float(np.sum((obs - obs.mean()) ** 2))
            r2 = "-" if sq == 0 else f"{1 - float(np.sum((obs - pre) ** 2)) / sq:.3f}"
            sufixo = "P" if externo else "CV"
            print(f"  {NOMES[m]}: RMSE{sufixo} {np.sqrt(np.mean((pre - obs) ** 2)):.4g}, "
                  f"R2{'pred' if externo else 'cv'} {r2}, "
                  f"{_pt('vies', 'bias')} {np.mean(pre - obs):+.3g}; {rotulo}{dobra}: {par}")
    teto = [NOMES[m] for m, r in res.items() if m != "knn" and r.get("teto") and max(r["parametros"]) >= r["teto"]]
    if teto:
        nomes = ", ".join(teto)
        print(_pt(f"  [ATENCAO] {nomes}: o numero de componentes escolhido bateu no teto; rode de novo com "
                  "--max-componentes maior.",
                  f"  [WARNING] {nomes}: the chosen number of components hit the limit; run again with a larger "
                  "--max-componentes."))
    print(_pt("Diferenca pequena entre metodos nesta quantidade de amostras nao e' evidencia de que um seja melhor. "
              "Nenhum modelo foi gravado.",
              "A small difference between methods with this many samples is not evidence that one is better. "
              "No model was saved."))
    if n < 30:
        print(_pt("  [ATENCAO] menos de 30 amostras: os numeros mudam muito de um sorteio de dobras para outro.",
                  "  [WARNING] fewer than 30 samples: the numbers change a lot between fold draws."))


def _ler(caminho: str, alvo: str, amostra: str) -> Tuple[pd.DataFrame, np.ndarray]:
    from guaraci.csv_robusto import ler_csv
    t = ler_csv(caminho, dtype=str)
    faltam = [c for c in (alvo, amostra) if c not in t.columns]
    if faltam:
        cols = ", ".join(str(c) for c in t.columns[:12])
        raise ValueError(_pt(f"coluna(s) {', '.join(faltam)} nao existe(m). Colunas: {cols}",
                             f"column(s) {', '.join(faltam)} not found. Columns: {cols}"))
    colunas = []
    for c in t.columns:
        if c in (alvo, amostra):
            continue
        try:
            colunas.append((float(str(c).strip().replace(",", ".")), c))
        except ValueError:
            continue
    if len(colunas) < 2:
        raise ValueError(_pt("nao achei colunas espectrais (cabecalhos numericos)",
                             "no spectral columns found (numeric headers)"))
    nomes = [c for _x, c in sorted(colunas)]
    X = t[nomes].apply(lambda s: s.astype(str).str.strip().str.replace(",", ".", regex=False)).to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise ValueError(_pt("ha' valor vazio no espectro", "empty value in a spectrum"))
    return t, X


def _preparar(caminho: str, alvo: str, amostra: str,
              tipo: Optional[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    t, X = _ler(caminho, alvo, amostra)
    if t[[alvo, amostra]].isna().any().any():
        raise ValueError(_pt("ha' valor vazio no alvo ou na amostra", "empty target or sample value"))
    grupos = t[amostra].str.strip().to_numpy()
    texto = t[alvo].str.strip()
    numeros = pd.to_numeric(texto.str.replace(",", ".", regex=False), errors="coerce")
    classe = (tipo == "classe") if tipo else bool(numeros.isna().any())
    if not classe and numeros.isna().any():
        raise ValueError(_pt("o alvo tem valor que nao e' numero", "the target has a non-numeric value"))
    y = texto.to_numpy(dtype=str) if classe else numeros.to_numpy(dtype=float)
    if (pd.Series(y).groupby(grupos).nunique() > 1).any():
        raise ValueError(_pt("a mesma amostra aparece com alvos diferentes",
                             "the same sample has different targets"))
    return X, y, grupos, classe


def executar(args: Sequence[str]) -> int:
    """0 calculado, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci basicos", exit_on_error=False, description=_pt(
        "Compara PCR com PLS (teor) ou kNN com PLS-DA (classe) nas mesmas dobras, por amostra fisica.",
        "Compares PCR with PLS (content) or kNN with PLS-DA (class) on the same folds, per physical sample."))
    p.add_argument("tabela", nargs="?", help=_pt("CSV: uma linha por espectro; cabecalhos numericos sao o eixo",
                                                 "CSV: one row per spectrum; numeric headers are the axis"))
    p.add_argument("--alvo", default="", help=_pt("coluna do teor ou da classe", "content or class column"))
    p.add_argument("--amostra", default="", help=_pt("coluna da amostra fisica", "physical sample column"))
    p.add_argument("--tipo", choices=("teor", "classe"), default=None,
                   help=_pt("padrao: teor se todo o alvo for numero", "default: content if every target is a number"))
    p.add_argument("--escala", choices=ESCALAS, default="centrar", help=_pt("escala das variaveis", "variable scaling"))
    p.add_argument("--snv", action="store_true", help=_pt("aplica SNV a cada espectro antes", "apply SNV first"))
    p.add_argument("--max-componentes", type=int, default=10, help=_pt("teto de componentes", "component limit"))
    p.add_argument("--teste", default="", help=_pt("CSV separado para validar (mesmas colunas)",
                                                   "separate CSV to validate on (same columns)"))
    p.add_argument("--saida", default="", help=_pt("grava as predicoes por espectro em CSV",
                                                   "writes per-spectrum predictions to CSV"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci basicos: {e}", file=sys.stderr)
        return 2
    if not (a.tabela and a.alvo and a.amostra):
        p.print_help()
        return 2
    try:
        if a.max_componentes < 1:
            raise ValueError(_pt("--max-componentes precisa ser 1 ou mais", "--max-componentes must be 1 or more"))
        X, y, grupos, classe = _preparar(a.tabela, a.alvo, a.amostra, a.tipo)
        n = np.unique(grupos).size
        if n < AMOSTRAS_MINIMAS:
            raise ValueError(_pt(f"sao precisas pelo menos {AMOSTRAS_MINIMAS} amostras fisicas; vieram {n}",
                                 f"at least {AMOSTRAS_MINIMAS} physical samples are needed; got {n}"))
        if classe:
            por_classe = pd.DataFrame({"y": y, "g": grupos}).drop_duplicates().groupby("y").size()
            if por_classe.size < 2 or por_classe.min() < 3:
                raise ValueError(_pt("sao precisas pelo menos 2 classes com 3 amostras cada",
                                     "at least 2 classes with 3 samples each are needed"))
        elif np.ptp(y) == 0:
            raise ValueError(_pt("o teor e' o mesmo em todas as amostras", "the content is the same in all samples"))
        if a.snv:
            from guaraci.preprocessamento import SNV
            X = SNV().fit(X).transform(X)
        simca: Optional[Dict[str, Any]] = None
        if a.teste:
            Xt, yt, gt, _c = _preparar(a.teste, a.alvo, a.amostra, "classe" if classe else "teor")
            if Xt.shape[1] != X.shape[1]:
                raise ValueError(_pt("o teste tem outro numero de variaveis", "the test set has another number of variables"))
            if a.snv:
                Xt = SNV().fit(Xt).transform(Xt)
            comuns = set(gt) & set(grupos)
            if comuns:
                print(_pt(f"  [ATENCAO] {len(comuns)} amostra(s) do teste tem o mesmo nome de amostra da calibracao: "
                          "se forem as mesmas, o teste nao e' independente.",
                          f"  [WARNING] {len(comuns)} test sample(s) share a sample name with the calibration set: "
                          "if they are the same, the test is not independent."))
            res = validar_externo(X, y, grupos, Xt, classe, a.escala, a.max_componentes)
            _imprimir(res, yt, gt, classe, a.escala, externo=True)
            if classe:
                classes = np.unique(y)
                escolha = avaliar_simca(X, y, grupos, a.escala, a.max_componentes)["parametros"]
                comp = int(np.median(escolha))
                aceita = _matriz_simca(X, y, Xt, classes, comp, a.escala)
                simca = {"aceita": aceita, "classes": classes, "parametros": [comp],
                         "por_classe": _acerto_simca(aceita, yt, gt, classes)}
                _imprimir_simca(simca)
            grupos, y = gt, yt
        else:
            res = avaliar_basicos(X, y, grupos, classe, a.escala, a.max_componentes)
            if classe:
                try:
                    simca = avaliar_simca(X, y, grupos, a.escala, a.max_componentes)
                except ValueError as e:      # poucas amostras por classe: os outros metodos continuam valendo
                    print(_pt(f"  [ATENCAO] SIMCA nao calculado: {e}", f"  [WARNING] SIMCA not computed: {e}"))
            _imprimir(res, y, grupos, classe, a.escala)
            if simca is not None:
                _imprimir_simca(simca)
        if a.saida:
            tab = pd.DataFrame({"amostra": grupos, "real": y})
            for m, r in res.items():
                tab[f"predito_{m}"] = r["predito"]
            if classe and simca is not None:
                for j, c in enumerate(simca["classes"]):
                    tab[f"simca_aceita_{c}"] = simca["aceita"][:, j]
            tab.to_csv(a.saida, index=False)
    except (ValueError, OSError, csv.Error) as e:
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
    return 0
