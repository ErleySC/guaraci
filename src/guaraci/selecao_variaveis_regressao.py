"""selecao_variaveis_regressao.py -- selecao de variaveis para a QUANTIFICACAO (PLS1), com CV aninhada.

A Etapa 4 (`selecao_variaveis.etapa4_selecao_variaveis`) so' existe para classificacao: numa corrida de
quantificacao -- e portanto em cada par de `guaraci pares` -- a chave `selecao_variaveis_etapa4: true`
nao fazia nada, em silencio. Este modulo e' o equivalente para regressao.

O que roda (todos sob o MESMO esquema de dobras externas da CV da regressao, group-aware quando ha'
`mae_id`):

- **Full**: todas as variaveis, com o numero de VLs reescolhido dentro de cada dobra externa.
- **iPLS** (Norgaard et al. 2000, Appl. Spectrosc. 54:413): o eixo e' dividido em `n_intervalos`
  intervalos contiguos; dentro de cada dobra externa, o melhor intervalo e' escolhido por CV INTERNA
  so' com as amostras de treino da dobra.
- **VIP >= 1** (Chong & Jun 2005): mascara calculada no modelo PLS ajustado SO' no treino da dobra.

Pre-processamento e numero de VLs sao ajustados dentro de cada dobra externa (o pre-processador e'
reajustado no treino da dobra; os VLs sao escolhidos por CV interna). O numero que sai e' o RMSECV
aninhado de cada metodo; ele e' comparavel com o RMSECV aninhado do Full, NAO com o RMSECV usado para
escolher os VLs do modelo final (aquele e' otimista por construcao).

O que continua sendo limitacao (e o log diz): escolher o MELHOR metodo da tabela usa a mesma validacao
que o mede, entao o vencedor e' otimista. Para um numero honesto do metodo escolhido, valide fora.
"""
from __future__ import annotations

import csv
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold, KFold

__all__ = ["selecao_regressao_aninhada", "gravar_tabela_selecao_regressao", "AVISO_ESCOLHA_REGRESSAO",
           "COLUNAS_SELECAO_REGRESSAO"]

AVISO_ESCOLHA_REGRESSAO = (
    "Escolher o melhor metodo desta tabela usa a mesma validacao que o mede: o vencedor e' otimista. "
    "Cite o RMSECV aninhado do Full como referencia e confirme o metodo escolhido numa validacao externa.")

COLUNAS_SELECAO_REGRESSAO = ("metodo", "rmsecv_aninhado", "r2cv_aninhado", "n_vars_medio", "n_lv_medio",
                             "faixa_mais_escolhida", "vezes_escolhida", "n_dobras")


def _rmse(a, b) -> float:
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _r2(y, yhat) -> float:
    y = np.asarray(y, float).ravel(); yhat = np.asarray(yhat, float).ravel()
    ss = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - yhat) ** 2) / ss) if ss > 0 else float("nan")


def _vip(pls: PLSRegression) -> np.ndarray:
    W = pls.x_weights_; T = pls.x_scores_; Q = pls.y_loadings_
    ss = np.sum(T ** 2, axis=0) * np.sum(Q ** 2, axis=0)
    Wn = W / np.linalg.norm(W, axis=0, keepdims=True)
    return np.sqrt(W.shape[0] * (Wn ** 2 @ ss) / ss.sum())


def _dobras(n: int, grupos: Optional[np.ndarray], n_splits: int, seed: int):
    if grupos is not None:
        k = max(2, min(n_splits, len(np.unique(grupos))))
        return list(GroupKFold(n_splits=k).split(np.zeros(n), groups=grupos))
    k = max(2, min(n_splits, n // 2))
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n)))


def _melhor_n_lv(X: np.ndarray, y: np.ndarray, grupos, lv_max: int, n_splits: int, seed: int) -> int:
    """VLs por CV interna (minimo do RMSECV), so' com as amostras recebidas."""
    lv_max = max(1, min(lv_max, X.shape[1], X.shape[0] - 2))
    dobras = _dobras(len(y), grupos, n_splits, seed)
    erros = np.zeros(lv_max)
    for tr, te in dobras:
        lim = max(1, min(lv_max, len(tr) - 1, X.shape[1]))
        for a in range(1, lv_max + 1):
            m = PLSRegression(n_components=min(a, lim), scale=False).fit(X[tr], y[tr])
            erros[a - 1] += float(np.sum((m.predict(X[te]).ravel() - y[te]) ** 2))
    return int(np.argmin(erros)) + 1


def _intervalos(p: int, n_intervalos: int) -> List[np.ndarray]:
    n_intervalos = max(1, min(int(n_intervalos), p))
    return [b for b in np.array_split(np.arange(p), n_intervalos) if b.size]


def _mascara_ipls(X, y, grupos, lv_max, n_intervalos, n_splits, seed) -> np.ndarray:
    melhor, erro_min = None, np.inf
    for idx in _intervalos(X.shape[1], n_intervalos):
        Xi = X[:, idx]
        a = _melhor_n_lv(Xi, y, grupos, min(lv_max, idx.size), n_splits, seed)
        pred = np.zeros_like(y)
        for tr, te in _dobras(len(y), grupos, n_splits, seed):
            pred[te] = PLSRegression(n_components=max(1, min(a, len(tr) - 1, idx.size)),
                                     scale=False).fit(Xi[tr], y[tr]).predict(Xi[te]).ravel()
        e = _rmse(y, pred)
        if e < erro_min:
            melhor, erro_min = idx, e
    m = np.zeros(X.shape[1], bool)
    m[melhor] = True
    return m


def _mascara_vip(X, y, grupos, lv_max, n_splits, seed) -> np.ndarray:
    a = _melhor_n_lv(X, y, grupos, lv_max, n_splits, seed)
    m = _vip(PLSRegression(n_components=a, scale=False).fit(X, y)) >= 1.0
    return m if m.sum() >= 2 else np.ones(X.shape[1], bool)


def selecao_regressao_aninhada(
        X_raw: np.ndarray, y: np.ndarray, fabrica_preproc: Callable[[], Any],
        grupos: Optional[np.ndarray] = None, eixo: Optional[np.ndarray] = None,
        lv_max: int = 10, n_intervalos: int = 20, n_splits: int = 5, seed: int = 42,
        metodos: Sequence[str] = ("full", "ipls", "vip")) -> Dict[str, Any]:
    """CV aninhada de Full, iPLS e VIP para PLS1. Devolve {"tabela": [...], "melhor": str, "aviso": str}.

    `fabrica_preproc()` devolve um pre-processador NOVO (nao ajustado): ele e' ajustado so' no treino de
    cada dobra externa. `eixo` (opcional) so' serve para dizer em que faixa caiu o intervalo do iPLS."""
    X_raw = np.asarray(X_raw, float)
    y = np.asarray(y, float).ravel()
    g = None if grupos is None else np.asarray(grupos)
    externas = _dobras(len(y), g, n_splits, seed)
    pred = {m: np.full(len(y), np.nan) for m in metodos}
    n_vars: Dict[str, List[int]] = {m: [] for m in metodos}
    n_lvs: Dict[str, List[int]] = {m: [] for m in metodos}
    escolhas: Dict[str, List[tuple]] = {m: [] for m in metodos}
    for tr, te in externas:
        pre = clone(fabrica_preproc()).fit(X_raw[tr], y[tr])
        Xtr, Xte = np.asarray(pre.transform(X_raw[tr]), float), np.asarray(pre.transform(X_raw[te]), float)
        gtr = None if g is None else g[tr]
        for m in metodos:
            if m == "full":
                mask = np.ones(Xtr.shape[1], bool)
            elif m == "ipls":
                mask = _mascara_ipls(Xtr, y[tr], gtr, lv_max, n_intervalos, n_splits, seed)
            elif m == "vip":
                mask = _mascara_vip(Xtr, y[tr], gtr, lv_max, n_splits, seed)
            else:
                raise ValueError(f"metodo de selecao desconhecido: {m!r}")
            a = _melhor_n_lv(Xtr[:, mask], y[tr], gtr, min(lv_max, int(mask.sum())), n_splits, seed)
            modelo = PLSRegression(n_components=a, scale=False).fit(Xtr[:, mask], y[tr])
            pred[m][te] = modelo.predict(Xte[:, mask]).ravel()
            n_vars[m].append(int(mask.sum())); n_lvs[m].append(a)
            if m == "ipls" and eixo is not None:
                e = np.asarray(eixo, float)[mask]
                escolhas[m].append((round(float(e.min()), 1), round(float(e.max()), 1)))
    tabela: List[Dict[str, Any]] = []
    nomes = {"full": "Full (todas)", "ipls": "iPLS", "vip": "VIP>=1"}
    for m in metodos:
        linha: Dict[str, Any] = {
            "metodo": nomes.get(m, m), "rmsecv_aninhado": _rmse(y, pred[m]), "r2cv_aninhado": _r2(y, pred[m]),
            "n_vars_medio": float(np.mean(n_vars[m])), "n_lv_medio": float(np.mean(n_lvs[m])),
            "faixa_mais_escolhida": "", "vezes_escolhida": "", "n_dobras": len(externas)}
        if escolhas[m]:
            vals, cont = np.unique(np.array([f"{a:g}-{b:g}" for a, b in escolhas[m]]), return_counts=True)
            linha["faixa_mais_escolhida"] = str(vals[int(np.argmax(cont))])
            linha["vezes_escolhida"] = int(cont.max())
        tabela.append(linha)
    melhor = min(tabela, key=lambda r: r["rmsecv_aninhado"])["metodo"]
    return {"tabela": tabela, "melhor": melhor, "aviso": AVISO_ESCOLHA_REGRESSAO,
            "rmsecv_full": next(r["rmsecv_aninhado"] for r in tabela if r["metodo"] == "Full (todas)")
            if "full" in metodos else float("nan")}


def gravar_tabela_selecao_regressao(res: Dict[str, Any], pasta_tabelas: str) -> str:
    """Grava `selecao_variaveis_regressao.csv` e devolve o caminho."""
    os.makedirs(pasta_tabelas, exist_ok=True)
    cam = os.path.join(pasta_tabelas, "selecao_variaveis_regressao.csv")
    with open(cam, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUNAS_SELECAO_REGRESSAO))
        w.writeheader()
        w.writerows(res["tabela"])
    return cam
