"""exploracao.py -- PCA exploratoria para a tela "Explorar amostras" do web.

Carrega os espectros da configuracao atual com o MESMO leitor do pipeline (`dados_io.load_data`), aplica a faixa
espectral, as faixas excluidas e o pre-processamento escolhido, e calcula uma PCA com T2 de Hotelling e residuo Q
(funcoes de `chemometric_stats`, as mesmas do pipeline). Serve para ACHAR amostras estranhas antes de modelar.

O que esta tela NAO e': o modelo PLS-DA nem a validacao. A PCA usa todas as amostras juntas (treino e teste), entao
nenhum numero daqui vale como desempenho. Por isso a tela diz isso no topo, e a exclusao de amostras que nasce
aqui so' vale gravada na configuracao (`excluir_amostras`, com motivo), onde o model card e a ficha anti-vazamento
a registram.

Identificador da amostra: a posicao na ordem de leitura ("#1", "#2", ...), a mesma que o pipeline usa para
aplicar `excluir_amostras`. O nome do arquivo (quando o leitor o informa) aparece so' na tela, como ajuda: ele
nao vai para o model card, que viaja junto com os resultados (mesma politica de `dados_io.sanitizar_metadados`).

Modulo de apresentacao: nenhuma metrica de modelo sai daqui (fora do nucleo congelado).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional

import numpy as np

__all__ = ["ids_das_amostras", "carregar_para_explorar", "pca_exploratoria"]


def ids_das_amostras(n: int) -> List[str]:
    """Identificadores por posicao na ordem de leitura: '#1' .. '#n' (os que `excluir_amostras` usa)."""
    return [f"#{i + 1}" for i in range(int(n))]


def carregar_para_explorar(cfg: Any) -> Dict[str, Any]:
    """Espectros da configuracao `cfg` (que nao e' alterada), prontos para a PCA.

    Devolve dict: wn (eixo), X_bruto, X (pre-processado), rotulos, grupos (ou None), ids, nomes (nome do arquivo
    ou ''), impressoes (`pipeline.impressao_espectro` de cada espectro como foi lido, antes da faixa), n_total
    (amostras lidas, antes de qualquer filtro), aviso_preproc (texto, vazio se o pre-processamento foi aplicado)."""
    from guaraci.dados_io import load_data
    from guaraci.spectra_preview import remover_faixas_excluidas
    c = copy.deepcopy(cfg)
    wn, X, rot, _conc, mae_id, meta = load_data(c)
    wn = np.asarray(wn, dtype=float)
    X = np.asarray(X, dtype=float)
    rot = np.asarray(rot, dtype=str)
    n = len(X)
    ids = np.asarray(ids_das_amostras(n))
    from guaraci.pipeline import impressao_espectro    # a mesma impressao que o motor confere em excluir_amostras
    impressoes = np.asarray([impressao_espectro(x) for x in X])
    nomes = (np.asarray([str(a) for a in meta["arquivo"]]) if meta is not None and "arquivo" in getattr(meta, "columns", [])
             and len(meta) == n else np.asarray([""] * n))
    grupos = np.asarray(mae_id, dtype=str) if mae_id is not None and len(mae_id) == n else None
    # classes excluidas na configuracao saem tambem daqui (o modelo nao as ve)
    excl_cls = {str(x) for x in (getattr(c, "exclude_classes", None) or [])}
    fica = np.array([r not in excl_cls for r in rot], dtype=bool)
    # faixa espectral da configuracao (o eixo pode vir decrescente)
    try:
        lo, hi = sorted((float(c.wn_min), float(c.wn_max)))
        na_faixa = (wn >= lo) & (wn <= hi)
        if int(na_faixa.sum()) >= 2:
            wn, X = wn[na_faixa], X[:, na_faixa]
    except (AttributeError, TypeError, ValueError):
        pass
    wn, X, _n_rem = remover_faixas_excluidas(wn, X, getattr(c, "exclude_ranges", None))
    X, rot, ids, nomes, impressoes = X[fica], rot[fica], ids[fica], nomes[fica], impressoes[fica]
    grupos = grupos[fica] if grupos is not None else None
    X_bruto = X
    aviso = ""
    try:
        from guaraci.preprocessamento import build_preprocessor
        Xp = np.asarray(build_preprocessor(c).fit_transform(X), dtype=float)
        if Xp.shape != X.shape or not np.all(np.isfinite(Xp)):
            raise ValueError("forma ou valores inesperados")
    except Exception as e:  # noqa: BLE001 -- tela exploratoria: sem o preset, segue com centragem e avisa
        Xp = X - X.mean(axis=0)
        aviso = f"{type(e).__name__}: {e}"
    return {"wn": wn, "X_bruto": X_bruto, "X": Xp, "rotulos": rot, "grupos": grupos, "ids": ids,
            "nomes": nomes, "impressoes": impressoes, "n_total": n, "aviso_preproc": aviso}


def pca_exploratoria(X: np.ndarray, n_comp: int = 5, incluir: Optional[np.ndarray] = None,
                     alpha: float = 0.05) -> Dict[str, Any]:
    """PCA ajustada nas amostras `incluir` (mascara; padrao todas) e aplicada a TODAS, para as excluidas
    aparecerem onde cairiam. Devolve T (scores), P (loadings, variaveis x comp), expl (fracao de variancia
    explicada por componente), T2, Q, t2_lim, q_lim (95 %), n_comp."""
    from sklearn.decomposition import PCA
    from guaraci.chemometric_stats import hotelling_t2_limit, q_residuals_limit
    X = np.asarray(X, dtype=float)
    incl = np.ones(len(X), dtype=bool) if incluir is None else np.asarray(incluir, dtype=bool)
    Xi = X[incl]
    k = int(max(1, min(n_comp, Xi.shape[0] - 1, Xi.shape[1])))
    media = Xi.mean(axis=0)
    pca = PCA(n_components=k, random_state=0).fit(Xi - media)
    T = pca.transform(X - media)
    P = pca.components_.T
    var_t = np.var(T[incl], axis=0, ddof=1)
    var_t[var_t <= 0] = np.finfo(float).eps
    T2 = np.sum(T ** 2 / var_t, axis=1)
    E = (X - media) - T @ P.T
    Q = np.sum(E ** 2, axis=1)
    n_i = int(incl.sum())
    t2_lim = float(hotelling_t2_limit(n_i, k, alpha)) if n_i > k + 1 else float("nan")
    q_lim = float(q_residuals_limit(Q[incl], alpha))
    return {"T": T, "P": P, "expl": pca.explained_variance_ratio_, "T2": T2, "Q": Q,
            "t2_lim": t2_lim, "q_lim": q_lim, "n_comp": k}
