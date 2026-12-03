"""diagnostico_pares.py -- RPD da validacao cruzada, sinal, ruido e misturas suspeitas de uma quantificacao.

Tres calculos que antes se faziam fora do programa, a partir das tabelas gravadas:

1. `rpd_cv` = DP(y de calibracao) / RMSECV. O `rpd` da tabela usa o conjunto de validacao interna, que numa curva
   de poucas misturas tem 3 a 5 teores: o DP desses teores oscila de modelo para modelo e o RPD sai incoerente com
   o R2 da validacao cruzada. O `rpd_cv` usa todos os teores da calibracao e acompanha o R2cv (RPD ~ 1/sqrt(1-R2cv)).
2. SINAL, RUIDO e razao sinal/ruido, sobre os espectros ja pre-processados:
   - `sinal_por_1pct`: norma (euclidiana) da inclinacao da regressao do espectro medio de cada nivel de teor contra
     o teor, isto e, quanto o espectro muda para cada 1 % (na unidade do teor) de adulterante;
   - `ruido_replicas`: distancia euclidiana media de cada replica a media da sua propria mistura (mae_id);
   - `razao_sinal_ruido` = sinal / ruido. Separa a sensibilidade quimica (sinal) da qualidade da medida (ruido).
3. PCA DA SERIE (`pca_serie`): PCA so' com os espectros ja pre-processados desta serie (puros + misturas de um
   adulterante), e a primeira componente (PC1) de cada espectro contra o teor rotulado. Numa serie bem preparada a
   PC1 acompanha o teor em linha; mistura fora da linha (troca de rotulo, preparo errado) ou serie que dobra (efeito
   nao linear, saturacao) aparece sem depender do modelo PLS. O sinal da PC1 e' orientado para crescer com o teor.
4. Misturas SUSPEITAS: validacao deixando uma mistura (mae_id) de fora de cada vez; uma mistura e marcada quando o
   erro medio dela, em modulo, passa de max(piso, k x 1,4826 x mediana dos erros absolutos do modelo), com piso = 1,0
   (unidade do teor) e k = 3. E' so' um alerta: o programa NUNCA exclui a mistura sozinho (excluir olhando o
   resultado torna o erro otimista).

As funcoes aceitam numpy puro e nao dependem do pipeline: o pipeline so' chama `diagnosticos`.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List

import numpy as np

#: Campos que o pipeline copia para a linha de figuras de merito (mesmos nomes das colunas do CSV).
CAMPOS = ("rpd_cv", "sinal_por_1pct", "ruido_replicas", "razao_sinal_ruido", "n_misturas_suspeitas",
          "rmsecv_ic_baixo", "rmsecv_ic_alto", "rmsep_holdout_ic_baixo", "rmsep_holdout_ic_alto")
#: Reamostragens do bootstrap por mistura e nivel de confianca dos intervalos de RMSECV e RMSEP.
N_BOOTSTRAP_IC = 2000
CONFIANCA_IC = 0.95

__all__ = ["CAMPOS", "ic_rmse", "N_BOOTSTRAP_IC", "CONFIANCA_IC", "rpd_cv", "sinal_ruido", "misturas_suspeitas", "diagnosticos", "pca_serie", "MAD_NORMAL", "PISO_SUSPEITA", "K_SUSPEITA"]

#: Fator que torna a mediana dos desvios absolutos (MAD) comparavel a um desvio-padrao normal.
MAD_NORMAL = 1.4826
#: Erro minimo (na unidade do teor) para uma mistura ser suspeita, qualquer que seja o MAD.
PISO_SUSPEITA = 1.0
#: Multiplo do MAD robusto acima do qual o erro de uma mistura chama atencao.
K_SUSPEITA = 3.0

_NAN = float("nan")


def rpd_cv(y_cal: Any, rmsecv: float) -> float:
    """DP(y de calibracao) / RMSECV; NaN se faltar variacao, erro ou amostras (nunca infinito)."""
    y = np.asarray(y_cal, dtype=float).ravel()
    y = y[np.isfinite(y)]
    try:
        e = float(rmsecv)
    except (TypeError, ValueError):
        return _NAN
    if y.size < 2 or not np.isfinite(e) or e <= 0:
        return _NAN
    sd = float(np.std(y, ddof=1))
    return sd / e if sd > 0 else _NAN


def ic_rmse(erros: Any, grupos: Any, seed: int = 0, n_boot: int = N_BOOTSTRAP_IC,
            confianca: float = CONFIANCA_IC) -> Dict[str, float]:
    """Intervalo percentil (bootstrap) do RMSE, reamostrando MISTURAS (grupos) e nao espectros.

    As replicas de uma mistura erram juntas: reamostrar espectros trataria 3 leituras da mesma mistura como 3
    amostras independentes e estreitaria o intervalo de forma enganosa. Com poucas misturas o intervalo e' largo e o
    percentil e' aproximado; com menos de 4 misturas devolve NaN. Devolve `{"baixo", "alto", "n_grupos"}`."""
    e = np.asarray(erros, dtype=float).ravel()
    out = {"baixo": _NAN, "alto": _NAN, "n_grupos": 0}
    if grupos is None:
        return out
    g = np.asarray(grupos)
    if g.size != e.size:
        return out
    ok = np.isfinite(e)
    e, g = e[ok], g[ok]
    unicos, idx = np.unique(g, return_inverse=True)
    out["n_grupos"] = int(unicos.size)
    if unicos.size < 4:
        return out
    soma = np.bincount(idx, weights=e ** 2, minlength=unicos.size)
    cont = np.bincount(idx, minlength=unicos.size).astype(float)
    rng = np.random.default_rng(int(seed))
    sorteio = rng.integers(0, unicos.size, size=(int(n_boot), unicos.size))
    rmse = np.sqrt(soma[sorteio].sum(axis=1) / cont[sorteio].sum(axis=1))
    a = (1.0 - float(confianca)) / 2.0
    out["baixo"], out["alto"] = (float(v) for v in np.quantile(rmse, [a, 1.0 - a]))
    return out


def sinal_ruido(X_pre: np.ndarray, y: Any, grupos: Any) -> Dict[str, float]:
    """Sinal por 1 %, ruido entre replicas e razao sinal/ruido (ver o docstring do modulo).

    `X_pre` = espectros ja pre-processados (n x p); `y` = teor de cada espectro; `grupos` = mae_id (replicas da
    mesma mistura compartilham o grupo). Sem replicas o ruido e a razao ficam NaN: nao ha' o que medir."""
    X = np.asarray(X_pre, dtype=float)
    teor = np.asarray(y, dtype=float).ravel()
    saida = {"sinal_por_1pct": _NAN, "ruido_replicas": _NAN, "razao_sinal_ruido": _NAN}
    if X.ndim != 2 or X.shape[0] != teor.size or teor.size < 2:
        return saida
    ok = np.isfinite(teor)
    X, teor = X[ok], teor[ok]
    niveis = np.unique(teor)
    if niveis.size >= 2:
        medias = np.vstack([X[teor == n].mean(axis=0) for n in niveis])
        xc = niveis - niveis.mean()
        beta = (xc @ (medias - medias.mean(axis=0))) / float(xc @ xc)   # inclinacao por comprimento de onda
        saida["sinal_por_1pct"] = float(np.linalg.norm(beta))
    if grupos is not None:
        g = np.asarray(grupos)[ok]
        dist: List[float] = []
        for u in np.unique(g):
            sel = g == u
            if int(sel.sum()) >= 2:
                bloco = X[sel]
                dist.extend(np.linalg.norm(bloco - bloco.mean(axis=0), axis=1).tolist())
        if dist:
            saida["ruido_replicas"] = float(np.mean(dist))
    s, r = saida["sinal_por_1pct"], saida["ruido_replicas"]
    if np.isfinite(s) and np.isfinite(r) and r > 0:
        saida["razao_sinal_ruido"] = s / r
    return saida


def pca_serie(X_pre: np.ndarray, y: Any, grupos: Any = None, conjunto: Any = None) -> Dict[str, Any]:
    """PC1 de cada espectro numa PCA so' desta serie (ver o docstring do modulo, item 3).

    `conjunto` (opcional, um rotulo por espectro, ex.: "modelo"/"teste") so' e' repassado, para a figura distinguir os
    espectros do teste externo. Devolve `{"pc1": [...], "teor": [...], "grupo": [...], "conjunto": [...], "var_pc1":
    fracao da variancia, "rho": Spearman PC1 x teor}`; listas vazias se faltar dado (menos de 3 espectros validos ou
    variancia nula)."""
    X = np.asarray(X_pre, dtype=float)
    teor = np.asarray(y, dtype=float).ravel()
    vazio: Dict[str, Any] = {"pc1": [], "teor": [], "grupo": [], "conjunto": [], "var_pc1": _NAN, "rho": _NAN}
    if X.ndim != 2 or X.shape[0] != teor.size:
        return vazio
    g = np.asarray(grupos).astype(str) if grupos is not None else np.array([""] * teor.size)
    cj = np.asarray(conjunto).astype(str) if conjunto is not None else np.array([""] * teor.size)
    if g.size != teor.size or cj.size != teor.size:
        return vazio
    ok = np.isfinite(teor) & np.all(np.isfinite(X), axis=1)
    if int(ok.sum()) < 3:
        return vazio
    Xc = X[ok] - X[ok].mean(axis=0)
    total = float(np.sum(Xc * Xc))
    if total <= 0:
        return vazio
    u, sv, _ = np.linalg.svd(Xc, full_matrices=False)
    pc1 = u[:, 0] * sv[0]
    t = teor[ok]
    from scipy.stats import spearmanr
    rho = float(spearmanr(pc1, t)[0]) if np.unique(t).size >= 2 else _NAN
    if np.isfinite(rho) and rho < 0:                 # sinal da PCA e' arbitrario: PC1 cresce com o teor
        pc1, rho = -pc1, -rho
    return {"pc1": pc1.tolist(), "teor": t.tolist(), "grupo": g[ok].tolist(), "conjunto": cj[ok].tolist(),
            "var_pc1": float(sv[0] ** 2 / total), "rho": rho}


def misturas_suspeitas(X_raw: np.ndarray, y: Any, grupos: Any,
                       fabrica: Callable[[int], Any], n_lv: int,
                       piso: float = PISO_SUSPEITA, k: float = K_SUSPEITA) -> Dict[str, Any]:
    """Validacao deixando uma mistura de fora; devolve `{"limiar", "mad", "misturas": [...], "n_suspeitas"}`.

    `fabrica(n)` devolve um pipeline novo (pre-processamento + PLS com `n` componentes). Cada item de `misturas`
    tem `grupo`, `teor`, `n_espectros`, `erro_medio` (previsto - referencia, com sinal) e `suspeita`."""
    X = np.asarray(X_raw, dtype=float)
    teor = np.asarray(y, dtype=float).ravel()
    g = np.asarray(grupos)
    vazio: Dict[str, Any] = {"limiar": _NAN, "mad": _NAN, "misturas": [], "n_suspeitas": 0}
    unicos = np.unique(g)
    if X.shape[0] != teor.size or g.size != teor.size or unicos.size < 4:
        return vazio
    pred = np.full(teor.size, np.nan)
    for u in unicos:
        fora = g == u
        try:
            modelo = fabrica(max(1, min(int(n_lv), int((~fora).sum()) - 1)))
            modelo.fit(X[~fora], teor[~fora].reshape(-1, 1))
            pred[fora] = np.asarray(modelo.predict(X[fora])).ravel()
        except (ValueError, np.linalg.LinAlgError):
            continue
    erro = pred - teor
    valido = np.isfinite(erro)
    if int(valido.sum()) < 4:
        return vazio
    mad = float(np.median(np.abs(erro[valido])))
    limiar = max(float(piso), float(k) * MAD_NORMAL * mad)
    itens: List[Dict[str, Any]] = []
    for u in unicos:
        sel = (g == u) & valido
        if not sel.any():
            continue
        medio = float(np.mean(erro[sel]))
        itens.append({"grupo": str(u), "teor": float(np.mean(teor[sel])), "n_espectros": int(sel.sum()),
                      "erro_medio": medio, "suspeita": bool(abs(medio) > limiar)})
    itens.sort(key=lambda d: -abs(d["erro_medio"]))
    return {"limiar": limiar, "mad": mad, "misturas": itens,
            "n_suspeitas": int(sum(1 for d in itens if d["suspeita"]))}


def diagnosticos(X_raw: np.ndarray, y: Any, grupos: Any, cfg: Any,
                 y_cal: Any, rmsecv: float, n_lv: int, erro_cv: Any = None, grupos_cv: Any = None,
                 erro_holdout: Any = None, grupos_holdout: Any = None,
                 pca_extra: Any = None) -> Dict[str, Any]:
    """Chamada unica do pipeline: RPD-CV, sinal/ruido, PCA da serie e (se `cfg.misturas_suspeitas`) as misturas
    suspeitas.

    `pca_extra` = (X, teor, grupos) do teste externo: entra SO' na PCA da serie (diagnostico sem rotulo de modelo; uma
    mistura mal rotulada que caiu no teste tambem precisa aparecer), transformado pelo pre-processador ajustado em
    `X_raw`. Sinal/ruido e misturas suspeitas continuam so' com o conjunto do modelo.

    O IC do RMSEP e' o do TESTE EXTERNO (holdout), o numero que se publica; a validacao interna 70/30 nao ganha IC.

    Nunca derruba a regressao: se algo falhar, os campos ficam NaN/vazios e o motivo vai em `aviso`."""
    out: Dict[str, Any] = {"rpd_cv": rpd_cv(y_cal, rmsecv), "sinal_por_1pct": _NAN, "ruido_replicas": _NAN,
                           "razao_sinal_ruido": _NAN, "n_misturas_suspeitas": "", "suspeitas": None, "aviso": "",
                           "rmsecv_ic_baixo": _NAN, "rmsecv_ic_alto": _NAN, "rmsep_holdout_ic_baixo": _NAN,
                           "rmsep_holdout_ic_alto": _NAN, "pca_serie": None}
    semente = int(getattr(cfg, "seed", 0) or 0)
    for pref, er, gr in (("rmsecv", erro_cv, grupos_cv), ("rmsep_holdout", erro_holdout, grupos_holdout)):
        if er is not None and gr is not None:
            ic = ic_rmse(er, gr, semente)
            out[f"{pref}_ic_baixo"], out[f"{pref}_ic_alto"] = ic["baixo"], ic["alto"]
    try:
        from guaraci.preprocessamento import build_preprocessor
        pre = build_preprocessor(cfg)
        X_pre = np.asarray(pre.fit_transform(np.asarray(X_raw, dtype=float)))
        out.update(sinal_ruido(X_pre, y, grupos))
        Xp, yp = X_pre, np.asarray(y, dtype=float).ravel()
        gp = np.asarray(grupos).astype(str) if grupos is not None else np.array([""] * yp.size)
        cj = np.array(["modelo"] * yp.size)
        if pca_extra is not None and pca_extra[0] is not None and pca_extra[1] is not None:
            Xe = np.asarray(pre.transform(np.asarray(pca_extra[0], dtype=float)))
            ye = np.asarray(pca_extra[1], dtype=float).ravel()
            ge = (np.asarray(pca_extra[2]).astype(str) if pca_extra[2] is not None and len(pca_extra[2]) == ye.size
                  else np.array([""] * ye.size))
            if Xe.ndim == 2 and Xe.shape[1] == Xp.shape[1] and Xe.shape[0] == ye.size:
                Xp, yp = np.vstack([Xp, Xe]), np.concatenate([yp, ye])
                gp, cj = np.concatenate([gp, ge]), np.concatenate([cj, ["teste"] * ye.size])
        out["pca_serie"] = pca_serie(Xp, yp, gp, cj)
    except Exception as e:  # noqa: BLE001 -- diagnostico nao derruba a quantificacao
        out["aviso"] = f"sinal/ruido nao calculado: {type(e).__name__}: {e}"
    if bool(getattr(cfg, "misturas_suspeitas", False)) and grupos is not None:
        try:
            from sklearn.cross_decomposition import PLSRegression
            from sklearn.pipeline import Pipeline

            from guaraci.preprocessamento import build_preprocessor as _bp

            def fabrica(n: int) -> Any:
                return Pipeline([("preproc", _bp(cfg)), ("pls", PLSRegression(n_components=n, scale=False))])

            r = misturas_suspeitas(X_raw, y, grupos, fabrica, n_lv)
            out["suspeitas"] = r
            out["n_misturas_suspeitas"] = r["n_suspeitas"]
        except Exception as e:  # noqa: BLE001
            out["aviso"] = (out["aviso"] + " | " if out["aviso"] else "") + \
                f"misturas suspeitas nao calculadas: {type(e).__name__}: {e}"
    return out
