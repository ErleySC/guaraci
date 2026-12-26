"""comparar_preproc_aninhado.py -- comparacao de pre-processamentos com validacao cruzada ANINHADA e agrupada.

Problema que resolve: `pipeline.compare_pipelines` escolhe o numero de variaveis latentes (VL) e o melhor
pre-processamento na MESMA validacao cruzada usada para reportar o desempenho. O numero que sai e' o maximo de
muitas estimativas ruidosas e por isso e' otimista (vies de selecao; Varma & Simon, BMC Bioinformatics 7:91, 2006;
Cawley & Talbot, JMLR 11:2079-2107, 2010). Este modulo avalia a PROCEDURA inteira ("escolha o preset e o n de VL
por CV interna e depois ajuste"):

  * CV externa agrupada (`GroupKFold` para regressao; `StableStratifiedGroupKFold` do Guaraci para
    classificacao, que e' estratificada, agrupada e com particao estavel entre versoes do scikit-learn);
  * em cada dobra externa, uma CV interna agrupada, feita SO com o treino da dobra, escolhe o par
    (preset, n de VL) de menor erro quadratico medio (media das dobras internas, como o `GridSearchCV`);
  * o modelo escolhido e' reajustado no treino da dobra externa e prediz a dobra externa uma unica vez;
  * o pre-processamento e' sempre ajustado so' no treino de cada dobra (passos sklearn em `Pipeline`).

Tambem devolve, separada e rotulada como OTIMISTA, a tabela "nao aninhada" por preset (melhor n de VL escolhido
na propria CV externa, como em `compare_pipelines`), para comparacao.

Modelos: regressao = `PLSRegression(scale=False)` com y em uma coluna; classificacao = PLS-DA
(`PLSRegression(scale=False)` sobre a codificacao 0/1 das classes presentes no treino, classe = argmax).

STATUS DE VALIDACAO:
  * Referencia independente: `sklearn.model_selection.GridSearchCV` (preset como parametro de um `Pipeline` e
    `n_components`) dentro de `cross_validate`/`cross_val_predict`, com o MESMO divisor e os mesmos grupos.
    `tests/test_comparar_preproc_aninhado.py` exige as mesmas escolhas por dobra e as mesmas predicoes (1e-10)
    em regressao e classificacao. Isso confere a ORQUESTRACAO (nada vaza da dobra externa, a selecao e o
    desempate seguem a regra declarada); os passos SNV/MSC/SG e o PLS sao os mesmos objetos nas duas pontas.
  * Teste de vies: y sem relacao com X, varias repeticoes; a metrica aninhada fica no nivel do acaso e a nao
    aninhada fica acima dela (numeros em docs/cientifico/metodo_comparar_preproc_aninhado.md).
  * Nao ha' oraculo em outro pacote (R caret/pls) para este modulo.

Nao ha' ligacao com o pipeline nem com o CLI: nada em guaraci importa este modulo.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import balanced_accuracy_score, accuracy_score, mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from guaraci.preprocessamento import MSC, SNV, SavGol
from guaraci.validacao_estatistica import StableStratifiedGroupKFold

__all__ = [
    "comparar_pre_processamentos_aninhado",
    "presets_padrao",
    "ResultadoComparacaoAninhada",
    "codificar_classes",
]

Etapas = List[Tuple[str, Any]]
Construtor = Callable[[], Etapas]


def presets_padrao(sg_janela: int = 25, sg_ordem: int = 2, sg_derivada: int = 1) -> Dict[str, Construtor]:
    """Os 8 presets de `compare_pipelines`, com os parametros do Savitzky-Golay EXPLICITOS.

    Cada valor e' uma funcao sem argumentos que devolve uma lista NOVA de passos `(nome, transformador)`."""
    def _sg() -> Tuple[str, Any]:
        return ("sg", SavGol(window_length=sg_janela, polyorder=sg_ordem, deriv=sg_derivada))

    def _mc() -> Tuple[str, Any]:
        return ("mc", StandardScaler(with_std=False))

    return {
        "MC": lambda: [_mc()],
        "Autoescala": lambda: [("auto", StandardScaler())],
        "SNV + MC": lambda: [("snv", SNV()), _mc()],
        "MSC + MC": lambda: [("msc", MSC()), _mc()],
        "SG + MC": lambda: [_sg(), _mc()],
        "SG -> SNV + MC": lambda: [_sg(), ("snv", SNV()), _mc()],
        "SNV -> SG + MC": lambda: [("snv", SNV()), _sg(), _mc()],
        "MSC -> SG + MC": lambda: [("msc", MSC()), _sg(), _mc()],
    }


def codificar_classes(y, classes) -> np.ndarray:
    """Matriz 0/1 (n x len(classes)); classe fora de `classes` vira linha de zeros."""
    y = np.asarray(y)
    return (y[:, None] == np.asarray(classes)[None, :]).astype(float)


@dataclass
class ResultadoComparacaoAninhada:
    tarefa: str
    metricas_aninhadas: Dict[str, float]          # desempenho da PROCEDURA (honesto)
    y_pred_externo: np.ndarray                    # predicao de cada amostra pela dobra externa que a continha
    escolhas: List[Dict[str, Any]]                # por dobra externa: preset, n_vl, erro interno
    frequencia_presets: Dict[str, float]          # fracao de dobras externas em que cada preset foi escolhido
    tabela_otimista_nao_aninhada: Dict[str, Dict[str, float]]   # OTIMISTA: n_vl escolhido na propria CV externa
    melhor_otimista: Dict[str, Any]               # OTIMISTA: o melhor preset da tabela acima e sua metrica
    dobras_externas: List[Tuple[np.ndarray, np.ndarray]]
    max_vl: int
    avisos: List[str] = field(default_factory=list)


def _predicoes_por_dobra(X, y, tarefa, divisoes, construir: Construtor, max_vl: int):
    """Para cada dobra: (alvo codificado do teste, predicoes [max_vl, n_teste, q], classes do treino).

    O pre-processamento e' ajustado uma vez por dobra (so' no treino) e o PLS para cada n de VL. Uma falha
    numerica num n de VL vira NaN nas predicoes daquele n."""
    saida = []
    for tr, te in divisoes:
        if tarefa == "classificacao":
            classes = np.unique(y[tr])
            Ytr, Yte = codificar_classes(y[tr], classes), codificar_classes(y[te], classes)
        else:
            classes = None
            Ytr, Yte = y[tr].reshape(-1, 1), y[te].reshape(-1, 1)
        pre = Pipeline(construir())
        preds = np.full((max_vl, len(te), Ytr.shape[1]), np.nan)
        try:
            Xtr = pre.fit_transform(X[tr])
            Xte = pre.transform(X[te])
        except (ValueError, np.linalg.LinAlgError):
            saida.append((Yte, preds, classes))
            continue
        for k in range(1, max_vl + 1):
            try:
                pls = PLSRegression(n_components=k, scale=False).fit(Xtr, Ytr)
                preds[k - 1] = np.asarray(pls.predict(Xte)).reshape(len(te), -1)
            except (ValueError, np.linalg.LinAlgError):
                pass
        saida.append((Yte, preds, classes))
    return saida


def _erro_medio_interno(por_dobra, max_vl: int) -> np.ndarray:
    """Media, entre dobras, do erro quadratico medio de cada n de VL (mesma regra do GridSearchCV com
    `neg_mean_squared_error`). Dobra com predicao NaN torna o candidato NaN."""
    erros = np.full((len(por_dobra), max_vl), np.nan)
    for i, (Yte, preds, _c) in enumerate(por_dobra):
        for k in range(max_vl):
            if np.all(np.isfinite(preds[k])):
                erros[i, k] = mean_squared_error(Yte, preds[k])
    return np.mean(erros, axis=0)


def _divisoes(divisor, X, y, grupos) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [(np.asarray(tr), np.asarray(te)) for tr, te in divisor.split(X, y, grupos)]


def _metricas(tarefa, y, y_pred, Ypred_cod=None, classes=None) -> Dict[str, float]:
    if tarefa == "regressao":
        press = float(np.sum((y - y_pred) ** 2))
        ss = float(np.sum((y - y.mean()) ** 2))
        return {"rmse": float(np.sqrt(press / len(y))),
                "q2": float(1.0 - press / ss) if ss > 0 else float("nan")}
    Y = codificar_classes(y, classes)
    press = float(np.sum((Y - Ypred_cod) ** 2))
    ss = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    return {"rmse": float(np.sqrt(press / Y.size)),
            "q2": float(1.0 - press / ss) if ss > 0 else float("nan"),
            "acuracia": float(accuracy_score(y, y_pred)),
            "acuracia_balanceada": float(balanced_accuracy_score(y, y_pred))}


def _alinhar(preds_k, classes_dobra, classes_globais) -> np.ndarray:
    """Coloca as colunas da dobra nas posicoes das classes globais (classe ausente do treino = 0)."""
    M = np.zeros((preds_k.shape[0], len(classes_globais)))
    pos = np.searchsorted(classes_globais, classes_dobra)
    M[:, pos] = preds_k
    return M


def comparar_pre_processamentos_aninhado(
        X, y, grupos=None, tarefa: str = "regressao", presets: Optional[Dict[str, Construtor]] = None,
        max_vl: int = 10, n_dobras_externas: int = 5, n_dobras_internas: int = 4, seed: int = 42,
        sg_janela: int = 25, sg_ordem: int = 2, sg_derivada: int = 1,
        divisor_externo: Any = None, divisor_interno: Any = None) -> ResultadoComparacaoAninhada:
    """Compara pre-processamentos para PLS/PLS-DA com CV externa agrupada e selecao por CV interna agrupada.

    Parametros
    ----------
    X : (n, p) espectros brutos.
    y : (n,) resposta numerica (regressao) ou rotulos (classificacao).
    grupos : (n,) id do grupo de replicas (ex.: `mae_id`). Sem grupos cada amostra vira um grupo, com aviso:
        replicas da mesma amostra fisica em lados opostos da divisao tornam as duas CVs otimistas.
    tarefa : "regressao" ou "classificacao".
    presets : dict nome -> funcao que devolve uma lista nova de passos sklearn NAO supervisionados (o `fit` recebe
        so' X). Padrao: `presets_padrao(...)`.
    max_vl : maior numero de VL avaliado (1..max_vl).
    n_dobras_externas, n_dobras_internas, seed : divisores padrao. Regressao: `GroupKFold` (deterministico, `seed`
        nao e' usado). Classificacao: `StableStratifiedGroupKFold(n, seed)`.
    divisor_externo, divisor_interno : objetos com `split(X, y, groups)` que substituem os padroes.

    Criterio de escolha (interna): menor media, entre dobras internas, do erro quadratico medio (em y, ou na
    codificacao 0/1 para classificacao). Empate exato: o primeiro na ordem (preset na ordem do dict, n de VL
    crescente). Candidato com falha numerica em alguma dobra e' descartado.
    """
    if tarefa not in ("regressao", "classificacao"):
        raise ValueError(f"tarefa deve ser 'regressao' ou 'classificacao', recebido {tarefa!r}")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if tarefa == "regressao":
        y = y.astype(float).ravel()
    if X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError("X deve ser (n, p) e y deve ter n elementos")
    if max_vl < 1:
        raise ValueError("max_vl deve ser >= 1")
    avisos: List[str] = []
    if grupos is None:
        msg = ("comparar_pre_processamentos_aninhado: sem `grupos`, cada amostra vira um grupo. Se houver replicas "
               "da mesma amostra fisica, as duas CVs (aninhada e nao aninhada) ficam otimistas.")
        warnings.warn(msg, UserWarning, stacklevel=2)
        avisos.append(msg)
        grupos = np.arange(len(y))
    grupos = np.asarray(grupos)
    if len(grupos) != len(y):
        raise ValueError("grupos deve ter n elementos")
    if presets is None:
        presets = presets_padrao(sg_janela, sg_ordem, sg_derivada)
    nomes = list(presets)
    if not nomes:
        raise ValueError("presets vazio")

    def _novo_divisor(k):
        if tarefa == "classificacao":
            return StableStratifiedGroupKFold(n_splits=k, seed=seed)
        return GroupKFold(n_splits=k)

    div_ext = divisor_externo if divisor_externo is not None else _novo_divisor(n_dobras_externas)
    div_int = divisor_interno if divisor_interno is not None else _novo_divisor(n_dobras_internas)
    dobras_ext = _divisoes(div_ext, X, y, grupos)

    classes_globais = np.unique(y) if tarefa == "classificacao" else None
    n = len(y)
    y_pred = np.empty(n, dtype=y.dtype if tarefa == "classificacao" else float)
    Ycod_pred = np.zeros((n, len(classes_globais))) if classes_globais is not None else None
    escolhas: List[Dict[str, Any]] = []

    # ---- CV aninhada: escolha so' com o treino de cada dobra externa ----
    for i, (tr, te) in enumerate(dobras_ext):
        Xtr, ytr, gtr = X[tr], y[tr], grupos[tr]
        dobras_int = _divisoes(div_int, Xtr, ytr, gtr)
        melhor: Tuple[float, str, int] = (np.inf, "", 0)
        for nome in nomes:
            erros = _erro_medio_interno(_predicoes_por_dobra(Xtr, ytr, tarefa, dobras_int, presets[nome], max_vl),
                                        max_vl)
            for k in range(max_vl):
                if np.isfinite(erros[k]) and erros[k] < melhor[0]:
                    melhor = (float(erros[k]), nome, k + 1)
        if not melhor[1]:
            raise RuntimeError(f"dobra externa {i}: nenhum (preset, n de VL) ajustou em todas as dobras internas")
        erro_int, nome, k = melhor
        Yte, preds, classes = _predicoes_por_dobra(X, y, tarefa, [(tr, te)], presets[nome], k)[0]
        pk = preds[k - 1]
        if not np.all(np.isfinite(pk)):
            raise RuntimeError(f"dobra externa {i}: o modelo escolhido ({nome}, {k} VL) falhou no treino externo")
        if tarefa == "classificacao":
            y_pred[te] = classes[np.argmax(pk, axis=1)]
            Ycod_pred[te] = _alinhar(pk, classes, classes_globais)
        else:
            y_pred[te] = pk.ravel()
        escolhas.append({"dobra": i, "preset": nome, "n_vl": k, "erro_quadratico_interno": erro_int,
                         "n_treino": int(len(tr)), "n_teste": int(len(te))})

    metricas = _metricas(tarefa, y, y_pred, Ycod_pred, classes_globais)
    freq = {nome: sum(e["preset"] == nome for e in escolhas) / len(escolhas) for nome in nomes}

    # ---- Tabela NAO aninhada (OTIMISTA): n de VL escolhido na propria CV externa ----
    tabela: Dict[str, Dict[str, float]] = {}
    for nome in nomes:
        por_dobra = _predicoes_por_dobra(X, y, tarefa, dobras_ext, presets[nome], max_vl)
        melhor_k, melhor_press, melhor_met = 0, np.inf, None
        for k in range(max_vl):
            if not all(np.all(np.isfinite(p[k])) for _Y, p, _c in por_dobra):
                continue
            yp = np.empty(n, dtype=y_pred.dtype)
            Yc = np.zeros((n, len(classes_globais))) if classes_globais is not None else None
            for (_tr, te), (_Y, p, c) in zip(dobras_ext, por_dobra):
                if tarefa == "classificacao":
                    yp[te] = c[np.argmax(p[k], axis=1)]
                    Yc[te] = _alinhar(p[k], c, classes_globais)
                else:
                    yp[te] = p[k].ravel()
            m = _metricas(tarefa, y, yp, Yc, classes_globais)
            press = m["rmse"]
            if press < melhor_press:
                melhor_k, melhor_press, melhor_met = k + 1, press, m
        if melhor_met is None:
            avisos.append(f"preset {nome!r}: nenhum n de VL ajustou em todas as dobras externas (fora da tabela)")
            continue
        tabela[nome] = {"n_vl": float(melhor_k), **melhor_met}
    if tabela:
        nome_ot = min(tabela, key=lambda s: tabela[s]["rmse"])
        melhor_ot: Dict[str, Any] = {"preset": nome_ot, **tabela[nome_ot],
                                     "rotulo": "OTIMISTA: preset e n de VL escolhidos na mesma CV que mede"}
    else:
        melhor_ot = {}

    return ResultadoComparacaoAninhada(
        tarefa=tarefa, metricas_aninhadas=metricas, y_pred_externo=y_pred, escolhas=escolhas,
        frequencia_presets=freq, tabela_otimista_nao_aninhada=tabela, melhor_otimista=melhor_ot,
        dobras_externas=dobras_ext, max_vl=int(max_vl), avisos=avisos)

