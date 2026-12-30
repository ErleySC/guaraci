"""resultados_io.py — Escrita dos artefatos de resultado em disco: resumo do
modelo (resumo_modelo.txt), model card (model_card.md) e identificadores das
amostras (CSV). Também as notas metodológicas e as métricas do modelo PLS.

Extraído de pipeline.py (dívida técnica pós-auditoria): estas funções são
CHAMADAS por executar() para persistir os resultados de uma corrida, mas não
dependem do orquestrador — só de config (__version__, _NIVEL_NOME), numpy,
pandas e sklearn. pipeline.py reexporta todos os nomes, então
`pipeline.save_model_summary(...)`, `pq.generate_model_card(...)`,
`pq.append_regression_summary(...)` etc. seguem funcionando (executar e os
testes consomem via fachada).
"""
from __future__ import annotations

from guaraci import planilha_segura as _ps

import os
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression

from guaraci.classificadores import ddsimca_alpha_sustentado
from guaraci.config import REPO_URL, Config, __version__, _NIVEL_NOME

if TYPE_CHECKING:
    from guaraci.linearity import LackOfFitResult
    from guaraci.robustness import RobustnessResult
    from guaraci.portao_correcao_sinal import VeredictoCorrecaoSinal
    from guaraci.politica_pooled_local import DecisaoPooledLocal

__all__ = [
    "pls_model_metrics",
    "save_identifiers",
    "save_identifiers_pca",
    "generate_pca_model_card",
    "save_model_summary",
    "sem_bloco_de_classificacao",
    "motivo_lod_nao_estimavel",
    "motivo_sem_lod",
    "selo_do_holdout",
    "sem_lod_em_modelo_fraco",
    "append_regression_summary",
    "anexar_bloco_modelo",
    "append_heatmap_summary",
    "generate_model_card",
    "append_regression_model_card",
    "append_identification_model_card",
    "append_purity_model_card",
    "append_linearity_robustness_model_card",
    "append_correcao_sinal_model_card",
    "append_politica_pooled_local_model_card",
    "save_design_audit",
    "load_design_audit",
    "MARCADOR_DADOS_SINTETICOS",
    "MARCADOR_GARANTIA_AGRUPAMENTO",
    "MARCADOR_LEIA_PRIMEIRO",
    "MARCADOR_MULTIELEMENTAR",
]

# Auditoria de delineamento (Bloco 11) persistida tambem em JSON, ao lado do
# model card. O model card ja' traz os mesmos achados em prosa (para leitura
# humana); o JSON existe porque as INTERFACES precisam dos achados
# estruturados -- o painel de status da aba Projeto do app web mostra
# severidade por achado, e extrair isso de volta do Markdown seria reparsear
# texto que ja' foi serializado uma vez.
NOME_AUDITORIA_DELINEAMENTO = "auditoria_delineamento.json"


def save_design_audit(pasta: str, achados: List[Dict[str, str]]) -> None:
    """Grava os achados da auditoria de delineamento em JSON na pasta de
    resultados. Best-effort: falha de escrita nao derruba a execucao (o
    model card ja' tem os mesmos achados em prosa)."""
    import json
    import logging
    try:
        os.makedirs(pasta, exist_ok=True)
        caminho = os.path.join(pasta, NOME_AUDITORIA_DELINEAMENTO)
        with open(caminho, "w", encoding="utf-8") as f:
            json.dump(achados, f, ensure_ascii=False, indent=2)
    except OSError as e:
        logging.getLogger(__name__).warning(
            "auditoria de delineamento nao persistida em JSON: %s", e)


#: abaixo disto o teste externo sozinho nao sustenta um numero (heuristica do programa, nao norma)
_TESTE_MINIMO, _R2CV_MINIMO = 10, 0.5


def motivo_teste_nao_publicavel(holdout: Optional[Mapping[str, Any]], r2cv: Any = None,
                                lang: Optional[str] = None) -> str:
    """Por que o RMSEP do holdout NAO deve ser apresentado como o numero publicavel ('' se nada impede).

    Achado com cenario sintetico (2026-12-27): Raman com fluorescencia, R2cv negativo e 3 amostras de teste com
    R2 = 0,96 saia rotulado "numero publicavel"."""
    from guaraci.idioma_relatorio import t as _t
    if not holdout:
        return ""
    motivos = []
    # a trava e' por AMOSTRA fisica: 18 espectros com 3 replicas sao 6 amostras
    n = holdout.get("n_amostras", holdout.get("n"))
    if n is not None and int(n) < _TESTE_MINIMO:
        motivos.append(_t(f"o teste tem so {int(n)} amostras (o minimo e' {_TESTE_MINIMO})",
                          f"the test set has only {int(n)} samples (the minimum is {_TESTE_MINIMO})", lang))
    try:
        cv = float(r2cv)
    except (TypeError, ValueError):
        cv = float("nan")
    if np.isfinite(cv) and cv < _R2CV_MINIMO:
        motivos.append(_t(f"a validacao cruzada nao sustenta o modelo (R2cv = {cv:.2f})",
                          f"cross-validation does not support the model (R2cv = {cv:.2f})", lang))
    return "; ".join(motivos)


def selo_do_holdout(holdout: Optional[Mapping[str, Any]], r2cv: Any = None, lang: Optional[str] = None) -> str:
    """O rotulo do RMSEP do teste na tela da rodada: o mesmo criterio do resumo, para os dois nao se contradizerem."""
    from guaraci.idioma_relatorio import t as _t
    fraco = motivo_teste_nao_publicavel(holdout, r2cv, lang)
    if fraco:
        return _t(f"NAO publicavel: {fraco}", f"NOT publishable: {fraco}", lang)
    return _t("numero publicavel", "publishable number", lang)


def sem_lod_em_modelo_fraco(fom: Dict[str, Any], r2cv: Any) -> Dict[str, Any]:
    """LOD/LOQ de um modelo que a validacao cruzada nao sustenta (R2cv abaixo do mesmo corte do "nao publicavel")
    nao e' um numero: troca por NaN. Sem isso saia "nao publicavel" e, logo abaixo, "LOD 5,20"."""
    try:
        cv = float(r2cv)
    except (TypeError, ValueError):
        return fom
    if not np.isfinite(cv) or cv >= _R2CV_MINIMO:
        return fom
    novo = dict(fom)
    for chave in ("lod", "loq", "lod_min", "loq_min", "lod_ic_baixo", "lod_ic_alto", "loq_ic_baixo", "loq_ic_alto"):
        if chave in novo:
            novo[chave] = float("nan")
    novo["lod_nao_estimavel"] = True
    return novo


def motivo_lod_nao_estimavel(r2cv: Any, lang: Optional[str] = None) -> str:
    """A frase que vai no lugar do LOD/LOQ."""
    from guaraci.idioma_relatorio import t as _t
    return _t(f"nao estimavel: o modelo nao se sustenta na validacao cruzada (R2cv = {float(r2cv):.2f}; o minimo "
              f"e' {_R2CV_MINIMO:.2f}). O que fazer: confira os teores de referencia e o codigo das amostras, ou meca "
              "mais amostras cobrindo a faixa",
              f"not estimable: cross-validation does not support the model (R2cv = {float(r2cv):.2f}; the minimum "
              f"is {_R2CV_MINIMO:.2f}). What to do: check the reference contents and sample codes, or measure more "
              "samples across the range", lang)


def motivo_sem_lod(lod: Any, r2cv: Any = None, lang: Optional[str] = None) -> str:
    """Por que o LOD/LOQ nao saiu e o que fazer; vazio quando ha um numero."""
    from guaraci.idioma_relatorio import t as _t

    def _num(v: Any) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    if np.isfinite(_num(lod)):
        return ""
    if np.isfinite(_num(r2cv)) and _num(r2cv) < _R2CV_MINIMO:
        return motivo_lod_nao_estimavel(r2cv, lang)
    return _t("nao calculado: o treino nao tem replicas suficientes para medir o ruido. O que fazer: leia cada amostra "
              "2 vezes ou mais e de' as leituras o mesmo codigo de grupo e o mesmo teor",
              "not computed: the training data lack enough replicates to measure the noise. What to do: read each "
              "sample 2 or more times and give the readings the same group code and content", lang)


def alerta_holdout_regressao(holdout: Optional[Dict[str, Any]], rmsecv: Any = None,
                             lang: Optional[str] = None) -> str:
    """Texto de alerta quando o holdout de uma regressao saiu MUITO pior que a validacao cruzada
    (R2 < 0, ou RMSEP > 2x RMSECV). Vazio se nada indica isso.

    Achado com um conjunto publico de NIR (2026-11-18): RMSECV 0,81 e holdout R2 = -5,1, impresso como "numero
    publicavel" sem ressalva; a causa era uma amostra do holdout fora do dominio do modelo. O RMSEP do holdout
    continua sendo o numero a reportar, mas o programa nao pode apresenta-lo como desempenho do metodo sem
    dizer que o modelo nao generalizou."""
    from guaraci.idioma_relatorio import t as _t
    if not holdout:
        return ""
    def _f(v: Any) -> Optional[float]:
        try:
            return None if v is None else float(v)
        except (TypeError, ValueError):
            return None
    r2, rmsep, rmsecv = _f(holdout.get("r2")), _f(holdout.get("rmsep")), _f(rmsecv)
    motivos = []
    if r2 is not None and np.isfinite(r2) and r2 < 0:
        motivos.append(_t(f"R2 do holdout = {r2:.2f} (pior que prever a media)",
                          f"holdout R2 = {r2:.2f} (worse than predicting the mean)", lang))
    if (rmsep is not None and rmsecv is not None and np.isfinite(rmsep) and np.isfinite(rmsecv)
            and rmsecv > 0 and rmsep > 2 * rmsecv):
        motivos.append(_t(f"RMSEP do holdout {rmsep:.3g} > 2x RMSECV {rmsecv:.3g}",
                          f"holdout RMSEP {rmsep:.3g} > 2x RMSECV {rmsecv:.3g}", lang))
    if not motivos:
        return ""
    if not (r2 is not None and np.isfinite(r2) and r2 < 0):
        # So' a razao com a CV: o modelo ainda explica o holdout (R2 >= 0); quem esta' otimista e' a CV.
        r2_txt = "" if r2 is None or not np.isfinite(r2) else f" (R2 do holdout = {r2:.3f})"
        r2_en = "" if r2 is None or not np.isfinite(r2) else f" (holdout R2 = {r2:.3f})"
        return _t("O HOLDOUT SAIU BEM PIOR QUE A VALIDACAO CRUZADA: " + "; ".join(motivos) + r2_txt + ". A validacao "
                  "cruzada esta' otimista (grupos parecidos entre dobras, amostra do holdout na borda da faixa ou VLs "
                  "demais). Reporte o RMSEP do holdout, nao o RMSECV.",
                  "THE HOLDOUT CAME OUT MUCH WORSE THAN CROSS-VALIDATION: " + "; ".join(motivos) + r2_en + ". The "
                  "cross-validation is optimistic (similar groups across folds, a holdout sample at the edge of the "
                  "range, or too many LVs). Report the holdout RMSEP, not the RMSECV.",
                  lang)
    return _t("O MODELO NAO GENERALIZOU PARA O HOLDOUT: " + "; ".join(motivos) + ". Costuma ser amostra fora "
              "do dominio da calibracao (extrapolacao) ou numero de VLs alto demais. Veja o grafico predito x "
              "real do holdout antes de reportar; nao apresente a validacao cruzada como desempenho do metodo.",
              "THE MODEL DID NOT GENERALIZE TO THE HOLDOUT: " + "; ".join(motivos) + ". This is usually a sample "
              "outside the calibration domain (extrapolation) or too many LVs. Look at the holdout predicted vs "
              "reference plot before reporting; do not present the cross-validation as the method's performance.",
              lang)


def load_design_audit(pasta: str) -> List[Dict[str, str]]:
    """Le os achados gravados por `save_design_audit`. Lista vazia quando o
    arquivo nao existe (execucao anterior a este formato) ou esta ilegivel --
    quem chama deve tratar vazio como "nao ha informacao", nunca como
    "nenhum problema encontrado"."""
    import json
    caminho = os.path.join(pasta, NOME_AUDITORIA_DELINEAMENTO)
    try:
        with open(caminho, encoding="utf-8") as f:
            dados = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    return dados if isinstance(dados, list) else []


def pls_model_metrics(modelo: PLSRegression, X: np.ndarray, Y: np.ndarray,
                         Y_cv: np.ndarray) -> Tuple[float, float, float]:
    """R2X via 1 - SS(X - T @ P^T) / SS(X_centered); R2Y via 1 - SS(res)/SS(Y);
    Q2 likewise using CV predictions. Rigorous reconstruction formula."""
    X = np.asarray(X, dtype=float)
    T = np.asarray(modelo.x_scores_,   dtype=float)
    P = np.asarray(modelo.x_loadings_, dtype=float)

    X_c = X - X.mean(axis=0)
    ss_x_total = float(np.sum(X_c ** 2))
    ss_x_res   = float(np.sum((X_c - T @ P.T) ** 2))
    r2x = float(1.0 - ss_x_res / ss_x_total) if ss_x_total > 0 else 0.0

    Y = np.asarray(Y, dtype=float)
    Y_cv = np.asarray(Y_cv, dtype=float)
    predizer = getattr(modelo, "predict_pls", modelo.predict)   # PLS-LDA: a regressao, nao a LDA
    Y_hat = np.asarray(predizer(X), dtype=float)
    ss_total = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    if ss_total <= 0:
        return r2x, 0.0, 0.0
    r2y = float(1.0 - float(np.sum((Y - Y_hat) ** 2)) / ss_total)
    q2  = float(1.0 - float(np.sum((Y - Y_cv)  ** 2)) / ss_total)
    return r2x, r2y, q2


def save_identifiers(rotulos: np.ndarray, pred_lab: np.ndarray,
                            scores_pls: np.ndarray, T2: np.ndarray,
                            Q: np.ndarray, t2_lim: float, q_lim: float,
                            pasta: str, prefixo: str = "LV") -> None:
    """Table with IDs, true/predicted classes and per-sample diagnostics.

    `prefixo` nomeia as colunas de scores: "LV" (PLS-DA) ou "PC" (uma unica classe, T2/Q na PCA)."""
    n = len(rotulos)
    n_lvs_save = min(3, scores_pls.shape[1])
    dados = {
        "ID":             [f"S{i:03d}" for i in range(n)],
        "indice":         np.arange(n),
        "classe_real":    rotulos,
        "classe_predita": pred_lab,
        "correto":        rotulos == pred_lab,
    }
    for k in range(n_lvs_save):
        dados[f"{prefixo}{k+1}"] = scores_pls[:, k]
    dados["T2"]          = T2
    dados["T2_outlier"]  = T2 > t2_lim
    dados["Q"]           = Q
    dados["Q_outlier"]   = Q > q_lim
    _ps.tabela(pd.DataFrame(dados)).to_csv(
        os.path.join(pasta, "amostras_identificadores.csv"),
        index=False, sep=";", decimal=",")


def save_identifiers_pca(rotulos: np.ndarray, scores: np.ndarray, T2: np.ndarray, Q: np.ndarray,
                         t2_lim: float, q_lim: float, pasta: str) -> None:
    """A mesma tabela por amostra, para uma execucao so' de PCA: scores em PCs, sem classe predita."""
    n = len(rotulos)
    dados = {"ID": [f"S{i:03d}" for i in range(n)], "indice": np.arange(n), "classe_real": rotulos}
    for k in range(scores.shape[1]):
        dados[f"PC{k + 1}"] = scores[:, k]
    dados["T2"] = T2
    dados["T2_outlier"] = T2 > t2_lim
    dados["Q"] = Q
    dados["Q_outlier"] = Q > q_lim
    _ps.tabela(pd.DataFrame(dados)).to_csv(os.path.join(pasta, "amostras_identificadores.csv"),
                               index=False, sep=";", decimal=",")


#: Notas metodologicas de uma execucao exploratoria (so' PCA): (titulo, nota), em ingles e em portugues.
_NOTAS_PCA: List[Tuple[str, str]] = [
    ("Scope", "Unsupervised exploration. No model was trained to predict classes or contents, so this run "
     "has no accuracy, cross-validation, holdout or p-value. Visual grouping in the scores is not evidence "
     "that samples can be classified."),
    ("T2 and Q limits", "95% limits computed on the same samples used to fit the PCA (in-sample), so Q tends "
     "to be optimistic for new samples. A point above a limit is a sample to inspect, not to delete."),
]
_NOTAS_PCA_PT: List[Tuple[str, str]] = [
    ("Alcance", "Exploracao nao supervisionada. Nenhum modelo foi treinado para prever classe ou teor, entao "
     "esta execucao nao tem acuracia, validacao cruzada, holdout nem p-valor. Agrupamento visto nos scores "
     "nao e' prova de que as amostras possam ser classificadas."),
    ("Limites de T2 e Q", "Limites de 95% calculados com as mesmas amostras que ajustaram a PCA, entao o Q "
     "tende a ser otimista para amostras novas. Ponto acima do limite e' amostra para conferir, nao para apagar."),
]

#: Notas metodologicas de transparencia (Methods section de artigo) --
#: compartilhadas por save_model_summary (.txt) e generate_model_card (.md),
#: fonte unica para nao divergirem com o tempo.
_NOTAS_METODOLOGICAS: List[Tuple[str, str]] = [
    ("LV selection", "Parsimony rule of thumb (smallest number of LVs with "
     "RMSECV within 2% of the minimum). Prevents overfitting on broad "
     "RMSECV plateaus with high max_lvs. The 2% tolerance is a practical "
     "convention, not a published criterion; the cross-validation basis is "
     "Wold (1978) Technometrics 20:397-405."),
    ("CV-ANOVA F-test", "Eriksson et al. (2008) formula applied to one-hot "
     "Y_bin matrix. With K>2 classes, columns of Y_bin are not independent "
     "(row-sums constrained to 1), so the F-statistic degrees of freedom "
     "are approximate. Report as global omnibus test only; do not "
     "interpret individual class F-values."),
    ("SHAP values", "Computed on the full training set (in-sample) using "
     "TreeExplainer. Represent feature importance for the fitted model, "
     "not out-of-sample generalization. For publication, state: "
     "'SHAP analysis was performed on training data (n=X); "
     "importance rankings may be optimistic.'"),
    ("Benchmark hyperparameters", "SVM (C=10, gamma=scale), RF (300 trees), "
     "GBM (200 trees, lr=0.05), XGBoost (300 trees, lr=0.05) use "
     "literature-based heuristics, not cross-validated tuning. "
     "Comparisons are indicative of order-of-magnitude differences; "
     "nested-CV would be required for rigorous pairwise claims."),
    ("VIP bootstrap", "Group-aware (mae_id): resamples physical measurement "
     "points (T1/T2/T3 kept together), preventing inflated stability "
     "from correlated replicates. Standard stratified bootstrap "
     "(per-sample) would overestimate VIP confidence intervals."),
]


#: Ressalvas do model card em PT, cada uma ligada ao modulo que a torna
#: pertinente (R5-11: o card falava de SHAP/benchmark que nao tinham rodado).
_NOTAS_MODEL_CARD: List[Tuple[str, str, Optional[str]]] = [
    ("Selecao de VLs", "Regra pratica de parcimonia (tolerancia de 2% acima "
     "do RMSECV minimo): evita sobreajuste em platos largos. A tolerancia de "
     "2% e uma convencao pratica, nao um criterio publicado; a base da "
     "validacao cruzada e Wold (1978) Technometrics 20:397-405.", None),
    ("F do CV-ANOVA", "Formula de Eriksson et al. (2008) sobre a matriz Y "
     "one-hot; com mais de 2 classes as colunas nao sao independentes e os "
     "graus de liberdade sao aproximados. Use so' como teste global.",
     "run_cv_anova"),
    ("SHAP", "Calculado no treino inteiro (dentro da amostra): mostra a "
     "importancia para o modelo ajustado, nao generalizacao; pode ser otimista.",
     "run_shap"),
    ("Hiperparametros do benchmark", "SVM, RF, GBM e XGBoost usam heuristicas "
     "da literatura, sem ajuste por validacao cruzada: a comparacao indica ordem "
     "de grandeza, nao diferencas finas.", "run_benchmark"),
    ("Bootstrap do VIP", "Reamostra amostras fisicas (replicas juntas) quando ha' "
     "mae_id; bootstrap por espectro superestimaria a estabilidade.", "n_bootstrap_vip"),
]


#: Marcadores de PROSA (sujeitos a i18n/reescrita) dos avisos do model card e
#: do resumo_modelo.txt. Instrução de 2026-10-02 (Parte 3): um teste que
#: digita este texto de novo quebra toda vez que a prosa muda de idioma/forma
#: (aconteceu com "GROUPING GUARANTEE" -> "GARANTIA DE AGRUPAMENTO" nesta
#: mesma branch). Testes devem importar ESTAS constantes em vez de
#: redigitar o texto -- a fonte de verdade fica só aqui.
MARCADOR_DADOS_SINTETICOS = "DADOS SINTETICOS DE DEMONSTRACAO"
MARCADOR_GARANTIA_AGRUPAMENTO = "GARANTIA DE AGRUPAMENTO"
MARCADOR_LEIA_PRIMEIRO = "## Leia primeiro"
MARCADOR_MULTIELEMENTAR = "PERFIL MULTIELEMENTAR EM VALIDACAO"
# Os mesmos marcadores no model card em ingles (GUARACI_IDIOMA=en).
MARCADOR_DADOS_SINTETICOS_EN = "SYNTHETIC DEMONSTRATION DATA"
MARCADOR_GARANTIA_AGRUPAMENTO_EN = "GROUPING GUARANTEE"
MARCADOR_LEIA_PRIMEIRO_EN = "## Read first"
MARCADOR_MULTIELEMENTAR_EN = "MULTI-ELEMENT PROFILE UNDER VALIDATION"

#: nome do nivel em ingles (config._NIVEL_NOME e' PT).
_NIVEL_NOME_EN = {
    "N1": "Classification by species",
    "N2": "Pure/adulterated discrimination",
    "N3": "Content quantification",
}

#: _NOTAS_MODEL_CARD em ingles (mesma ordem e mesmas chaves de ativacao).
_NOTAS_MODEL_CARD_EN: List[Tuple[str, str, Optional[str]]] = [
    ("LV selection", "Parsimony rule of thumb (2% tolerance above the minimum "
     "RMSECV): avoids overfitting on broad plateaus. The 2% tolerance is a "
     "practical convention, not a published criterion; the cross-validation "
     "basis is Wold (1978) Technometrics 20:397-405.", None),
    ("CV-ANOVA F", "Eriksson et al. (2008) formula on the one-hot Y matrix; "
     "with more than 2 classes the columns are not independent and the "
     "degrees of freedom are approximate. Use it only as a global test.",
     "run_cv_anova"),
    ("SHAP", "Computed on the whole training set (in-sample): shows importance "
     "for the fitted model, not generalisation; may be optimistic.",
     "run_shap"),
    ("Benchmark hyperparameters", "SVM, RF, GBM and XGBoost use literature "
     "heuristics, without cross-validated tuning: the comparison shows order of "
     "magnitude, not fine differences.", "run_benchmark"),
    ("VIP bootstrap", "Resamples physical samples (replicates together) when "
     "there is a mae_id; per-spectrum bootstrap would overestimate stability.", "n_bootstrap_vip"),
]


#: arquivo com o resumo canonico (chaves fixas do pipeline, para maquina): quem le metricas do
#: resumo le daqui (resumo_parse.ler_resumo_canonico), nao do .txt, que sai no idioma da sessao.
NOME_RESUMO_CANONICO = "resumo_modelo.json"
_FORMATO_RESUMO = "guaraci-resumo/1"

#: as notas metodologicas do resumo em portugues (mesma ordem de _NOTAS_METODOLOGICAS).
_NOTAS_METODOLOGICAS_PT: List[Tuple[str, str]] = [
    ("Selecao de VLs", "Regra pratica de parcimonia (menor numero de VLs com RMSECV ate' 2% acima do "
     "minimo). Evita sobreajuste em platos largos de RMSECV com max_lvs alto. A tolerancia de 2% e' "
     "uma convencao pratica, nao um criterio publicado; a base da validacao cruzada e' Wold (1978) "
     "Technometrics 20:397-405."),
    ("Teste F do CV-ANOVA", "Formula de Eriksson et al. (2008) aplicada a matriz Y_bin (uma coluna por "
     "classe). Com K>2 classes as colunas de Y_bin nao sao independentes (cada linha soma 1), entao os "
     "graus de liberdade do F sao aproximados. Relate so' como teste global; nao interprete o F de "
     "cada classe."),
    ("Valores SHAP", "Calculados no treino inteiro (dentro da amostra) com TreeExplainer. Mostram a "
     "importancia das variaveis para o modelo ajustado, nao a generalizacao. Para publicar, declare: "
     "'a analise SHAP foi feita nos dados de treino (n=X); a ordem de importancia pode ser otimista.'"),
    ("Hiperparametros da comparacao", "SVM (C=10, gamma=scale), RF (300 arvores), GBM (200 arvores, "
     "lr=0.05) e XGBoost (300 arvores, lr=0.05) usam heuristicas da literatura, sem ajuste por "
     "validacao cruzada. A comparacao indica diferencas de ordem de grandeza; afirmacoes rigorosas par "
     "a par exigiriam validacao cruzada aninhada."),
    ("Bootstrap do VIP", "Agrupado por mae_id: reamostra os pontos de medicao fisicos (T1/T2/T3 "
     "juntos), o que evita estabilidade inflada por replicas correlacionadas. Um bootstrap estratificado "
     "por espectro superestimaria a confianca dos intervalos do VIP."),
]

#: severidade da auditoria no resumo legivel.
_SEVERIDADE_EN = {"CRITICO": "CRITICAL", "AVISO": "WARNING", "OK": "OK", "INFO": "INFO"}


#: metricas de classificacao que, com uma classe so', sao 1,0 (ou 0) por construcao
_METRICAS_1CLASSE = re.compile(r"(Holdout (accuracy|balanced acc|F1|Cohen)|BCa |Permutation p-value|  Acc )")


#: linhas do resumo que so' existem com 2+ classes; numa quantificacao de um material elas nao sao escritas
_SO_CLASSIFICACAO = re.compile(
    r"(Accuracy \(CV\)|Balanced accuracy|F1 \(macro\)|Cohen's kappa|R2X$|R2Y$|Q2$|ROC |--- ROC|  AUC |"
    r"--- Accuracy p(er|or) (class|classe)|  Acc |Holdout (accuracy|balanced acc|F1|Cohen|classes)|BCa |Permutation |Wold |"
    r"CV-ANOVA |Optimal LVs|LVs at the ceiling|Imbalance ratio|Largest class|Smallest class|Classes missing)")


def sem_bloco_de_classificacao(info: Dict[str, object]) -> Dict[str, object]:
    """Quantificacao de UM material: o PLS-DA nao separa nada, entao nenhum campo de classificacao e' escrito (saiam
    como R2X/R2Y/Q2 = 0,0000 e acuracia 1,0000 por classe). O metodo passa a ser o que de fato mede: PLS-R."""
    novo = {k: v for k, v in info.items() if not _SO_CLASSIFICACAO.match(k)}
    novo["Method"] = "PLS-R"
    return novo


def _sem_metricas_de_uma_classe(info: Dict[str, object]) -> Dict[str, object]:
    """Classificacao de uma classe: acerto no teste, IC, permutacao e acerto por classe viram 'n/a'."""
    if info.get("Total classes") != 1 or info.get("Method") in ("PCA", "PLS-R"):
        return info
    return {k: ("n/a (uma unica classe)" if _METRICAS_1CLASSE.match(k) else v) for k, v in info.items()}


#: titulo de cada nota do resumo -> chave que liga o metodo (as listas seguem a ordem de _NOTAS_MODEL_CARD).
_CHAVE_DA_NOTA: Dict[str, Optional[str]] = {
    nota[0]: flag for lista in (_NOTAS_METODOLOGICAS, _NOTAS_METODOLOGICAS_PT)
    for nota, (_t, _n, flag) in zip(lista, _NOTAS_MODEL_CARD)}


def _rodou(flag: str, info: Dict[str, object], cfg: Any) -> bool:
    """O metodo da nota rodou nesta execucao? O CV-ANOVA deixa numero no resumo (so' roda em classificacao); SHAP e
    benchmark seguem a chave que os liga, como no model card."""
    if flag == "run_cv_anova":
        return "CV-ANOVA F" in info
    if cfg is None:
        return True
    if flag == "n_bootstrap_vip":   # o bootstrap do VIP so' roda com a figura de VIP do objetivo
        from guaraci.modos_analise import should_generate
        return int(getattr(cfg, flag, 0) or 0) > 0 and should_generate(cfg, "vip")
    return bool(getattr(cfg, flag, False))


def _texto_resumo(info: Dict[str, object], lang: Optional[str] = None, cfg: Any = None) -> str:
    """Texto do resumo. `lang=None` = canonico (chaves fixas do pipeline, o formato que os leitores
    por regex conhecem); 'pt'/'en' = o resumo_modelo.txt legivel, num idioma so'."""
    from guaraci import idioma_relatorio as _i
    canonico = lang is None
    en = (not canonico) and _i.idioma(lang) == "en"

    def T(pt: str, ing: str, canon: str) -> str:
        return canon if canonico else (ing if en else pt)

    def rot(k: str) -> str:
        return k if canonico else _i.rotulo_linha_resumo(k, lang)

    def val(v: object) -> str:
        if canonico:
            return f"{v:.4f}" if isinstance(v, float) else str(v)
        return _i.valor_resumo(v, lang)

    info = _sem_metricas_de_uma_classe(info)
    so_pca = info.get("Method") == "PCA"
    so_teor = info.get("Method") == "PLS-R"
    linhas: List[str] = ["=" * 60,
                         T("  Resumo da PCA", "  PCA Summary", "  PCA Summary") if so_pca else
                         T("  Resumo do modelo PLS-R (teor)", "  PLS-R Model Summary (content)",
                           "  PLS-R Model Summary (content)") if so_teor else
                         T("  Resumo do modelo PLS-DA", "  PLS-DA Model Summary", "  PLS-DA Model Summary"),
                         "=" * 60, ""]
    # R5-S3/M-19(b) (revisao cega 2026-09-26): o que importa para NAO citar
    # um numero errado vinha depois de ~100 linhas de metricas.
    _aud = info.get("auditoria_delineamento")
    _crit = [a for a in (_aud if isinstance(_aud, list) else [])
             if isinstance(a, dict) and a.get("severidade") == "critico"]

    def msg(a: Dict[str, Any]) -> str:
        m = str(a.get("mensagem", ""))
        return m if canonico else _i.achado(m, lang)

    linhas.append(T("  LEIA PRIMEIRO", "  READ FIRST", "  LEIA PRIMEIRO"))
    if _crit:
        if so_pca:
            linhas.append(T(f"  {len(_crit)} problema(s) CRITICO(s) de delineamento (resolver antes de concluir):",
                            f"  {len(_crit)} CRITICAL design problem(s) (fix before concluding anything):",
                            f"  {len(_crit)} problema(s) CRITICO(s) de delineamento (resolver antes de concluir):"))
        else:
            linhas.append(T(f"  {len(_crit)} problema(s) CRITICO(s) de delineamento -- nao cite as",
                            f"  {len(_crit)} CRITICAL design problem(s) -- do not cite the",
                            f"  {len(_crit)} problema(s) CRITICO(s) de delineamento -- nao cite as"))
            linhas.append(T("  metricas abaixo antes de resolver:", "  metrics below before fixing them:",
                            "  metricas abaixo antes de resolver:"))
        for a in _crit:
            linhas.append(f"    - {a.get('nome', '?')}: {msg(a)}")
    else:
        linhas.append(T("  Nenhum problema critico de delineamento detectado.",
                        "  No critical design problem detected.",
                        "  Nenhum problema critico de delineamento detectado."))
    if so_pca:
        linhas += [T("  Analise exploratoria: so' PCA. Nao ha' modelo de classificacao nem de teor,",
                     "  Exploratory analysis: PCA only. There is no classification or content model,",
                     "  Analise exploratoria: so' PCA. Nao ha' modelo de classificacao nem de teor,"),
                   T("  e nada aqui mede desempenho. Ressalvas: model_card.md.",
                     "  and nothing here measures performance. Caveats: model_card.md.",
                     "  e nada aqui mede desempenho. Ressalvas: model_card.md."),
                   ""]
    else:
        linhas += [T("  Como ler: o desempenho fora da amostra e' o do HOLDOUT",
                     "  How to read: out-of-sample performance is the HOLDOUT",
                     "  Como ler: o desempenho fora da amostra e' o do HOLDOUT"),
                   T("  (linhas 'Holdout ...'); a validacao cruzada (VC) e' otimista se a",
                     "  ('Holdout ...' lines); cross-validation (CV) is optimistic if the",
                     "  (linhas 'Holdout ...'); a validacao cruzada (CV) e' otimista se a"),
                   T("  garantia de agrupamento for 'media' ou 'nenhuma'. Ressalvas: model_card.md.",
                     "  grouping guarantee is 'medium' or 'none'. Caveats: model_card.md.",
                     "  garantia de agrupamento for 'medium' ou 'none'. Ressalvas: model_card.md."),
                   ""]
    escalares = [(k, v) for k, v in info.items() if not isinstance(v, (dict, list))]
    estruturados = {k: v for k, v in info.items() if isinstance(v, (dict, list))}
    if canonico:
        # largura pela MAIOR chave de todo o resumo (estruturadas inclusive), como sempre foi
        largura = max(len(k) for k in info.keys()) + 2
    else:
        largura = max([len(rot(k)) for k, _ in escalares] or [0]) + 2
    for k, v in escalares:
        linhas.append(f"  {rot(k):<{largura}s}: {val(v)}")

    # M-19(b): a auditoria de delineamento saia como repr() Python de uma
    # lista de dicts, numa linha, longe das metricas. Agora e' um bloco
    # legivel logo apos elas, uma linha por achado, com a severidade.
    achados = estruturados.pop("auditoria_delineamento", None)
    if isinstance(achados, list) and achados:
        linhas.append("")
        linhas.append(T("  Auditoria de delineamento (ler ANTES de citar as metricas):",
                        "  Design audit (read BEFORE citing the metrics):",
                        "  Auditoria de delineamento (ler ANTES de citar as metricas):"))
        for a in achados:
            sev = str(a.get("severidade", "?")).upper()
            if en:
                sev = _SEVERIDADE_EN.get(sev, sev)
            nome = a.get('nome', '?') if canonico else f"`{a.get('nome', '?')}`"   # id da checagem
            linhas.append(f"    [{sev}] {nome}: {msg(a)}")
    for k, v in estruturados.items():
        linhas.append("")
        linhas.append(f"  {rot(k)}:")
        if isinstance(v, dict):
            for kk, vv in v.items():
                # valor de enum gravado em PT ("normalizacao: nenhuma") sai no idioma do relatorio; o canonico fica
                linhas.append(f"    {kk}: {_i.valor(vv, lang) if (not canonico and isinstance(vv, str)) else vv}")
        else:
            for item in v:
                linhas.append(f"    - {item}")

    # Methodological transparency notes (for article Methods section)
    linhas.append("")
    linhas.append("-" * 60)
    linhas.append(T("  Notas metodologicas (para a revisao do artigo)",
                    "  Methodological Notes (for article peer review)",
                    "  Methodological Notes (for article peer review)"))
    linhas.append("-" * 60)
    if so_pca:
        notas = _NOTAS_PCA_PT if (not canonico and not en) else _NOTAS_PCA
    else:
        notas = _NOTAS_METODOLOGICAS_PT if (not canonico and not en) else _NOTAS_METODOLOGICAS
        # So' a nota do que rodou (a lista segue a ordem de _NOTAS_MODEL_CARD, que diz a chave de cada uma).
        notas = [n for n in notas
                 if _CHAVE_DA_NOTA.get(n[0]) is None or _rodou(_CHAVE_DA_NOTA[n[0]], info, cfg)]
    for title, note in notas:
        linhas.append("")
        linhas.append(f"  [{title}]")
        # Word-wrap at 70 chars
        line = "    "
        for w in note.split():
            if len(line) + len(w) + 1 > 70:
                linhas.append(line)
                line = "    " + w + " "
            else:
                line += w + " "
        if line.strip():
            linhas.append(line)
    return "\n".join(linhas) + "\n"


def _gravar_canonico(pasta: str, texto: str, anexar: bool = False) -> None:
    """Grava (ou anexa a) o resumo canonico em resumo_modelo.json."""
    import json
    caminho = os.path.join(pasta, NOME_RESUMO_CANONICO)
    if anexar:
        try:
            with open(caminho, encoding="utf-8") as f:
                dados = json.load(f)
        except (OSError, ValueError):
            return    # execucao antiga (so' o .txt): nada a anexar
        texto = str(dados.get("texto", "")) + texto
    from guaraci.idioma_relatorio import idioma
    with open(caminho, "w", encoding="utf-8") as f:
        json.dump({"formato": _FORMATO_RESUMO, "idioma_do_txt": idioma(), "texto": texto},
                  f, ensure_ascii=False, indent=1)


def save_model_summary(pasta: str, info: Dict[str, object], cfg: Any = None) -> None:
    """resumo_modelo.txt no idioma da sessao (para ler) + resumo_modelo.json com o texto canonico
    (chaves fixas, para os leitores por regex: relatorios, assistente, app)."""
    from guaraci.idioma_relatorio import idioma
    with open(os.path.join(pasta, "resumo_modelo.txt"), "w", encoding="utf-8") as f:
        f.write(_texto_resumo(info, idioma(), cfg))
    _gravar_canonico(pasta, _texto_resumo(info, None, cfg))


def _anexar_ao_resumo(pasta: str, linhas: List[str], o_que: str) -> None:
    """Anexa um bloco ao resumo: canonico no .json, no idioma da sessao no .txt."""
    from guaraci.idioma_relatorio import linha_resumo
    try:
        with open(os.path.join(pasta, "resumo_modelo.txt"), "a", encoding="utf-8") as f:
            f.write("\n".join(linha_resumo(x) for x in linhas) + "\n")
        _gravar_canonico(pasta, "\n".join(linhas) + "\n", anexar=True)
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar {o_que} ao resumo: {e}")



#: marca das linhas de AVISO do modelo no resumo canonico (uma linha por aviso, com o texto em PT e
#: EN: o relatorio, que pode estar em outro idioma que o do resumo, escolhe o seu). Ler com
#: `resumo_parse.avisos_do_modelo`.
MARCADOR_AVISO_MODELO = "[AVISO-MODELO]"


def anexar_bloco_modelo(pasta: str, titulo: Tuple[str, str],
                        itens: List[Tuple[str, str, str]], *, aviso: bool) -> None:
    """Anexa um bloco (avisos ou registros) ao resumo_modelo.txt/.json e ao model_card.md.

    `itens` = [(codigo, texto_pt, texto_en)]. Com `aviso=True` cada item vira uma linha
    `[AVISO-MODELO] codigo PT=... EN=...` no resumo canonico (lida por `avisos_do_modelo`, que os
    relatorios PDF/DOCX/XLSX usam) e um paragrafo `[AVISO]` no resumo legivel, no idioma da sessao.
    Sem itens, nao faz nada. Append-only, como os outros blocos: o resumo ja foi gravado."""
    if not itens:
        return
    import textwrap
    from guaraci.idioma_relatorio import idioma, t as T
    en = idioma() == "en"
    tit = titulo[1] if en else titulo[0]
    barra = "=" * 60
    txt: List[str] = ["", barra, f"  {tit.upper()}", barra]
    canon: List[str] = ["", barra, f"  {titulo[0].upper()}", barra]
    for codigo, pt, ing in itens:
        corpo = ing if en else pt
        marca = "[WARNING]" if (aviso and en) else ("[AVISO]" if aviso else "-")
        linhas = textwrap.wrap(corpo, width=74)
        txt.append(f"  {marca} {linhas[0]}")
        txt += [f"      {x}" for x in linhas[1:]]
        if aviso:
            canon.append(f"  {MARCADOR_AVISO_MODELO} {codigo} PT={' '.join(pt.split())} EN={' '.join(ing.split())}")
        else:
            canon.append(f"  - {' '.join(pt.split())}")
    try:
        with open(os.path.join(pasta, "resumo_modelo.txt"), "a", encoding="utf-8") as f:
            f.write("\n".join(txt) + "\n")
        _gravar_canonico(pasta, "\n".join(canon) + "\n", anexar=True)
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar '{titulo[0]}' ao resumo: {e}")
    cartao = os.path.join(pasta, "model_card.md")
    if os.path.isfile(cartao):
        md = ["", f"## {tit}", ""] + [f"- {'**' + T('Aviso', 'Warning') + ':** ' if aviso else ''}"
                                      f"{' '.join((ing if en else pt).split())}" for _c, pt, ing in itens]
        try:
            with open(cartao, "a", encoding="utf-8") as f:
                f.write("\n".join(md) + "\n")
        except OSError as e:
            print(f"  [AVISO] Nao foi possivel anexar '{titulo[0]}' ao model card: {e}")


def _texto(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import t as _t
    return _t(pt, en)


def _origem_erro(fom: Dict[str, Any], lang: str) -> str:
    """Diz de onde veio o erro de concentracao que entrou no LOD."""
    informado = float(fom.get("erro_referencia") or 0.0)
    if informado > 0:
        return (f"erro de referencia informado: {informado:.3g}" if lang == "pt"
                else f"stated reference error: {informado:.3g}")
    usado = float(fom.get("erro_concentracao_usado", float("nan")))
    if not np.isfinite(usado):
        return "erro de referencia: nao informado" if lang == "pt" else "reference error: not stated"
    return (f"erro de referencia nao informado; usado o RMSEC: {usado:.3g}" if lang == "pt"
            else f"reference error not stated; RMSEC used: {usado:.3g}")


def ressalva_lod(lod: Any, *erros: Any, lang: Optional[str] = None) -> Optional[str]:
    """Frase de ressalva quando o LOD fica abaixo do erro de predicao (RMSECV, RMSEP ou RMSEP do holdout):
    o modelo nao distingue teores menores que o proprio erro, entao esse LOD nao pode ser citado. None se nao ha' caso."""
    def _f(v: Any) -> float:
        try:
            x = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return x if np.isfinite(x) else float("nan")
    validos = [e for e in (_f(v) for v in erros) if not np.isnan(e)]
    if np.isnan(_f(lod)) or not validos or _f(lod) >= max(validos):
        return None
    from guaraci.idioma_relatorio import t as _t
    return _t(f"LOD {_f(lod):.3g} abaixo do erro de predicao ({max(validos):.3g}): nao o cite como limite de deteccao.",
              f"LOD {_f(lod):.3g} is below the prediction error ({max(validos):.3g}): do not cite it as a detection limit.",
              lang)


def append_regression_summary(
        pasta: str,
        pooled: Optional[Dict[str, object]] = None,
        tabela_especie: Optional[List[Dict[str, object]]] = None,
        fom_pooled: Optional[Dict[str, float]] = None,
        holdout: Optional[Dict[str, Any]] = None) -> None:
    """Anexa o bloco de regressao PLS (com figuras de merito analiticas de
    Valderrama, Braga & Poppi 2009) ao resumo_modelo.txt.

    Motivacao: LOD/LOQ/SEN/SEL/gamma so eram impressos no console/log; agora
    tambem entram no resumo persistido (que a aba Relatorios do app captura).
    E append-only DE PROPOSITO: a regressao roda depois de o resumo ser gravado
    a 1a vez em executar(), e reordenar esse orquestrador seria arriscado.
    """

    def _fmt(v: object, nd: int = 3, suf: str = "") -> str:
        try:
            fv = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "n/a"
        return f"{fv:.{nd}f}{suf}" if np.isfinite(fv) else "n/a"

    def _fmtg(v: object) -> str:
        """Algarismos significativos (SEN e delta_x ficam em 1e-4 com derivada: '0.000' escondia o valor)."""
        try:
            fv = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "n/a"
        return f"{fv:.3g}" if np.isfinite(fv) else "n/a"

    linhas: List[str] = [
        "", "=" * 60,
        "  PLS Regression — Analytical Figures of Merit",
        "  (Valderrama, Braga & Poppi, 2009, Quim. Nova 32(5):1278-1287)",
        "=" * 60,
    ]
    if pooled is not None:
        linhas.append("")
        linhas.append("  Pooled metrics:")
        linhas.append(f"    R2cal .....: {_fmt(pooled.get('r2c'), 4)}")
        linhas.append(f"    R2val .....: {_fmt(pooled.get('r2v'), 4)}")
        linhas.append(f"    RMSEC .....: {_fmt(pooled.get('rmsec'))}")
        linhas.append(f"    RMSECV ....: {_fmt(pooled.get('rmsecv'))}")
        if pooled.get('r2cv') is not None:
            linhas.append(f"    R2cv ......: {_fmt(pooled.get('r2cv'), 4)}")
        linhas.append(f"    RMSEP .....: {_fmt(pooled.get('rmsep'))}")
        if pooled.get('bias') is not None:
            linhas.append(f"    Bias ......: {_fmt(pooled.get('bias'), 4)}")
        linhas.append("    (RMSEP acima = validacao INTERNA: split 70/30 dos dados de")
        linhas.append("     treino, n pequeno; nao e' o numero publicavel.)")
        if holdout is not None:
            _fraco = motivo_teste_nao_publicavel(holdout, pooled.get('r2cv'))
            linhas.append(
                f"    RMSEP (holdout) : {_fmt(holdout.get('rmsep'))}"
                f"   n={holdout.get('n')}  R2={_fmt(holdout.get('r2'), 3)}  "
                f"bias={_fmt(holdout.get('bias'), 3)}"
                + ("" if _fraco else "   <- numero publicavel"))
            if holdout.get("n_amostras") is not None:
                linhas.append(f"      {_texto('Amostras fisicas no teste', 'Physical samples in the test set')}: "
                              f"{holdout['n_amostras']}  "
                              + _texto("(n acima conta espectros)", "(n above counts spectra)"))
            if _fraco:
                from guaraci.idioma_relatorio import t as _t
                _rot = _t("NAO PUBLICAVEL", "NOT PUBLISHABLE")
                linhas.append(f"      [{_rot}] {_fraco}")
            _alerta = alerta_holdout_regressao(holdout, pooled.get('rmsecv'))
            if _alerta:
                linhas.append(f"      [{'ALERT' if _alerta.startswith('THE') else 'ALERTA'}] {_alerta}")
            if holdout.get('n_sem_modelo'):
                linhas.append(
                    f"      ({holdout['n_sem_modelo']} amostra(s) do holdout "
                    f"sem modelo de regressao para a classe atribuida)")
        # RPD/RER com a faixa de uso ao lado: um RPD nu vira alegacao
        # exagerada em texto (Williams 2014; AACC 39-00.01).
        if pooled.get('rpd') is not None:
            linhas.append(f"    SEP .......: {_fmt(pooled.get('sep'), 3)}")
            if holdout is not None and holdout.get("rpd") is not None:
                _nao = motivo_teste_nao_publicavel(holdout, pooled.get('r2cv'))
                linhas.append(f"    RPD (holdout) : {_fmt(holdout.get('rpd'), 2)}"
                              + (_texto("  (NAO publicavel)", "  (NOT publishable)") if _nao else ""))
            linhas.append(f"    RPD .......: {_fmt(pooled.get('rpd'), 2)}"
                          f"  ({pooled.get('rpd_faixa', '-')})")
            linhas.append("      " + _texto(
                "(RPD interno: a mesma divisao que escolheu os VLs; otimista, nao cite)",
                "(internal RPD: the same split that chose the LVs; optimistic, do not quote)"))
            linhas.append(f"    RER .......: {_fmt(pooled.get('rer'), 1)}")
        if pooled.get('dmody_crit') is not None:
            linhas.append(f"    DModY critico (SIMCA): "
                          f"{_fmt(pooled.get('dmody_crit'), 3)}")
            linhas.append(f"    Amostras fora do DModY: "
                          f"{pooled.get('n_fora_do_dmody', 'n/a')}")
    if tabela_especie:
        linhas.append("")
        linhas.append("  Per-species figures of merit:")
        hdr = (f"    {'Species':<18s} {'LVs':>3s} {'RMSEP':>7s} {'R2val':>6s} "
               f"{'LOD':>7s} {'LOQ':>7s} {'SEN':>7s} {'SEL':>6s}")
        linhas.append(hdr)
        linhas.append("    " + "-" * (len(hdr) - 4))
        for t in tabela_especie:
            linhas.append(
                f"    {str(t.get('especie', ''))[:18]:<18s} "
                f"{int(t.get('n_lv', 0) or 0):>3d} "  # type: ignore[call-overload]
                # ^ t: Dict[str, object]; .get() devolve object, sem
                # overload de int() compativel -- typing solto de proposito
                # (dado heterogeneo por especie), nao vale apertar aqui.
                f"{_fmt(t.get('rmsep'), 2):>7s} {_fmt(t.get('r2val'), 3):>6s} "
                f"{_fmt(t.get('lod'), 2):>7s} {_fmt(t.get('loq'), 2):>7s} "
                f"{_fmtg(t.get('sensibilidade')):>7s} "
                f"{_fmt(t.get('seletividade_media'), 3):>6s}")
            # Bloco 12: LOD/LOQ nunca isolado -- IC do ruido (construcao do GUARACI,
            # ver chemometric_stats.regression_figures_of_merit) +
            # faixa/desvio-padrao do conjunto de VALIDACAO logo abaixo.
            _lod = t.get("lod")
            if t.get("lod_ic_baixo") is not None and isinstance(_lod, (int, float, np.number)) \
                    and np.isfinite(_lod):
                _conf = t.get("lod_ic_confianca")
                _conf_txt = f"{_conf * 100:.0f}%" if _conf is not None else "?"  # type: ignore[operator]
                linhas.append(
                    f"      IC({_conf_txt}): LOD "
                    f"[{_fmt(t.get('lod_ic_baixo'), 2)}-"
                    f"{_fmt(t.get('lod_ic_alto'), 2)}]  "
                    f"LOQ [{_fmt(t.get('loq_ic_baixo'), 2)}-"
                    f"{_fmt(t.get('loq_ic_alto'), 2)}]  |  "
                    f"validacao: [{_fmt(t.get('validacao_teor_min'), 2)}, "
                    f"{_fmt(t.get('validacao_teor_max'), 2)}] "
                    f"DP={_fmt(t.get('validacao_teor_dp'), 2)}")
                linhas.append("      " + _texto(
                    f"Faixa do LOD conforme o fundo: {_fmt(t.get('lod_min'), 2)} a {_fmt(t.get('lod'), 2)}; "
                    f"{_origem_erro(t, 'pt')}",
                    f"LOD range over sample background: {_fmt(t.get('lod_min'), 2)} to {_fmt(t.get('lod'), 2)}; "
                    f"{_origem_erro(t, 'en')}"))
            _motivo = motivo_sem_lod(t.get("lod"), t.get("r2cv"))
            if _motivo:
                linhas.append(f"      [!] LOD/LOQ {_motivo}")
            _ressalva = ressalva_lod(t.get("lod"), t.get("rmsecv"), t.get("rmsep"))
            if _ressalva:
                linhas.append(f"      [!] {_ressalva}")
            # T1 (rodada multiagente 2026-09-10, Passo 202): margem de
            # predicao conforme por especie (conformal.conformal_margin_
            # regression) -- so' reporta numero quando alcancavel; senao
            # diz explicitamente por que nao (NAO_VALIDADO, mesma
            # disciplina do IC de LOD/LOQ acima).
            if t.get("conformal_alcancavel") is True:
                linhas.append(
                    f"      Intervalo de predicao (conforme, 95%): "
                    f"+/-{_fmt(t.get('conformal_margem'), 2)} "
                    f"({t.get('conformal_n_grupos')} grupos de validacao)")
            elif t.get("conformal_alcancavel") is False:
                linhas.append(
                    f"      Intervalo de predicao: NAO_VALIDADO "
                    f"({t.get('conformal_n_grupos')} grupo(s) de validacao, "
                    f"minimo 19 p/ alpha=0.05)")
    if fom_pooled is not None:
        linhas.append("")
        linhas.append("  Figures of merit (single pooled model):")
        linhas.append(f"    LOD .......: {_fmt(fom_pooled.get('lod'), 2)}")
        linhas.append(f"    LOQ .......: {_fmt(fom_pooled.get('loq'), 2)}")
        _motivo = motivo_sem_lod(fom_pooled.get("lod"), (pooled or {}).get("r2cv"))
        if _motivo:
            linhas.append(f"    [!] LOD/LOQ {_motivo}")
        else:
            linhas.append("    " + _texto(f"LOD minimo: {_fmt(fom_pooled.get('lod_min'), 2)}  ({_origem_erro(fom_pooled, 'pt')})",
                                          f"Lower LOD: {_fmt(fom_pooled.get('lod_min'), 2)}  ({_origem_erro(fom_pooled, 'en')})"))
        linhas.append(f"    SEN .......: {_fmtg(fom_pooled.get('sensibilidade'))}")
        linhas.append(f"    gamma .....: {_fmt(fom_pooled.get('sensibilidade_analitica'), 2)}")
        linhas.append(f"    SEL .......: {_fmt(fom_pooled.get('seletividade_media'), 3)}")
        linhas.append(f"    delta_x ...: {_fmtg(fom_pooled.get('delta_x_ruido'))}")
        _ressalva = ressalva_lod(fom_pooled.get("lod"), (pooled or {}).get("rmsecv"), (pooled or {}).get("rmsep"),
                                 (holdout or {}).get("rmsep"))
        if _ressalva:
            linhas.append(f"    [!] {_ressalva}")
    linhas.append("")
    linhas.append("  LOD, LOQ, RMSEP and the validation range are in the unit of the reference concentration.")
    linhas.append("  Note: LOD/LOQ/SEN require physical replicates (mae_id) to")
    linhas.append("  estimate instrumental noise; 'n/a' means none available.")

    _anexar_ao_resumo(pasta, linhas, "regressao")
    _gravar_figuras_de_merito_csv(pasta, pooled, tabela_especie, fom_pooled, holdout)


#: colunas de `Tables/regressao_figuras_de_merito.csv` (uma linha por modelo)
COLUNAS_MERITO = ("modelo", "n_lv", "n_cal", "n_val", "rmsec", "rmsecv", "rmsep", "r2cal", "r2val", "r2cv", "bias",
                  "sep", "rpd", "rpd_cv", "rer", "lod", "loq", "sensibilidade", "sensibilidade_analitica",
                  "seletividade_media", "delta_x_ruido", "rmsep_holdout", "r2_holdout", "n_holdout",
                  "sep_holdout", "rpd_holdout", "rer_holdout",
                  "sinal_por_1pct", "ruido_replicas", "razao_sinal_ruido", "n_misturas_suspeitas",
                  "rmsecv_ic_baixo", "rmsecv_ic_alto", "rmsep_holdout_ic_baixo", "rmsep_holdout_ic_alto",
                  "selecao_melhor", "rmsecv_selecao", "rmsecv_full_aninhado", "faixa_selecao")


def _gravar_figuras_de_merito_csv(pasta_relatorios: str, pooled: Optional[Dict[str, object]],
                                  tabela_especie: Optional[List[Dict[str, object]]],
                                  fom_pooled: Optional[Dict[str, float]], holdout: Optional[Dict[str, Any]]) -> None:
    """Grava `Tables/regressao_figuras_de_merito.csv`: as mesmas figuras de merito do resumo, em tabela
    (o texto do resumo nao serve para montar uma tabela de artigo sem copiar a mao).

    Um modelo unico (pooled) ou uma linha por especie. Numero ausente vira vazio, nunca 0."""
    import csv
    import os

    def _n(v: object) -> Any:
        try:
            f = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return ""
        return f if np.isfinite(f) else ""

    linhas: List[Dict[str, Any]] = []
    if pooled is not None:
        ho: Any = pooled.get("holdout") or holdout or {}
        sel: Any = pooled.get("selecao") or {}
        fom = fom_pooled or {}
        linhas.append({
            "modelo": "pooled", "n_lv": pooled.get("n_lv", ""), "n_cal": pooled.get("n_cal", ""),
            "n_val": pooled.get("n_val", ""), "rmsec": _n(pooled.get("rmsec")), "rmsecv": _n(pooled.get("rmsecv")),
            "rmsep": _n(pooled.get("rmsep")), "r2cal": _n(pooled.get("r2c")), "r2val": _n(pooled.get("r2v")),
            "r2cv": _n(pooled.get("r2cv")), "bias": _n(pooled.get("bias")), "sep": _n(pooled.get("sep")),
            "rpd": _n(pooled.get("rpd")), "rpd_cv": _n(pooled.get("rpd_cv")), "rer": _n(pooled.get("rer")),
            "sinal_por_1pct": _n(pooled.get("sinal_por_1pct")), "ruido_replicas": _n(pooled.get("ruido_replicas")),
            "razao_sinal_ruido": _n(pooled.get("razao_sinal_ruido")),
            "n_misturas_suspeitas": pooled.get("n_misturas_suspeitas", ""), "lod": _n(fom.get("lod")),
            **{k: _n(pooled.get(k)) for k in ("rmsecv_ic_baixo", "rmsecv_ic_alto", "rmsep_holdout_ic_baixo", "rmsep_holdout_ic_alto")},
            "loq": _n(fom.get("loq")), "sensibilidade": _n(fom.get("sensibilidade")),
            "sensibilidade_analitica": _n(fom.get("sensibilidade_analitica")),
            "seletividade_media": _n(fom.get("seletividade_media")), "delta_x_ruido": _n(fom.get("delta_x_ruido")),
            "rmsep_holdout": _n(ho.get("rmsep")), "r2_holdout": _n(ho.get("r2")), "n_holdout": ho.get("n", ""),
            "sep_holdout": _n(ho.get("sep")), "rpd_holdout": _n(ho.get("rpd")), "rer_holdout": _n(ho.get("rer")),
            "selecao_melhor": sel.get("melhor", ""),
            "rmsecv_selecao": _n(sel.get("rmsecv_melhor")),
            "rmsecv_full_aninhado": _n(sel.get("rmsecv_full")),
            "faixa_selecao": sel.get("faixa", "")})
    for t in tabela_especie or []:
        linhas.append({
            "modelo": str(t.get("especie", "")), "n_lv": t.get("n_lv", ""), "n_cal": t.get("n_cal", ""),
            "n_val": t.get("n_val", ""), "rmsec": _n(t.get("rmsec")), "rmsecv": _n(t.get("rmsecv")),
            "rmsep": _n(t.get("rmsep")), "r2cal": _n(t.get("r2c")), "r2val": _n(t.get("r2val")),
            "r2cv": _n(t.get("r2cv")), "bias": _n(t.get("bias")), "sep": _n(t.get("sep")), "rpd": _n(t.get("rpd")), "rpd_cv": _n(t.get("rpd_cv")),
            "sinal_por_1pct": _n(t.get("sinal_por_1pct")), "ruido_replicas": _n(t.get("ruido_replicas")),
            "razao_sinal_ruido": _n(t.get("razao_sinal_ruido")),
            "n_misturas_suspeitas": t.get("n_misturas_suspeitas", ""),
            **{k: _n(t.get(k)) for k in ("rmsecv_ic_baixo", "rmsecv_ic_alto", "rmsep_holdout_ic_baixo", "rmsep_holdout_ic_alto")},
            "rer": _n(t.get("rer")), "lod": _n(t.get("lod")), "loq": _n(t.get("loq")),
            "sensibilidade": _n(t.get("sensibilidade")),
            "sensibilidade_analitica": _n(t.get("sensibilidade_analitica")),
            "seletividade_media": _n(t.get("seletividade_media")), "delta_x_ruido": _n(t.get("delta_x_ruido")),
            "rmsep_holdout": "", "r2_holdout": "", "n_holdout": "", "sep_holdout": "", "rpd_holdout": "",
            "rer_holdout": "", "selecao_melhor": "", "rmsecv_selecao": "", "rmsecv_full_aninhado": "",
            "faixa_selecao": ""})
    if not linhas:
        return
    from guaraci.config import NOME_TABELAS, pasta_execucao
    pasta_tab = pasta_execucao(os.path.dirname(os.path.abspath(pasta_relatorios)), NOME_TABELAS)
    try:
        os.makedirs(pasta_tab, exist_ok=True)
        with open(os.path.join(pasta_tab, "regressao_figuras_de_merito.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(COLUNAS_MERITO))
            w.writeheader()
            w.writerows(map(_ps.registro, linhas))
    except OSError as e:
        print(f"  [AVISO] regressao_figuras_de_merito.csv nao gravado: {e}")
    _gravar_misturas_suspeitas_csv(pasta_tab, pooled, tabela_especie)
    _gravar_pca_serie_csv(pasta_tab, pooled)


def _gravar_pca_serie_csv(pasta_tab: str, pooled: Optional[Dict[str, object]]) -> None:
    """Grava `pca_serie.csv`: PC1 de cada espectro numa PCA so' desta serie, com o teor, a mistura (grupo) e o conjunto
    (`modelo` ou `teste` externo). A figura `fig_pca_serie` dos pares le este arquivo."""
    import csv
    import os

    r = pooled.get("pca_serie") if pooled is not None else None
    if not isinstance(r, dict) or not r.get("pc1"):
        return
    try:
        with open(os.path.join(pasta_tab, "pca_serie.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["grupo", "conjunto", "teor", "pc1", "var_pc1", "spearman_pc1_teor"])
            cj = r.get("conjunto") or [""] * len(r["pc1"])
            for g, c, t, p in zip(r["grupo"], cj, r["teor"], r["pc1"]):
                w.writerow(_ps.linha([g, c, f"{float(t):.6g}", f"{float(p):.6g}", f"{float(r['var_pc1']):.4f}",
                            f"{float(r['rho']):.4f}"]))
    except OSError as e:
        print(f"  [AVISO] pca_serie.csv nao gravado: {e}")


def _gravar_misturas_suspeitas_csv(pasta_tab: str, pooled: Optional[Dict[str, object]],
                                   tabela_especie: Optional[List[Dict[str, object]]]) -> None:
    """Grava `misturas_suspeitas.csv` (so' com `misturas_suspeitas: true`): uma linha por mistura, ordenada pelo
    erro absoluto, com o limiar usado e a marca `suspeita`. E' alerta: nada e' excluido do modelo."""
    import csv
    import os

    itens: List[Dict[str, Any]] = []
    fontes: List[Any] = ([("pooled", pooled.get("suspeitas"))] if pooled is not None else [])
    fontes += [(str(t.get("especie", "")), t.get("suspeitas")) for t in tabela_especie or []]
    for modelo, s in fontes:
        if not isinstance(s, dict):
            continue
        for m in s.get("misturas", []):
            itens.append({"modelo": modelo, **m, "limiar": s.get("limiar", "")})
    if not itens:
        return
    try:
        with open(os.path.join(pasta_tab, "misturas_suspeitas.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["modelo", "grupo", "teor", "n_espectros", "erro_medio", "limiar",
                                               "suspeita"])
            w.writeheader()
            w.writerows(map(_ps.registro, itens))
    except OSError as e:
        print(f"  [AVISO] misturas_suspeitas.csv nao gravado: {e}")


def append_heatmap_summary(pasta: str, resultado: Dict[str, object]) -> None:
    """Anexa ao resumo_modelo.txt o balanco do heatmap especie x adulterante
    (R2cv por combinacao). Deixa EXPLICITO quantas combinacoes NAO atingem o
    limiar de aceite -- uma quantificacao que so funciona em parte das
    combinacoes nao deve ser lida como sucesso geral. Append-only pelo mesmo
    motivo de append_regression_summary (roda depois do 1o flush do resumo).
    """
    limiar   = float(resultado.get("limiar_r2", 0.70))   # type: ignore[arg-type]
    n_falhas = int(resultado.get("n_falhas", 0))          # type: ignore[call-overload]
    n_ok     = int(resultado.get("n_ok", 0))              # type: ignore[call-overload]
    n_na     = int(resultado.get("n_na", 0))              # type: ignore[call-overload]
    n_total  = int(resultado.get("n_total", 0))           # type: ignore[call-overload]
    matriz   = resultado.get("matriz", {}) or {}
    linhas: List[str] = [
        "", "=" * 60,
        "  Quantificacao por especie x adulterante (R2cv, group-aware)",
        "=" * 60,
        f"  Limiar de aceite: R2cv >= {limiar:.2f}",
        f"  Combinacoes avaliadas: {n_total} | aprovadas: {n_ok} | "
        f"abaixo do limiar: {n_falhas} | sem dados (n/a): {n_na}",
        f"  >> {n_falhas}/{n_total} combinacoes abaixo de R2cv = {limiar:.2f}",
    ]
    if isinstance(matriz, dict) and matriz:
        abaixo = []
        for (esp, ad), r2 in matriz.items():
            try:
                fr = float(r2)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fr) and fr < limiar:
                abaixo.append(f"    {esp} x {ad}: R2cv={fr:.3f}")
        linhas.append("")
        linhas.append("  Combinacoes abaixo do limiar (nao quantificaveis):")
        linhas.extend(abaixo or
                      ["    (nenhuma — todas as combinacoes com dados passaram)"])
    _anexar_ao_resumo(pasta, linhas, "heatmap")


# =========================================================================
#  Model Card (Mitchell et al. 2019, "Model Cards for Model Reporting",
#  FAT* '19) -- resumo de 1 documento por execucao para uso pretendido,
#  dados, metricas e limitacoes. Montagem a partir de dados JA CALCULADOS
#  (resumo/hardware/config) -- nao introduz ciencia nova, so' organiza o
#  que ja existe no padrao esperado por quem avalia "ferramenta profissional"
#  (ML-ops/auditoria), analogo ao model card do Hugging Face Hub.
# =========================================================================

def _faixa_do_resumo(resumo: Dict[str, Any]) -> Tuple[str, str]:
    """(rotulo, valor) da faixa espectral do resumo, com a unidade que a execucao gravou.

    A chave vem do perfil (`Faixa espectral (nm)`, `... (cm⁻¹)` ou sem unidade); resumos
    antigos usam `Faixa espectral (cm-1)`. Nenhuma unidade e' presumida aqui."""
    for chave, valor in resumo.items():
        if str(chave).startswith("Faixa espectral"):
            return str(chave), str(valor)
    return "Faixa espectral", "-"


def _md_tabela(linhas: List[Tuple[str, str]],
               cabecalho: Optional[Tuple[str, str]] = None) -> str:
    """Monta uma tabela Markdown de 2 colunas (Campo | Valor)."""
    # M-19(a) do parecer de 2026-09-25: varios valores trazem " | " como
    # separador interno ("recomendacao=... | n_amostras=... | veredito=...").
    # Num GFM cada "|" abre uma CELULA: a linha virava 4 colunas sob um
    # cabecalho de 2, e o renderizador DESCARTAVA as extras -- inclusive o
    # status "nao validado". O pipe interno e' escapado: sempre 2 celulas.
    def _esc(t: object) -> str:
        return str(t).replace("|", "\\|").replace("\n", " ")

    if cabecalho is None:
        from guaraci.idioma_relatorio import t as _t
        cabecalho = (_t("Campo", "Field"), _t("Valor", "Value"))
    out = [f"| {cabecalho[0]} | {cabecalho[1]} |", "|---|---|"]
    for k, v in linhas:
        out.append(f"| {_esc(k)} | {_esc(v)} |")
    return "\n".join(out)


def _bloco_amostras_excluidas(cfg: Any, T: Any) -> List[str]:
    """Aviso do model card quando `excluir_amostras` tirou amostras a mao (tela Explorar amostras do web).
    Vazio quando nada foi excluido. Os ids sao `#posicao@impressao` (impressao = hash curto do espectro), nunca nomes de arquivo."""
    info = getattr(cfg, "exclusao_amostras_info", None) or {}
    ids = list(info.get("ids") or [])
    if not ids:
        return []
    lista = ", ".join(ids[:30]) + (" ..." if len(ids) > 30 else "")
    return [
        T("> ## ⚠️ AMOSTRAS EXCLUIDAS A MAO", "> ## ⚠️ SAMPLES EXCLUDED BY HAND"),
        ">",
        T(f"> {len(ids)} de {info.get('n_total', '?')} espectros sairam da analise antes da particao "
          f"(`excluir_amostras`): {lista}. Motivo declarado: {info.get('motivo', '-')}.",
          f"> {len(ids)} of {info.get('n_total', '?')} spectra left the analysis before the split "
          f"(`excluir_amostras`): {lista}. Stated reason: {info.get('motivo', '-')}."),
        ">",
        T("> Excluir amostras depois de ver um resultado e' risco de vies de selecao: as metricas abaixo valem para "
          "o conjunto que sobrou, e quem le precisa saber quando e por que a exclusao foi feita.",
          "> Excluding samples after seeing a result risks selection bias: the metrics below hold for the remaining "
          "set, and readers need to know when and why the exclusion was made."),
        "",
    ]


def generate_pca_model_card(pasta: str, cfg: "Config", resumo: Dict[str, object],
                            hw: Dict[str, Any], classes_unicas: np.ndarray) -> None:
    """`model_card.md` de uma execucao so' de PCA: descreve a exploracao, sem algoritmo supervisionado,
    metricas de desempenho ou uso preditivo."""
    from guaraci import idioma_relatorio as _i18n
    from guaraci.perfil_matriz import cfg_profile
    lang = _i18n.idioma()

    def T(pt: str, en: str) -> str:
        return _i18n.t(pt, en, lang)

    def R(chave: str) -> str:
        return _i18n.rotulo_linha_resumo(chave, lang).strip()

    perfil = cfg_profile(cfg)
    voc = _i18n.vocabulario(perfil.vocabulario, lang)
    matriz = re.sub(r"^(a|o|as|os|the)\s+", "", voc["matriz"].strip(), flags=re.IGNORECASE)
    faixa_rot, faixa_val = _faixa_do_resumo(resumo)
    if lang == "en":
        faixa_rot = faixa_rot.replace("Faixa espectral", "Spectral range")
    linhas: List[str] = [
        f"# Model Card -- GUARACI v{__version__}",
        "",
        T(f"*Gerado automaticamente em {datetime.now():%Y-%m-%d %H:%M}. Descreve UMA execucao exploratoria "
          "(PCA); nao ha' modelo preditivo nesta pasta.*",
          f"*Generated automatically on {datetime.now():%Y-%m-%d %H:%M}. Describes ONE exploratory run (PCA); "
          "there is no predictive model in this folder.*"),
        "",
    ]
    if cfg.mode == "sintetico":
        linhas += [f"> ## ⚠️ {T('EXECUTADO COM', 'RUN ON')} "
                   f"{T(MARCADOR_DADOS_SINTETICOS, MARCADOR_DADOS_SINTETICOS_EN)}",
                   ">",
                   T("> Espectros gerados pelo programa, nao medidos. Use apenas para testar o funcionamento.",
                     "> Spectra generated by the program, not measured. Use only to check that it runs."),
                   ""]
    linhas += _bloco_amostras_excluidas(cfg, T)
    achados = resumo.get("auditoria_delineamento")
    achados = [a for a in achados if isinstance(a, dict)] if isinstance(achados, list) else []
    criticos = [a for a in achados if a.get("severidade") == "critico"]
    linhas += [T(MARCADOR_LEIA_PRIMEIRO, MARCADOR_LEIA_PRIMEIRO_EN), ""]
    if criticos:
        linhas += [T(f"**{len(criticos)} problema(s) CRITICO(s) no delineamento — resolva antes de concluir:**",
                     f"**{len(criticos)} CRITICAL design problem(s) — fix before concluding anything:**"), ""]
        linhas += [f"- **`{a['nome']}`**: {_i18n.achado(a['mensagem'], lang)}" for a in criticos]
    else:
        linhas += [T("Nenhum problema critico de delineamento detectado.", "No critical design problem detected.")]
    linhas += [
        "",
        T("## 1. Detalhes da analise", "## 1. Analysis details"),
        "",
        _md_tabela([
            (T("Versao", "Version"), __version__),
            (T("Tipo de analise", "Analysis type"), T("Exploratoria (nao supervisionada)",
                                                      "Exploratory (unsupervised)")),
            (T("Algoritmo", "Algorithm"), T("PCA (analise de componentes principais)",
                                            "PCA (Principal Component Analysis)")),
            (T("Pre-processamento", "Pre-processing"),
             _i18n.preprocessamento(resumo.get("Pre-processamento", "-"), lang)),
            (T("Perfil de tecnica", "Technique profile"), _perfil_txt(perfil, lang)),
            (T("Matriz", "Matrix"), matriz),
            (faixa_rot, faixa_val),
            *([(T("Saturacao do detector", "Detector saturation"), str(resumo["Saturacao do detector"]))]
              if resumo.get("Saturacao do detector") else []),
            (T("Tag de execucao", "Run tag"), str(resumo.get("Tag", "-"))),
            (T("Licenca", "License"), "GPL-3.0-or-later"),
            (T("Repositorio", "Repository"), REPO_URL.split("://", 1)[1]),
        ]),
        "",
        T("## 2. Uso pretendido", "## 2. Intended use"),
        "",
        T("Ver como as amostras se distribuem, quais variaveis explicam essa distribuicao e quais amostras "
          "destoam. Nao serve para classificar, autenticar ou quantificar amostras novas.",
          "To see how samples spread, which variables explain that spread and which samples stand out. It "
          "cannot classify, authenticate or quantify new samples."),
        "",
        T("## 3. Resultado da PCA", "## 3. PCA results"),
        "",
        _md_tabela([(R(k), f"{v:.4g}" if isinstance(v, float) else str(v)) for k, v in resumo.items()
                    if k.startswith(("PCs ", "Variancia ", "Hotelling", "Q-residual", "N outliers"))]),
        "",
        T("## 4. Dados", "## 4. Data"),
        "",
        _md_tabela([(T("Classes/especies", "Classes/species"), ", ".join(str(c) for c in classes_unicas))]
                   + [(R(k), str(resumo.get(k, "-")))
                      for k in ("Total samples", "Total variables", "Total classes", "NaN integrity",
                                "Integridade Inf", "Constant variables", "Exact duplicates")]),
    ]
    if achados:
        icone = ({"ok": "OK", "aviso": "WARNING", "critico": "CRITICAL", "silenciado": "SILENCED"}
                 if lang == "en" else
                 {"ok": "OK", "aviso": "AVISO", "critico": "CRITICO", "silenciado": "SILENCIADO"})
        linhas += ["", T("## Auditoria de Delineamento", "## Design Audit"), "",
                   _md_tabela([(f"`{a['nome']}`",
                                f"[{icone.get(a['severidade'], a['severidade'].upper())}] "
                                f"{_i18n.achado(a['mensagem'], lang)}") for a in achados],
                              cabecalho=(T("Checagem", "Check"), T("Resultado", "Result")))]
    linhas += ["", T("## Ressalvas", "## Caveats"), ""]
    for titulo, nota in (_NOTAS_PCA if lang == "en" else _NOTAS_PCA_PT):
        linhas.append(f"- **{titulo}:** {nota}")
    ef = resumo.get("parametros_efetivos")
    if isinstance(ef, dict) and ef:
        linhas += ["", T("## Parametros efetivos desta execucao", "## Effective parameters of this run"), "",
                   _md_tabela([(f"`{k}`", _valor_parametro(v, lang)) for k, v in ef.items()
                               if k != "ajustes_hardware"],
                              cabecalho=(T("Parametro", "Parameter"), T("Valor", "Value")))]
    with open(os.path.join(pasta, "model_card.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")


def generate_model_card(pasta: str, cfg: "Config", resumo: Dict[str, object],
                      hw: Dict[str, Any], classes_unicas: np.ndarray) -> None:
    """Gera `model_card.md` (secoes de Mitchell et al. 2019, adaptado a um
    pipeline quimiometrico de autenticacao/quantificacao). Escrito no MESMO
    ponto de `save_model_summary` -- reaproveita o dict `resumo` inteiro,
    ja com todas as metricas/diagnosticos/integridade de dados calculados,
    em vez de recalcular ou receber duzias de parametros separados.

    Um idioma so' (`idioma_relatorio.idioma()`, o da sessao): rotulos do
    resumo, valores curtos e mensagens da auditoria passam por
    `idioma_relatorio` -- antes o card em PT trazia "Total samples",
    "Accuracy (CV)" etc. no meio.

    Regressao (N2/N3) e' um addendum ANEXADO depois (mesmo padrao de
    `append_regression_summary`), pois so' fica disponivel mais tarde em
    executar() -- ver `append_regression_model_card`.
    """
    resumo = _sem_metricas_de_uma_classe(resumo)
    from guaraci import idioma_relatorio as _i18n
    lang = _i18n.idioma()

    def T(pt: str, en: str) -> str:
        return _i18n.t(pt, en, lang)

    def R(chave: str) -> str:
        return _i18n.rotulo_resumo(chave, lang)

    so_teor = resumo.get("Method") == "PLS-R"   # quantificacao de um material: nao ha' classificacao a descrever
    nivel = "N3" if so_teor else cfg.level
    nivel_nome = T(_NIVEL_NOME.get(nivel, nivel), _NIVEL_NOME_EN.get(nivel, nivel))
    agora = datetime.now().strftime("%Y-%m-%d %H:%M")

    # A matriz e o vocabulario vem do PERFIL (guaraci/perfis_matriz/*.yaml),
    # nunca do codigo: o texto anterior afirmava o dominio de origem em
    # qualquer execucao -- inclusive rodando sobre outra matriz (medido na
    # auditoria mestre de 2026-08-17). Um model card que declara a matriz
    # errada e' pior que um sem matriz nenhuma.
    from guaraci.perfil_matriz import cfg_profile
    perfil = cfg_profile(cfg)
    voc = _i18n.vocabulario(perfil.vocabulario, lang)
    if lang == "en":
        uso_pretendido = {
            "N1": (f"Identification of the {voc['classe']} in {voc['matriz']} from the "
                   "spectrum (multiclass classification by PLS-DA)."),
            "N2": (f"Authentication PER {voc['classe'].upper()} ({voc['conforme']} vs. "
                   f"{voc['nao_conforme']}) by one-class DD-SIMCA, in {voc['matriz']}."),
            "N3": (f"Quantification of {voc['alvo']} in {voc['matriz']}, calibrated "
                   f"separately per {voc['classe']} (PLS-R)."),
        }.get(nivel, "Chemometric analysis of spectral data.")
    else:
        # contrair(): o vocabulario traz o artigo ("o teor...", "a matriz...") e
        # "de o teor ... em a matriz" saia literal no card.
        uso_pretendido = _i18n.contrair({
            "N1": (f"Identificacao de {voc['classe']} em {voc['matriz']} a partir do "
                   "espectro (classificacao multiclasse via PLS-DA)."),
            "N2": (f"Autenticacao POR {voc['classe'].upper()} ({voc['conforme']} vs. "
                   f"{voc['nao_conforme']}) via DD-SIMCA one-class, em {voc['matriz']}."),
            "N3": (f"Quantificacao de {voc['alvo']} em {voc['matriz']}, calibrada "
                   f"separadamente por {voc['classe']} (PLS-R)."),
        }.get(nivel, "Analise quimiometrica de dados espectrais."))

    linhas: List[str] = [
        f"# Model Card -- GUARACI v{__version__}",   # nome do formato (Mitchell et al. 2019)
        "",
        T(f"*Gerado automaticamente em {agora}. Este documento descreve os "
          "artefatos de UMA execucao do pipeline; regenere a cada novo "
          "conjunto de dados ou configuracao.*",
          f"*Generated automatically on {agora}. This document describes the "
          "artefacts of ONE pipeline run; regenerate it for every new dataset "
          "or configuration.*"),
        "",
    ]
    # Passo 57 (achado na revisao com o usuario): dados sinteticos
    # (`dados_io.generate_synthetic_data`) tem sinal construido com uma
    # banda marcadora limpa por classe -- metricas quase perfeitas
    # (accuracy/balanced accuracy/kappa = 1,0000) sao ESPERADAS nesse
    # regime, nao evidencia de desempenho. Sem esta marca, um exemplo
    # sintetico e' indistinguivel de um resultado real no documento --
    # exatamente o tipo de "metrica perfeita sem contexto" que ja foi
    # achado de auditoria grave quando apareceu em dataset real. Primeiro
    # aviso do documento (antes ate' do grouping_guarantee).
    if cfg.mode == "sintetico":
        linhas += [
            f"> ## ⚠️ {T('EXECUTADO COM', 'RUN ON')} "
            f"{T(MARCADOR_DADOS_SINTETICOS, MARCADOR_DADOS_SINTETICOS_EN)}",
            ">",
            T("> Esta execucao usou o gerador sintetico "
              "(`dados_io.generate_synthetic_data`), nao espectros reais "
              "medidos. O sinal de cada classe/adulterante e' construido com "
              "uma banda marcadora limpa -- metricas perfeitas ou quase "
              "perfeitas (acuracia, acuracia balanceada, kappa = 1,0000) sao "
              "ESPERADAS neste regime e NAO indicam desempenho real do "
              "metodo. Use apenas para verificar que o pipeline roda de "
              "ponta a ponta; nunca cite estes numeros como evidencia de "
              "desempenho em dado real.",
              "> This run used the synthetic generator "
              "(`dados_io.generate_synthetic_data`), not real measured "
              "spectra. The signal of each class/adulterant is built with a "
              "clean marker band -- perfect or near-perfect metrics "
              "(accuracy, balanced accuracy, kappa = 1.0000) are EXPECTED in "
              "this regime and do NOT show real performance of the method. "
              "Use it only to check that the pipeline runs end to end; never "
              "cite these numbers as evidence of performance on real data."),
            "",
        ]
    _mr = getattr(cfg, "multielementar_resumo", None) or {}
    if cfg.mode == "multielementar":
        _anova = _mr.get("anova", {})
        _sens = _mr.get("sensibilidade_censura", {})
        _ses = _mr.get("efeito_de_sessao", {})
        _muda = (T("MUDA", "CHANGES") if _sens.get("muda") else
                 (T("nao muda", "does not change") if _sens.get("muda") is False
                  else T("nao pode ser comparada", "cannot be compared")))
        linhas += [
            f"> ## ⚠️ {T(MARCADOR_MULTIELEMENTAR, MARCADOR_MULTIELEMENTAR_EN)}",
            ">",
            f"> {_mr.get('selo', T('em validacao', 'under validation'))}.",
            T(f"> Unidade: {_mr.get('unidade', '?')}. Censura: politica "
              f"'{_mr.get('politica_censura', '?')}', limiar {_mr.get('limiar_censura', '?')}, "
              f"LOD/{_mr.get('divisor_lod', '?')}; transformacao: {_mr.get('transformacao', '?')}.",
              f"> Unit: {_mr.get('unidade', '?')}. Censoring: policy "
              f"'{_mr.get('politica_censura', '?')}', threshold {_mr.get('limiar_censura', '?')}, "
              f"LOD/{_mr.get('divisor_lod', '?')}; transformation: {_mr.get('transformacao', '?')}."),
            T(f"> Elementos modelados: {len(_mr.get('elementos_modelados', []))}; excluidos por "
              f"censura: {_mr.get('elementos_excluidos') or 'nenhum'}.",
              f"> Modelled elements: {len(_mr.get('elementos_modelados', []))}; excluded by "
              f"censoring: {_mr.get('elementos_excluidos') or 'none'}."),
            T(f"> ANOVA por elemento sobre a unidade independente ({_anova.get('correcao', '?')}): "
              f"{len(_anova.get('elementos_com_diferenca_entre_grupos', []))} elemento(s) com "
              f"diferenca entre grupos (FDR < {_anova.get('alpha', '?')}). Tabelas: ",
              f"> ANOVA per element on the independent unit ({_anova.get('correcao', '?')}): "
              f"{len(_anova.get('elementos_com_diferenca_entre_grupos', []))} element(s) with a "
              f"difference between groups (FDR < {_anova.get('alpha', '?')}). Tables: ")
            + "`Tabelas/multielementar_anova_por_elemento.csv`, `Tabelas/multielementar_comparacoes.csv`; "
            + T("detalhe: ", "detail: ") + "`Relatorios/multielementar.json`.",
            T(f"> Sensibilidade da censura (as duas politicas): a conclusao {_muda}",
              f"> Censoring sensitivity (both policies): the conclusion {_muda}")
            + (f": {sorted(_sens.get('diferencas', {}))}" if _sens.get("muda") else "") + ".",
            T("> Efeito de sessao (QC): ", "> Session effect (QC): ")
            + (str(_ses.get("elementos_com_efeito_de_sessao")) if _ses.get("testado") else
               T("nao testado -- ", "not tested -- ") + str(_ses.get("motivo", ""))) + ".",
            "",
        ]
    _marca_agr = T(MARCADOR_GARANTIA_AGRUPAMENTO, MARCADOR_GARANTIA_AGRUPAMENTO_EN)
    if cfg.grouping_guarantee == "medium":
        linhas += [
            f"> ## ⚠️ {_marca_agr}: {T('MEDIA', 'MEDIUM')}",
            ">",
            T("> A validacao foi agrupada pelo grupo que VOCE declarou (coluna ou "
              "arquivo de grupos). O software nao consegue verificar se esses "
              "grupos sao de fato independentes: se replicas ou diluicoes da "
              "mesma sessao/lote receberam grupos diferentes, as metricas sao "
              "otimistas.",
              "> Validation was grouped by the group YOU declared (column or "
              "group file). The software cannot check whether those groups are "
              "really independent: if replicates or dilutions of the same "
              "session/batch got different groups, the metrics are optimistic."),
            "",
        ]
    elif cfg.grouping_guarantee != "high":
        linhas += [
            f"> ## ⚠️ {_marca_agr}: "
            f"{T({'none': 'NENHUMA', 'unknown': 'DESCONHECIDA'}.get(cfg.grouping_guarantee, cfg.grouping_guarantee.upper()), cfg.grouping_guarantee.upper())}",
            ">",
            T("> Sem identificador de grupo (amostra fisica) confiavel: a validacao "
              "caiu em `StratifiedKFold`, sem protecao contra vazamento entre "
              "replicas da mesma amostra. Trate as metricas como exploratorias. "
              "Declare `coluna_grupo` ou `arquivo_grupos` para proteger.",
              "> No reliable group (physical sample) identifier: validation fell "
              "back to `StratifiedKFold`, without protection against leakage "
              "between replicates of the same sample. Treat the metrics as "
              "exploratory. Declare `coluna_grupo` or `arquivo_grupos` to protect it."),
            "",
        ]
    # R5-11: "Leia primeiro" -- os CRITICOS da auditoria no topo, em linguagem
    # simples, em vez de enterrados no meio do documento.
    _aud_lst = resumo.get("auditoria_delineamento")
    _crit = [a for a in (_aud_lst if isinstance(_aud_lst, list) else [])
             if isinstance(a, dict) and a.get("severidade") == "critico"]
    linhas += [T(MARCADOR_LEIA_PRIMEIRO, MARCADOR_LEIA_PRIMEIRO_EN), ""]
    if _crit:
        linhas += [T(f"**{len(_crit)} problema(s) CRITICO(s) no delineamento — nao "
                     "cite as metricas abaixo antes de resolver:**",
                     f"**{len(_crit)} CRITICAL design problem(s) — do not cite the "
                     "metrics below before solving them:**"), ""]
        linhas += [f"- **`{a['nome']}`**: {_i18n.achado(a['mensagem'], lang)}" for a in _crit]
    else:
        linhas += [T("Nenhum problema critico de delineamento detectado. Mesmo assim, "
                     "o numero que vale como desempenho fora da amostra e' o do "
                     "**holdout** (abaixo), nao o da validacao cruzada.",
                     "No critical design problem detected. Even so, the number that "
                     "counts as out-of-sample performance is the **holdout** "
                     "(below), not the cross-validation one.")]
    linhas += [""]
    _faixa_rot, _faixa_val = _faixa_do_resumo(resumo)
    if lang == "en":
        _faixa_rot = _faixa_rot.replace("Faixa espectral", "Spectral range")
    _matriz_txt = re.sub(r"^(a|o|as|os|the)\s+", "", voc["matriz"].strip(), flags=re.IGNORECASE)
    linhas += [
        T("## 1. Detalhes do Modelo", "## 1. Model Details"),
        "",
        _md_tabela([
            (T("Plataforma", "Platform"), T("GUARACI -- Plataforma de Quimiometria",
                                            "GUARACI -- Chemometrics Platform")),
            (T("Versao", "Version"), __version__),
            (T("Tipo de analise", "Analysis type"), f"{nivel} ({nivel_nome})"),
            (T("Algoritmo principal", "Main algorithm"),
             T("PLS-DA (analise discriminante por minimos quadrados parciais)",
               "PLS-DA (Partial Least Squares Discriminant Analysis)") if nivel != "N3" else
             T("PLS-DA + PLS-R por especie", "PLS-DA + PLS-R per species") if not so_teor else
             T("PLS-R (regressao por minimos quadrados parciais)", "PLS-R (partial least squares regression)")),
            (T("Pre-processamento", "Pre-processing"),
             _i18n.preprocessamento(resumo.get("Pre-processamento", "-"), lang)),
            (T("Perfil de tecnica", "Technique profile"),
             _perfil_txt(perfil, lang)),
            (T("Matriz", "Matrix"), _matriz_txt),
            (_faixa_rot, _faixa_val),
            (T("Faixa de trabalho declarada", "Declared working range"),
             (f"{perfil.faixa_trabalho[0]} {T('a', 'to')} {perfil.faixa_trabalho[1]}"
              if perfil.faixa_trabalho else T("nao declarada no perfil", "not declared in the profile"))),
            *([(T("Saturacao do detector", "Detector saturation"),
                str(resumo["Saturacao do detector"]))] if resumo.get("Saturacao do detector") else []),
            (T("Tag de execucao", "Run tag"), str(resumo.get("Tag", "-"))),
            (T("Licenca", "License"), "GPL-3.0-or-later"),
            (T("Repositorio", "Repository"), REPO_URL.split("://", 1)[1]),
        ]),
        "",
        T("## 2. Uso Pretendido", "## 2. Intended Use"),
        "",
        f"**{T('Uso primario', 'Primary use')}:** {uso_pretendido}",
        "",
        T("**Usuarios primarios:** pesquisadores em quimiometria, laboratorios "
          "de controle de qualidade, projetos academicos "
          "(graduacao/pos-graduacao).",
          "**Primary users:** chemometrics researchers, quality-control "
          "laboratories, academic projects (undergraduate/graduate)."),
        "",
        T("**Fora do escopo:** nao substitui metodos analiticos de referencia "
          "regulamentados (ex.: cromatografia certificada) sem validacao "
          "cruzada formal; nao validado para matrizes/instrumentos fora do "
          "conjunto de calibracao; nao e' um dispositivo medico/forense.",
          "**Out of scope:** does not replace regulated reference analytical "
          "methods (e.g. certified chromatography) without formal cross-"
          "validation; not validated for matrices/instruments outside the "
          "calibration set; not a medical/forensic device."),
        "",
        T("## 3. Fatores Relevantes", "## 3. Relevant Factors"),
        "",
        _md_tabela([
            (T("Classes/especies", "Classes/species"), ", ".join(str(c) for c in classes_unicas)),
            (R("Group-aware (mae_id)"),
             _i18n.valor(resumo.get("Group-aware (mae_id)", "-"), lang)),
            (R("N grupos mae_id"), str(resumo.get("N grupos mae_id", "-"))),
            *([] if so_teor else [(R("Imbalance ratio"), f"{resumo.get('Imbalance ratio', 'n/a')}")]),
        ]),
        "",
        *_bloco_amostras_excluidas(cfg, T),
        T("## 4. Limites de diagnostico (o desempenho do teor esta' no fim)",
          "## 4. Diagnostic limits (content performance is at the end)") if so_teor else
        T("## 4. Metricas de Desempenho (validacao cruzada)",
          "## 4. Performance Metrics (cross-validation)"),
        "",
        _md_tabela([
            (R(k), f"{v:.4f}" if isinstance(v, float) else _i18n.valor(v, lang))
            for k, v in resumo.items()
            if k in ("Accuracy (CV)", "Balanced accuracy", "F1 (macro)",
                     "Cohen's kappa", "R2X", "R2Y", "Q2",
                     "Permutation p-value", "Hotelling T2 (95%)",
                     "Q-residual (95%)", "ROC AUC macro (OvR)",
                     "BCa Accuracy", "BCa Balanced acc.", "BCa F1 (macro)",
                     "BCa Cohen's kappa", "Martens n_significativas",
                     "Martens n_folds_validos", "DModX critical (SIMCA)",
                     "N samples outside DModX")
        ]),
        "",
        T("## 5. Dados de Avaliacao/Treino", "## 5. Evaluation/Training Data"),
        "",
        _md_tabela([
            (R(k), str(resumo.get(k, "-")))
            for k in ("Total samples", "Total variables", "Total classes", "NaN integrity",
                      "Integridade Inf", "Constant variables", "Exact duplicates")
        ]),
    ]
    if not so_teor:
        linhas += [
            "",
            T("## 6. Acuracia por classe (validacao cruzada)",
              "## 6. Accuracy per class (cross-validation)"),
            "",
            _md_tabela([
                (k.replace("  Acc ", ""), f"{v:.4f}" if isinstance(v, float) else str(v))
                for k, v in resumo.items() if k.startswith("  Acc ")
            ], cabecalho=(T("Classe", "Class"), T("Acuracia", "Accuracy"))),
        ]

    # DD-SIMCA por classe (N2), se disponivel
    ddsimca_linhas = [(k.replace("DD-SIMCA ", "").replace(" sens/esp", ""), str(v))
                      for k, v in resumo.items()
                      if k.startswith("DD-SIMCA ") and k.endswith("sens/esp")]
    if ddsimca_linhas:
        linhas += ["", T("**DD-SIMCA -- sensibilidade/especificidade por classe:**",
                         "**DD-SIMCA -- sensitivity/specificity per class:**"), "",
                   _md_tabela(ddsimca_linhas, cabecalho=(T("Classe", "Class"),
                                                         T("Sens./espec.", "Sens./spec.")))]

    # M-19(c): o holdout (dado nunca visto por nenhuma escolha) nao
    # aparecia no model card; so' no resumo. Os numeros que valem como
    # desempenho fora da amostra ficam aqui, ao lado da ressalva de classes.
    _ho_linhas = [(R(k), f"{v:.4f}" if isinstance(v, float) else _i18n.valor(v, lang))
                  for k, v in resumo.items()
                  if k.startswith(("Holdout n", "Holdout accuracy",
                                   "Holdout balanced", "Holdout F1",
                                   "Holdout Cohen", "BCa Holdout",
                                   "Holdout classes"))]
    if _ho_linhas:
        linhas += ["", T("## Holdout", "## Holdout"), "",
                   T("Amostras reservadas ANTES de qualquer escolha (VLs, pre-"
                     "processamento, limiares): e' o desempenho fora da amostra.",
                     "Samples set aside BEFORE any choice (LVs, pre-processing, "
                     "thresholds): this is the out-of-sample performance."),
                   "", _md_tabela(_ho_linhas)]

    # Auditoria de delineamento (Bloco 11) -- roda por padrao em toda
    # execucao (pipeline.run_audit), nao opt-in. Icone por
    # severidade para leitura rapida; "silenciado" ainda aparece, com a
    # justificativa anexada na propria mensagem -- nunca some do
    # relatorio so' por ter sido silenciado.
    _achados_audit = resumo.get("auditoria_delineamento")
    if isinstance(_achados_audit, list) and _achados_audit:
        _icone_sev = ({"ok": "OK", "aviso": "WARNING", "critico": "CRITICAL",
                       "silenciado": "SILENCED"} if lang == "en" else
                      {"ok": "OK", "aviso": "AVISO", "critico": "CRITICO",
                       "silenciado": "SILENCIADO"})
        linhas += [
            "", T("## Auditoria de Delineamento", "## Design Audit"), "",
            T("Roda por padrao em toda execucao -- checagens silenciaveis "
              "individualmente, sempre com justificativa registrada (nunca "
              "desaparecem do relatorio so' por terem sido silenciadas).",
              "Runs by default on every run -- checks can be silenced one by "
              "one, always with a recorded reason (they never disappear from "
              "the report just because they were silenced)."),
            "",
            _md_tabela([
                (f"`{a['nome']}`", f"[{_icone_sev.get(a['severidade'], a['severidade'].upper())}] "
                 f"{_i18n.achado(a['mensagem'], lang)}")
                for a in _achados_audit
            ], cabecalho=(T("Checagem", "Check"), T("Resultado", "Result"))),
        ]

    linhas += [
        "",
        T("## 7. Consideracoes Eticas", "## 7. Ethical Considerations"),
        "",
        T("Amostras provenientes de uma unica regiao/instrumento; tamanhos "
          "de referencia por classe podem ser pequenos (ver secao 5). "
          "Resultados nao devem ser generalizados para lotes, safras ou "
          "instrumentos fora do conjunto de calibracao sem revalidacao.",
          "Samples come from a single region/instrument; reference sizes per "
          "class may be small (see section 5). Results must not be "
          "generalised to batches, harvests or instruments outside the "
          "calibration set without revalidation."),
        "",
        T("## 8. Ressalvas e Recomendacoes", "## 8. Caveats and Recommendations"),
        "",
    ]
    for titulo, nota, flag in (_NOTAS_MODEL_CARD_EN if lang == "en" else _NOTAS_MODEL_CARD):
        if flag is None or _rodou(flag, resumo, cfg):
            linhas.append(f"- **{titulo}:** {nota}")
    # M-03: parametros EFETIVOS (o que de fato rodou) e ajustes de extras por
    # RAM -- o rodape antigo afirmava "nao afeta os resultados" enquanto a RAM
    # livre trocava n_splits_cv e mudava a metrica. Agora o hardware so' pode desligar/reduzir EXTRAS, e tudo fica
    # registrado aqui.
    _ef = resumo.get("parametros_efetivos")
    if isinstance(_ef, dict) and _ef:
        _linhas_ef = []
        for _k, _v in _ef.items():
            if _k == "ajustes_hardware":
                continue
            _linhas_ef.append((f"`{_k}`", _valor_parametro(_v, lang)))
        linhas += ["", T("## Parametros efetivos desta execucao",
                         "## Effective parameters of this run"), "",
                   T("Tudo que define o numero reportado, como foi USADO (e nao "
                     "so' como foi pedido).",
                     "Everything that defines the reported number, as it was USED "
                     "(not only as it was requested)."), "",
                   _md_tabela(_linhas_ef, cabecalho=(T("Parametro", "Parameter"),
                                                     T("Valor", "Value")))]
        _aj = _ef.get("ajustes_hardware") or []
        if _aj:
            linhas += ["", T("**Extras ajustados por RAM livre (nenhum parametro "
                             "cientifico foi alterado):**",
                             "**Extras adjusted to free RAM (no scientific "
                             "parameter was changed):**"), ""]
            linhas += [f"- `{a['parametro']}`: {a['pedido']} -> {a['efetivo']} "
                       f"({a['motivo']})" for a in _aj]
        else:
            linhas += ["", T("Nenhum ajuste por hardware foi aplicado.",
                             "No hardware adjustment was applied.")]
    _rt = hw.get("ram_total_gb")
    _ram_txt = T("nao medida", "not measured") if _rt is None else f"total {_rt} GB"
    linhas += [
        "",
        T(f"*Hardware da execucao: RAM {_ram_txt}, "
          f"CPU {hw.get('cpu_fisicos', '?')} fisicos/{hw.get('cpu_logicos', '?')} "
          f"logicos. O hardware nao altera parametros cientificos; so' modulos "
          f"opcionais, e cada ajuste aparece acima.*",
          f"*Run hardware: RAM {_ram_txt}, "
          f"CPU {hw.get('cpu_fisicos', '?')} physical/{hw.get('cpu_logicos', '?')} "
          f"logical. Hardware does not change scientific parameters; only "
          f"optional modules, and every adjustment is listed above.*"),
    ]

    caminho = os.path.join(pasta, "model_card.md")
    try:
        with open(caminho, "w", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel gerar model_card.md: {e}")


def _perfil_txt(perfil: Any, lang: str) -> str:
    """Nome do perfil + descricao. A descricao dos perfis embutidos e' PT; em EN so' o nome."""
    if not getattr(perfil, "descricao", ""):
        return f"`{perfil.nome}`"
    if lang == "en":
        return (f"`{perfil.nome}` (no matrix profile declared -- no matrix default applied)"
                if perfil.nome == "generico" else f"`{perfil.nome}`")
    return f"`{perfil.nome}` ({perfil.descricao})"


def _valor_parametro(v: Any, lang: str) -> str:
    """Valor de `parametros_efetivos` legivel: dict vira `chave=valor; ...`, booleano vira sim/nao."""
    from guaraci import idioma_relatorio as _i18n
    if isinstance(v, bool):
        return _i18n.valor(v, lang)
    if isinstance(v, dict):
        if not v:
            return "-"
        partes = []
        for k, x in v.items():
            if isinstance(x, (list, tuple)):
                x = len(x) if x else 0
            partes.append(f"`{k}`={_valor_parametro(x, lang)}")
        return "; ".join(partes)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(str(x) for x in v) + "]"
    if isinstance(v, str):
        return _i18n.valor(v, lang)       # enum gravado em PT ("nenhuma") no idioma do relatorio
    return str(v)


def append_regression_model_card(
        pasta: str,
        pooled: Optional[Dict[str, object]] = None,
        tabela_especie: Optional[List[Dict[str, object]]] = None,
        fom_pooled: Optional[Dict[str, float]] = None,
        holdout: Optional[Dict[str, Any]] = None) -> None:
    """Anexa o addendum de regressao (N2/N3) ao model_card.md -- mesmos
    parametros de `append_regression_summary` (chamar as duas juntas nos
    mesmos pontos de executar()), append-only pelo mesmo motivo: a
    regressao roda DEPOIS de `generate_model_card` no fluxo de executar().
    """
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return   # model_card.md nao foi gerado (ex.: generate_model_card falhou)
    from guaraci.idioma_relatorio import t as T

    def _fmt(v: object, nd: int = 3) -> str:
        try:
            fv = float(v)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return "n/a"
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "n/a"

    linhas: List[str] = ["", T("## 9. Addendum -- Quantificacao (N2/N3, PLS-R)",
                               "## 9. Addendum -- Quantification (N2/N3, PLS-R)"), ""]
    if pooled is not None:
        _linhas_pooled = [
            (T("RMSEP (modelo unico, validacao interna 70/30)",
               "RMSEP (single pooled model, internal 70/30 validation)"), _fmt(pooled.get("rmsep"), 3)),
            (T("R2val (modelo unico, validacao interna)",
               "R2val (single pooled model, internal validation)"), _fmt(pooled.get("r2v"), 4)),
        ]
        if holdout is not None:
            _fraco = motivo_teste_nao_publicavel(holdout, pooled.get("r2cv"))
            _selo_pt = f"NAO publicavel: {_fraco}" if _fraco else "numero publicavel"
            _selo_en = f"NOT publishable: {_fraco}" if _fraco else "publishable number"
            _linhas_pooled.append(
                (T(f"RMSEP (HOLDOUT, n={holdout.get('n')}) -- {_selo_pt}",
                   f"RMSEP (HOLDOUT, n={holdout.get('n')}) -- {_selo_en}"),
                 _fmt(holdout.get("rmsep"), 3)))
            _linhas_pooled.append(
                (T("R2 (holdout)", "R2 (holdout)"), _fmt(holdout.get("r2"), 3)))
        if pooled.get("dmody_crit") is not None:
            _linhas_pooled.append(
                (T("DModY critico (SIMCA)", "Critical DModY (SIMCA)"), _fmt(pooled.get("dmody_crit"), 3)))
            _linhas_pooled.append(
                (T("Amostras fora do DModY", "Samples outside DModY"),
                 str(pooled.get("n_fora_do_dmody", "n/a"))))
        linhas.append(_md_tabela(_linhas_pooled))
    if tabela_especie:
        def _linha_especie(t: Dict[str, Any]) -> str:
            base = (f"RMSEP={_fmt(t.get('rmsep'), 2)} | "
                    f"LOD={_fmt(t.get('lod'), 2)} | "
                    f"LOQ={_fmt(t.get('loq'), 2)}")
            if t.get("lod_ic_baixo") is None:
                return base
            _conf = t.get("lod_ic_confianca")
            _conf_txt = f"{_conf * 100:.0f}%" if _conf is not None else "?"
            # Bloco 12: LOD/LOQ nunca isolado -- IC do ruido (construcao do GUARACI,
            # 2014 nao e' esta formula) + faixa/desvio-padrao da VALIDACAO juntos.
            return (f"{base} | {T('IC', 'CI')}({_conf_txt})=[{_fmt(t.get('lod_ic_baixo'), 2)}-"
                    f"{_fmt(t.get('lod_ic_alto'), 2)}]/"
                    f"[{_fmt(t.get('loq_ic_baixo'), 2)}-"
                    f"{_fmt(t.get('loq_ic_alto'), 2)}] | "
                    f"{T('validacao', 'validation')}=[{_fmt(t.get('validacao_teor_min'), 2)}, "
                    f"{_fmt(t.get('validacao_teor_max'), 2)}] "
                    f"({T('DP', 'SD')}={_fmt(t.get('validacao_teor_dp'), 2)})")

        artigo = any(np.isfinite(float(str(t.get("lod_min", "nan")))) for t in tabela_especie)
        nota_pt = ("LOD/LOQ: limite superior de Allegrini & Olivieri, 2014" if artigo
                   else "LOD/LOQ so' com o ruido de replica, sem alavancagem nem erro de referencia")
        nota_en = ("LOD/LOQ: upper limit of Allegrini & Olivieri, 2014" if artigo
                   else "LOD/LOQ from replicate noise only, without leverage or reference error")
        linhas += ["", T(f"**Figuras de merito por especie (SEN/SEL: Valderrama, Braga & Poppi, 2009; {nota_pt}; "
                         "o IC e' a incerteza do ruido de replica):**",
                         f"**Figures of merit per species (SEN/SEL: Valderrama, Braga & Poppi, 2009; {nota_en}; "
                         "the CI is the uncertainty of the replicate noise):**"), "",
                   _md_tabela([
                       (str(t.get("especie", "")), _linha_especie(t))
                       for t in tabela_especie
                   ], cabecalho=(T("Especie", "Species"), T("Valor", "Value")))]
    if fom_pooled is not None:
        _sem = T("nao estimavel", "not estimable") if fom_pooled.get("lod_nao_estimavel") else None
        linhas.append(_md_tabela([
            ("LOD", _sem or _fmt(fom_pooled.get('lod'), 2)),
            ("LOQ", _sem or _fmt(fom_pooled.get('loq'), 2)),
            (T("Sensibilidade (SEN)", "Sensitivity (SEN)"), _fmt(fom_pooled.get("sensibilidade"), 3)),
        ]))

    avisos = [f"{t.get('especie', '')}: {r}" for t in (tabela_especie or [])
              if (r := ressalva_lod(t.get("lod"), t.get("rmsecv"), t.get("rmsep")))]
    if fom_pooled is not None:
        r = ressalva_lod(fom_pooled.get("lod"), (pooled or {}).get("rmsecv"), (pooled or {}).get("rmsep"),
                         (holdout or {}).get("rmsep"))
        avisos += [r] if r else []
    _sem_numero = [(t.get("especie", ""), t.get("lod"), t.get("r2cv")) for t in (tabela_especie or [])]
    if fom_pooled is not None:
        _sem_numero.append(("", fom_pooled.get("lod"), (pooled or {}).get("r2cv")))
    for _nome, _lod_v, _cv in _sem_numero:
        _motivo = motivo_sem_lod(_lod_v, _cv)
        if _motivo:
            avisos.append(f"{str(_nome) + ': ' if _nome else ''}LOD/LOQ {_motivo}")
    linhas += ["", *(f"**[!]** {a}" for a in avisos)] if avisos else []

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar regressao ao model card: {e}")


def append_identification_model_card(pasta: str,
                                      ensemble: Dict[Any, Dict[str, Any]]
                                      ) -> None:
    """Anexa o addendum de Identificacao especie x adulterante (Bloco 9b)
    ao model_card.md -- mesmo padrao append-only de
    `append_regression_model_card` (chamada depois de `generate_model_card`
    no fluxo de `executar()`, sem re-escrever o arquivo).

    Esta e' UM dos 3 lugares onde a ressalva de nao-validacao tem que
    aparecer (D5, Bloco 9b) -- os outros dois sao o log da execucao
    (`pipeline.executar()`) e o manifesto (`predicao.generate_manifest`,
    chave `identification_coverage`). Lista TODA combinacao, nunca so' as
    validadas -- omitir as nao-validadas seria esconder exatamente a
    ressalva que esta secao existe para tornar visivel.

    SEM NUMERO de secao fixo (ao contrario de `append_regression_model_card`,
    que sempre escreve "## 9."): esta funcao e' chamada logo apos o dominio
    de aplicabilidade, ANTES da regressao (secao 9, condicional, so' roda
    quando ha' adulterante+especies suficientes) -- numerar como "## 10."
    produziria "10." aparecendo ANTES de "9." no arquivo sempre que a
    regressao rodasse depois (achado real, verificado lendo o model_card.md
    gerado por uma execucao de teste). Titulo sem numero e' correto em
    qualquer ordem de chamada.
    """
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return
    from guaraci.idioma_relatorio import t as T

    linhas: List[str] = [
        "", T("## Addendum -- Identificacao especie x adulterante (fluxo cego)",
              "## Addendum -- Species x adulterant identification (blind flow)"), "",
        T("Ensemble conformal calibrado por combinacao especie x adulterante "
          "-- `alpha_alcancavel` e' o "
          "MENOR erro que a calibracao atual pode garantir para aquela "
          "combinacao (`1/(n_grupos+1)`); `n/a` quando `n_grupos<=1` (nem um "
          "limiar minimamente informativo pode ser calculado).",
          "Conformal ensemble calibrated per species x adulterant combination "
          "-- `alpha_alcancavel` is the SMALLEST error the current calibration "
          "can guarantee for that combination (`1/(n_grupos+1)`); `n/a` when "
          "`n_grupos<=1` (not even a minimally informative threshold can be "
          "computed)."),
        "",
    ]
    if not ensemble:
        linhas.append(T("*Nenhuma combinacao especie x adulterante calibrada "
                        "nesta execucao (sem `mae_id`, ou dataset sem "
                        "adulterante nomeavel).*",
                        "*No species x adulterant combination calibrated in "
                        "this run (no `mae_id`, or dataset without a named "
                        "adulterant).*"))
    else:
        n_validado = sum(1 for v in ensemble.values()
                          if str(v["cobertura_status"].value) == "validado")
        linhas.append(T(
            f"**{len(ensemble)} combinacoes calibradas, {n_validado} com "
            f"cobertura VALIDADA.** Combinacoes NAO validadas nao "
            f"identificam amostra nenhuma com garantia estatistica -- "
            f"aparecem so' como candidato informacional (ver "
            f"`identificacao.identify_sample`).",
            f"**{len(ensemble)} calibrated combinations, {n_validado} with "
            f"VALIDATED coverage.** NON-validated combinations identify no "
            f"sample with a statistical guarantee -- they appear only as an "
            f"informational candidate (see `identificacao.identify_sample`)."))
        def _fmt_alpha(a: Optional[float]) -> str:
            return "n/a" if a is None else f"{a:.3f}"

        linhas.append("")
        linhas.append(_md_tabela([
            (f"{esp} x {adult}",
             f"n_grupos={v['n_grupos']} | status={v['cobertura_status'].value} | "
             f"alpha_alcancavel={_fmt_alpha(v['alpha_alcancavel'])}")
            for (esp, adult), v in sorted(ensemble.items())
        ], cabecalho=(T("Especie x adulterante", "Species x adulterant"), T("Calibracao", "Calibration"))))

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar identificacao ao model card: {e}")


def append_purity_model_card(pasta: str,
                              modelos_por_especie: Dict[str, Dict[str, Any]]
                              ) -> None:
    """Anexa o addendum de DD-SIMCA de pureza por especie (Detectar,
    Bloco 9b) ao model_card.md -- mesmo padrao append-only das duas
    funcoes acima, mesmo motivo do titulo sem numero fixo.

    Este e' o segundo sinal de Detectar (`predicao.detect_purity`),
    complementar ao dominio de aplicabilidade -- ver docstring de
    `predicao.PurityResult` para a diferenca entre os dois. `confiavel`
    (`n_grupos_calibracao>=3`) e' o mesmo limiar ja usado no aviso de
    `DDSimca.fit` para "regiao larga/conservadora por construcao" --
    abaixo dele, o metodo AINDA decide aceitar/rejeitar, mas sem alpha
    declarado com lastro (fica de fora da soma de Bonferroni).
    """
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return
    from guaraci.idioma_relatorio import t as T

    linhas: List[str] = [
        "", T("## Addendum -- DD-SIMCA de pureza por especie (Detectar, fluxo cego)",
              "## Addendum -- Purity DD-SIMCA per species (Detect, blind flow)"), "",
        T("Segundo sinal de Detectar, complementar ao dominio de "
          "aplicabilidade: o dominio de aplicabilidade e' ajustado em toda a "
          "amostragem (pura + adulterada) e responde 'isto e' parecido com "
          "algo que vimos'; este DD-SIMCA e' ajustado SO' nos puros de cada "
          "especie e responde 'isto e' puro para a especie predita'. Uma "
          "amostra adulterada pode passar no dominio de aplicabilidade (ela "
          "FAZ parte do treino dele) e ainda assim ser rejeitada aqui.",
          "Second Detect signal, complementary to the applicability domain: "
          "the applicability domain is fitted on the whole sampling (pure + "
          "adulterated) and answers 'is this like something we have seen'; "
          "this DD-SIMCA is fitted ONLY on the pure samples of each species "
          "and answers 'is this pure for the predicted species'. An "
          "adulterated sample can pass the applicability domain (it IS part "
          "of its training) and still be rejected here."),
        "",
    ]
    if not modelos_por_especie:
        linhas.append(T("*Nenhum modelo DD-SIMCA de pureza calibrado nesta execucao.*",
                        "*No purity DD-SIMCA model calibrated in this run.*"))
    else:
        def _confiavel(m: Dict[str, Any]) -> bool:
            return ddsimca_alpha_sustentado(
                int(m.get("n_grupos_calibracao", 0)), m.get("sens_logo"))

        n_confiavel = sum(1 for m in modelos_por_especie.values()
                           if _confiavel(m))
        linhas.append(T(
            f"**{len(modelos_por_especie)} especies calibradas, "
            f"{n_confiavel} com alpha sustentado por evidencia** "
            f"(sensibilidade LOGO >= 0,90 com 5 ou mais grupos, ou 19 ou "
            f"mais grupos). Nas demais, a taxa de falsa rejeicao de "
            f"amostras puras novas e' DESCONHECIDA e pode ser alta: o alpha "
            f"declarado (0,05) nao entra na soma de Bonferroni de "
            f"`predict_blind` -- decide aceitar/rejeitar mesmo assim, mas "
            f"sem garantia numerica com lastro.",
            f"**{len(modelos_por_especie)} calibrated species, "
            f"{n_confiavel} with alpha backed by evidence** "
            f"(LOGO sensitivity >= 0.90 with 5 or more groups, or 19 or "
            f"more groups). For the others the false-rejection rate of new "
            f"pure samples is UNKNOWN and may be high: the declared alpha "
            f"(0.05) does not enter the Bonferroni sum of `predict_blind` -- "
            f"it still decides accept/reject, but without a numeric "
            f"guarantee behind it."))
        linhas.append("")
        def _celula(m: Dict[str, Any]) -> str:
            _sens = m.get("sens_logo")
            _txt_sens = f"sens_logo={_sens:.2f} | " if _sens is not None else ""
            return (f"n_grupos_calibracao={m.get('n_grupos_calibracao', 'n/a')}"
                    f" | {_txt_sens}"
                    + T(f"confiavel={'sim' if _confiavel(m) else 'nao'}",
                        f"reliable={'yes' if _confiavel(m) else 'no'}"))

        linhas.append(_md_tabela([
            (esp, _celula(m))
            for esp, m in sorted(modelos_por_especie.items())
        ], cabecalho=(T("Especie", "Species"), T("Calibracao", "Calibration"))))

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar pureza ao model card: {e}")


def append_linearity_robustness_model_card(
        pasta: str,
        linearidade: Optional["LackOfFitResult"] = None,
        robustez: Optional[Dict[str, "RobustnessResult"]] = None,
        ) -> None:
    """Anexa o addendum de linearidade formal + robustez (Bloco 13d) ao
    model_card.md -- mesmo padrao append-only das funcoes acima, mesmo
    motivo do titulo sem numero fixo (chamada em ponto variavel do fluxo,
    dependendo de quais diagnosticos o objetivo/nivel ligou).

    `linearidade`: resultado de `linearity.lack_of_fit_test` (ou `None` --
    diagnostico nao rodado nesta execucao). `robustez`: dict nome->
    `robustness.RobustnessResult` de `robustness.run_robustness_protocol`
    (ou `None`). Os dois sao independentes -- qualquer combinacao
    presente/ausente e' valida (cada um pode nao ser computavel/aplicavel
    sem o outro)."""
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return
    if linearidade is None and not robustez:
        return
    from guaraci.idioma_relatorio import t as T

    def _fmt(v: Optional[float], nd: int = 4) -> str:
        if v is None:
            return "n/a"
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return "n/a"
        return f"{fv:.{nd}f}" if np.isfinite(fv) else "n/a"

    linhas: List[str] = [
        "", T("## Addendum -- Linearidade formal e robustez",
              "## Addendum -- Formal linearity and robustness"), "",
    ]

    if linearidade is not None:
        linhas += [T("**Teste de falta de ajuste** -- "
                     "Draper & Smith, *Applied Regression Analysis*, cap. "
                     "2.6. H0: a reta de calibracao e' adequada (sem "
                     "curvatura sistematica detectavel); rejeitar H0 "
                     "(p < alpha) indica falta de ajuste significativa.",
                     "**Lack-of-fit test** -- Draper & Smith, *Applied "
                     "Regression Analysis*, ch. 2.6. H0: the calibration line "
                     "is adequate (no detectable systematic curvature); "
                     "rejecting H0 (p < alpha) means significant lack of fit."), ""]
        if not linearidade.computavel:
            linhas.append(T(f"*Nao computavel: {linearidade.motivo}*",
                            f"*Not computable: {linearidade.motivo}*"))
        else:
            # Com niveis = grupos (erro puro so' de replicas tecnicas) o teste tende a rejeitar
            # linearidade mesmo numa curva reta (limitacao documentada em `linearity.py`): nesse
            # caso o veredito de rejeicao e' "nao conclusivo", nunca "curvatura detectada"
            # (auditoria de 2026-11-10: o exemplo `quantificar`, linear por construcao, saia
            # com "curvatura detectada").
            so_replicas_tecnicas = getattr(linearidade, "nivel_por", "conc") == "grupo"
            if linearidade.linear:
                veredito = T("sem falta de ajuste detectavel", "no detectable lack of fit")
            elif so_replicas_tecnicas:
                veredito = T("NAO CONCLUSIVO (o erro puro vem so' de replicas tecnicas e subestima o erro real)",
                             "INCONCLUSIVE (pure error comes from technical replicates only and underestimates the real error)")
            else:
                veredito = T("FALTA DE AJUSTE SIGNIFICATIVA (curvatura detectada)",
                             "SIGNIFICANT LACK OF FIT (curvature detected)")
            linhas.append(_md_tabela([
                ("F", _fmt(linearidade.F, 3)),
                (T("p-valor", "p-value"), _fmt(linearidade.p_value, 4)),
                (T("graus de liberdade (falta de ajuste, erro puro)",
                   "degrees of freedom (lack of fit, pure error)"),
                 f"{linearidade.df_lof}, {linearidade.df_pe}"),
                (T("niveis da curva (com replica)", "curve levels (with replicate)"),
                 f"{linearidade.n_niveis} ({linearidade.n_niveis_com_replica})"),
                ("alpha", _fmt(linearidade.alpha, 2)),
                (T("veredito", "verdict"), veredito),
            ]))
            aviso = getattr(linearidade, "aviso_erro_puro", None)
            if aviso:
                # texto fixo nos dois idiomas (o campo do resultado fica em PT, para o log)
                linhas += ["", T(f"*Ressalva:* {aviso}",
                                 "*Caveat:* pure error is estimated from technical replicates of the same "
                                 "mae_id only (it underestimates preparation error) and independent preparations "
                                 "of the same concentration count as distinct levels: the test tends to reject "
                                 "linearity -- use nivel_por='conc' if there are independent preparations")]
        linhas.append("")

    if robustez:
        linhas += [T("**Protocolo de robustez** -- variacao do resultado "
                     "final sob perturbacao controlada (pre-processamento, "
                     "ruido/deriva sinteticos). Reportado como INTERVALO "
                     "(minimo-maximo), nao como aprovado/reprovado -- mesma "
                     "filosofia do LOD/LOQ como intervalo: "
                     "declarar o que os dados sustentam.",
                     "**Robustness protocol** -- variation of the final result "
                     "under controlled perturbation (pre-processing, synthetic "
                     "noise/drift). Reported as an INTERVAL (minimum-maximum), "
                     "not as pass/fail -- same philosophy as LOD/LOQ as an "
                     "interval: state what the data support."), ""]
        linhas.append(_md_tabela([
            (nome, T(f"referencia={_fmt(r.baseline, 4)} | "
                     f"intervalo=[{_fmt(r.minimo, 4)}, {_fmt(r.maximo, 4)}] | "
                     f"mediana={_fmt(r.mediana, 4)} | "
                     f"variacao_absoluta={_fmt(r.variacao_absoluta, 4)} | "
                     f"n_replicas={r.n_replicas}",
                     f"baseline={_fmt(r.baseline, 4)} | "
                     f"interval=[{_fmt(r.minimo, 4)}, {_fmt(r.maximo, 4)}] | "
                     f"median={_fmt(r.mediana, 4)} | "
                     f"absolute_variation={_fmt(r.variacao_absoluta, 4)} | "
                     f"n_replicates={r.n_replicas}"))
            for nome, r in sorted(robustez.items())
        ], cabecalho=(T("Perturbacao", "Perturbation"), T("Resultado", "Result"))))
        linhas.append("")

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar linearidade/robustez ao "
              f"model card: {e}")


def append_correcao_sinal_model_card(
        pasta: str, veredictos: List["VeredictoCorrecaoSinal"]) -> None:
    """Anexa o veredito do portao de aceite de correcao de sinal (Bloco 20,
    `portao_correcao_sinal.avaliar_correcao_sinal`/`_pls`) ao model_card.md
    -- mesmo padrao append-only das funcoes acima, mesmo motivo do titulo
    sem numero fixo (o portao pode rodar em pontos variados do fluxo,
    dependendo de quais tecnicas de correcao o usuario tem configuradas).

    NUNCA esconder um veredito 'neutro'/'rejeitado' -- e' exatamente o que
    o Bloco 20 existe para tornar visivel (uma tecnica sem prova de ganho
    continua DISPONIVEL, mas o usuario ve o veredito ao lado da opcao).
    Lista TODO veredito recebido, na ordem dada -- nunca filtra so' os
    aprovados."""
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return
    if not veredictos:
        return
    from guaraci.idioma_relatorio import t as T

    linhas: List[str] = [
        "", T("## Addendum -- Portao de aceite de correcao de sinal",
              "## Addendum -- Acceptance gate for signal correction"), "",
        T("Cada tecnica de correcao de sinal so' e' recomendada se passar por "
          "este portao: mesmo pipeline com/sem a tecnica, sob o MESMO split "
          "agrupado bloqueado, comparado por teste de Wilcoxon pareado "
          "(mesmo metodo validado na comparacao N-PLS vs. PLS-DA por pixel"
          "). 'Neutro'/'rejeitado' nao remove a tecnica do leque "
          "configuravel -- so' declara que o ganho nao esta' comprovado "
          "neste dataset/cenario.",
          "Each signal-correction technique is only recommended if it passes "
          "this gate: the same pipeline with/without the technique, under the "
          "SAME locked grouped split, compared by a paired Wilcoxon test (same "
          "method validated in the per-pixel N-PLS vs. PLS-DA comparison). "
          "'Neutral'/'rejected' does not remove the technique from the "
          "configurable set -- it only states that the gain is not proven on "
          "this dataset/scenario."), "",
    ]
    linhas.append(_md_tabela([
        (v.metodo, T(f"veredito={v.veredito} | metrica={v.metrica} "
                     f"sem={v.valor_sem:.4g} com={v.valor_com:.4g} | "
                     f"efeito_padronizado={v.tamanho_efeito_padronizado:.3f} | "
                     f"p={v.p_valor:.4f} | n_pares={v.n_pares} | "
                     f"poder_suficiente={'sim' if v.poder_suficiente else 'nao'}",
                     f"verdict={v.veredito} | metric={v.metrica} "
                     f"without={v.valor_sem:.4g} with={v.valor_com:.4g} | "
                     f"standardised_effect={v.tamanho_efeito_padronizado:.3f} | "
                     f"p={v.p_valor:.4f} | n_pairs={v.n_pares} | "
                     f"enough_power={'yes' if v.poder_suficiente else 'no'}"))
        for v in veredictos
    ], cabecalho=(T("Tecnica", "Technique"), T("Resultado", "Result"))))
    linhas.append("")

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar portao de correcao de "
              f"sinal ao model card: {e}")


def append_politica_pooled_local_model_card(
        pasta: str, decisoes: List["DecisaoPooledLocal"]) -> None:
    """Anexa a decisao pooled vs. local por especie (Bloco 26,
    `politica_pooled_local.decidir_pooled_vs_local`) ao model_card.md --
    mesmo padrao append-only das funcoes acima. Lista TODA especie
    avaliada, inclusive as com dados insuficientes (recomendacao pooled
    por definicao, nunca escondida) -- nunca so' as que foram pra local."""
    caminho = os.path.join(pasta, "model_card.md")
    if not os.path.isfile(caminho):
        return
    if not decisoes:
        return
    from guaraci.idioma_relatorio import t as T

    linhas: List[str] = [
        "", T("## Addendum -- Modelo unico (pooled) vs. local por especie",
              "## Addendum -- Single pooled vs. local model per species"), "",
        T("Local (modelo separado por especie) so' e' recomendado quando a "
          "especie tem amostras suficientes (mesmo limiar de "
          "`pls_regression_by_species`) E o portao de aceite "
          "aprova o ganho sobre o modelo unico com poder estatistico suficiente "
          "-- nunca so' porque o RMSEP local saiu menor num unico split.",
          "Local (a separate model per species) is only recommended when the "
          "species has enough samples (same threshold as "
          "`pls_regression_by_species`) AND the acceptance gate approves the "
          "gain over the pooled model with enough statistical power -- never "
          "just because the local RMSEP came out lower on a single split."), "",
    ]
    linhas.append(_md_tabela([
        (d.especie,
         T(f"recomendacao={d.recomendacao} | n_amostras={d.n_amostras} "
           f"(minimo={d.n_minimo}) | ",
           f"recommendation={d.recomendacao} | n_samples={d.n_amostras} "
           f"(minimum={d.n_minimo}) | ")
         + (T("veredito", "verdict") + f"={d.veredito.veredito} "
            f"(p={d.veredito.p_valor:.4f}, n={d.veredito.n_pares})"
            if d.veredito is not None else
            T("portao nao rodado (dados insuficientes)", "gate not run (insufficient data)")))
        for d in decisoes
    ], cabecalho=(T("Especie", "Species"), T("Decisao", "Decision"))))
    linhas.append("")

    try:
        with open(caminho, "a", encoding="utf-8") as f:
            f.write("\n".join(linhas) + "\n")
    except OSError as e:
        print(f"  [AVISO] Nao foi possivel anexar politica pooled vs. "
              f"local ao model card: {e}")
