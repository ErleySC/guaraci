"""modos_analise.py — Camada de OBJETIVO CIENTIFICO da analise.

Fonte UNICA de verdade sobre QUAIS figuras/relatorios pertencem a cada
objetivo cientifico (Exploratorio / Classificacao / Quantificacao). O motor
(`pipeline.executar`) consulta `should_generate(cfg, chave)` em cada ponto de
geracao de figura, de mode que cada mode produza EXCLUSIVAMENTE os
resultados pertinentes ao seu objetivo — sem duplicacoes nem graficos de
outros modos (o defeito auditado: N2 e N3 geravam o mesmo conjunto de
figuras, misturando classificacao e quantificacao).

Preserva os termos N1/N2/N3 intactos (decisao do usuario): quando
`cfg.objective == "auto"` (default) o objetivo e' DERIVADO do nivel,
mantendo 100% do comportamento historico:

    N1 (Classificacao por especie)     -> classificacao
    N2 (Discriminacao puro/adulterado) -> classificacao
    N3 (Quantificacao de teor)         -> quantificacao

`cfg.objective` pode ser fixado explicitamente em "exploratorio" |
"classificacao" | "quantificacao" para SOBREPOR essa derivacao. O Modo
Exploratorio e' a funcao NOVA: um objetivo que gera apenas as analises
nao-supervisionadas (PCA/HCA/loadings/pre-processamento), sem as figuras
supervisionadas de PLS-DA nem de regressao.

Modulo PURO: sem numpy/sklearn/matplotlib, sem dependencia de pipeline —
importavel por qualquer camada (motor, CLI, app) sem risco de ciclo.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Set

if TYPE_CHECKING:                      # evita import circular em runtime
    from guaraci.config import Config

__all__ = [
    "EXPLORATORIO",
    "CLASSIFICACAO",
    "QUANTIFICACAO",
    "OBJETIVO_ROTULO",
    "resolve_objective",
    "should_generate",
    "exploratory_figures_enabled",
    "figure_plan",
    "describe_plan",
    "graficos_do_objetivo",
]

# ---- Objetivos cientificos -------------------------------------------------
EXPLORATORIO = "exploratorio"
CLASSIFICACAO = "classificacao"
QUANTIFICACAO = "quantificacao"

_OBJETIVOS_VALIDOS: Set[str] = {EXPLORATORIO, CLASSIFICACAO, QUANTIFICACAO}

# Rotulo amigavel (UI/terminal). Valor interno inalterado.
OBJETIVO_ROTULO: Dict[str, str] = {
    EXPLORATORIO: "Exploratorio",
    CLASSIFICACAO: "Classificacao",
    QUANTIFICACAO: "Quantificacao",
}

# Derivacao objetivo <- nivel quando cfg.objective == "auto" (preserva
# comportamento historico; NAO renomeia N1/N2/N3).
_OBJETIVO_POR_NIVEL: Dict[str, str] = {
    "N1": CLASSIFICACAO,
    "N2": CLASSIFICACAO,
    "N3": QUANTIFICACAO,
}

# ---- Pertinencia figura -> objetivo(s) -------------------------------------
# Chaves consultadas por pipeline.executar() em cada ponto de geracao. Uma
# figura so' e' salva se o objetivo resolvido pertencer a este conjunto.
# Figuras de OVERVIEW (fig1_pca_scores, fig3_outliers T2/Q) NAO aparecem aqui
# de proposito: sao contexto valido em qualquer mode e alimentam o resumo,
# entao `should_generate` retorna True para elas (fail-open p/ chave desconhecida).
_FIG_OBJETIVOS: Dict[str, Set[str]] = {
    # --- Contexto (qualquer objetivo) ---
    "espectros_medios":   {EXPLORATORIO, CLASSIFICACAO, QUANTIFICACAO},
    "pca_scores":         {EXPLORATORIO, CLASSIFICACAO, QUANTIFICACAO},
    "outliers_t2q":       {EXPLORATORIO, CLASSIFICACAO, QUANTIFICACAO},
    "hca_comparacao":     {EXPLORATORIO, CLASSIFICACAO},
    # --- Exploratorias (nao-supervisionadas) ---
    "hca":                {EXPLORATORIO},
    "loadings":           {EXPLORATORIO},
    "biplot":             {EXPLORATORIO},
    "preprocessamento":   {EXPLORATORIO},
    # --- Classificacao (supervisionada PLS-DA e derivados) ---
    "plsda_scores":       {CLASSIFICACAO},
    "confusao":           {CLASSIFICACAO},
    "roc":                {CLASSIFICACAO},
    "vip":                {CLASSIFICACAO},
    "selecao_lvs":        {CLASSIFICACAO},
    "sr_vip":             {CLASSIFICACAO},
    "score_contribution": {CLASSIFICACAO},
    "ddsimca":            {CLASSIFICACAO},
    "opls":               {CLASSIFICACAO},
    "etapa4":             {CLASSIFICACAO},
    "comparar_pipelines": {CLASSIFICACAO},
    "wold":               {CLASSIFICACAO},
    "holdout":            {CLASSIFICACAO},
    "martens":            {CLASSIFICACAO},
    "benchmark":          {CLASSIFICACAO},
    "monte_carlo":        {CLASSIFICACAO},
    "shap":               {CLASSIFICACAO},
    # --- Quantificacao (regressao PLS) ---
    "regressao":          {QUANTIFICACAO},
    "benchmark_regressao": {QUANTIFICACAO},
    "heatmap_especie_adulterante": {QUANTIFICACAO},
}

def _ddsimca_efetivo(cfg: "Config") -> bool:
    """True se DD-SIMCA sera de fato gerado (ver pipeline.executar()).

    N1 sempre ignora (mesmo com o toggle ligado); N2 forca ligado
    internamente; demais casos respeitam o toggle explicito do usuario.
    """
    nivel = getattr(cfg, "level", "N1")
    if nivel == "N1":
        return False
    if nivel == "N2":
        return True
    return bool(getattr(cfg, "run_ddsimca", False))


# Requisito ADICIONAL (alem do objetivo) para uma figura opt-in realmente
# ser gerada: o toggle correspondente em Config precisa estar ligado. Chaves
# ausentes daqui sao incondicionais dentro do seu objetivo (sempre geradas).
# Espelha as condicoes reais checadas em pipeline.executar() -- mantido aqui
# para que o PREVIEW (figure_plan/describe_plan) nunca prometa uma
# figura que o motor vai pular por causa de um toggle desligado.
_FIG_REQUISITO: Dict[str, Callable[["Config"], bool]] = {
    "hca_comparacao":     lambda cfg: bool(getattr(cfg, "compare_hca_pipelines", False)),
    "vip":                lambda cfg: getattr(cfg, "n_bootstrap_vip", 0) > 0,
    "score_contribution": lambda cfg: bool(getattr(cfg, "detailed_figures", False)),
    "martens":            lambda cfg: bool(getattr(cfg, "run_martens", False)),
    # DD-SIMCA depende do NIVEL, nao so' do toggle (ver pipeline.executar()):
    # N1 sempre IGNORA (mesmo com toggle ligado -- diagnostico de pureza nao
    # agrega a identificacao de especie); N2 FORCA ligado internamente
    # (quando ha dados de concentracao); demais niveis respeitam o toggle.
    "ddsimca":            lambda cfg: _ddsimca_efetivo(cfg),
    "opls":               lambda cfg: bool(getattr(cfg, "run_opls", False)),
    "etapa4":             lambda cfg: bool(getattr(cfg, "executar_etapa4", False)),
    "comparar_pipelines": lambda cfg: bool(getattr(cfg, "comparar_pipelines", False)),
    "wold":               lambda cfg: bool(getattr(cfg, "run_wold", False)),
    "holdout":            lambda cfg: getattr(cfg, "frac_holdout", 0.0) > 0.0,
    "benchmark":          lambda cfg: bool(getattr(cfg, "run_benchmark", False)),
    "monte_carlo":        lambda cfg: bool(getattr(cfg, "run_monte_carlo", False)),
    "shap":               lambda cfg: (bool(getattr(cfg, "run_benchmark", False))
                                        and bool(getattr(cfg, "run_shap", False))),
    "benchmark_regressao": lambda cfg: bool(getattr(cfg, "run_benchmark_regression", False)),
}

# Descricao curta de cada chave (para o painel de terminal / UI).
_FIG_DESCRICAO: Dict[str, str] = {
    "espectros_medios": "Espectros medios por classe",
    "pca_scores": "Scores PCA",
    "outliers_t2q": "T2 de Hotelling e Q por amostra",
    "hca_comparacao": "Dendrogramas por pre-processamento",
    "heatmap_especie_adulterante": "R2cv por especie x adulterante",
    "hca": "Dendrograma HCA",
    "loadings": "Loadings PCA",
    "biplot": "Biplot PCA (scores + loadings)",
    "preprocessamento": "Efeito do pre-processamento",
    "plsda_scores": "Scores PLS-DA",
    "confusao": "Matriz de confusao + metricas por classe",
    "roc": "Curvas ROC/AUC multiclasse",
    "vip": "VIP scores (bootstrap)",
    "selecao_lvs": "Selecao de variaveis latentes",
    "sr_vip": "Selectivity Ratio + VIP",
    "score_contribution": "Contribuicao de score",
    "ddsimca": "DD-SIMCA (autenticacao de pureza)",
    "opls": "OPLS-DA (scores + S-plot)",
    "etapa4": "Selecao de variaveis (iPLS/sPLS-DA/SPA/AG)",
    "comparar_pipelines": "Comparacao de pipelines de pre-proc",
    "wold": "Teste de permutacao (Wold)",
    "holdout": "Avaliacao em holdout",
    "martens": "Teste de incerteza de Martens",
    "benchmark": "Auto-Benchmark (SVM/RF/GBM/XGBoost)",
    "monte_carlo": "Monte Carlo CV",
    "shap": "SHAP values",
    "regressao": "Regressao PLS + figuras de merito analiticas",
    "benchmark_regressao": "Auto-Benchmark de regressao (Ridge/Lasso/EN/SVR/RF vs PLS-R)",
}


def resolve_objective(cfg: "Config") -> str:
    """Retorna o objetivo cientifico efetivo do run.

    Prioridade: `cfg.objective` explicito (exploratorio/classificacao/
    quantificacao) sobrepoe; caso contrario ('auto' ou ausente/invalido)
    deriva do `cfg.level` preservando o comportamento historico.
    """
    obj = (getattr(cfg, "objective", "auto") or "auto").strip().lower()
    if obj in _OBJETIVOS_VALIDOS:
        return obj
    return _OBJETIVO_POR_NIVEL.get(getattr(cfg, "level", "N1"), CLASSIFICACAO)


def selecionado(cfg: "Config", chave: str, objetivo: Optional[str] = None) -> bool:
    """A selecao de graficos do usuario (`graficos`) inclui `chave`?

    "padrao": o conjunto essencial do objetivo (campo `padrao` do catalogo);
    "todos": tudo que se aplica; lista ("loadings, biplot"): so' os nomeados.
    Em qualquer modo, os graficos de etapas opt-in (benchmark, OPLS-DA, SHAP...) contam
    como selecionados: a etapa so' roda quando o usuario a liga, e o mesmo gate decide
    o calculo -- uma lista de graficos nao pode desligar em silencio uma etapa pedida."""
    from guaraci.catalogo_tecnicas import GRAFICOS
    sel = str(getattr(cfg, "figure_selection", "padrao") or "padrao").strip().lower()
    g = GRAFICOS.get(chave)
    if sel == "todos" or (g is not None and g.get("opt_in")):
        return True
    if sel != "padrao":
        return chave in {c.strip() for c in sel.split(",")}
    if g is None:
        return True
    return (objetivo or resolve_objective(cfg)) in g["padrao"]


def should_generate(cfg: "Config", chave: str) -> bool:
    """True se a figura `chave` pertence ao objetivo resolvido de `cfg` e esta
    na selecao de graficos do usuario (`selecionado`).

    Chaves nao mapeadas retornam True (fail-open): o gating so' SUPRIME o que
    sabidamente pertence a outro objetivo ou esta fora da selecao; nunca esconde
    silenciosamente uma figura desconhecida."""
    objetivos = _FIG_OBJETIVOS.get(chave)
    if objetivos is None:
        return True
    obj = resolve_objective(cfg)
    if chave in _EXPLORATORIAS_DETALHE and obj == CLASSIFICACAO and getattr(cfg, "detailed_figures", False):
        return True     # escotilha de `exploratory_figures_enabled`: figuras_detalhadas e' pedido explicito
    return obj in objetivos and selecionado(cfg, chave, obj)


#: Exploratorias que a Classificacao tambem gera quando o usuario liga `figuras_detalhadas`
#: (mesma regra de `exploratory_figures_enabled`; f70e4ae tinha perdido essa escotilha).
_EXPLORATORIAS_DETALHE = frozenset({"hca", "loadings", "biplot", "preprocessamento"})


def exploratory_figures_enabled(cfg: "Config") -> bool:
    """Regra unica p/ as exploratorias opcionais (HCA/loadings/pre-proc).

    Ligadas quando o objetivo e' Exploratorio (nucleo do mode) OU quando o
    usuario pediu detalhe extra dentro da Classificacao (escotilha de
    compatibilidade: `detailed_figures=True` nunca perde funcionalidade).
    Em Quantificacao ficam desligadas (filtradas).
    """
    obj = resolve_objective(cfg)
    if obj == EXPLORATORIO:
        return True
    if obj == CLASSIFICACAO and getattr(cfg, "detailed_figures", False):
        return True
    return False


def figure_plan(cfg: "Config") -> List[str]:
    """Lista ordenada das chaves de figura que este run VAI de fato produzir.

    Filtra por dois criterios, ambos necessarios: (1) a figura pertence ao
    objetivo cientifico resolvido (`_FIG_OBJETIVOS`); (2) se a figura e'
    opt-in, o toggle correspondente em `cfg` esta ligado (`_FIG_REQUISITO`).
    Sem o segundo filtro, o preview prometeria figuras (ex.: DD-SIMCA,
    Benchmark) que o motor pula porque o usuario nao ligou o toggle.

    Base para o painel de terminal (secao 5 da auditoria) e para a UI
    informar 'quais graficos serao produzidos' antes de executar.
    """
    return [chave for chave in _FIG_OBJETIVOS
            if should_generate(cfg, chave) and _FIG_REQUISITO.get(chave, lambda _cfg: True)(cfg)]


def describe_plan(cfg: "Config") -> List[str]:
    """Descricoes legiveis das figuras pertinentes (para exibir ao usuario)."""
    return [_FIG_DESCRICAO.get(k, k) for k in figure_plan(cfg)]


def graficos_do_objetivo(objetivo: str) -> List[str]:
    """Ids de grafico que uma corrida do `objetivo` pode gravar, na ordem do motor (para a escolha na tela).

    So' os do pipeline (`_FIG_OBJETIVOS`): os de outros comandos (monitorar) ficam de fora. Os de etapas
    opt-in (benchmark, OPLS-DA...) entram: na lista, saem quando a etapa e' ligada, como em `selecionado`."""
    obj = (objetivo or "").strip().lower()
    if obj not in _OBJETIVOS_VALIDOS:
        obj = CLASSIFICACAO
    return [k for k, objs in _FIG_OBJETIVOS.items() if obj in objs]
