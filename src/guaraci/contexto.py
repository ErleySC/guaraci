"""contexto.py -- ajuste automatico por contexto (regras declarativas, offline).

O contexto (modo de entrada, nivel, objetivo, colunas declaradas) decide quatro
coisas, e SO' elas:

  ocultar   opcoes que nao se aplicam ao modo de entrada atual (so' visual)
  ajustar   AJUSTE AUTOMATICO, so' por compatibilidade (lista branca `AJUSTES`):
            algo que o motor ignoraria ou recusaria de qualquer forma
  sugerir   escolha que MUDA o resultado cientifico: so' sugestao, nunca aplicada
  recusar   combinacao sem remedio seguro: erro com causa e acao

Nunca e' automatico: alpha, esquema de validacao, unidade de analise, politica de
censura, ligar a selecao de variaveis sem o usuario ter ligado um metodo dela (`LIGAR_MAE`), metodo final. Todo ajuste mostra `Ajustado: X ->
Y. Motivo: Z. Desfazer: ...`, fica na lista `cfg.ajustes_automaticos` e vai para
a configuracao efetiva gravada com os resultados. `ajuste_automatico: false`
(ou `--sem-ajuste-automatico`) desliga os ajustes.

Importa so' stdlib (e `modos_analise`, que e' leve): carrega em milissegundos.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["Contexto", "Ajuste", "Resultado", "AJUSTES", "SUGESTOES", "RECUSAS", "contexto_de", "LIGAR_MAE",
           "PARAMETRO_DE", "PARAMETRO_SO_EM", "SO_OBJETIVO", "estado_opcoes", "sem_efeito", "a_ligar", "requisitos",
           "aplicar", "ajustar_tardio", "FAIXA_NIR_PADRAO", "FAIXA_ABERTA", "campos_visiveis", "desfazer", "texto_efetiva", "gravar_efetiva", "MODOS_TABULARES", "PREPROC_TABULAR"]

#: Modos de entrada que leem uma tabela de elementos (nao espectro).
MODOS_TABULARES = ("multielementar",)
PREPROC_TABULAR = ("autoscaling", "mc")

# Opcoes que so' valem em certos modos de entrada (ocultas nos demais). Chave de opcao -> modos.
APLICA_A: Dict[str, Tuple[str, ...]] = {
    "imagem_incluir_textura": ("imagem",), "perfil_tecnica": ("imagem",),
    "hsi_pasta_dataset": ("hsi",), "hplc_detector": ("hplc",),
    "cromatografia_canal": ("hplc",), "cromatograma_max_pontos": ("hplc", "gcms"),
    "espectro_max_pontos": ("dx", "opus", "spc", "sp", "spa", "rmn"),
    "eem_espalhamento": ("eem",), "eem_espalhamento_largura_nm": ("eem",), "eem_raman": ("eem",), "parafac_nao_negativo": ("eem",),
    "hsi_calibracao": ("hsi",), "hsi_referencia_branco": ("hsi",), "hsi_referencia_escuro": ("hsi",),
    "hsi_eixo_bandas": ("hsi",), "hsi_validacao": ("hsi",), "hsi_cv_dobras": ("hsi",),
    "sinal_entrada": ("dx", "csv", "opus", "spc", "sp", "spa"), "sinal_referencia": ("dx", "csv", "opus", "spc", "sp", "spa"),
    "hsi_eixo_espectral": ("hsi",), "arquivo_variavel_dados": ("hsi", "csv"), "arquivo_variavel_eixo": ("hsi", "csv"),
    "imagem_referencia": ("imagem",), "imagem_segmentacao": ("imagem",),
    "icp_unidade": ("multielementar",), "icp_coluna_amostra": ("multielementar",),
    "icp_coluna_tipo": ("multielementar",), "icp_coluna_sessao": ("multielementar",),
    "icp_padrao_interno": ("multielementar",), "icp_politica_censura": ("multielementar",),
    "icp_limiar_censura": ("multielementar",), "icp_log": ("multielementar",),
    "arquivo_csv": ("csv", "multielementar"), "coluna_concentracao": ("csv",),
    "coluna_classe": ("csv", "multielementar"), "coluna_grupo": ("csv", "multielementar"),
    "arquivo_grupos": ("dx", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "eem"),
    "faixa_min_cm": ("dx", "csv", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "eem", "sintetico"),
    "faixa_max_cm": ("dx", "csv", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "eem", "sintetico"),
    "saturacao": ("dx", "csv", "opus", "spc", "sp", "spa"),
    "faixas_excluir": ("dx", "csv", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "sintetico"),
    "normalizacao": ("dx", "csv", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "sintetico"),
    "ims_rip_janela": ("dx", "csv", "opus", "spc", "sp", "spa", "rmn", "hplc", "gcms", "sintetico"),
    # leitura do nome/titulo dos arquivos JCAMP-DX: so' o leitor .dx usa
    "dx_ler_titulo": ("dx",), "dx_teor_no_nome": ("dx",), "dx_parte_classe": ("dx",),
}

_TOGGLES_SO_CLASSIFICACAO = ("opls_da", "comparar_pre_processamentos",
                             "teste_wold", "teste_cv_anova", "teste_martens",
                             "benchmark", "monte_carlo", "shap_benchmark")
_TOGGLES_SO_QUANTIFICACAO = ("benchmark_regressao",)

#: Metodo que voce liga -> etapa-mae sem a qual ele nao roda, e o objetivo em que a regra vale. Com ajuste
#: automatico, a mae e' ligada junto (fica registrado em `ajustes_automaticos`, com a receita para desfazer);
#: sem ajuste automatico, a revisao e o pre-voo avisam que o metodo ficaria sem efeito.
LIGAR_MAE: Tuple[Tuple[str, str, str], ...] = (
    ("selecao_spa", "selecao_variaveis_etapa4", "classificacao"),
    ("selecao_ag", "selecao_variaveis_etapa4", "classificacao"),
    ("selecao_cars", "selecao_variaveis_etapa4", "classificacao"),
    ("selecao_uve", "selecao_variaveis_etapa4", "classificacao"),
    ("shap_benchmark", "benchmark", "classificacao"),
    ("monte_carlo_incluir_todos", "monte_carlo", "classificacao"),
    ("comparar_hca", "figuras_detalhadas", "classificacao"),
)

#: Opcao que so' tem efeito em certos objetivos (alem das de `_TOGGLES_SO_*`, que o ajuste desliga fora deles).
SO_OBJETIVO: Dict[str, Tuple[str, ...]] = {
    **{k: ("classificacao",) for k in _TOGGLES_SO_CLASSIFICACAO},
    **{k: ("quantificacao",) for k in _TOGGLES_SO_QUANTIFICACAO},
    # na quantificacao a selecao compara Completo, iPLS e VIP; SPA/AG/CARS/UVE sao da classificacao
    "selecao_spa": ("classificacao",), "selecao_ag": ("classificacao",), "selecao_cars": ("classificacao",),
    "selecao_uve": ("classificacao",), "monte_carlo_incluir_todos": ("classificacao",),
    "ddsimca": ("classificacao",), "ddsimca_pcv": ("classificacao",), "modo_ddsimca": ("classificacao",),
    "misturas_suspeitas": ("quantificacao",), "protocolo_robustez": ("quantificacao",),
    # no exploratorio as figuras detalhadas ja' saem todas; na quantificacao sao filtradas
    "figuras_detalhadas": ("classificacao",),
    "comparar_hca": ("exploratorio", "classificacao"),
    "selecao_variaveis_etapa4": ("classificacao", "quantificacao"),
}

#: Parametro -> opcao (liga/desliga) que precisa estar ligada para o parametro valer. Em `PARAMETRO_SO_EM`, a
#: dependencia so' existe no objetivo dado (ex.: comparar_hca precisa de figuras_detalhadas so' na classificacao).
PARAMETRO_SO_EM: Dict[str, str] = {"comparar_hca": "classificacao"}
PARAMETRO_DE: Dict[str, str] = {
    "comparar_hca": "figuras_detalhadas",
    "opls_ortogonais": "opls_da", "n_permutacoes_wold": "teste_wold",
    "ddsimca_componentes": "ddsimca", "ddsimca_limite": "ddsimca", "modo_ddsimca": "ddsimca", "ddsimca_pcv": "ddsimca",
    "ipls_intervalos": "selecao_variaveis_etapa4", "vip_limiar": "selecao_variaveis_etapa4",
    "sr_fracao": "selecao_variaveis_etapa4", "splsda_variaveis": "selecao_variaveis_etapa4",
    "selecao_spa": "selecao_variaveis_etapa4", "selecao_ag": "selecao_variaveis_etapa4",
    "selecao_cars": "selecao_variaveis_etapa4", "selecao_uve": "selecao_variaveis_etapa4",
    "spa_max_variaveis": "selecao_spa", "spa_inicios": "selecao_spa",
    "ag_populacao": "selecao_ag", "ag_geracoes": "selecao_ag", "ag_mutacao": "selecao_ag",
    "ag_fracao_inicial": "selecao_ag", "cars_iteracoes": "selecao_cars", "cars_fracao": "selecao_cars",
    "uve_repeticoes": "selecao_uve", "uve_fracao": "selecao_uve",
    "raios_cosmicos_limiar": "remover_raios_cosmicos", "raios_cosmicos_janela": "remover_raios_cosmicos",
    "shap_benchmark": "benchmark", "shap_max_amostras": "shap_benchmark",
    "monte_carlo_incluir_todos": "monte_carlo", "monte_carlo_fracao_teste": "monte_carlo",
}


@dataclass
class Contexto:
    modo_entrada: str
    nivel: str
    objetivo: str                      # ja resolvido (exploratorio/classificacao/quantificacao)
    pre_processamento: str
    tem_grupo: bool
    tem_concentracao: bool
    espectral: bool
    faixa: Tuple[float, float] = (0.0, 0.0)   # (faixa_min_cm, faixa_max_cm) atuais


@dataclass
class Ajuste:
    regra: str
    campo: str                         # chave de configuracao (YAML)
    de: Any
    para: Any
    motivo: str
    desfazer: str = ""                 # vazio = a receita padrao abaixo

    def linha(self) -> str:
        receita = self.desfazer or f"defina `{self.campo}: {_fmt(self.de)}` e rode com --sem-ajuste-automatico"
        return (f"Ajustado: {self.campo} {_fmt(self.de)} -> {_fmt(self.para)}. Motivo: {self.motivo}. "
                f"Desfazer: {receita}.")


@dataclass
class Resultado:
    ajustes: List[Ajuste] = field(default_factory=list)
    sugestoes: List[str] = field(default_factory=list)
    erros: List[str] = field(default_factory=list)

    def linhas(self) -> List[str]:
        return ([a.linha() for a in self.ajustes] + [f"Sugestao: {s}" for s in self.sugestoes])


def _fmt(v: Any) -> str:
    return str(v).lower() if isinstance(v, bool) else str(v)


def _attr(chave: str) -> str:
    from guaraci.config_io import _CONFIG_SPEC
    for s in _CONFIG_SPEC:
        if s["key"] == chave:
            return s["attr"]
    raise KeyError(chave)


def contexto_de(cfg: Any) -> Contexto:
    from guaraci import modos_analise as ma
    modo = str(getattr(cfg, "mode", "") or "")
    pre = str(getattr(cfg, "default_preprocessing", "") or "")
    return Contexto(
        modo_entrada=modo, nivel=str(getattr(cfg, "level", "") or ""), objetivo=ma.resolve_objective(cfg),
        pre_processamento=pre,
        tem_grupo=bool(getattr(cfg, "group_column", None) or getattr(cfg, "group_file", None)),
        tem_concentracao=bool(getattr(cfg, "conc_column", None)),
        espectral=modo not in MODOS_TABULARES and modo not in ("imagem", "hsi"),
        faixa=(float(getattr(cfg, "wn_min", 0.0)), float(getattr(cfg, "wn_max", 0.0))))


#: Faixa padrao da Config (FT-NIR, cm-1). Nos modos cujo eixo nao e' numero de onda ela corta tudo.
FAIXA_NIR_PADRAO = (4000.0, 10000.0)
FAIXA_ABERTA = (-5000.0, 1.0e9)
#: Modos cujo eixo e' indice, tempo de retencao, ppm ou grade de fluorescencia (nao cm-1).
MODOS_EIXO_NAO_CM = ("imagem", "gcms", "hplc", "eem", "rmn")
_MOTIVO_FAIXA = ("o eixo deste modo nao e' numero de onda: a faixa padrao de NIR (4000 a 10000 cm-1) cortaria todas as variaveis",
                 "this mode's axis is not wavenumber: the default NIR range (4000 to 10000 cm-1) would cut every variable")


# --------------------------------------------------------------------------
# Regras. Cada ajuste: (id, quando(ctx), campo, valor-alvo(ctx), motivo). So' o que esta
# aqui pode ser alterado sem o usuario pedir. Teste: tests/test_contexto.py.
# --------------------------------------------------------------------------
AJUSTES: Tuple[Tuple[str, Callable[[Contexto], bool], str, Any, Tuple[str, str]], ...] = (
    ("tabular_preproc", lambda c: c.modo_entrada in MODOS_TABULARES + ("imagem",) and c.pre_processamento not in PREPROC_TABULAR,
     "pre_processamento", "autoscaling",
     ("uma tabela de elementos ou de medidas de imagem nao e espectro: MSC, SNV e Savitzky-Golay nao se aplicam",
      "an element table or image measures are not a spectrum: MSC, SNV and Savitzky-Golay do not apply")),
    ("n1_sem_ddsimca", lambda c: c.nivel == "N1", "ddsimca", False,
     ("o nivel N1 (identificar a classe) nao usa o DD-SIMCA", "level N1 (identify the class) does not use DD-SIMCA")),
    # so' quando a faixa ainda e' a padrao (o usuario nao escolheu); a 2a regra ve o efeito da 1a
    ("faixa_eixo_nao_cm_min", lambda c: c.modo_entrada in MODOS_EIXO_NAO_CM and c.faixa == FAIXA_NIR_PADRAO,
     "faixa_min_cm", FAIXA_ABERTA[0], _MOTIVO_FAIXA),
    ("faixa_eixo_nao_cm_max", lambda c: c.modo_entrada in MODOS_EIXO_NAO_CM and c.faixa == (FAIXA_ABERTA[0], FAIXA_NIR_PADRAO[1]),
     "faixa_max_cm", FAIXA_ABERTA[1], _MOTIVO_FAIXA),
    ("n2_com_ddsimca", lambda c: c.nivel == "N2", "ddsimca", True,
     ("o nivel N2 (puro x adulterado) roda o DD-SIMCA", "level N2 (pure vs adulterated) runs DD-SIMCA")),
) + tuple(
    (f"objetivo_{k}", (lambda c: c.objetivo != "classificacao"), k, False,
     ("este objetivo nao e classificacao: o motor ignoraria esta etapa",
      "this objective is not classification: the engine would skip this step"))
    for k in _TOGGLES_SO_CLASSIFICACAO
) + tuple(
    (f"objetivo_{k}", (lambda c: c.objetivo != "quantificacao"), k, False,
     ("este objetivo nao e quantificacao: o motor ignoraria esta etapa",
      "this objective is not quantification: the engine would skip this step"))
    for k in _TOGGLES_SO_QUANTIFICACAO
)

#: Sugestoes (nunca aplicadas): (id, quando, texto)
SUGESTOES: Tuple[Tuple[str, Callable[[Contexto, Any], bool], Tuple[str, str]], ...] = (
    ("grupo_sem_validacao_agrupada",
     lambda c, cfg: c.tem_grupo and not bool(getattr(cfg, "group_by_mae_id", True)),
     ("ha coluna de grupo declarada mas a validacao por grupo esta desligada: com replicas, "
      "a metrica sai otimista. Para aceitar: `validacao_group_aware: true`.",
      "a group column is declared but group-aware validation is off: with replicates the metric "
      "comes out optimistic. To accept: `validacao_group_aware: true`.")),
    ("censura_padrao_visivel",
     lambda c, cfg: c.modo_entrada == "multielementar",
     ("politica de censura em uso: `icp_politica_censura` (a analise e refeita com as duas "
      "politicas e o relatorio diz se a conclusao muda).",
      "censoring policy in use: `icp_politica_censura` (the analysis is redone with both policies "
      "and the report says whether the conclusion changes).")),
)

#: Recusas: (id, quando, mensagem com causa e acao)
RECUSAS: Tuple[Tuple[str, Callable[[Contexto, Any], bool], Tuple[str, str]], ...] = (
    ("n3_sem_concentracao",
     lambda c, cfg: c.nivel == "N3" and c.modo_entrada == "csv" and not c.tem_concentracao,
     ("o nivel N3 (quantificar) precisa de `coluna_concentracao` no modo csv. Informe a coluna com o "
      "teor, ou troque o nivel para N1 (classificar) ou N2 (puro x adulterado).",
      "level N3 (quantify) needs `coluna_concentracao` in csv mode. Give the content column, or "
      "change the level to N1 (classify) or N2 (pure vs adulterated).")),
)


def aplicar(cfg: Any, *, auto: Optional[bool] = None, lang: str = "PT") -> Resultado:
    """Avalia as regras no contexto de `cfg`. Com ajuste automatico ligado,
    aplica a lista branca em `cfg` (e guarda em `cfg.ajustes_automaticos`).
    `lang` escolhe o idioma das mensagens (o log do motor usa PT)."""
    L = 1 if str(lang).upper() == "EN" else 0
    if auto is None:
        auto = bool(getattr(cfg, "auto_adjust", True))
    ctx = contexto_de(cfg)
    r = Resultado()
    for rid, quando, msg in RECUSAS:
        if quando(ctx, cfg):
            r.erros.append(msg[L])
    if auto:
        for rid, quando_aj, campo, alvo, motivo in AJUSTES:
            if not quando_aj(ctx):
                continue
            attr = _attr(campo)
            atual = getattr(cfg, attr, None)
            if _igual(atual, alvo):
                continue
            setattr(cfg, attr, alvo)
            r.ajustes.append(Ajuste(rid, campo, _legivel(atual), _legivel(alvo), motivo[L]))
            ctx = contexto_de(cfg)             # regras seguintes enxergam o ajuste ja feito
        for filho, mae, objetivo in LIGAR_MAE:
            if ctx.objetivo != objetivo or not bool(getattr(cfg, _attr(filho), False)):
                continue
            attr = _attr(mae)
            atual = getattr(cfg, attr, None)
            if bool(atual):
                continue
            setattr(cfg, attr, True)
            r.ajustes.append(Ajuste(
                f"ligar_{mae}", mae, _legivel(atual), True,
                (f"`{filho}: true` so' roda com `{mae}: true`", f"`{filho}: true` only runs with `{mae}: true`")[L],
                (f"desligue `{filho}` (ou rode com --sem-ajuste-automatico)",
                 f"turn `{filho}` off (or run with --sem-ajuste-automatico)")[L]))
    for sid, quando, texto in SUGESTOES:
        if quando(ctx, cfg):
            r.sugestoes.append(texto[L])
    cfg.ajustes_automaticos = [dict(regra=a.regra, campo=a.campo, de=a.de, para=a.para, motivo=a.motivo)
                               for a in r.ajustes]
    cfg.sugestoes_contexto = list(r.sugestoes)
    return r


def ajustar_tardio(cfg: Any, regra: str, campo: str, novo: Any, motivo: Tuple[str, str], lang: str = "PT",
                   desfazer: Any = "") -> Optional[Ajuste]:
    """Ajuste que so' da' para decidir DEPOIS de ler os dados (eixo, numero de amostras). Mesmo contrato dos
    ajustes de `aplicar`: grava em `cfg.ajustes_automaticos` (vai para a configuracao efetiva) e `desfazer`
    o reverte ao fim da execucao, entao o `cfg` do usuario nao muda. Respeita `auto_adjust: false`."""
    if not bool(getattr(cfg, "auto_adjust", True)):
        return None
    attr = _attr(campo)
    atual = getattr(cfg, attr, None)
    if _igual(atual, novo):
        return None
    setattr(cfg, attr, novo)
    i = 1 if str(lang).upper() == "EN" else 0
    receita = desfazer[i] if isinstance(desfazer, (tuple, list)) else desfazer
    aj = Ajuste(regra, campo, _legivel(atual), _legivel(novo), motivo[i], receita)
    cfg.ajustes_automaticos = list(getattr(cfg, "ajustes_automaticos", []) or []) + [
        dict(regra=aj.regra, campo=aj.campo, de=aj.de, para=aj.para, motivo=aj.motivo)]
    return aj


def desfazer(cfg: Any, *, manter_registro: bool = False) -> int:
    """Reverte os ajustes automaticos ja registrados em `cfg`. Devolve quantos.
    `manter_registro=True` volta os valores mas deixa a lista (para relatorio)."""
    n = 0
    for a in reversed(list(getattr(cfg, "ajustes_automaticos", []) or [])):
        setattr(cfg, _attr(a["campo"]), a["de"])
        n += 1
    if not manter_registro:
        cfg.ajustes_automaticos = []
    return n


# Campos cujo valor e' caminho do usuario: a configuracao efetiva grava so' o nome final.
_CAMPOS_CAMINHO = ("pasta_dados", "pasta_saida", "arquivo_csv", "arquivo_grupos", "hsi_pasta_dataset",
                   "hsi_referencia_branco", "hsi_referencia_escuro", "sinal_referencia")


def texto_efetiva(cfg: Any) -> str:
    """config_efetiva.yaml: o que a execucao REALMENTE usou (depois do ajuste
    automatico), sem caminhos completos da maquina."""
    import os
    from guaraci.config_io import _CONFIG_SPEC, _attr_para_yaml, _fmt_yaml
    linhas = ["# Configuracao EFETIVA desta execucao (depois do ajuste automatico).",
              "# Caminhos de arquivo aparecem so' pelo nome final.", ""]
    for a in getattr(cfg, "ajustes_automaticos", []) or []:
        linhas.append(f"# Ajustado: {a['campo']} {_fmt(a['de'])} -> {_fmt(a['para'])}. Motivo: {a['motivo']}.")
    for s in _CONFIG_SPEC:
        v = _attr_para_yaml(s, cfg)
        if s["key"] in _CAMPOS_CAMINHO and isinstance(v, str) and v:
            v = os.path.basename(v.rstrip("/\\")) or "(definido)"
        linhas.append(f"{s['key']}: {_fmt_yaml(v)}")
    return "\n".join(linhas) + "\n"


def gravar_efetiva(cfg: Any, pasta: str, pasta_relatorios: str) -> None:
    """Grava config_efetiva.yaml na pasta do resultado e os ajustes/sugestoes em JSON."""
    import json
    import os
    with open(os.path.join(pasta, "config_efetiva.yaml"), "w", encoding="utf-8") as fh:
        fh.write(texto_efetiva(cfg))
    with open(os.path.join(pasta_relatorios, "ajustes_automaticos.json"), "w", encoding="utf-8") as fh:
        json.dump({"ajuste_automatico": bool(getattr(cfg, "auto_adjust", True)),
                   "ajustes": list(getattr(cfg, "ajustes_automaticos", []) or []),
                   "ajustes_hardware": list(getattr(cfg, "ajustes_hardware", []) or []),
                   "sugestoes": list(getattr(cfg, "sugestoes_contexto", []) or [])},
                  fh, ensure_ascii=False, indent=2, default=str)


def _igual(a: Any, b: Any) -> bool:
    if isinstance(b, bool):
        return bool(a) == b
    a, b = ("" if x is None else x for x in (a, b))   # campo opcional vazio: "" no padrao, None depois de salvar e reler
    return str(a).strip().lower() == str(b).strip().lower()


def _legivel(v: Any) -> Any:
    return v


def campos_visiveis(cfg: Any, campos: Sequence[str]) -> List[str]:
    """Remove as opcoes que nao se aplicam ao modo de entrada de `cfg`."""
    modo = str(getattr(cfg, "mode", "") or "")
    return [k for k in campos if k not in APLICA_A or modo in APLICA_A[k]]


# --------------------------------------------------------------------------
# Estado das opcoes: o que esta ligado, o que ficou sem efeito e o que nao se aplica
# --------------------------------------------------------------------------
_OBJ_ROTULO = {"classificacao": ("classificacao", "classification"), "quantificacao": ("quantificacao", "quantification"),
               "exploratorio": ("exploratorio", "exploratory")}


def _valor_e_padrao(chave: str, cfg: Any) -> Tuple[Any, Any]:
    import dataclasses
    from guaraci.config import Config
    attr = _attr(chave)
    padrao: Any = None
    for f in dataclasses.fields(Config):
        if f.name == attr:
            padrao = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
            break
    return getattr(cfg, attr, None), padrao


def _ligada(chave: str, cfg: Any) -> bool:
    try:
        return bool(getattr(cfg, _attr(chave), False))
    except KeyError:
        return False


def estado_opcoes(cfg: Any, lang: str = "PT") -> List[Dict[str, Any]]:
    """Estado de cada opcao do catalogo NESTA configuracao, como a execucao vai ve-la (depois do ajuste
    automatico, feito numa copia: `cfg` nao muda). `estado`: "ligada", "desligada", "alterada" (parametro fora do
    padrao, em uso), "sem_efeito" (escolhida, mas
    a etapa de que depende esta desligada), "fora_do_modo" ou "fora_do_objetivo"; `motivo` diz por que.
    So' entram opcoes liga/desliga e parametros que voce mudou do padrao."""
    import copy
    from guaraci.catalogo_opcoes import OPCOES
    from guaraci.config_io import _CONFIG_SPEC
    L = 1 if str(lang).upper() == "EN" else 0
    efetiva = copy.deepcopy(cfg)
    try:
        aplicar(efetiva, lang=lang)
    except Exception:  # noqa: BLE001 -- o estado e' informativo; uma regra quebrada nao derruba a tela
        efetiva = cfg
    ctx = contexto_de(efetiva)
    tipos = {s["key"]: s.get("tipo") for s in _CONFIG_SPEC}
    out: List[Dict[str, Any]] = []
    for chave, o in OPCOES.items():
        if chave not in tipos:
            continue
        booleana = tipos[chave] == "bool"
        valor, padrao = _valor_e_padrao(chave, efetiva)
        mudou = not _igual(valor, padrao) if padrao is not None else False
        if not booleana and not mudou:
            continue
        nome = o.get("nome", (chave, chave))[L]
        estado = ("ligada" if bool(valor) else "desligada") if booleana else "alterada"
        motivo = ""
        if chave in APLICA_A and ctx.modo_entrada not in APLICA_A[chave]:
            estado = "fora_do_modo"
            motivo = (f"nao se aplica ao modo de entrada '{ctx.modo_entrada}'",
                      f"does not apply to input mode '{ctx.modo_entrada}'")[L]
        elif chave in SO_OBJETIVO and ctx.objetivo not in SO_OBJETIVO[chave]:
            estado = "fora_do_objetivo"
            obj = (" ou " if L == 0 else " or ").join(_OBJ_ROTULO.get(o, (o, o))[L] for o in SO_OBJETIVO[chave])
            atual = _OBJ_ROTULO.get(ctx.objetivo, (ctx.objetivo,) * 2)[L]
            motivo = (f"so' vale na {obj}; o objetivo agora e' {atual}", f"only applies to {obj}; the goal now is {atual}")[L]
        elif (bool(valor) or not booleana) and PARAMETRO_DE.get(chave) == "ddsimca" and ctx.nivel == "N1" \
                and mudou:
            # o proprio ajuste desliga o DD-SIMCA no N1: mandar ligar `ddsimca: true` seria conselho errado
            estado = "sem_efeito"
            motivo = ("o nivel N1 (identificar a classe) nao usa o DD-SIMCA",
                      "level N1 (identify the class) does not use DD-SIMCA")[L]
        elif (bool(valor) or not booleana) and chave in PARAMETRO_DE \
                and PARAMETRO_SO_EM.get(chave, ctx.objetivo) == ctx.objetivo \
                and not _ligada(PARAMETRO_DE[chave], efetiva):
            estado = "sem_efeito"
            motivo = (f"precisa de `{PARAMETRO_DE[chave]}: true`", f"needs `{PARAMETRO_DE[chave]}: true`")[L]
        out.append(dict(chave=chave, nome=nome, estado=estado, motivo=motivo, valor=valor, tela=o.get("tela", "")))
    return out


def sem_efeito(cfg: Any, lang: str = "PT") -> List[Dict[str, Any]]:
    """Opcoes que VOCE escolheu (ligou, ou mudou do padrao) e que esta execucao nao vai usar, com o motivo."""
    out = []
    for e in estado_opcoes(cfg, lang):
        if e["estado"] == "sem_efeito":
            out.append(e)
        elif e["estado"] in ("fora_do_modo", "fora_do_objetivo"):
            valor, padrao = _valor_e_padrao(e["chave"], cfg)
            if (isinstance(padrao, bool) and bool(valor) and not padrao) or \
                    (not isinstance(padrao, bool) and padrao is not None and not _igual(valor, padrao)):
                out.append(e)
    return out


def a_ligar(cfg: Any, lang: str = "PT") -> List[Ajuste]:
    """Etapas-mae que o ajuste automatico vai ligar porque voce ligou um metodo que depende delas."""
    import copy
    copia = copy.deepcopy(cfg)
    r = aplicar(copia, lang=lang)
    return [a for a in r.ajustes if a.regra.startswith("ligar_")]


_MODOS_NOME = {"dx": "dx", "csv": "csv", "opus": "opus", "spc": "spc", "sp": "sp", "spa": "spa", "rmn": "rmn", "hplc": "hplc",
               "gcms": "gcms", "eem": "eem", "hsi": "hsi", "imagem": "imagem", "multielementar": "multielementar",
               "sintetico": "sintetico"}


def requisitos(chave: str, lang: str = "PT") -> str:
    """O que a opcao precisa para ter efeito (etapa ligada, objetivo, modo de entrada), em uma linha; "" se nada.
    E' a linha "Precisa de" da ajuda do campo (terminal e web), tirada das mesmas tabelas que o ajuste usa."""
    L = 1 if str(lang).upper() == "EN" else 0
    partes: List[str] = []
    mae = PARAMETRO_DE.get(chave)
    if mae:
        auto = any(f == chave for f, _m, _o in LIGAR_MAE)
        so_em = PARAMETRO_SO_EM.get(chave)
        quando = ((f" na {_OBJ_ROTULO[so_em][0]}", f" in {_OBJ_ROTULO[so_em][1]}")[L]) if so_em else ""
        partes.append((f"`{mae}: true`{quando}" + (" (ligada sozinha ao rodar)" if auto else ""),
                       f"`{mae}: true`{quando}" + (" (turned on by itself at run time)" if auto else ""))[L])
    objs = SO_OBJETIVO.get(chave)
    if objs:
        nomes = [_OBJ_ROTULO.get(o, (o, o))[L] for o in objs]
        partes.append(("objetivo " + " ou ".join(nomes), " or ".join(nomes) + " goal")[L])
    if chave in APLICA_A:
        modos = ", ".join(_MODOS_NOME.get(m, m) for m in APLICA_A[chave])
        partes.append((f"modo de entrada {modos}", f"input mode {modos}")[L])
    return "; ".join(partes)
