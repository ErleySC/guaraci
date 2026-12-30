"""pre_interpretacao.py -- leitura preliminar de uma rodada: o que cada grafico mostra, em numeros, e o que isso indica.

Pedido de 2026-12-26: ao terminar a rodada, o relatorio traz junto uma pre-interpretacao que liga os graficos aos
resultados ("este esta proximo do indicado, este nao esta tao bom, este nao esta tao ruim").

Como funciona (modulo de apresentacao, fora do nucleo congelado: nao calcula metrica nova do modelo):

- le o que a rodada JA gravou: resumo_modelo.txt (chaves canonicas), auditoria_delineamento.json, a tabela de
  figuras de merito da regressao, o resumo da PCA que `figuras.fig1_pca_scores` grava e a lista de graficos;
- cada item sai com o numero, o criterio usado, a fonte do criterio e os graficos onde se ve aquilo;
- quatro niveis: "proximo do indicado", "intermediario", "fora do indicado" e "nao da para concluir".
  Nao existe corte universal de bom/ruim: os criterios dizem o que foi conferido (ex.: "o intervalo do acerto
  no teste exclui o acaso"), e o corte sem norma publicada esta marcado como heuristico;
- nao contradiz o resto do programa por construcao: os achados de resultado sao os do registro unico do
  assistente (`assistente_regras.avaliar`, os mesmos da "Leitura do resultado" no terminal), o alerta de holdout
  da regressao e' o de `resultados_io.alerta_holdout_regressao`, a faixa do RPD e' a de
  `chemometric_stats.interpret_rpd`, e quando o cartao de resultado (`cartao_resultado`) existe a manchete e'
  o veredito dele;
- um problema critico de delineamento poe teto na leitura: nenhum item sai como "proximo do indicado" enquanto
  a auditoria marcar critico.

Nao le as imagens: o texto vem dos numeros que os graficos desenham. Teste: tests/test_pre_interpretacao.py.
Documentacao: MANUAL.md, secao 5.4b.
"""
from __future__ import annotations

import csv
import json
import math
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from guaraci.pre_interpretacao_guia import AVISOS_AUDITORIA, orientar, orientar_aviso, termos_dos_itens

__all__ = ["NIVEIS", "Leitura", "PreInterpretacao", "interpretar_execucao", "formatar_markdown",
           "formatar_terminal", "proximos_passos", "gravar_pre_interpretacao", "NOME_ARQUIVO", "NOME_RESUMO_PCA",
           "resumo_pca", "gravar_resumo_pca"]

NOME_ARQUIVO = "pre_interpretacao.md"
_NOME_RESUMO_CURTO = "pre_interpretacao_resumo.md"
NOME_RESUMO_PCA = "pca_resumo.json"

#: nivel -> (simbolo, rotulo PT, rotulo EN). Ordem = do pior para o melhor (a manchete usa o pior).
NIVEIS: Dict[str, Tuple[str, str, str]] = {
    "ruim": ("✗", "Fora do indicado", "Outside the indicated"),
    "inconclusivo": ("?", "Não dá para concluir", "Cannot conclude"),
    "medio": ("~", "Intermediário (nem bom, nem ruim)", "Intermediate (neither good nor bad)"),
    "ok": ("✓", "Próximo do indicado", "Close to the indicated"),
    "info": ("i", "Para registro", "For the record"),
}
_ORDEM = {k: i for i, k in enumerate(NIVEIS)}

#: Taxa de falso alarme dos limites de 95 % de T2, Q e DModX: ~5 % das amostras ficam fora por acaso.
_ALFA_LIMITES = 0.05
#: Abaixo deste p (binomial) o excesso de amostras fora dos limites nao e' acaso.
_P_EXCESSO = 0.01
#: Mesmo limiar do cartao de resultado e do assistente: abaixo dele o R2 "explica pouco do teor" (heuristico).
_R2_POUCO = 0.5
#: Separacao no plano PC1 x PC2 (heuristico do Guaraci, sem norma publicada; descritivo, nao e' validacao).
_PCA_SEPARADO, _PCA_PARCIAL = 0.90, 0.60

_HEURISTICO = ("heurístico do Guaraci, sem norma publicada", "Guaraci heuristic, no published norm")


def _t(pt: bool, txt_pt: str, txt_en: str) -> str:
    return txt_pt if pt else txt_en


def _fmt(v: Optional[float], pt: bool, casas: int = 2) -> str:
    if v is None or not math.isfinite(v):
        return "-"
    s = f"{v:.{casas}f}"
    return s.replace(".", ",") if pt else s


def _pct(v: Optional[float], pt: bool, casas: int = 0) -> str:
    return "-" if v is None else _fmt(100.0 * v, pt, casas) + " %"


def _num(v: Any) -> Optional[float]:
    try:
        f = float(str(v).strip().split()[0].rstrip("%"))
    except (TypeError, ValueError, IndexError):
        return None
    return f if math.isfinite(f) else None


def _p(p: float, pt: bool) -> str:
    return ("p < " + _fmt(0.001, pt, 3)) if p < 0.001 else f"p = {_fmt(p, pt, 3)}"


def _ref(chave: str) -> str:
    """Citacao curta + DOI do catalogo de referencias conferidas (catalogo_referencias)."""
    from guaraci.catalogo_referencias import REFS as REFERENCIAS
    r = REFERENCIAS.get(chave)
    if r is None:
        return chave
    nomes = [a.split(",")[0].strip() for a in r.autores.split(";") if a.strip()]
    if "et al" in r.autores or len(nomes) > 2:
        autor = f"{nomes[0]} et al."
    else:
        autor = " & ".join(nomes)
    return f"{autor} ({r.ano}), https://doi.org/{r.doi}"


#: "O que e' isso?" de cada item, em linguagem de quem nao conhece o termo. Chave = id do item (ou o seu comeco).
EXPLICACOES: Dict[str, Tuple[str, str]] = {
    "holdout_vs_acaso": (
        "Teste (holdout) são amostras separadas antes de montar o modelo. Acurácia balanceada é a média dos acertos de cada classe. Acaso é o que se acertaria no chute (1 em 3, com 3 classes). O intervalo de 95 % é a faixa em que o acerto verdadeiro provavelmente está.",
        "The test (holdout) set is samples set aside before building the model. Balanced accuracy is the mean hit rate over the classes. Chance is what guessing would give (1 in 3 with 3 classes). The 95 % interval is the range where the true hit rate probably lies."),
    "sem_holdout": (
        "Validação cruzada é separar os dados em partes e prever cada parte com um modelo feito com as outras. Teste (holdout) são amostras que não entram em nada disso.",
        "Cross-validation splits the data into parts and predicts each part with a model built on the others. A test (holdout) set is samples that take no part in any of this."),
    "acerto_por_classe": (
        "É a porcentagem de amostras de cada classe que o modelo identificou certo, uma classe por vez.",
        "The share of samples of each class that the model identified correctly, one class at a time."),
    "ic_nao_estimavel": (
        "Intervalo de confiança BCa é a margem de incerteza do acerto, calculada repetindo a conta com sorteios dos próprios dados.",
        "The BCa confidence interval is the uncertainty margin of the hit rate, computed by redoing the calculation on resamples of the data."),
    "holdout_vs_cv": (
        "RMSEP é o erro típico nas amostras de teste; RMSECV é o erro típico na validação cruzada. Os dois estão na unidade do teor.",
        "RMSEP is the typical error on the test samples; RMSECV is the typical error in cross-validation. Both are in the unit of the content."),
    "r2": (
        "R² diz quanto da diferença de teor entre as amostras o modelo consegue explicar: 1 é tudo, 0 é o mesmo que usar a média.",
        "R² says how much of the content difference between samples the model explains: 1 is all of it, 0 is the same as using the mean."),
    "rpd": (
        "RPD é quantas vezes a variação dos teores é maior que o erro do modelo. Quanto maior, mais o modelo consegue distinguir teores diferentes.",
        "RPD is how many times the spread of the contents is larger than the model error. The larger, the better the model tells contents apart."),
    "loq": (
        "LOQ (limite de quantificação) é o menor teor que o método consegue medir com um número confiável.",
        "LOQ (limit of quantification) is the lowest content the method can measure with a trustworthy number."),
    "intervalo_predicao": (
        "É a margem de erro (mais ou menos quanto) do teor previsto para uma amostra nova.",
        "The error margin (plus or minus how much) of the predicted content of a new sample."),
    "fora_T²": (
        "T² mede o quanto uma amostra está longe do centro das outras, dentro do que o modelo descreve. Valor alto = amostra extrema.",
        "T² measures how far a sample is from the centre of the others, within what the model describes. High = an extreme sample."),
    "fora_Q": (
        "Q é a parte do espectro da amostra que o modelo não consegue reconstruir. Valor alto = o espectro tem algo que o modelo não conhece.",
        "Q is the part of a sample's spectrum that the model cannot reconstruct. High = the spectrum has something the model does not know."),
    "fora_DModX": (
        "DModX é a distância da amostra ao modelo: a mesma sobra do espectro medida pelo Q, numa escala usada por outros programas (SIMCA).",
        "DModX is the distance of a sample to the model: the same leftover of the spectrum that Q measures, on a scale used by other software (SIMCA)."),
    "pca_sem_numeros": (
        "PCA é um resumo dos espectros em poucos eixos (componentes), sem usar as classes.",
        "PCA summarises the spectra into a few axes (components), without using the classes."),
    "pca_variancia": (
        "PC1 e PC2 são os dois eixos principais da PCA. Variância explicada é quanto da variação entre os espectros cada eixo mostra.",
        "PC1 and PC2 are the two main PCA axes. Explained variance is how much of the variation between spectra each axis shows."),
    "pca_separacao": (
        "O gráfico de scores é o mapa das amostras nos eixos da PCA. Amostras próximas têm espectros parecidos.",
        "The score plot is the map of the samples on the PCA axes. Samples that are close have similar spectra."),
    "sem_auditoria": (
        "A auditoria de delineamento confere se o jeito de coletar e separar as amostras permite confiar nos números.",
        "The design audit checks whether the way samples were collected and split allows the numbers to be trusted."),
    "auditoria:": (
        "A auditoria de delineamento confere se o jeito de coletar e separar as amostras permite confiar nos números. Crítico = o problema pode invalidar o resultado.",
        "The design audit checks whether the way samples were collected and split allows the numbers to be trusted. Critical = the problem may invalidate the result."),
    "garantia_agrupamento": (
        "Réplicas e medidas da mesma sessão ou lote precisam ficar juntas, do mesmo lado da validação. Se ficam divididas, o modelo acerta por reconhecer a sessão, não a amostra.",
        "Replicates and readings from the same session or batch must stay together, on the same side of the validation. If split, the model scores by recognising the session, not the sample."),
    "avisos_auditoria": (
        "São pontos que a auditoria pede para você conferir; sozinhos não invalidam o resultado.",
        "Points the audit asks you to check; on their own they do not invalidate the result."),
    "regra:": (
        "É um alerta do assistente do Guaraci sobre um padrão que costuma indicar problema no resultado.",
        "A warning from the Guaraci assistant about a pattern that usually points to a problem in the result."),
    "etapa_falhou": (
        "Uma parte que a rodada deveria entregar (por exemplo, a quantificação) não foi calculada. Os números que sobraram não a substituem.",
        "A part the run should deliver (for instance, quantification) was not computed. The numbers that remain do not replace it."),
    "sem_resumo": (
        "O resumo do modelo é o arquivo onde a rodada grava os números.",
        "The model summary is the file where the run writes its numbers."),
}

#: o que cada marca quer dizer (abre o relatorio)
SIGNIFICADO_NIVEL: Dict[str, Tuple[str, str]] = {
    "ok": ("o critério conferido foi cumprido.", "the checked criterion was met."),
    "medio": ("há uma ressalva: dá para usar com cuidado, depois de olhar o motivo.", "there is a caveat: usable with care, after looking at the reason."),
    "ruim": ("o critério não foi cumprido: não conte com este resultado.", "the criterion was not met: do not rely on this result."),
    "inconclusivo": ("faltam dados para dizer se está bom ou ruim.", "there is not enough data to say whether it is good or bad."),
    "info": ("número para conhecimento, sem julgamento.", "a number to know about, with no judgement."),
}

_GARANTIA = {"high": ("alta", "high"), "medium": ("média", "medium"), "none": ("nenhuma", "none")}

_CHECAGENS = {
    "agrupamento": ("proteção das réplicas na validação", "replicate protection in validation"),
    "unidade_independente": ("unidade realmente independente", "truly independent unit"),
    "confundimento_classe_sessao": ("classe misturada com a sessão de coleta", "class confounded with collection session"),
    "grupo_em_varias_classes": ("grupo presente em mais de uma classe", "group present in more than one class"),
    "classe_unica": ("uma classe só", "single class"),
    "duplicatas": ("espectros duplicados", "duplicate spectra"),
    "sinal_suspeito": ("espectro sem sinal ou com valor absurdo", "dead spectrum or absurd value"),
    "n_insuficiente": ("poucas unidades independentes", "too few independent units"),
    "faixa_validacao_uso": ("faixa calibrada comparada com a faixa de uso", "calibrated range against the working range"),
    "validacao_externa": ("falta de validação externa sua", "your own external validation is missing"),
}


def _checagem(nome: Any, pt: bool) -> str:
    par = _CHECAGENS.get(str(nome))
    return par[0 if pt else 1] if par else str(nome)


def explicar(ident: str, pt: bool) -> str:
    """"O que e' isso?" do item `ident`."""
    for chave, par in EXPLICACOES.items():
        if ident == chave or ident.startswith(chave + "_") or (chave.endswith(":") and ident.startswith(chave)):
            return par[0 if pt else 1]
    return ""


#: acentos que faltam na tabela de `reports._ACENTOS_PT` e aparecem nas regras de resultado.
_ACENTOS_EXTRA = {"critico": "crítico", "metrica": "métrica", "Nao": "Não", "selecao": "seleção", "sessao": "sessão",
                  "calibracao": "calibração", "sessoes": "sessões", "sao": "são", "entao": "então", "rejeicao": "rejeição",
                  "atipica": "atípica", "deteccao": "detecção", "diferencas": "diferenças", "diluicoes": "diluições",
                  "possivel": "possível", "estimavel": "estimável", "compativel": "compatível", "estatisticos": "estatísticos",
                  "replicas": "réplicas", "Dominio": "Domínio", "dominio": "domínio", "padroes": "padrões", "nivel": "nível", "fisicas": "físicas", "preve": "prevê", "heuristico": "heurístico", "grafico": "gráfico"}


def _acentos(texto: str) -> str:
    from guaraci.reports import _acentuar
    texto = _acentuar(texto)
    return re.sub(r"(?<![:/\\\w])(" + "|".join(_ACENTOS_EXTRA) + r")(?!\w)", lambda m: _ACENTOS_EXTRA[m.group(1)], texto)


# ------------------------------------------------------------------ estruturas
@dataclass
class Leitura:
    """Um item da pre-interpretacao."""
    id: str
    secao: str                     # classificacao | quantificacao | exploracao | outliers | delineamento
    nivel: str                     # chave de NIVEIS
    titulo: str
    numero: str                    # o numero lido, ja' formatado
    criterio: str                  # o que foi conferido
    fonte: str                     # de onde vem o criterio ("" = descritivo)
    texto: str                     # leitura em uma ou duas frases
    figuras: List[str] = field(default_factory=list)   # caminhos relativos a pasta da rodada
    porque: str = ""               # por que este item recebeu esta marca, em uma frase
    pode_indicar: str = ""         # explicacoes possiveis, que o programa nao testou (pre_interpretacao_guia)
    nao_permite: str = ""          # o que este numero nao deixa concluir
    fazer: str = ""                # proximo passo


@dataclass
class Aviso:
    """Um aviso do programa, como foi emitido, com o que pode indicar e o que fazer (vazios = sem orientacao)."""
    origem: str
    mensagem: str
    pode_indicar: str = ""
    fazer: str = ""


@dataclass
class PreInterpretacao:
    pasta: str
    tipo: str                      # classificacao | quantificacao | exploratorio | geral
    manchete: str
    nivel_geral: str
    leituras: List[Leitura]
    conversas: List[str]           # leituras que cruzam dois graficos/resultados
    limites: List[str]             # o que esta leitura nao faz
    lang: str = "PT"
    avisos: List[Aviso] = field(default_factory=list)   # tudo que o programa avisou na rodada


# ------------------------------------------------------------------ leitura da rodada
def _subpasta(pasta: str, chave: str) -> str:
    from guaraci.config import pasta_execucao
    return pasta_execucao(pasta, chave)


def _ler_cfg(pasta: str) -> Any:
    caminho = os.path.join(pasta, "config_efetiva.yaml")
    if not os.path.isfile(caminho):
        return None
    try:
        from guaraci.config_io import load_config
        return load_config(caminho)
    except Exception:  # noqa: BLE001 -- config antiga/ilegivel: segue so' com o resumo
        return None


def _objetivo(cfg: Any, resumo: str, pasta: str) -> str:
    if cfg is not None:
        try:
            from guaraci.modos_analise import CLASSIFICACAO, EXPLORATORIO, QUANTIFICACAO, resolve_objective
            obj = resolve_objective(cfg)
            return {CLASSIFICACAO: "classificacao", QUANTIFICACAO: "quantificacao",
                    EXPLORATORIO: "exploratorio"}.get(obj, "geral")
        except Exception:  # noqa: BLE001
            pass
    from guaraci.resumo_parse import modo_do_resumo
    if re.search(r"Explorat", os.path.basename(os.path.dirname(pasta.rstrip(os.sep))) or ""):
        return "exploratorio"
    return modo_do_resumo(resumo)


def _figuras(pasta: str) -> List[str]:
    from guaraci.config import NOME_GRAFICOS
    raiz = _subpasta(pasta, NOME_GRAFICOS)
    out: List[str] = []
    if os.path.isdir(raiz):
        for r, _d, arqs in os.walk(raiz):
            for a in arqs:
                if a.lower().endswith((".png", ".svg", ".pdf", ".jpg")):
                    out.append(os.path.relpath(os.path.join(r, a), pasta))
    return sorted(out)


def _figs(todas: Sequence[str], *prefixos: str) -> List[str]:
    return [f for f in todas if os.path.basename(f).startswith(prefixos)]


def _ler_csv_merito(pasta: str) -> List[Dict[str, str]]:
    from guaraci.config import NOME_TABELAS
    caminho = os.path.join(_subpasta(pasta, NOME_TABELAS), "regressao_figuras_de_merito.csv")
    try:
        with open(caminho, encoding="utf-8") as fh:
            return list(csv.DictReader(fh))
    except OSError:
        return []


def _ler_pca(pasta: str) -> Optional[Dict[str, Any]]:
    from guaraci.config import NOME_TABELAS
    caminho = os.path.join(_subpasta(pasta, NOME_TABELAS), NOME_RESUMO_PCA)
    try:
        with open(caminho, encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


# ------------------------------------------------------------------ resumo da PCA (gravado na rodada)
def resumo_pca(scores: Any, var_pct: Any, rotulos: Any) -> Dict[str, Any]:
    """Numeros do grafico de scores e do scree, para a pre-interpretacao: variancia por componente (%) e, com
    2+ classes, a fracao de amostras cujo centro de classe mais proximo no plano PC1 x PC2 e' o da propria
    classe (descritivo: a PCA nao viu as classes; nao e' um acerto de classificacao)."""
    import numpy as np
    S = np.asarray(scores, dtype=float)
    v = [float(x) for x in np.asarray(var_pct, dtype=float).ravel()]
    out: Dict[str, Any] = {"var_pct": v, "n": int(S.shape[0]) if S.ndim == 2 else 0}
    if rotulos is None or S.ndim != 2 or S.shape[1] < 2:
        return out
    rot = np.asarray(rotulos).astype(str)
    classes = sorted(set(rot.tolist()))
    out["n_por_classe"] = {c: int((rot == c).sum()) for c in classes}
    if len(classes) < 2:
        return out
    P = S[:, :2]
    centros = np.array([P[rot == c].mean(axis=0) for c in classes])
    d = ((P[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
    mais_perto = np.array(classes)[d.argmin(axis=1)]
    certo = mais_perto == rot
    out["fracao_centro_proprio"] = float(certo.mean())
    out["fracao_por_classe"] = {c: float(certo[rot == c].mean()) for c in classes}
    return out


def gravar_resumo_pca(scores: Any, var_pct: Any, rotulos: Any, cfg: Any) -> Optional[str]:
    """Grava <rodada>/Tabelas/pca_resumo.json. Falha nunca derruba a rodada (devolve None)."""
    try:
        pasta = str(getattr(cfg, "output_folder", "") or "")
        if not pasta or not os.path.isdir(pasta):
            return None
        from guaraci.config import NOME_TABELAS
        dest_dir = _subpasta(pasta, NOME_TABELAS)
        os.makedirs(dest_dir, exist_ok=True)
        destino = os.path.join(dest_dir, NOME_RESUMO_PCA)
        with open(destino, "w", encoding="utf-8") as fh:
            json.dump(resumo_pca(scores, var_pct, rotulos), fh, ensure_ascii=False, indent=1)
        return destino
    except Exception:  # noqa: BLE001 -- complemento de figura
        return None


# ------------------------------------------------------------------ regras
def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) para X ~ Binomial(n, p)."""
    from scipy.stats import binom
    return float(binom.sf(k - 1, n, p)) if k > 0 else 1.0


def _wilson(p: float, n: int) -> Tuple[float, float]:
    from guaraci.assistente_regras import _wilson as w
    return w(p, n)


def _de_achado(a: Any, pt: bool, secao: str, figuras: List[str]) -> Leitura:
    from guaraci.assistente_regras import citar
    nivel = {"critico": "ruim", "aviso": "medio"}.get(a.severidade, "info")
    mensagem, causa, fazer = a.mensagem, a.causa, a.fazer
    if pt:   # o registro de regras escreve sem acentos (console); no relatorio sai acentuado, como nos demais
        mensagem, causa, fazer = _acentos(mensagem), _acentos(causa), _acentos(fazer)
    crit = _t(pt, f"regra `{a.id}` do assistente (a mesma da Leitura do resultado no terminal)",
              f"assistant rule `{a.id}` (the same as the Result check in the terminal)")
    return Leitura(f"regra:{a.id}", secao, nivel, mensagem, "", crit,
                   "; ".join(citar(r) for r in a.refs), mensagem, figuras, porque=mensagem, pode_indicar=causa, fazer=fazer)


def _leituras_classificacao(r: Dict[str, Any], resumo: str, figs: List[str], pt: bool) -> List[Leitura]:
    from guaraci.resumo_parse import parse_accuracy_by_class
    out: List[Leitura] = []
    k = int(_num(r.get("Total classes")) or 0)
    acaso = 1.0 / k if k >= 2 else None
    f_conf = _figs(figs, "fig4_confusao", "fig2_plsda_scores", "fig_roc_auc")
    f_hold = _figs(figs, "fig_extra_holdout")
    ba_h, n_h = _num(r.get("Holdout balanced acc")), int(_num(r.get("Holdout n")) or 0)
    ba_cv = _num(r.get("Balanced accuracy"))
    if ba_h is not None and n_h > 0 and acaso is not None:
        n_tot, n_uni = _num(r.get("Total samples")), _num(r.get("N unidades independentes"))
        # replicas da mesma unidade nao sao independentes: o intervalo usa o numero aproximado de unidades do teste
        n_ef = max(1, int(round(n_h * n_uni / n_tot))) if (n_tot and n_uni and n_uni < n_tot) else n_h
        lo, hi = _wilson(ba_h, n_ef)
        if lo > acaso:
            nivel, txt = "ok", _t(pt, f"No teste, o acerto fica acima do acaso ({_pct(acaso, pt)}) mesmo no limite de baixo do intervalo.",
                                  f"On the test set the hit rate stays above chance ({_pct(acaso, pt)}) even at the lower end of the interval.")
        elif ba_h > acaso:
            nivel, txt = "medio", _t(pt, "O acerto no teste passa do acaso, mas o intervalo ainda inclui o acaso: o teste tem poucas leituras para afirmar.",
                                     "The test hit rate is above chance, but the interval still includes chance: the test has too few readings to say.")
        else:
            nivel, txt = "ruim", _t(pt, "No teste, o modelo não acerta mais que o acaso.", "On the test set the model does no better than chance.")
        out.append(Leitura(
            "holdout_vs_acaso", "classificacao", nivel,
            _t(pt, "Acerto no teste (holdout) comparado ao acaso", "Test (holdout) hit rate against chance"),
            _t(pt, f"acurácia balanceada {_fmt(ba_h, pt)} (IC 95 % de Wilson {_fmt(lo, pt)} a {_fmt(hi, pt)}, ~{n_ef} unidades em {n_h} leituras); acaso = {_fmt(acaso, pt)}",
               f"balanced accuracy {_fmt(ba_h, pt)} (Wilson 95 % CI {_fmt(lo, pt)} to {_fmt(hi, pt)}, ~{n_ef} units in {n_h} readings); chance = {_fmt(acaso, pt)}"),
            _t(pt, "o limite de baixo do intervalo passa do acaso (1/número de classes). O intervalo conta unidades (leituras do teste × unidades/leituras), porque réplicas da mesma unidade não são independentes. A regra de comparar com o acaso é do Guaraci; a referência é do princípio de validação.",
               "the lower end of the interval is above chance (1/number of classes). The interval counts units (test readings × units/readings), because replicates of the same unit are not independent. The rule of comparing with chance is Guaraci's; the reference supports the validation principle."),
            _ref("westad2015"), txt, f_hold + f_conf,
            porque=_t(pt, f"O pior caso do intervalo é {_fmt(lo, pt)} e o acaso é {_fmt(acaso, pt)}: "
                          + ("o pior caso ainda ganha do chute." if nivel == "ok" else
                             ("o acerto ganha do chute, mas o pior caso não." if nivel == "medio" else "o acerto não ganha do chute.")),
                      f"The low end of the interval is {_fmt(lo, pt)} and chance is {_fmt(acaso, pt)}: "
                      + ("even the worst case beats guessing." if nivel == "ok" else
                         ("the hit rate beats guessing, but the worst case does not." if nivel == "medio" else "the hit rate does not beat guessing.")))))
    elif ba_cv is not None:
        out.append(Leitura(
            "sem_holdout", "classificacao", "inconclusivo",
            _t(pt, "Sem conjunto de teste", "No test set"),
            _t(pt, f"acurácia balanceada na validação cruzada {_fmt(ba_cv, pt)}", f"cross-validated balanced accuracy {_fmt(ba_cv, pt)}"),
            _t(pt, "o número que vale como desempenho fora da amostra é o do teste (holdout)", "the number that counts as out-of-sample performance is the test (holdout) one"),
            _ref("esbensen2010"),
            _t(pt, "Só há a validação cruzada, que sai otimista quando participa das escolhas do modelo.",
               "Only cross-validation is available, and it comes out optimistic when it takes part in model choices."), f_conf,
            porque=_t(pt, "Nenhuma amostra foi separada para teste.", "No sample was set aside for testing.")))
    por_classe = parse_accuracy_by_class(resumo)
    if len(por_classe) >= 2:
        pior = min(por_classe, key=por_classe.get)
        melhor = max(por_classe.values())
        vp = por_classe[pior]
        if acaso is not None and vp <= acaso:
            nivel = "ruim"
        elif melhor - vp > 0.15:
            nivel = "medio"
        else:
            nivel = "ok"
        lista = ", ".join(f"{c} {_fmt(v, pt)}" for c, v in sorted(por_classe.items(), key=lambda x: x[1]))
        out.append(Leitura(
            "acerto_por_classe", "classificacao", nivel,
            _t(pt, "Acerto por classe (validação cruzada)", "Hit rate per class (cross-validation)"),
            lista,
            _t(pt, f"diferença entre a melhor e a pior classe até 0,15 ({_HEURISTICO[0]}); pior classe acima do acaso",
               f"gap between best and worst class up to 0.15 ({_HEURISTICO[1]}); worst class above chance"),
            "",
            (_t(pt, "Todas as classes acertam igual.", "Every class is hit equally.") if melhor - vp < 1e-9 else
             _t(pt, f"As classes acertam de forma parecida; a que mais erra é {pior}.", f"Classes are hit about equally; the one missed most is {pior}.")
             if nivel == "ok" else
             _t(pt, f"A classe {pior} é a que mais erra: veja na matriz de confusão com qual classe ela se confunde.",
                f"Class {pior} is the one missed most: see in the confusion matrix which class it is confused with.")),
            _figs(figs, "fig4_confusao"),
            porque=_t(pt, f"A melhor classe acerta {_fmt(melhor, pt)} e a pior {_fmt(vp, pt)}.",
                      f"The best class scores {_fmt(melhor, pt)} and the worst {_fmt(vp, pt)}.")))
    ci = str(r.get("BCa Holdout Bal.acc") or r.get("BCa Balanced acc.") or "")
    if "estimavel" in ci or "estimable" in ci:
        out.append(Leitura(
            "ic_nao_estimavel", "classificacao", "inconclusivo",
            _t(pt, "Intervalo de confiança (BCa) não estimável", "Confidence interval (BCa) not estimable"),
            _fmt(_num(ci), pt),
            _t(pt, "reamostragens sem variação não dão intervalo", "resamples without variation give no interval"),
            _ref("efron1987"),
            _t(pt, "Todas as reamostragens deram o mesmo valor (acerto perfeito ou poucos grupos por classe): não há como dizer a incerteza do número.",
               "Every resample gave the same value (perfect hit rate or too few groups per class): the uncertainty of the number cannot be stated."),
            f_hold,
            porque=_t(pt, "A conta da margem de incerteza não saiu, então não se sabe o quanto o número pode variar.",
                      "The uncertainty margin could not be computed, so it is unknown how much the number can vary.")))
    return out


def _linha_csv(linhas: List[Dict[str, str]], modelo: str = "pooled") -> Dict[str, Optional[float]]:
    for ln in linhas:
        if ln.get("modelo") == modelo:
            return {k: _num(v) for k, v in ln.items() if k != "modelo"}
    return {}


_RPD_EN = {"nao estimavel": "not estimable", "nao utilizavel": "not usable", "triagem grosseira": "rough screening",
           "triagem": "screening", "controle de qualidade": "quality control",
           "controle de processo / quantificacao": "process control / quantification"}
_RPD_PT = {"nao estimavel": "não estimável", "nao utilizavel": "não utilizável", "triagem grosseira": "triagem grosseira",
           "triagem": "triagem", "controle de qualidade": "controle de qualidade",
           "controle de processo / quantificacao": "controle de processo / quantificação"}


def _faixa_rpd(rpd: float, pt: bool = True) -> str:
    """A faixa de `chemometric_stats.interpret_rpd` (a mesma do resumo), so' traduzida."""
    from guaraci.chemometric_stats import interpret_rpd
    f = interpret_rpd(rpd)
    return (_RPD_PT if pt else _RPD_EN).get(f, f)


def _leitura_falhas(falhas: List[str], pt: bool) -> Leitura:
    """A rodada gravou que uma etapa principal falhou: nao ha' numero a aprovar."""
    itens = "; ".join(_acentos(f) if pt else f for f in falhas)
    return Leitura(
        "etapa_falhou", "geral", "ruim",
        _t(pt, "Parte do resultado principal não foi produzida", "Part of the main result was not produced"),
        "", _t(pt, "a rodada gravou ETAPAS_COM_FALHA.txt", "the run wrote ETAPAS_COM_FALHA.txt"), "",
        _t(pt, f"O que a rodada registrou: {itens} Corrija a causa e rode de novo.",
           f"What the run recorded (in Portuguese): {itens} Fix the cause and run again."), [],
        porque=_t(pt, "Uma etapa que entrega o resultado falhou.", "A step that delivers the result failed."))


def _leituras_quantificacao(resumo: str, csv_merito: List[Dict[str, str]], figs: List[str], pt: bool) -> List[Leitura]:
    from guaraci.resultados_io import alerta_holdout_regressao
    from guaraci.resumo_parse import parse_regressao
    out: List[Leitura] = []
    reg = parse_regressao(resumo)
    pooled, hold = reg.get("pooled") or {}, reg.get("holdout")
    csvp = _linha_csv(csv_merito)
    f_pred = _figs(figs, "figS2_pls_regressao", "figS2b_predito_medido_faixa")
    f_merito = _figs(figs, "figS3_merito_regressao")
    # 1) teste contra validacao cruzada (o mesmo alerta que o resumo imprime)
    alerta = alerta_holdout_regressao(dict(hold) if hold else None, pooled.get("rmsecv"), "pt" if pt else "en")
    if hold and hold.get("rmsep") is not None:
        r2h = hold.get("r2")
        k = hold.get("n_amostras")
        _am, _am_en = ("", "") if k is None else (f" de {k} amostras", f" from {k} samples")
        if alerta:
            nivel = "ruim" if (r2h is not None and r2h < 0) else "medio"
        else:
            nivel = "ok"
        out.append(Leitura(
            "holdout_vs_cv", "quantificacao", nivel,
            _t(pt, "Erro no teste (holdout) comparado à validação cruzada", "Test (holdout) error against cross-validation"),
            _t(pt, f"RMSEP do teste {_fmt(hold['rmsep'], pt, 3)} (n = {hold['n']} espectros{_am}, R² {_fmt(r2h, pt)}); RMSECV {_fmt(pooled.get('rmsecv'), pt, 3)}",
               f"test RMSEP {_fmt(hold['rmsep'], pt, 3)} (n = {hold['n']} spectra{_am_en}, R² {_fmt(r2h, pt)}); RMSECV {_fmt(pooled.get('rmsecv'), pt, 3)}"),
            _t(pt, "RMSEP do teste até 2× o RMSECV e R² do teste ≥ 0 (corte heurístico do Guaraci, o mesmo alerta do resumo_modelo.txt; a referência é do princípio de validar com teste)",
               "test RMSEP up to 2× the RMSECV and test R² ≥ 0 (Guaraci heuristic cut, the same alert as resumo_modelo.txt; the reference supports test-set validation)"),
            _ref("esbensen2010"),
            alerta or _t(pt, "O teste confirma a validação cruzada: o erro fora da amostra é da mesma ordem.",
                         "The test confirms cross-validation: the out-of-sample error is of the same order."),
            f_pred,
            porque={"ok": _t(pt, "O erro no teste não passa do dobro do erro da validação cruzada.", "The test error is at most twice the cross-validation error."),
                    "medio": _t(pt, "O erro no teste passa do dobro do erro da validação cruzada.", "The test error is more than twice the cross-validation error."),
                    "ruim": _t(pt, "No teste o modelo erra mais do que se usasse a média dos teores.", "On the test set the model errs more than using the mean content.")}[nivel]))
    elif pooled.get("rmsecv") is not None:
        out.append(Leitura(
            "sem_holdout_reg", "quantificacao", "inconclusivo",
            _t(pt, "Sem conjunto de teste", "No test set"),
            _t(pt, f"RMSECV {_fmt(pooled.get('rmsecv'), pt, 3)}", f"RMSECV {_fmt(pooled.get('rmsecv'), pt, 3)}"),
            _t(pt, "o número que vale como desempenho fora da amostra é o do teste (holdout)", "the number that counts as out-of-sample performance is the test (holdout) one"),
            _ref("esbensen2010"),
            _t(pt, "Só há a validação cruzada; ela não substitui amostras independentes.", "Only cross-validation is available; it does not replace independent samples."),
            f_pred,
            porque=_t(pt, "Nenhuma amostra foi separada para teste.", "No sample was set aside for testing.")))
    # 2) R2 (mesmo limiar do cartao de resultado)
    r2 = hold.get("r2") if hold else pooled.get("r2cv")
    if r2 is not None:
        fonte_r2 = _t(pt, "teste", "test") if hold else _t(pt, "validação cruzada", "cross-validation")
        nivel = "ruim" if r2 < 0 else ("medio" if r2 < _R2_POUCO else "ok")
        out.append(Leitura(
            "r2", "quantificacao", nivel,
            _t(pt, f"Quanto do teor o modelo explica ({fonte_r2})", f"How much of the content the model explains ({fonte_r2})"),
            f"R² {_fmt(r2, pt)}",
            _t(pt, f"R² ≥ {_fmt(_R2_POUCO, pt)} ({_HEURISTICO[0]}; o mesmo limiar do cartão de resultado); R² < 0 é pior que prever a média",
               f"R² ≥ {_fmt(_R2_POUCO, pt)} ({_HEURISTICO[1]}; the same threshold as the result card); R² < 0 is worse than predicting the mean"),
            "",
            {"ruim": _t(pt, "O modelo prevê pior que usar a média dos teores.", "The model predicts worse than using the mean content."),
             "medio": _t(pt, "O modelo explica pouco da variação do teor; os pontos do gráfico predito × referência se espalham longe da diagonal.",
                         "The model explains little of the content variation; the points of the predicted × reference plot spread far from the diagonal."),
             "ok": _t(pt, "Os pontos do gráfico predito × referência acompanham a diagonal. R² alto não diz se o erro serve ao seu uso: veja o RMSEP e o RPD.",
                      "The points of the predicted × reference plot follow the diagonal. A high R² does not say whether the error suits your use: see RMSEP and RPD.")}[nivel],
            f_pred,
            porque=_t(pt, f"R² de {_fmt(r2, pt)}, comparado com o mínimo de {_fmt(_R2_POUCO, pt)}.",
                      f"R² of {_fmt(r2, pt)}, compared with the minimum of {_fmt(_R2_POUCO, pt)}.")))
    # 3) RPD (faixa de chemometric_stats.interpret_rpd, com a ressalva dela)
    rpd, de_onde = None, ""
    for chave, rot in (("rpd_holdout", _t(pt, "teste", "test")), ("rpd", _t(pt, "validação interna", "internal validation")),
                       ("rpd_cv", _t(pt, "validação cruzada", "cross-validation"))):
        if csvp.get(chave) is not None:
            rpd, de_onde = csvp[chave], rot
            break
    especies_rpd = [(ln.get("modelo"), _num(ln.get("rpd_cv"))) for ln in csv_merito if ln.get("modelo") != "pooled"]
    especies_rpd = [(m, v) for m, v in especies_rpd if v is not None]
    if rpd is None and especies_rpd:
        rpd, de_onde = min(v for _m, v in especies_rpd), _t(pt, "validação cruzada, pior espécie", "cross-validation, worst species")
    if rpd is not None:
        faixa = _faixa_rpd(rpd, pt)
        # ✓ so' para RPD medido no teste: validacao interna e cruzada tambem escolheram o modelo.
        no_teste = csvp.get("rpd_holdout") is not None
        nivel = "ruim" if rpd < 2.0 else ("medio" if rpd < 3.0 or not no_teste else "ok")
        otimista = bool(alerta) and de_onde != _t(pt, "teste", "test")
        detalhe = ("; " + ", ".join(f"{m} {_fmt(v, pt, 1)}" for m, v in especies_rpd)) if especies_rpd else ""
        out.append(Leitura(
            "rpd", "quantificacao", nivel,
            _t(pt, "Erro relativo à variação dos teores (RPD)", "Error relative to the content variation (RPD)"),
            f"RPD {_fmt(rpd, pt, 1)} ({de_onde}){detalhe} -> {faixa}",
            _t(pt, "faixa de uso do RPD: < 2 não utilizável, 2 a 3 triagem, ≥ 3 controle de qualidade (convenção de NIR agrícola, sem fonte única para os cortes)",
               "RPD use band: < 2 not usable, 2 to 3 screening, ≥ 3 quality control (agricultural NIR convention, no single source for the cuts)"),
            _ref("williams2014") + _t(pt, " (definição); crítica aos cortes fixos: Esbensen, Geladi & Larsen (2014), NIR news 25(5):24-28",
                                      " (definition); critique of fixed cuts: Esbensen, Geladi & Larsen (2014), NIR news 25(5):24-28"),
            _t(pt, "Compare também o RMSEP com o erro aceito pelo seu método oficial: a faixa do RPD é só orientação.",
               "Also compare the RMSEP with the error your official method accepts: the RPD band is guidance only."),
            f_merito,
            porque=_t(pt, f"O RPD não foi medido no teste ({de_onde}), então não recebe ✓.",
                      f"This RPD was not measured on the test set ({de_onde}), so it gets no ✓.")
            if not no_teste and rpd >= 3.0 else
            _t(pt, f"A variação dos teores é {_fmt(rpd, pt, 1)} vezes o erro do modelo; essa marca começa em "
                          + {"ruim": "menos de 2.", "medio": "2 e vai até 3.", "ok": "3."}[nivel],
                      f"The spread of the contents is {_fmt(rpd, pt, 1)} times the model error; this mark is for "
                      + {"ruim": "less than 2.", "medio": "2 up to 3.", "ok": "3 or more."}[nivel])))
        if otimista:
            aviso_rpd = _t(pt, "Este RPD não vem do teste, e no teste o erro passou do dobro do da validação cruzada: não o cite como desempenho.",
                           "This RPD does not come from the test set, and there the error was more than twice the cross-validation one: it may be optimistic, do not cite it as performance.")
            if nivel == "medio" and rpd >= 3.0:
                out[-1].id = "rpd_otimista"   # fora da conversa R² × RPD, que fala de RPD baixo
                out[-1].nao_permite = _t(pt, "Não dá para dizer que o método serve para controle de processo com base neste RPD.",
                                         "This RPD does not support saying the method is fit for process control.")
                out[-1].porque = aviso_rpd
                out[-1].pode_indicar = _t(pt, "O erro real do modelo pode ser bem maior do que este RPD sugere.",
                                          "The real error of the model may be much larger than this RPD suggests.")
                out[-1].fazer = _t(pt, "Informe o RMSEP do teste junto do RPD, ou no lugar dele.", "Report the test RMSEP next to the RPD, or instead of it.")
            else:
                out[-1].porque += " " + aviso_rpd
    # 4) LOQ contra a faixa validada e contra o erro observado, por especie
    # O LOQ atual vem so' do ruido entre replicas (10 * delta_x * ||b||): nao ve o erro do modelo. Um LOQ menor que
    # o erro tipico fora da amostra nao se sustenta, e nao pode sair como "proximo do indicado".
    erro, nome_erro = (hold.get("rmsep") if hold else None), _t(pt, "erro no teste (RMSEP)", "test error (RMSEP)")
    if erro is None:
        erro, nome_erro = pooled.get("rmsecv"), _t(pt, "erro da validação cruzada (RMSECV)", "cross-validation error (RMSECV)")
    for esp in reg.get("especies") or []:
        faixa = str(esp.get("faixa_validacao") or "")
        m = re.match(r"\s*([-+]?\d+(?:\.\d+)?)\s*[,;]\s*([-+]?\d+(?:\.\d+)?)", faixa)
        loq = esp.get("loq")
        if loq is None:
            from guaraci.reports import _acentuar
            from guaraci.resultados_io import motivo_sem_lod
            motivo = motivo_sem_lod(None, next((c.get("r2cv") for c in csv_merito if c.get("modelo") == str(esp.get("especie"))), None), "pt" if pt else "en")
            out.append(Leitura(
                f"loq_{esp.get('especie')}", "quantificacao", "inconclusivo",
                _t(pt, f"Limite de detecção e de quantificação ({esp.get('especie')})", f"Detection and quantification limits ({esp.get('especie')})"),
                _t(pt, "não saiu número", "no number"),
                _t(pt, "R²cv ≥ 0,5 e leituras replicadas no treino", "R²cv ≥ 0.5 and replicate readings in training"),
                _ref("olivieri2006"),
                _t(pt, "Sem LOD/LOQ, não declare o menor teor que o método detecta ou quantifica.",
                   "Without LOD/LOQ, do not state the lowest content the method detects or quantifies."),
                f_merito, porque=_acentuar(f"LOD/LOQ {motivo}.") if pt else f"LOD/LOQ {motivo}."))
        if m and loq is not None:
            baixo = float(m.group(1))
            abaixo_do_erro = erro is not None and erro >= loq
            nivel = "medio" if loq > baixo else ("inconclusivo" if abaixo_do_erro else "ok")
            numero = _t(pt, f"LOQ {_fmt(loq, pt)}; faixa validada {_fmt(baixo, pt)} a {_fmt(float(m.group(2)), pt)}",
                        f"LOQ {_fmt(loq, pt)}; validated range {_fmt(baixo, pt)} to {_fmt(float(m.group(2)), pt)}")
            if erro is not None:
                numero += f"; {nome_erro} {_fmt(erro, pt, 3)}"
            texto = {
                "medio": _t(pt, "Os teores mais baixos da faixa estão abaixo do LOQ: ali o número previsto não deve ser reportado como quantificação.",
                            "The lowest contents of the range are below the LOQ: there the predicted number should not be reported as quantification."),
                "ok": _t(pt, "A faixa validada inteira fica acima do LOQ.", "The whole validated range lies above the LOQ."),
                "inconclusivo": _t(pt, "O LOQ calculado está provavelmente baixo demais: ele considera só o ruído entre réplicas, não o erro do modelo. Não o reporte como limite do método.",
                                   "The computed LOQ is probably too low: it accounts only for the noise between replicates, not for the model error. Do not report it as the method limit."),
            }[nivel]
            porque = _t(pt, f"O LOQ ({_fmt(loq, pt)}) é {'maior' if nivel == 'medio' else 'menor'} que o menor teor validado ({_fmt(baixo, pt)}).",
                        f"The LOQ ({_fmt(loq, pt)}) is {'above' if nivel == 'medio' else 'below'} the lowest validated content ({_fmt(baixo, pt)}).")
            if abaixo_do_erro:
                porque += _t(pt, f" Mas o {nome_erro}, {_fmt(erro, pt, 3)}, não é menor que o próprio LOQ: um teor desse tamanho não seria medido com número confiável.",
                             f" But the {nome_erro}, {_fmt(erro, pt, 3)}, is not smaller than the LOQ itself: a content of that size would not be measured with a trustworthy number.")
            out.append(Leitura(
                f"loq_{esp.get('especie')}", "quantificacao", nivel,
                _t(pt, f"Limite de quantificação frente à faixa ({esp.get('especie')})", f"Quantification limit against the range ({esp.get('especie')})"),
                numero,
                _t(pt, "o LOQ fica abaixo do menor teor validado e acima do erro típico fora da amostra (conferência de coerência do Guaraci, sem norma publicada)",
                   "the LOQ lies below the lowest validated content and above the typical out-of-sample error (Guaraci consistency check, no published standard)"),
                _ref("olivieri2006"), texto, f_merito, porque=porque))
        if esp.get("pi_validado") is False:
            out.append(Leitura(
                f"intervalo_predicao_{esp.get('especie')}", "quantificacao", "inconclusivo",
                _t(pt, f"Intervalo de predição ({esp.get('especie')})", f"Prediction interval ({esp.get('especie')})"),
                _t(pt, f"{esp.get('pi_n_grupos')} grupos de validação", f"{esp.get('pi_n_grupos')} validation groups"),
                _t(pt, "≥ 19 grupos independentes para α = 0,05 (conformal)", "≥ 19 independent groups for α = 0.05 (conformal)"),
                _ref("lei2018"),
                _t(pt, "Com poucos grupos, a margem de erro de uma amostra nova não tem garantia.",
                   "With few groups, the error margin of a new sample has no guarantee."),
                f_pred,
                porque=_t(pt, f"Há {esp.get('pi_n_grupos')} grupos de validação e são precisos pelo menos 19.",
                          f"There are {esp.get('pi_n_grupos')} validation groups and at least 19 are needed.")))
    return out


def _ids_fora(pasta: str) -> Dict[str, List[str]]:
    """Identificadores das amostras acima do limite de T2 e de Q (Tabelas/amostras_identificadores.csv)."""
    from guaraci.config import NOME_TABELAS
    caminho = os.path.join(_subpasta(pasta, NOME_TABELAS), "amostras_identificadores.csv")
    out: Dict[str, List[str]] = {"T²": [], "Q": []}
    try:
        with open(caminho, encoding="utf-8") as fh:
            for ln in csv.DictReader(fh, delimiter=";"):
                for nome, col in (("T²", "T2_outlier"), ("Q", "Q_outlier")):
                    if str(ln.get(col, "")).strip().lower() in ("true", "1", "sim", "yes"):
                        out[nome].append(str(ln.get("ID") or ln.get("indice") or "?"))
    except OSError:
        pass
    return out


def _pasta_tabelas(pasta: str) -> str:
    from guaraci.config import NOME_TABELAS
    return os.path.basename(_subpasta(pasta, NOME_TABELAS))


def _lista_ids(ids: List[str], maximo: int = 8) -> str:
    return ", ".join(ids[:maximo]) + (f" (+{len(ids) - maximo})" if len(ids) > maximo else "")


def _leituras_outliers(r: Dict[str, Any], figs: List[str], pt: bool, pasta: str = "") -> List[Leitura]:
    out: List[Leitura] = []
    ids = _ids_fora(pasta) if pasta else {}
    n = int(_num(r.get("Total samples")) or 0)
    if n <= 0:
        return out
    itens = (("N outliers T2", "T²", "fig3_outliers"), ("N outliers Q", "Q", "fig3_outliers"),
             ("N samples outside DModX", "DModX", "fig3_outliers"))
    espaco = "PCA" if r.get("Espaco de T2/Q") else "PLS-DA"   # uma unica classe: T2/Q vem da PCA
    for chave, nome, pref in itens:
        k = _num(r.get(chave))
        if k is None:
            continue
        k = int(k)
        esperado = _ALFA_LIMITES * n
        p = _binom_sf(k, n, _ALFA_LIMITES)
        nivel = "medio" if p < _P_EXCESSO else "ok"
        out.append(Leitura(
            f"fora_{nome}", "outliers", nivel,
            _t(pt, f"Amostras acima do limite de {nome} (95 %, modelo {espaco})",
               f"Samples above the {nome} limit (95 %, {espaco} model)"),
            _t(pt, f"{k} de {n} ({_pct(k / n, pt)}); esperado por acaso ~{_fmt(esperado, pt, 1)}; {_p(p, pt)}",
               f"{k} of {n} ({_pct(k / n, pt)}); expected by chance ~{_fmt(esperado, pt, 1)}; {_p(p, pt)}"),
            _t(pt, f"um limite de 95 % deixa ~5 % das amostras fora por acaso; excesso quando P(≥ {k}) < {_fmt(_P_EXCESSO, pt)} (binomial, regra do Guaraci; a referência é dos gráficos T² e Q)",
               f"a 95 % limit leaves ~5 % of samples out by chance; excess when P(≥ {k}) < {_P_EXCESSO} (binomial, a Guaraci rule; the reference is for the T² and Q charts)"),
            _ref("kourti1995"),
            (_t(pt, f"Mais amostras fora do limite de {nome} do que o acaso explica: veja se vêm da mesma sessão ou lote.",
                f"More samples outside the {nome} limit than chance explains: check whether they come from the same session or batch.")
             if nivel == "medio" else
             _t(pt, f"O número de amostras fora do limite de {nome} é compatível com o acaso.",
                f"The number of samples outside the {nome} limit is compatible with chance."))
            + (_t(pt, f" Amostras: {_lista_ids(ids[nome])} ({_pasta_tabelas(pasta)}/amostras_identificadores.csv).",
                  f" Samples: {_lista_ids(ids[nome])} ({_pasta_tabelas(pasta)}/amostras_identificadores.csv).") if ids.get(nome) else "")
            + (_t(pt, " O DModX não tem gráfico próprio: o número está no resumo_modelo.txt.",
                  " DModX has no plot of its own: the number is in resumo_modelo.txt.") if nome == "DModX" else ""),
            _figs(figs, pref) if nome != "DModX" else [],
            porque=(_t(pt, f"Há {k} amostras fora, e o acaso explicaria cerca de {_fmt(esperado, pt, 1)}.",
                       f"{k} samples are outside, and chance would explain about {_fmt(esperado, pt, 1)}."))))
    return out


def _conciliar_q_dmodx(leituras: List[Leitura], pt: bool) -> None:
    """Q e DModX sao o MESMO residuo por amostra com limites calculados de formas diferentes (pipeline.py:
    o DModX reapresenta o Q). Se um acusa excesso e o outro nao, a leitura nao pode escolher um dos dois."""
    q = next((x for x in leituras if x.id == "fora_Q"), None)
    d = next((x for x in leituras if x.id == "fora_DModX"), None)
    if q is None or d is None or q.nivel == d.nivel:
        return
    d.id += "_discorda"
    d.nivel = "inconclusivo"
    d.porque = _t(pt, "Duas medidas da mesma coisa (Q e DModX) deram respostas opostas.",
                  "Two measures of the same thing (Q and DModX) gave opposite answers.")
    d.texto = _t(pt, f"O DModX e o Q vêm do mesmo resíduo de cada amostra, mas com limites calculados de formas diferentes, e aqui discordam "
                     f"(Q: {q.numero.split(';')[0]}; DModX: {d.numero.split(';')[0]}). Não conclua sobre amostras fora do modelo por um só deles: "
                     "olhe o gráfico de T² e Q.",
                 f"DModX and Q come from the same residual of each sample, but with limits computed differently, and here they disagree "
                     f"(Q: {q.numero.split(';')[0]}; DModX: {d.numero.split(';')[0]}). Do not conclude about samples outside the model from one of them alone: "
                     "look at the T² and Q plot.")


def _leituras_pca(pca: Optional[Dict[str, Any]], figs: List[str], pt: bool) -> List[Leitura]:
    out: List[Leitura] = []
    f_scores, f_scree = _figs(figs, "fig1_pca_scores", "fig_biplot_pca"), _figs(figs, "fig1b_pca_scree")
    if not pca:
        if f_scores:
            out.append(Leitura(
                "pca_sem_numeros", "exploracao", "inconclusivo",
                _t(pt, "PCA", "PCA"), "-",
                _t(pt, "a rodada não gravou o resumo da PCA (rodada anterior a esta versão)",
                   "the run did not save the PCA summary (run older than this version)"),
                "", _t(pt, "Rode de novo para ter a leitura dos gráficos da PCA.", "Run again to get the reading of the PCA plots."),
                f_scores + f_scree,
                porque=_t(pt, "Os números da PCA não foram gravados nesta rodada.", "The PCA numbers were not saved for this run.")))
        return out
    v = [float(x) for x in pca.get("var_pct") or []]
    if len(v) >= 2:
        out.append(Leitura(
            "pca_variancia", "exploracao", "info",
            _t(pt, "Variância explicada pelas duas primeiras componentes", "Variance explained by the first two components"),
            _t(pt, f"PC1 {_fmt(v[0], pt, 1)} %, PC2 {_fmt(v[1], pt, 1)} % (soma {_fmt(v[0] + v[1], pt, 1)} %)",
               f"PC1 {_fmt(v[0], pt, 1)} %, PC2 {_fmt(v[1], pt, 1)} % (sum {_fmt(v[0] + v[1], pt, 1)} %)"),
            _t(pt, "descritivo: não há porcentagem certa, depende do pré-processamento e do quanto a variação é química",
               "descriptive: there is no right percentage, it depends on pre-processing and on how much of the variation is chemical"),
            "",
            _t(pt, f"O gráfico de scores mostra {_fmt(v[0] + v[1], pt, 1)} % da variação dos dados; o resto está nas componentes seguintes (scree).",
               f"The score plot shows {_fmt(v[0] + v[1], pt, 1)} % of the data variation; the rest is in the next components (scree)."),
            f_scree + f_scores))
    frac = pca.get("fracao_centro_proprio")
    if frac is not None:
        frac = float(frac)
        nivel = "ok" if frac >= _PCA_SEPARADO else ("medio" if frac >= _PCA_PARCIAL else "ruim")
        por = pca.get("fracao_por_classe") or {}
        pior = min(por, key=por.get) if por else None
        txt = {"ok": _t(pt, "No plano PC1 × PC2 as classes aparecem separadas, sem o modelo ter visto as classes.",
                         "In the PC1 × PC2 plane the classes appear separated, without the model having seen the classes."),
               "medio": _t(pt, f"No plano PC1 × PC2 as classes se sobrepõem em parte{f' (mais a {pior})' if pior else ''}; a diferença pode estar em componentes seguintes ou precisar de um modelo supervisionado.",
                           f"In the PC1 × PC2 plane the classes partly overlap{f' (most {pior})' if pior else ''}; the difference may lie in later components or need a supervised model."),
               "ruim": _t(pt, "No plano PC1 × PC2 as classes se misturam: a maior variação dos dados não é a diferença entre classes.",
                          "In the PC1 × PC2 plane the classes mix: the largest data variation is not the difference between classes.")}[nivel]
        out.append(Leitura(
            "pca_separacao", "exploracao", nivel,
            _t(pt, "Separação das classes no gráfico de scores da PCA", "Class separation in the PCA score plot"),
            _t(pt, f"{_pct(frac, pt)} das amostras ficam mais perto do centro da própria classe",
               f"{_pct(frac, pt)} of samples lie closest to their own class centre"),
            _t(pt, f"≥ {_pct(_PCA_SEPARADO, pt)} separadas, {_pct(_PCA_PARCIAL, pt)} a {_pct(_PCA_SEPARADO, pt)} sobreposição parcial ({_HEURISTICO[0]}); descritivo, não é acerto de classificação",
               f"≥ {_pct(_PCA_SEPARADO, pt)} separated, {_pct(_PCA_PARCIAL, pt)} to {_pct(_PCA_SEPARADO, pt)} partial overlap ({_HEURISTICO[1]}); descriptive, not a classification hit rate"),
            "", txt, f_scores,
            porque=_t(pt, f"{_pct(frac, pt)} das amostras caem perto do centro da própria classe; separadas é a partir de {_pct(_PCA_SEPARADO, pt)}.",
                      f"{_pct(frac, pt)} of samples fall near their own class centre; separated starts at {_pct(_PCA_SEPARADO, pt)}.")))
    return out


def _leituras_delineamento(achados: List[Dict[str, str]], r: Dict[str, Any], pt: bool, valida: bool = True) -> List[Leitura]:
    out: List[Leitura] = []
    if not achados:
        out.append(Leitura(
            "sem_auditoria", "delineamento", "inconclusivo",
            _t(pt, "Auditoria de delineamento", "Design audit"), "-",
            _t(pt, "a rodada não gravou auditoria_delineamento.json", "the run did not save auditoria_delineamento.json"),
            _ref("kapoor2023"),
            _t(pt, "Sem a auditoria não dá para dizer se a validação mede o que parece medir.",
               "Without the audit it cannot be said whether validation measures what it seems to."), [],
            porque=_t(pt, "O arquivo da auditoria não existe nesta rodada.", "The audit file does not exist for this run.")))
        return out
    from guaraci.idioma_relatorio import achado as traduz
    crit = [a for a in achados if str(a.get("severidade", "")).lower() in ("critico", "critical")]
    avisos = [a for a in achados if str(a.get("severidade", "")).lower() in ("aviso", "warning")]
    lang = "pt" if pt else "en"
    for a in crit:
        out.append(Leitura(
            f"auditoria:{a.get('nome')}", "delineamento", "ruim",
            _t(pt, f"Problema crítico de delineamento: {_checagem(a.get('nome'), pt)}", f"Critical design problem: {_checagem(a.get('nome'), pt)}"),
            "", _t(pt, "auditoria de delineamento (resumo_modelo.txt)", "design audit (resumo_modelo.txt)"),
            _ref("kapoor2023"), traduz(str(a.get("mensagem", "")), lang), [],
            porque=_t(pt, "A auditoria classificou este problema como crítico.", "The audit classed this problem as critical.")))
    garantia = str(r.get("Grouping guarantee") or "").split()[0:1]
    g = garantia[0].lower() if garantia else ""
    if valida and g in ("medium", "none"):   # no exploratorio nao ha validacao a proteger
        out.append(Leitura(
            "garantia_agrupamento", "delineamento", "medio" if g == "medium" else "ruim",
            _t(pt, "Garantia de que os grupos da validação são independentes", "Guarantee that validation groups are independent"),
            _GARANTIA[g][0 if pt else 1], _t(pt, "garantia alta = grupos pela estrutura de pastas/sessão; média = grupos declarados por você, não conferíveis",
                  "high guarantee = groups from folder/session structure; medium = groups you declared, not checkable"),
            _ref("kapoor2023"),
            _t(pt, "Os números da validação valem se os grupos que você declarou forem de fato independentes (sessão, lote, dia).",
               "The validation numbers hold if the groups you declared are really independent (session, batch, day)."), [],
            porque=(_t(pt, "Os grupos foram declarados por você, e o programa não consegue conferir se são independentes.",
                       "You declared the groups, and the program cannot check that they are independent.") if g == "medium" else
                    _t(pt, "Não há grupo: réplicas podem ter ido para os dois lados da validação.",
                       "There is no group: replicates may have gone to both sides of the validation."))))
    n_aviso = len(avisos)
    if n_aviso:
        out.append(Leitura(
            "avisos_auditoria", "delineamento", "info",
            _t(pt, "Avisos da auditoria de delineamento", "Design audit warnings"),
            str(n_aviso), _t(pt, "lista completa no bloco 'Auditoria de delineamento' do resumo_modelo.txt",
                             "full list in the 'Design audit' block of resumo_modelo.txt"),
            "", "; ".join(_checagem(a.get("nome"), pt) for a in avisos), [],
            porque=_t(pt, "A auditoria deixou avisos, nenhum deles crítico por si.", "The audit left warnings, none of them critical on its own.")))
    return out


def _manchete(resumo: str, achados_aud: List[Dict[str, str]], leituras: List[Leitura], pt: bool,
              tipo: str = "geral") -> Tuple[str, str]:
    pior = min((x.nivel for x in leituras if x.nivel != "info"), key=lambda k: _ORDEM[k], default="inconclusivo")
    propria, contagem, critica = _manchete_propria(leituras, pt)
    if any(x.id == "etapa_falhou" for x in leituras):
        frase = _t(pt, "Não cite esta rodada como resultado: parte do resultado principal não foi produzida.",
                   "Do not cite this run as a result: part of the main result was not produced.")
        return (f"{frase} ({contagem})" if contagem else frase), pior
    if tipo == "exploratorio" and not contagem and not critica and any(x.nivel == "info" for x in leituras):
        # so' ha' descricao (variancia, cargas): nao falta numero, falta o que aprovar ou reprovar
        return _t(pt, "Rodada exploratória: não há modelo para aprovar ou reprovar. Os itens abaixo descrevem os dados.",
                  "Exploratory run: there is no model to approve or reject. The items below describe the data."), pior
    if tipo == "exploratorio" or critica:   # o cartao le metricas de modelo, que o objetivo exploratorio nao tem
        return propria, pior
    try:   # cartao de resultado (interface): quando existe, a manchete abre com o veredito dele, para nao haver dois
        from guaraci.cartao_resultado import montar_cartao
        c = montar_cartao(resumo, achados_aud, "PT" if pt else "EN")
    except Exception:  # noqa: BLE001 -- modulo ausente (antes da interface nova) ou resumo inesperado
        return propria, pior
    if pior == "ruim" and c.get("veredito") != "nao_citar":
        return propria, pior     # o cartao nao olha o item fora do indicado: vale o mais severo
    return (f"{c.get('veredito_txt')} ({contagem})" if contagem else str(c.get("veredito_txt"))), pior


def _manchete_propria(leituras: List[Leitura], pt: bool) -> Tuple[str, str, bool]:
    """(frase, contagem por nivel, ha' problema critico)."""
    n = {k: sum(1 for x in leituras if x.nivel == k) for k in NIVEIS}
    contagem = ", ".join(f"{n[k]} {NIVEIS[k][1 if pt else 2].lower()}" for k in ("ok", "medio", "ruim", "inconclusivo") if n[k])
    if any(x.id.startswith("auditoria:") for x in leituras) or any(x.nivel == "ruim" and x.id.startswith("regra:") for x in leituras):
        return _t(pt, "Não cite estes números ainda: há problema crítico de delineamento ou de resultado.",
                  "Do not cite these numbers yet: there is a critical design or result problem."), contagem, True
    contagem = ", ".join(f"{n[k]} {NIVEIS[k][1 if pt else 2].lower()}" for k in ("ok", "medio", "ruim", "inconclusivo") if n[k])
    if n["ruim"]:
        frase = _t(pt, "Há resultado fora do indicado: comece pelos itens ✗.", "There is a result outside the indicated: start with the ✗ items.")
    elif n["medio"] or n["inconclusivo"]:
        frase = _t(pt, "Promissor, mas com ressalvas: leia os itens ~ e ? antes de citar os números.",
                   "Promising, but with caveats: read the ~ and ? items before citing the numbers.")
    elif n["ok"]:
        frase = _t(pt, "Os critérios conferidos foram cumpridos; confirme com amostras independentes.",
                   "The checked criteria were met; confirm with independent samples.")
    else:
        frase = _t(pt, "Não há números suficientes para uma leitura.", "There are not enough numbers for a reading.")
    return (f"{frase} ({contagem})" if contagem else frase), contagem, False


def _teto_critico(leituras: List[Leitura], pt: bool) -> None:
    """Com problema critico de delineamento nenhum item sai como 'proximo do indicado'."""
    if not any(x.id.startswith("auditoria:") for x in leituras):
        return
    for x in leituras:
        if x.nivel == "ok" and x.secao != "delineamento":
            x.nivel = "inconclusivo"
            x.porque = _t(pt, "Há um problema crítico de delineamento, então este número não pode ser julgado.",
                          "There is a critical design problem, so this number cannot be judged.")
            x.texto += _t(pt, " (Rebaixado: a auditoria marcou problema crítico, então este número pode não medir o que parece.)",
                          " (Downgraded: the audit flagged a critical problem, so this number may not measure what it seems to.)")


def _conversas(tipo: str, leituras: List[Leitura], r: Dict[str, Any], pca: Optional[Dict[str, Any]], pt: bool) -> List[str]:
    """Leituras que cruzam dois graficos ou resultados."""
    out: List[str] = []
    por = {x.id: x for x in leituras}
    frac = (pca or {}).get("fracao_centro_proprio")
    ba = _num(r.get("Holdout balanced acc")) or _num(r.get("Balanced accuracy"))
    if tipo == "classificacao" and frac is not None and ba is not None:
        frac = float(frac)
        if frac < _PCA_SEPARADO and ba >= 0.9:
            out.append(_t(pt, f"PCA × PLS-DA: a PCA mistura parte das classes ({_pct(frac, pt)} no centro próprio), mas o PLS-DA acerta {_fmt(ba, pt)}. "
                              "É comum (o PLS-DA procura a direção que separa as classes), mas com poucas unidades confira o teste de permutação e a ficha anti-vazamento antes de confiar.",
                          f"PCA × PLS-DA: the PCA mixes part of the classes ({_pct(frac, pt)} at their own centre), but PLS-DA hits {_fmt(ba, pt)}. "
                              "This is common (PLS-DA looks for the direction that separates classes), but with few units check the permutation test and the leakage sheet before trusting it."))
        elif frac >= _PCA_SEPARADO and ba >= 0.9:
            out.append(_t(pt, "PCA × PLS-DA: as classes já se separam na PCA e o PLS-DA acerta alto; os dois gráficos contam a mesma história.",
                          "PCA × PLS-DA: the classes already separate in the PCA and PLS-DA hits high; the two plots tell the same story."))
        elif frac >= _PCA_SEPARADO and ba < 0.7:
            out.append(_t(pt, f"PCA × PLS-DA: a PCA separa as classes, mas o PLS-DA acerta só {_fmt(ba, pt)}. Desconfie: a separação da PCA pode vir de sessão ou lote, que a validação agrupada não deixa o modelo usar.",
                          f"PCA × PLS-DA: the PCA separates the classes, but PLS-DA hits only {_fmt(ba, pt)}. Be wary: the PCA separation may come from session or batch, which grouped validation does not let the model use."))
    if "regra:acuracia_perfeita" in por and "ic_nao_estimavel" in por:
        out.append(_t(pt, "Acerto de 100 % sem intervalo de confiança: o número não diz quanto o modelo erraria em amostras novas.",
                      "100 % hit rate with no confidence interval: the number does not say how much the model would miss on new samples."))
    if por.get("fora_DModX") is not None and por["fora_DModX"].nivel == "medio" and por.get("holdout_vs_acaso", Leitura("", "", "", "", "", "", "", "")).nivel == "ok" \
            and not por["fora_DModX"].id.endswith("_discorda"):
        out.append(_t(pt, "Acerto alto com muitas amostras fora do DModX: o modelo classifica bem, mas parte das amostras tem espectro que ele não descreve; em amostras novas parecidas com essas, a classe prevista merece conferência.",
                      "High hit rate with many samples outside DModX: the model classifies well, but part of the samples have spectra it does not describe; for new samples like these, the predicted class deserves checking."))
    if tipo == "quantificacao" and por.get("r2") is not None and por.get("rpd") is not None and por["r2"].nivel == "ok" and por["rpd"].nivel in ("ruim", "medio") and not por["rpd"].porque.startswith(("Este RPD", "This RPD")):
        out.append(_t(pt, "R² × RPD: o R² é bom, mas o RPD fica na faixa de triagem ou abaixo; R² alto com faixa larga de teores não garante erro pequeno para o seu uso.",
                      "R² × RPD: R² is good, but RPD is in the screening band or below; a high R² with a wide content range does not guarantee a small error for your use."))
    return out


# ------------------------------------------------------------------ avisos da rodada
def _avisos_do_resumo(resumo: str) -> List[str]:
    """Linhas [AVISO]/[ALERTA] do resumo_modelo.txt, com as continuacoes mais recuadas."""
    out: List[str] = []
    linhas = resumo.splitlines()
    for i, ln in enumerate(linhas):
        m = re.match(r"^(\s*)\[(?:AVISO|ALERTA)\]\s*(.*)$", ln)
        if not m:
            continue
        partes = [m.group(2).strip()]
        for seg in linhas[i + 1:]:
            if not seg.strip() or len(seg) - len(seg.lstrip()) <= len(m.group(1)) or seg.lstrip().startswith("["):
                break
            partes.append(seg.strip())
        out.append(" ".join(p for p in partes if p))
    return out


def _sem_codigos(texto: str, pt: bool) -> str:
    """Troca o codigo interno de garantia (medium, none) pelo nome no idioma."""
    return re.sub(r"(agrupamento|grouping)(: )(high|medium|none)\b",
                  lambda m: m.group(1) + m.group(2) + _GARANTIA[m.group(3)][0 if pt else 1], texto)


def _avisos_da_rodada(rel: str, resumo: str, achados_aud: List[Dict[str, str]], pt: bool) -> List[Aviso]:
    from guaraci import coleta_avisos, idioma_console
    from guaraci.idioma_relatorio import achado as traduz
    from guaraci.idioma_relatorio import vazamentos
    out: List[Aviso] = []
    vistos: List[str] = []

    def chave(t: str) -> str:
        return re.sub(r"\W+", "", re.sub(r"\[[^\]]*\]", "", t)).lower()[:80]

    nomes_aud = tuple(f"{a.get('nome')}:" for a in achados_aud)
    for a in achados_aud:
        if str(a.get("severidade", "")).lower() not in ("aviso", "warning", "critico", "critical"):
            continue
        nome, msg = str(a.get("nome")), str(a.get("mensagem", ""))
        vistos.append(chave(msg))
        par = AVISOS_AUDITORIA.get(nome)
        out.append(Aviso(_t(pt, "auditoria", "audit") + f": {_checagem(nome, pt)}",
                         _sem_codigos(_acentos(msg), pt) if pt else traduz(msg, "en"), "", par[0 if pt else 1] if par else ""))
    for origem, mensagens in ((_t(pt, "durante a rodada", "during the run"), coleta_avisos.ler(rel)),
                              (_t(pt, "resumo do modelo", "model summary"), _avisos_do_resumo(resumo))):
        for msg in mensagens:
            # a auditoria ja' entrou acima, item por item; "Grouping guarantee: X" so' remete ao resumo
            sem_marca = re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", msg)
            if (achados_aud and ("[AUDITORIA]" in msg or sem_marca.startswith(nomes_aud))) or "Grouping guarantee:" in msg:
                continue
            limpa = " ".join(re.sub(r"^\s*(\[[^\]]*\]\s*)+", "", msg).split())
            k = chave(limpa)
            if not k or any(k in v or v in k for v in vistos if v):
                continue
            vistos.append(k)
            pode, fazer = orientar_aviso(msg, pt)
            if pt:
                texto = _acentos(limpa)
            else:   # o que o programa ainda nao traduz sai no original, marcado
                texto = idioma_console.traduzir_texto(limpa, "en")
                if vazamentos(texto, "en"):
                    texto = f"(message in Portuguese) {texto}"
            out.append(Aviso(origem, texto, pode, fazer))
    return out


def _leituras_ddsimca(resumo: str, pt: bool) -> List[Leitura]:
    """Os numeros do DD-SIMCA. So' marca ✗ abaixo de 50 % (heuristica do Guaraci: nao ha' corte publicado)."""
    from guaraci.cartao_resultado import _DDSIMCA

    def _nivel(numeros: str) -> str:
        v = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", numeros.split("(")[0])]
        return "ruim" if any(x < 50.0 for x in v) else "info"

    return [Leitura(
        f"ddsimca:{classe.strip()}", "classificacao", _nivel(numeros),
        _t(pt, f"DD-SIMCA: {classe.strip()}", f"DD-SIMCA: {classe.strip()}"), numeros.strip(),
        _t(pt, "sensibilidade (amostras puras aceitas) e especificidade (adulteradas recusadas); ✗ abaixo de 50 % (heurístico do Guaraci)",
           "sensitivity (pure samples accepted) and specificity (adulterated samples rejected); ✗ below 50 % (Guaraci heuristic)"), "",
        _t(pt, "Com poucas amostras puras ou adulteradas estes números variam muito; confira as contagens ao lado.",
           "With few pure or adulterated samples these numbers vary widely; check the counts beside them."), [],
        porque=_t(pt, "Uma única espécie: o resultado é o DD-SIMCA.", "A single species: the result is DD-SIMCA."))
        for classe, numeros in _DDSIMCA.findall(resumo)]


# ------------------------------------------------------------------ ponto de entrada
def interpretar_execucao(pasta: str, lang: str = "PT") -> PreInterpretacao:
    """Pre-interpretacao da rodada gravada em `pasta` (pasta da execucao, a que tem Relatorios/ e Graficos/)."""
    from guaraci import assistente_regras as ar
    from guaraci.config import NOME_RELATORIOS
    from guaraci.resultados_io import load_design_audit
    from guaraci.resumo_parse import ler_resumo_canonico
    pt = str(lang).upper() != "EN"
    rel = _subpasta(pasta, NOME_RELATORIOS)
    resumo = ler_resumo_canonico(os.path.join(rel, "resumo_modelo.txt")) or ""
    r = ar.resultado_de_resumo(resumo)
    cfg = _ler_cfg(pasta)
    tipo = _objetivo(cfg, resumo, pasta)
    figs = _figuras(pasta)
    achados_aud = load_design_audit(rel)
    pca = _ler_pca(pasta)
    from guaraci.cartao_resultado import ler_falhas_etapa
    falhas = ler_falhas_etapa(pasta)
    leituras: List[Leitura] = [_leitura_falhas(falhas, pt)] if falhas else []
    leituras += _leituras_delineamento(achados_aud, r, pt, valida=tipo != "exploratorio") if resumo else []
    # autenticacao de uma especie: acerto, permutacao e afins nao existem; o que se le e' o DD-SIMCA
    uma_classe = tipo == "classificacao" and _num(r.get("Total classes")) == 1 and "sens(LOGO)/" in resumo
    if uma_classe:
        leituras += _leituras_ddsimca(resumo, pt)
    elif tipo == "classificacao":
        leituras += _leituras_classificacao(r, resumo, figs, pt)
    elif tipo == "quantificacao":
        leituras += _leituras_quantificacao(resumo, _ler_csv_merito(pasta), figs, pt)
    leituras += _leituras_pca(pca, figs, pt)
    if resumo and tipo == "classificacao":
        # T2/Q/DModX do resumo sao do espaco do PLS-DA: so' dizem algo quando o objetivo e' classificar
        leituras += _leituras_outliers(r, figs, pt, pasta)
        _conciliar_q_dmodx(leituras, pt)
    if resumo:
        # mesmos achados da "Leitura do resultado" do terminal: nada aqui pode dizer o contrario deles
        f_val = _figs(figs, "fig_extra_holdout", "fig_extra_wold", "figS1_selecao_lvs")
        leituras += [_de_achado(a, pt, "validacao", f_val)
                     for a in ar.avaliar(cfg, None, r, "PT" if pt else "EN", momentos=["resultado"])
                     if a.id != "auditoria_critica"   # a auditoria ja' entra item por item acima
                     and not (uma_classe and a.id.startswith(("acuracia", "permutacao", "r2y", "q2")))]
    if not resumo:
        leituras.append(Leitura(
            "sem_resumo", "geral", "inconclusivo", _t(pt, "Resumo da rodada", "Run summary"), "-",
            _t(pt, "a pasta não tem Relatorios/resumo_modelo.txt", "the folder has no Reports/resumo_modelo.txt"), "",
            _t(pt, "Sem o resumo não há números para interpretar.", "Without the summary there are no numbers to interpret."), [],
            porque=_t(pt, "Falta o arquivo com os números.", "The file with the numbers is missing.")))
    _teto_critico(leituras, pt)
    for x in leituras:
        pode, nao, fazer = orientar(x.id, x.nivel, pt)
        x.pode_indicar, x.nao_permite, x.fazer = x.pode_indicar or pode, x.nao_permite or nao, x.fazer or fazer
    leituras.sort(key=lambda x: _ORDEM.get(x.nivel, 9))
    manchete, pior = _manchete(resumo, achados_aud, leituras, pt, tipo)
    limites = [
        _t(pt, "É uma leitura preliminar feita por regras fixas, não por inteligência artificial: o mesmo resultado sempre dá o mesmo texto.",
           "This is a preliminary reading made by fixed rules, not by artificial intelligence: the same result always gives the same text."),
        _t(pt, "Lê os números que os gráficos desenham, não as imagens. Olhe os gráficos citados antes de concluir.",
           "It reads the numbers the plots draw, not the images. Look at the cited plots before concluding."),
        _t(pt, "\"Próximo do indicado\" quer dizer que o critério citado foi cumprido, não que o modelo serve ao seu uso: isso depende do erro que o seu método aceita.",
           "\"Close to the indicated\" means the cited criterion was met, not that the model suits your use: that depends on the error your method accepts."),
        _t(pt, "Cortes marcados como heurísticos não têm norma publicada; os demais citam a fonte.",
           "Cuts marked as heuristic have no published norm; the others cite their source."),
    ]
    return PreInterpretacao(pasta, tipo, manchete, pior, leituras, _conversas(tipo, leituras, r, pca, pt), limites,
                            "PT" if pt else "EN", _avisos_da_rodada(rel, resumo, achados_aud, pt))


# ------------------------------------------------------------------ saida
_ROT_SECAO = {
    "delineamento": ("Delineamento e validação", "Design and validation"),
    "classificacao": ("Classificação", "Classification"),
    "quantificacao": ("Quantificação", "Quantification"),
    "exploracao": ("Exploração (PCA)", "Exploration (PCA)"),
    "outliers": ("Amostras fora do modelo", "Samples outside the model"),
    "validacao": ("Leitura do resultado (regras do assistente)", "Result check (assistant rules)"),
    "geral": ("Geral", "General"),
}


def proximos_passos(pi: PreInterpretacao, maximo: int = 5) -> List[str]:
    """O que fazer agora: as acoes dos itens que nao sairam como proximo do indicado, do mais grave ao menos."""
    passos: List[str] = []
    for x in pi.leituras:           # ja' ordenadas do pior para o melhor
        if x.nivel in ("ruim", "inconclusivo", "medio") and x.fazer and x.fazer not in passos:
            passos.append(x.fazer)
    return passos[:maximo]


def formatar_markdown(pi: PreInterpretacao) -> str:
    pt = pi.lang != "EN"
    i = 0 if pt else 1
    L = 1 if pt else 2
    rot_item = (("O que significa", "O que pode indicar", "O que não permite concluir", "O que fazer", "Por que esta marca"),
                ("What it means", "What it may indicate", "What it does not allow you to conclude", "What to do", "Why this mark"))[i]
    rot_conf = (("Número", "Critério", "Fonte", "Gráficos"), ("Number", "Criterion", "Source", "Plots"))[i]
    linhas = [_t(pt, "# Pré-interpretação dos resultados", "# Preliminary interpretation of the results"), "",
              f"**{pi.manchete}**", ""]
    passos = proximos_passos(pi)
    if passos:
        linhas += [_t(pt, "## O que fazer agora", "## What to do now"), ""] + [f"{n}. {p}" for n, p in enumerate(passos, 1)] + [""]
    if pi.conversas:
        linhas += [_t(pt, "## O que os gráficos dizem juntos", "## What the plots say together"), ""]
        linhas += [f"- {c}" for c in pi.conversas] + [""]
    vistos: List[str] = []
    for x in pi.leituras:
        if x.secao not in vistos:
            vistos.append(x.secao)
    for sec in vistos:
        linhas += [f"## {_ROT_SECAO.get(sec, (sec, sec))[i]}", ""]
        for x in (y for y in pi.leituras if y.secao == sec):
            simb, rp, re_ = NIVEIS.get(x.nivel, ("-", x.nivel, x.nivel))
            linhas += [f"### {simb} {x.titulo}", f"*{rp if pt else re_}*", ""]
            porque = x.porque if x.porque != x.titulo else ""
            for rotulo, valor in zip(rot_item, (x.texto, x.pode_indicar, x.nao_permite, x.fazer, porque)):
                if valor and not (rotulo == rot_item[0] and valor == x.titulo):
                    linhas.append(f"- **{rotulo}:** {valor}")
            conferido = [(rot_conf[0], x.numero), (rot_conf[1], x.criterio), (rot_conf[2], x.fonte),
                         (rot_conf[3], ", ".join(f"`{f}`" for f in x.figuras))]
            linhas += [f"- {rotulo}: {valor}" for rotulo, valor in conferido if valor] + [""]
    if pi.avisos:
        linhas += [_t(pt, "## Avisos que o programa emitiu nesta rodada", "## Warnings the program raised in this run"), "",
                   _t(pt, "Guardados para consulta. Quando não há orientação abaixo de um aviso, o programa não acrescenta palpite ao que a mensagem diz.",
                      "Kept for later reference. Where no guidance follows a warning, the program adds no guess to what the message says."), ""]
        for n, a in enumerate(pi.avisos, 1):
            linhas.append(f"{n}. **{a.origem}:** {a.mensagem}")
            if a.pode_indicar:
                linhas.append(f"   - {_t(pt, 'Pode indicar', 'May indicate')}: {a.pode_indicar}")
            if a.fazer:
                linhas.append(f"   - {_t(pt, 'O que fazer', 'What to do')}: {a.fazer}")
        linhas.append("")
    linhas += [_t(pt, "## Termos usados nesta rodada", "## Terms used in this run"), ""]
    for t in termos_dos_itens([x.id for x in pi.leituras]):
        linhas.append(f"- **{t.nome[i]}:** {t.o_que_e[i]} {t.como_ler[i]} {t.nao_diz[i]}")
    linhas += ["", _t(pt, "## O que significam as marcas", "## What the marks mean"), ""]
    linhas += [f"- **{s} {NIVEIS[k][L]}:** {SIGNIFICADO_NIVEL[k][i]}" for k, (s, _a, _b) in NIVEIS.items()] + [""]
    linhas += [_t(pt, "## Limites desta leitura", "## Limits of this reading"), ""] + [f"- {l}" for l in pi.limites]
    return "\n".join(linhas) + "\n"


def _agrupar_iguais(leituras: List[Leitura]) -> List[Tuple[Leitura, str, str]]:
    """Junta itens que so' diferem na especie (mesma marca e mesmo motivo): (item, titulo, numero)."""
    grupos: Dict[Tuple[str, str, str], List[Leitura]] = {}
    for x in leituras:
        base = re.sub(r"\s*\([^()]*\)$", "", x.titulo)
        grupos.setdefault((x.nivel, base, x.porque), []).append(x)
    out = []
    for (_nivel, base, _porque), itens in grupos.items():
        if len(itens) == 1:
            out.append((itens[0], itens[0].titulo, itens[0].numero))
            continue
        nomes = ", ".join(m.group(1) for m in (re.search(r"\(([^()]*)\)$", x.titulo) for x in itens) if m)
        numeros = dict.fromkeys(x.numero for x in itens)
        out.append((itens[0], f"{base} ({nomes})", next(iter(numeros)) if len(numeros) == 1 else ""))
    return out


def formatar_terminal(pi: PreInterpretacao, maximo: int = 8) -> str:
    """Resumo do fim da rodada, em blocos: conclusao, ressalvas, o que passou e o que fazer. O texto
    completo (o que cada item pode indicar e nao permite concluir) fica no arquivo."""
    pt = pi.lang != "EN"
    contagem = _manchete_propria(pi.leituras, pt)[1]
    conclusao = pi.manchete.replace(f" ({contagem})", "") if contagem else pi.manchete
    linhas = [_t(pt, "Pré-interpretação (resumo)", "Preliminary interpretation (summary)"), f"  {conclusao}"]
    julgados = [x for x in pi.leituras if x.nivel != "info"]
    ressalvas = _agrupar_iguais([x for x in julgados if x.nivel != "ok"])
    passaram = _agrupar_iguais([x for x in julgados if x.nivel == "ok"])
    if ressalvas or pi.conversas:
        linhas += ["", _t(pt, "Antes de citar os números:", "Before citing the numbers:")]
        for x, titulo, numero in ressalvas:      # nunca cortadas: sao o que muda a leitura
            linhas.append(f"  {NIVEIS[x.nivel][0]} {titulo}")
            if len(numero) > 25:   # numero curto ("media", "3 grupos") so' repete o motivo
                linhas.append(f"      {numero}")
            if x.porque and x.porque != x.titulo:
                linhas.append(f"      {x.porque}")
        linhas += [f"  » {c}" for c in pi.conversas[:2]]
    if passaram:
        linhas += ["", _t(pt, "Dentro do critério:", "Within the criterion:")]
        linhas += [f"  {NIVEIS['ok'][0]} {titulo}" + (f": {numero}" if numero else "") for _x, titulo, numero in passaram[:maximo]]
        if len(passaram) > maximo:
            linhas.append(_t(pt, f"  e mais {len(passaram) - maximo} no arquivo", f"  and {len(passaram) - maximo} more in the file"))
    ddsimca = [x for x in pi.leituras if x.id.startswith("ddsimca:") and x.nivel == "info"]
    if ddsimca:   # e' o RESULTADO da autenticacao de uma especie: aparece mesmo sem julgamento
        linhas += ["", _t(pt, "Resultado do DD-SIMCA (sensibilidade / especificidade):", "DD-SIMCA result (sensitivity / specificity):")]
        linhas += [f"  {x.titulo.replace('DD-SIMCA: ', '')}: {x.numero if pt else x.numero.replace('nao validado', 'not validated').replace('grupos_LOGO', 'LOGO groups').replace('puros', 'pure').replace('adult=', 'adulterated=')}" for x in ddsimca]
    passos = proximos_passos(pi, 3)
    if passos:
        linhas += ["", _t(pt, "O que fazer agora:", "What to do now:")]
        linhas += [f"  {n}. {p}" for n, p in enumerate(passos, 1)]
    linhas.append("")
    if pi.avisos:
        linhas.append(_t(pt, f"{len(pi.avisos)} aviso(s) da rodada guardados no arquivo abaixo, com o que fazer.",
                         f"{len(pi.avisos)} warning(s) of this run saved in the file below, with what to do."))
    linhas.append(_t(pt, "Termos explicados em Ajuda > T (Termos dos resultados).",
                     "Terms are explained in Help > T (Result terms)."))
    return "\n".join(linhas)


def _formatar_resumo(pi: PreInterpretacao) -> str:
    """O arquivo de uma pagina: conclusao, ressalvas, o que passou e o que fazer."""
    pt = pi.lang != "EN"
    contagem = _manchete_propria(pi.leituras, pt)[1]
    conclusao = pi.manchete.replace(f" ({contagem})", "") if contagem else pi.manchete
    julgados = [x for x in pi.leituras if x.nivel != "info"]
    ressalvas = _agrupar_iguais([x for x in julgados if x.nivel != "ok"])
    passaram = _agrupar_iguais([x for x in julgados if x.nivel == "ok"])
    linhas = [_t(pt, "# Resumo da pré-interpretação", "# Preliminary interpretation: summary"), "", f"**{conclusao}**", ""]
    if ressalvas or pi.conversas:
        linhas += [_t(pt, "## Antes de citar os números", "## Before citing the numbers"), ""]
        for x, titulo, numero in ressalvas:
            linhas += [f"### {NIVEIS[x.nivel][0]} {titulo}", ""]
            if len(numero) > 25:
                linhas += [numero, ""]
            if x.porque and x.porque != x.titulo:
                linhas += [x.porque, ""]
        linhas += [f"- {c}" for c in pi.conversas] + ([""] if pi.conversas else [])
    if passaram:
        linhas += [_t(pt, "## Dentro do critério", "## Within the criterion"), "",
                   _t(pt, "| Item | Valor |", "| Item | Value |"), "|---|---|"]
        linhas += [f"| {NIVEIS['ok'][0]} {t.replace('|', '/')} | {n.replace('|', '/')} |" for _x, t, n in passaram] + [""]
    ddsimca = [x for x in pi.leituras if x.id.startswith("ddsimca:") and x.nivel == "info"]
    if ddsimca:
        linhas += [_t(pt, "## Resultado do DD-SIMCA (sensibilidade / especificidade)", "## DD-SIMCA result (sensitivity / specificity)"), ""]
        linhas += [f"- {x.titulo.replace('DD-SIMCA: ', '')}: {x.numero if pt else x.numero.replace('nao validado', 'not validated').replace('grupos_LOGO', 'LOGO groups').replace('puros', 'pure').replace('adult=', 'adulterated=')}" for x in ddsimca] + [""]
    passos = proximos_passos(pi)
    if passos:
        linhas += [_t(pt, "## O que fazer agora", "## What to do now"), ""] + [f"{n}. {p}" for n, p in enumerate(passos, 1)] + [""]
    linhas += ["---", ""]
    if pi.avisos:
        linhas += [_t(pt, f"A rodada emitiu {len(pi.avisos)} aviso(s); estão no arquivo completo, com o que fazer.",
                      f"The run emitted {len(pi.avisos)} warning(s); they are in the full file, with what to do."), ""]
    linhas += [_t(pt, f"Interpretação completa, item por item: `{NOME_ARQUIVO}`, nesta pasta.",
                  f"Full interpretation, item by item: `{NOME_ARQUIVO}`, in this folder."), "",
               _t(pt, "É uma leitura preliminar feita por regras fixas: confira os gráficos antes de concluir.",
                  "This is a preliminary reading made by fixed rules: check the plots before concluding.")]
    return "\n".join(linhas) + "\n"


def _acentuar_arquivo(caminho: str) -> None:
    """Acentua um .md que o nucleo grava sem acento (o model_card); o programa nao le' numero dele."""
    from guaraci.reports import _acentuar
    try:
        with open(caminho, encoding="utf-8") as fh:
            texto = fh.read()
        with open(caminho, "w", encoding="utf-8") as fh:
            fh.write(_acentuar(texto))
    except (OSError, UnicodeDecodeError):
        return      # sem model_card (ou ilegivel) nao ha' o que acentuar


def gravar_pre_interpretacao(pasta: str, lang: str = "PT") -> Tuple[str, PreInterpretacao]:
    """Grava <rodada>/Relatorios/pre_interpretacao.md (completo) e pre_interpretacao_resumo.md (uma
    pagina); devolve (caminho do completo, objeto)."""
    from guaraci.config import NOME_RELATORIOS
    pi = interpretar_execucao(pasta, lang)
    rel = _subpasta(pasta, NOME_RELATORIOS)
    os.makedirs(rel, exist_ok=True)
    destino = os.path.join(rel, NOME_ARQUIVO)
    with open(destino, "w", encoding="utf-8") as fh:
        fh.write(formatar_markdown(pi))
    if str(lang).upper() != "EN":
        _acentuar_arquivo(os.path.join(rel, "model_card.md"))
    with open(os.path.join(rel, _NOME_RESUMO_CURTO), "w", encoding="utf-8") as fh:
        fh.write(_formatar_resumo(pi))
    from guaraci.resumo_legivel import gravar_resumo_legivel
    try:
        gravar_resumo_legivel(rel, lang)
    except (OSError, ValueError) as e:   # complemento: sem ele a interpretacao continua valendo
        logging.getLogger("guaraci").warning("resumo organizado nao gravado: %s", e)
    return destino, pi
