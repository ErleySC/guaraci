"""cartao_resultado.py -- a manchete de uma execucao: o numero que vale, o intervalo e um veredito de uma linha.

Antes, depois de rodar, a pessoa lia cerca de 170 linhas de log e um resumo de 80 linhas em monoespacado
antes de achar a metrica do teste (holdout). Este modulo le o que o pipeline JA gravou (resumo_modelo.txt e
auditoria_delineamento.json) e monta o cartao do topo das telas Validacao e Inicio:

- `metrica`: a do TESTE (holdout) quando existe; senao a da validacao cruzada, marcada como otimista.
- `ic`: o intervalo BCa como o resumo o traz, ou o motivo de nao haver intervalo.
- `veredito`: uma linha, com as ressalvas que a justificam ("utilizavel com ressalvas: A, B").

Modulo de apresentacao: nao calcula numero nenhum, so' le e escolhe o que mostrar (fora do nucleo congelado).
As regras do veredito sao conservadoras de proposito: na duvida, o cartao rebaixa, nunca promove.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from guaraci.resultados_io import motivo_teste_nao_publicavel
from guaraci.resumo_parse import MODO_QUANTIFICACAO, modo_do_resumo, parse_regressao

__all__ = ["montar_cartao", "ler_falhas_etapa", "VEREDITOS"]

#: niveis do veredito, do pior para o melhor: (chave, rotulo PT, rotulo EN, cor semantica dos design tokens)
VEREDITOS: Dict[str, Tuple[str, str, str]] = {
    "nao_citar": ("Não cite estas métricas", "Do not cite these metrics", "error"),
    "exploratorio": ("Só exploratório", "Exploratory only", "warn"),
    "ressalvas": ("Utilizável com ressalvas", "Usable with caveats", "warn"),
    "sem_ressalva_critica": ("Sem ressalva crítica", "No critical caveat", "success"),
}

#: abaixo disto, acerto perfeito costuma ser vazamento ou classes separadas por sessao (mesmo limiar do aviso do log)
_UNIDADES_POUCAS = 30


#: linha do resumo canonico: "DD-SIMCA <classe> sens(LOGO)/esp : 90.0% / 80.0% (...)"
_DDSIMCA = re.compile(r"DD-SIMCA (.+?) sens\(LOGO\)/(?:esp|spec)\s*:\s*(.+)")

def _linha(resumo: str, chave: str) -> Optional[str]:
    m = re.search(rf"^\s*{re.escape(chave)}\s*:\s*(.*)$", resumo or "", re.MULTILINE)
    return m.group(1).strip() if m else None


def _num(txt: Optional[str]) -> Optional[float]:
    if txt is None:
        return None
    m = re.match(r"\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", txt)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


def _ic(txt: Optional[str]) -> Tuple[Optional[Tuple[float, float]], str]:
    """(limites, observacao) de uma linha 'BCa ...' do resumo: '0.83 [0.71, 0.92] (so' 9 grupos: ...)'."""
    if not txt:
        return None, ""
    m = re.search(r"\[\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)\s*\]\s*(.*)$", txt)
    if m:
        return (float(m.group(1)), float(m.group(2))), m.group(3).strip(" ()")
    m = re.search(r"\[([^\]]+)\]", txt)
    return None, (m.group(1).strip() if m else "")


def _fmt(v: Optional[float], pt: bool, casas: int = 2) -> str:
    if v is None:
        return "-"
    s = f"{v:.{casas}f}"
    return s.replace(".", ",") if pt else s


def _criticos(achados: List[Dict[str, str]]) -> List[str]:
    return [str(a.get("mensagem", "")).strip() for a in achados or []
            if str(a.get("severidade", "")).lower() in ("critico", "critical")]


def _ressalva(pt: bool, txt_pt: str, txt_en: str) -> str:
    return txt_pt if pt else txt_en


def ler_falhas_etapa(pasta: str) -> List[str]:
    """Etapas principais que a rodada gravou como nao produzidas (ETAPAS_COM_FALHA.txt); [] se nenhuma."""
    from guaraci.pipeline import NOME_MARCADOR_FALHA_ETAPA
    try:
        with open(os.path.join(pasta, NOME_MARCADOR_FALHA_ETAPA), encoding="utf-8") as fh:
            return [ln[2:].strip() for ln in fh if ln.startswith("- ")]
    except OSError:
        return []


def montar_cartao(resumo: str, achados: Optional[List[Dict[str, str]]] = None, lang: str = "PT",
                  falhas: Optional[List[str]] = None) -> Dict[str, Any]:
    """Cartao de resultado a partir do texto do resumo e dos achados da auditoria de delineamento.

    Devolve dict com: `tipo` ('classificacao'|'quantificacao'), `rotulo` (nome da metrica), `valor` (texto),
    `fonte` ('holdout'|'cv'), `n` (texto ou ''), `ic` (texto), `veredito` (chave de VEREDITOS), `veredito_txt`,
    `cor`, `ressalvas` (lista curta de frases), `criticos` (mensagens CRITICO da auditoria, ate' 3) e
    `garantia` ('high'|'medium'|'none'|'?'). Nunca lanca excecao por resumo incompleto: o que falta vira '-'."""
    pt = str(lang).upper() != "EN"
    resumo = resumo or ""
    criticos = _criticos(achados or [])
    garantia = (_linha(resumo, "Grouping guarantee") or "?").split()[0].lower()
    unidades = _num(_linha(resumo, "N unidades independentes"))
    ressalvas: List[str] = []
    cartao: Dict[str, Any] = {"garantia": garantia, "criticos": criticos[:3]}
    cv_pior_que_media = False

    if modo_do_resumo(resumo) == MODO_QUANTIFICACAO:
        reg = parse_regressao(resumo)
        hold = reg.get("holdout")
        pooled = reg.get("pooled") or {}
        cartao["tipo"] = "quantificacao"
        if hold and hold.get("rmsep") is not None:
            cartao.update(rotulo=_ressalva(pt, "RMSEP no teste (holdout)", "RMSEP on the test set (holdout)"),
                          valor=_fmt(hold["rmsep"], pt, 3), fonte="holdout",
                          n=f"n = {hold['n']}",
                          ic=(f"R² = {_fmt(hold.get('r2'), pt)} · bias = {_fmt(hold.get('bias'), pt, 3)}"))
        else:
            cartao.update(rotulo=_ressalva(pt, "RMSECV (validação cruzada)", "RMSECV (cross-validation)"),
                          valor=_fmt(pooled.get("rmsecv"), pt, 3), fonte="cv", n="",
                          ic=f"R²cv = {_fmt(pooled.get('r2cv'), pt)}")
            ressalvas.append(_ressalva(pt, "sem conjunto de teste: o número é da validação cruzada, que é otimista",
                                       "no test set: the number comes from cross-validation, which is optimistic"))
        fraco = motivo_teste_nao_publicavel(hold, pooled.get("r2cv"), "PT" if pt else "EN")
        if fraco:
            ressalvas.insert(0, _ressalva(pt, f"não publicável: {fraco}", f"not publishable: {fraco}"))
        r2cv = pooled.get("r2cv")
        cv_pior_que_media = r2cv is not None and r2cv <= 0
        r2 = hold.get("r2") if hold else pooled.get("r2cv")
        if r2 is not None and r2 < 0.5:
            ressalvas.append(_ressalva(pt, f"R² de {_fmt(r2, pt)}: o modelo explica pouco do teor",
                                       f"R² of {_fmt(r2, pt)}: the model explains little of the content"))
    elif _num(_linha(resumo, "Total classes")) == 1 and _DDSIMCA.search(resumo):
        # autenticacao de uma especie: acerto e permutacao nao existem; o resultado e' o DD-SIMCA
        cartao["tipo"] = "classificacao"
        classe, numeros = _DDSIMCA.search(resumo).groups()
        cartao.update(rotulo=_ressalva(pt, "DD-SIMCA: sensibilidade / especificidade",
                                       "DD-SIMCA: sensitivity / specificity"),
                      valor=numeros.split("(")[0].strip(), fonte="cv", n="", ic="")
        ressalvas.append(_ressalva(
            pt, f"uma única espécie ({classe.strip()}): julgue pela sensibilidade e especificidade do DD-SIMCA",
            f"a single species ({classe.strip()}): judge by the DD-SIMCA sensitivity and specificity"))
    else:
        cartao["tipo"] = "classificacao"
        ba_hold = _num(_linha(resumo, "Holdout balanced acc"))
        if ba_hold is not None:
            lim, obs = _ic(_linha(resumo, "BCa Holdout Bal.acc"))
            cartao.update(rotulo=_ressalva(pt, "Acurácia balanceada no teste (holdout)",
                                           "Balanced accuracy on the test set (holdout)"),
                          valor=_fmt(ba_hold, pt), fonte="holdout",
                          n=f"n = {int(_num(_linha(resumo, 'Holdout n')) or 0)}")
            valor = ba_hold
        else:
            ba_cv = _num(_linha(resumo, "Balanced accuracy"))
            lim, obs = _ic(_linha(resumo, "BCa Balanced acc."))
            cartao.update(rotulo=_ressalva(pt, "Acurácia balanceada (validação cruzada)",
                                           "Balanced accuracy (cross-validation)"),
                          valor=_fmt(ba_cv, pt), fonte="cv", n="")
            ressalvas.append(_ressalva(pt, "sem conjunto de teste: o número é da validação cruzada, que é otimista",
                                       "no test set: the number comes from cross-validation, which is optimistic"))
            valor = ba_cv
        if lim is not None:
            cartao["ic"] = (f"IC 95%: {_fmt(lim[0], pt)} a {_fmt(lim[1], pt)}" if pt else
                            f"95% CI: {_fmt(lim[0], pt)} to {_fmt(lim[1], pt)}")
            if "grupos" in obs or "groups" in obs:
                ressalvas.append(_ressalva(pt, "intervalo com poucos grupos tende a ser estreito demais",
                                           "an interval from few groups tends to be too narrow"))
        else:
            cartao["ic"] = _ressalva(pt, "IC não estimável", "CI not estimable")
            if obs:
                cartao["ic_motivo"] = obs
        perm = _num(_linha(resumo, "Permutation p-value"))
        if perm is not None and perm > 0.05:
            ressalvas.append(_ressalva(pt, f"teste de permutação p = {_fmt(perm, pt, 3)}: não se distingue do acaso",
                                       f"permutation test p = {_fmt(perm, pt, 3)}: not distinguishable from chance"))
        if valor is not None and valor >= 0.999 and (unidades is None or unidades < _UNIDADES_POUCAS):
            ressalvas.append(_ressalva(
                pt, f"acerto perfeito com {int(unidades) if unidades else '?'} unidades independentes: confira a ficha "
                    "anti-vazamento", f"perfect score with {int(unidades) if unidades else '?'} independent units: check "
                    "the leakage sheet"))

    if garantia == "medium":
        ressalvas.append(_ressalva(pt, "grupos declarados por você: o programa não verifica se são independentes",
                                   "groups declared by you: the software cannot check they are independent"))

    if criticos or cv_pior_que_media or falhas:
        veredito = "nao_citar"
    elif garantia == "none":
        veredito = "exploratorio"
        ressalvas.insert(0, _ressalva(pt, "validação não agrupada: réplicas podem estar no treino e no teste",
                                      "validation not grouped: replicates may sit in training and test"))
    elif ressalvas:
        veredito = "ressalvas"
    else:
        veredito = "sem_ressalva_critica"
    rot_pt, rot_en, cor = VEREDITOS[veredito]
    texto = rot_pt if pt else rot_en
    if veredito == "nao_citar":
        if falhas:
            texto += (": parte do resultado principal não foi produzida (veja ETAPAS_COM_FALHA.txt)" if pt else
                      ": part of the main result was not produced (see ETAPAS_COM_FALHA.txt)")
        elif criticos:
            texto += (": problema crítico de delineamento" if pt else ": critical design problem")
        else:
            texto += (": a validação cruzada é pior que prever a média" if pt else
                      ": cross-validation is worse than predicting the mean")
    elif ressalvas:
        texto += ": " + "; ".join(ressalvas[:3])
    elif veredito == "sem_ressalva_critica":
        texto += ("; confirme com validação externa antes de publicar" if pt else
                  "; confirm with external validation before publishing")
    cartao.update(veredito=veredito, veredito_txt=texto, cor=cor, ressalvas=ressalvas)
    cartao.setdefault("ic", "")
    return cartao
