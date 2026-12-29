"""curva_cli.py -- `guaraci curva`: curva de calibracao univariada e adicao de padrao.

    guaraci curva DADOS.csv [--peso nenhum|1/x|1/x2] [--unidade mg/L] [--alpha 0.05]
                  [--saida PASTA] [--sem-figuras] [--idioma pt|en]

CSV longo, uma linha por leitura:

    tipo,concentracao,sinal,amostra[,preparo][,diluicao]

tipo: padrao | branco | amostra | adicao. Em `adicao`, concentracao e' a ADICIONADA, na solucao medida.
Com a coluna `preparo`, as releituras de uma mesma preparacao viram a media dela (uma unidade); sem a
coluna, CADA LINHA conta como preparacao independente.

A conta esta' em `curva_univariada.py`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from guaraci import curva_univariada as cu

__all__ = ["executar", "analisar", "REQUISITOS", "gerar_exemplo"]

#: Mostrado na tela do menu e no --help ANTES de rodar, e repetido no relatorio.
REQUISITOS: Dict[str, Tuple[str, ...]] = {
    "pt": (
        "CSV com as colunas tipo, concentracao, sinal e amostra (uma linha por leitura).",
        "tipo: padrao, branco, amostra ou adicao (adicao de padrao).",
        "Curva externa: 3 ou mais concentracoes diferentes (5 ou mais e' o recomendado).",
        "Adicao de padrao: por amostra, 3 ou mais adicoes diferentes, incluindo a sem adicao (zero).",
        "Para testar a linearidade, prepare 2 ou mais solucoes por concentracao.",
        "Releituras da mesma solucao: ponha a coluna preparo, senao cada linha conta como solucao nova.",
        "So' reta. Um sinal por leitura (pico, area ou absorbancia ja' medidos), nao o espectro inteiro.",
        "Nao corrige deriva, interferencia espectral nem efeito de matriz (a adicao de padrao so' compensa o proporcional).",
    ),
    "en": (
        "CSV with the columns type, concentration, signal and sample (one row per reading).",
        "type: standard, blank, sample or addition (standard addition).",
        "External curve: 3 or more different concentrations (5 or more recommended).",
        "Standard addition: per sample, 3 or more different additions, including the unspiked one (zero).",
        "To test linearity, prepare 2 or more solutions per concentration.",
        "Re-reads of the same solution: add a preparation column, otherwise each row counts as a new solution.",
        "Straight line only. One signal per reading (peak, area or absorbance already measured), not a whole spectrum.",
        "Does not correct drift, spectral interference or matrix effects (standard addition only compensates proportional ones).",
    ),
}

#: aqui e nao em config.py, que e' nucleo congelado
PASTA_SAIDA = {"pt": "resultados_curva", "en": "curve_results"}

_COLUNAS = {"tipo": ("tipo", "type"), "conc": ("concentracao", "concentration", "conc"), "sinal": ("sinal", "signal"),
            "amostra": ("amostra", "sample"), "preparo": ("preparo", "preparation"), "diluicao": ("diluicao", "dilution")}
_TIPOS = {"padrao": "padrao", "standard": "padrao", "branco": "branco", "blank": "branco",
          "amostra": "amostra", "sample": "amostra", "adicao": "adicao", "addition": "adicao"}

_ERROS = {
    "arquivo": ("Arquivo nao encontrado: {arq}", "File not found: {arq}"),
    "leitura": ("Nao consegui ler o CSV: {det}", "Could not read the CSV: {det}"),
    "colunas": ("Faltam colunas no CSV: {faltam}. Esperado: tipo, concentracao, sinal, amostra.",
                "Missing columns in the CSV: {faltam}. Expected: type, concentration, signal, sample."),
    "tipo": ("Linha {linha}: tipo {valor!r} desconhecido (use padrao, branco, amostra ou adicao).",
             "Line {linha}: unknown type {valor!r} (use standard, blank, sample or addition)."),
    "numero": ("Linha {linha}: {coluna} vazio ou nao numerico ({valor!r}).", "Line {linha}: {coluna} empty or not a number ({valor!r})."),
    "sem_nome": ("Linha {linha}: falta o nome da amostra.", "Line {linha}: the sample name is missing."),
    "conc_negativa": ("Linha {linha}: concentracao negativa.", "Line {linha}: negative concentration."),
    "diluicao": ("Amostra {amostra}: a diluicao tem de ser positiva e a mesma em todas as linhas.",
                 "Sample {amostra}: the dilution must be positive and the same on every line."),
    "vazio": ("O CSV nao tem padroes nem adicoes: nao ha' curva para ajustar.",
              "The CSV has neither standards nor additions: there is no curve to fit."),
    "sem_curva": ("Ha' amostras, mas nenhum padrao para a curva externa.", "There are samples but no standards for the external curve."),
    "poucos_niveis": ("{onde}: so' {n} concentracoes diferentes; sao necessarias pelo menos {minimo}.",
                      "{onde}: only {n} different concentrations; at least {minimo} are needed."),
    "sem_inclinacao": ("{onde}: a inclinacao nao se distingue de zero e nao da' para calcular. O sinal nao responde a concentracao, "
                       "ou ha' um ponto muito errado: confira os valores.",
                       "{onde}: the slope cannot be told apart from zero. The signal does not respond to concentration, "
                       "or one point is badly wrong: check the values."),
    "peso_com_zero": ("Peso {peso} nao aceita padrao com concentracao zero. Marque-o como branco ou use --peso nenhum.",
                      "Weight {peso} does not accept a zero-concentration standard. Mark it as blank or use --peso nenhum."),
    "peso_desconhecido": ("Peso desconhecido: {peso}.", "Unknown weight: {peso}."),
    "alpha": ("--alpha precisa estar entre 0 e 1.", "--alpha must be between 0 and 1."),
    "nao_finito": ("{onde}: valores invalidos.", "{onde}: invalid values."),
    "adicao_negativa": ("{onde}: concentracao adicionada negativa.", "{onde}: negative added concentration."),
    "adicao_inclinacao_negativa": ("{onde}: o sinal CAI quando se adiciona padrao; a adicao de padrao nao se aplica.",
                                   "{onde}: the signal DROPS when standard is added; standard addition does not apply."),
}

_AVISOS = {
    "poucos_niveis_rec": ("{onde}: {n} concentracoes; com menos de 5 a curva e o LOD sao pouco confiaveis.",
                          "{onde}: {n} concentrations; below 5 the curve and the LOD are poorly supported."),
    "sem_replica": ("{onde}: sem preparacoes repetidas, a linearidade NAO foi testada (R2 alto nao a demonstra).",
                    "{onde}: without repeated preparations linearity was NOT tested (a high R2 does not show it)."),
    "nao_linear": ("{onde}: a RETA NAO DESCREVE OS DADOS (falta de ajuste, p = {p:.3g}). As concentracoes abaixo nao sao confiaveis; "
                   "reduza a faixa ou verifique saturacao.",
                   "{onde}: the STRAIGHT LINE DOES NOT DESCRIBE THE DATA (lack of fit, p = {p:.3g}). The concentrations below are not "
                   "reliable; narrow the range or check for saturation."),
    "g_alto": ("{onde}: inclinacao mal determinada (g = {g:.2g}); os intervalos sao so' aproximados.",
               "{onde}: poorly determined slope (g = {g:.2g}); the intervals are only approximate."),
    "heterocedastico": ("A dispersao das replicas no nivel mais alto e' {razao:.0f} vezes a do mais baixo: considere --peso 1/x ou 1/x2.",
                        "Replicate spread at the highest level is {razao:.0f} times that at the lowest: consider --peso 1/x or 1/x2."),
    "poucos_brancos": ("LOD do branco com apenas {n} brancos (7 ou mais e' o usual).", "Blank-based LOD with only {n} blanks (7 or more is usual)."),
    "branco_sem_variacao": ("Os brancos deram todos o mesmo valor (resolucao do aparelho): nao servem para o LOD.",
                            "All blanks read the same (instrument resolution): they cannot give a LOD."),
    "lod_nao_calculado": ("LOD e LOQ NAO calculados: com peso, sao necessarios 2 ou mais brancos. Nada foi censurado.",
                          "LOD and LOQ NOT computed: with weights, 2 or more blanks are needed. Nothing was censored."),
    "lod_acima_padrao": ("O LOQ ({loq:.4g}) esta' acima do menor padrao ({menor:.4g}): os padroes baixos nao sao quantificaveis.",
                         "The LOQ ({loq:.4g}) is above the lowest standard ({menor:.4g}): the low standards are not quantifiable."),
    "amostra_dispersa": ("Amostra {amostra}: as preparacoes discordam entre si mais do que o ruido da curva explica. A media e o "
                         "intervalo NAO valem: refaca a preparacao.",
                         "Sample {amostra}: its preparations disagree more than the curve noise explains. The mean and the interval "
                         "do NOT hold: redo the preparation."),
    "sem_branco_adicao": ("Adicao de padrao sem branco: o resultado inclui qualquer sinal de fundo.",
                          "Standard addition without a blank: the result includes any background signal."),
    "curvatura": ("{onde}: ha' CURVATURA (teste de Mandel, p = {p:.3g}); a reta pode errar a concentracao sem que o R2 mostre.",
                  "{onde}: there is CURVATURE (Mandel test, p = {p:.3g}); the line may miss the concentration while R2 looks fine."),
    "ponto_suspeito": ("{onde}: o ponto (concentracao {x:g}, sinal {y:g}) destoa dos demais (p = {p:.3g}). Confira o preparo e a "
                       "digitacao. Nada foi removido.",
                       "{onde}: the point (concentration {x:g}, signal {y:g}) disagrees with the others (p = {p:.3g}). Check its "
                       "preparation and typing. Nothing was removed."),
    "ponto_suspeito_disperso": (
        "{onde}: o ponto (concentracao {x:g}, sinal {y:g}) destoa dos demais (p = {p:.3g}). A dispersao cresce com a "
        "concentracao, e isso sozinho produz esse aviso: rode com --peso 1/x ou 1/x2 antes de desconfiar do ponto. Nada foi removido.",
        "{onde}: the point (concentration {x:g}, signal {y:g}) disagrees with the others (p = {p:.3g}). The scatter grows "
        "with concentration, which alone can raise this warning: run with --peso 1/x or 1/x2 before doubting the point. "
        "Nothing was removed."),
    "brancos_dispersos": ("Os brancos variam muito mais que os padroes: um deles pode estar contaminado, e o LOD fica alto.",
                          "The blanks scatter far more than the standards: one may be contaminated, and the LOD is inflated."),
    "figuras_limitadas": ("So' as primeiras {n} figuras de adicao de padrao foram desenhadas; os numeros de todas estao no CSV.",
                          "Only the first {n} standard-addition figures were drawn; the numbers for all are in the CSV."),
    "sem_ruido": ("Os pontos caem exatamente na reta (dado arredondado ou calculado?): nao ha' ruido para estimar, "
                  "o LOD pelo residuo nao e' calculado e intervalo de largura zero nao significa certeza.",
                  "The points fall exactly on the line (rounded or computed data?): there is no noise to estimate, "
                  "the residual-based LOD is not computed and a zero-width interval does not mean certainty."),
    "intercepto_negativo": ("{onde}: o resultado e' negativo alem do erro: o branco da' mais sinal que a amostra? Confira o branco.",
                            "{onde}: the result is negative beyond its error: does the blank read higher than the sample? Check the blank."),
    "adicao_pequena": ("{onde}: a concentracao estimada e' mais de 5 vezes a maior adicao; a extrapolacao e' longa. "
                       "Adicione quantidades comparaveis a da amostra.",
                       "{onde}: the estimate is more than 5 times the largest addition; the extrapolation is long. "
                       "Spike amounts comparable to the sample."),
    "sem_zero": ("{onde}: falta a leitura sem adicao (zero).", "{onde}: the unspiked reading (zero) is missing."),
    "um_branco": ("So' um branco: a incerteza dele nao entra no intervalo da adicao de padrao.",
                  "Only one blank: its uncertainty is not included in the standard-addition interval."),
}

_SITUACAO = {"ok": ("ok", "ok"), "abaixo_lod": ("abaixo do LOD", "below LOD"), "abaixo_loq": ("abaixo do LOQ", "below LOQ"),
             "fora_da_faixa": ("FORA da faixa dos padroes (extrapolado)", "OUTSIDE the range of the standards (extrapolated)"),
             "curva_reprovada": ("NAO CONFIAVEL (reta reprovada)", "NOT RELIABLE (line rejected)"),
             "preparacoes_discordam": ("NAO CONFIAVEL (preparacoes discordam)", "NOT RELIABLE (preparations disagree)")}
MAX_FIGURAS = 50


def _t(par: Tuple[str, str], en: bool) -> str:
    return par[1 if en else 0]


def _formatar(par: Tuple[str, str], dados: Dict[str, Any], en: bool) -> str:
    """`onde` e' um par (PT, EN), para o rotulo sair no idioma do resto da frase."""
    onde = dados.get("onde", ("Curva", "Curve"))
    return _t(par, en).format(**{**dados, "onde": _t(onde, en)})


def _msg_erro(e: cu.ErroCurva, en: bool) -> str:
    return _formatar(_ERROS[e.codigo], e.dados, en)


# ------------------------------------------------------------------ leitura
def _sem_acento(texto: object) -> str:
    """'Concentração' e 'concentracao' sao a mesma coluna."""
    decomposto = unicodedata.normalize("NFKD", str(texto).strip().lower())
    return "".join(c for c in decomposto if not unicodedata.combining(c))


def _ler(caminho: str) -> List[Dict[str, Any]]:
    from guaraci.csv_robusto import ler_csv
    if not os.path.isfile(caminho):
        raise cu.ErroCurva("arquivo", arq=caminho)
    try:
        df = ler_csv(caminho, dtype=str, keep_default_na=False)
    except Exception as e:  # noqa: BLE001 -- pandas/csv levantam varios tipos; vira mensagem
        raise cu.ErroCurva("leitura", det=str(e)) from e
    df = df.fillna("")                            # linha curta: campo ausente e' vazio, nao "nan"
    nomes = {_sem_acento(c): c for c in df.columns}
    col = {k: next((nomes[a] for a in aliases if a in nomes), None) for k, aliases in _COLUNAS.items()}
    faltam = [k for k in ("tipo", "conc", "sinal", "amostra") if col[k] is None]
    if faltam:
        raise cu.ErroCurva("colunas", faltam=", ".join(_COLUNAS[k][0] for k in faltam))

    def numero(bruto: str, linha: int, coluna: str) -> float:
        try:
            v = float(str(bruto).strip().replace(",", "."))
        except ValueError:
            v = float("nan")
        if not np.isfinite(v):
            raise cu.ErroCurva("numero", linha=linha, coluna=coluna, valor=bruto)
        return v

    linhas: List[Dict[str, Any]] = []
    for i, reg in enumerate(df.to_dict("records"), start=2):
        if not any(str(v).strip() for v in reg.values()):
            continue
        bruto = _sem_acento(reg[col["tipo"]])
        tipo = _TIPOS.get(bruto)
        if tipo is None:
            raise cu.ErroCurva("tipo", linha=i, valor=reg[col["tipo"]])
        amostra = str(reg[col["amostra"]]).strip()
        if tipo in ("amostra", "adicao") and not amostra:
            raise cu.ErroCurva("sem_nome", linha=i)
        conc: Optional[float] = None
        if tipo in ("padrao", "adicao"):
            conc = numero(reg[col["conc"]], i, "concentracao")
            if conc < 0:
                raise cu.ErroCurva("conc_negativa", linha=i)
        dil = str(reg[col["diluicao"]]).strip() if col["diluicao"] else ""
        linhas.append(dict(
            tipo=tipo, conc=conc, sinal=numero(reg[col["sinal"]], i, "sinal"), amostra=amostra,
            preparo=(str(reg[col["preparo"]]).strip() if col["preparo"] else ""),
            diluicao=numero(dil, i, "diluicao") if dil else 1.0, linha=i))
    return linhas


def _unidades(linhas: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Releituras da mesma preparacao viram a media. Preparo vazio = a propria linha."""
    grupos: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in linhas:
        nome = r["amostra"] if r["tipo"] in ("amostra", "adicao") else ""
        chave = (r["tipo"], nome, r["conc"], r["preparo"] or f"#{r['linha']}")
        grupos.setdefault(chave, []).append(r)
    return [dict(g[0], sinal=float(np.mean([r["sinal"] for r in g])), leituras=len(g),
                 diluicoes={r["diluicao"] for r in g}) for g in grupos.values()]


def _diluicao(unidades: List[Dict[str, Any]], amostra: str) -> float:
    ds = set().union(*(u["diluicoes"] for u in unidades))
    if len(ds) != 1 or min(ds) <= 0:
        raise cu.ErroCurva("diluicao", amostra=amostra)
    return float(ds.pop())


# ------------------------------------------------------------------ analise
def _diagnosticos(r: cu.Reta, lof: cu.FaltaDeAjuste, onde: Tuple[str, str], avisos: List[Tuple[str, Dict[str, Any]]]) -> None:
    if lof.niveis < cu.NIVEIS_RECOMENDADOS:
        avisos.append(("poucos_niveis_rec", dict(onde=onde, n=lof.niveis)))
    if not lof.computavel:
        avisos.append(("sem_replica", dict(onde=onde)))
    elif lof.p is not None and lof.p < r.alpha:
        avisos.append(("nao_linear", dict(onde=onde, p=lof.p)))
    curva = cu.teste_curvatura(r)
    if curva is not None and curva < r.alpha:
        avisos.append(("curvatura", dict(onde=onde, p=curva)))
    fora = cu.ponto_suspeito(r)
    if fora is not None and fora[1] < r.alpha / 5:
        i = fora[0]
        avisos.append(("ponto_suspeito", dict(onde=onde, x=float(r.x[i]), y=float(r.y[i]), p=fora[1])))
    if r.g > cu.G_AVISO:
        avisos.append(("g_alto", dict(onde=onde, g=r.g)))


def _reprovada(r: cu.Reta, lof: cu.FaltaDeAjuste) -> bool:
    """Falta de ajuste (com replica) no alpha pedido, ou Mandel forte (p < alpha/5; entre os dois e' so' aviso)."""
    curva = cu.teste_curvatura(r)
    return bool((lof.computavel and lof.p is not None and lof.p < r.alpha) or (curva is not None and curva < r.alpha / 5))


def _por_amostra(unidades: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grupos: Dict[str, List[Dict[str, Any]]] = {}
    for u in unidades:
        grupos.setdefault(u["amostra"], []).append(u)
    return grupos


def _situacao(conc_solucao: float, lim: Optional[cu.Limites], faixa: Optional[Tuple[float, float]], reprovada: bool) -> str:
    """Compara na concentracao da solucao medida (antes da diluicao)."""
    if reprovada:
        return "curva_reprovada"
    if lim is not None and lim.lod is not None and conc_solucao < lim.lod:
        return "abaixo_lod"
    if lim is not None and lim.loq is not None and conc_solucao < lim.loq:
        return "abaixo_loq"
    if faixa is not None and not (faixa[0] <= conc_solucao <= faixa[1]):
        return "fora_da_faixa"
    return "ok"


def analisar(caminho: str, peso: str = "nenhum", alpha: float = 0.05) -> Dict[str, Any]:
    """Le o CSV e devolve curva externa (ou None), adicoes, amostras e avisos. Levanta `cu.ErroCurva`."""
    u = _unidades(_ler(caminho))
    padroes = [x for x in u if x["tipo"] == "padrao"]
    brancos = [x["sinal"] for x in u if x["tipo"] == "branco"]
    amostras = [x for x in u if x["tipo"] == "amostra"]
    adicoes = [x for x in u if x["tipo"] == "adicao"]
    if not padroes and not adicoes:
        raise cu.ErroCurva("vazio")
    if amostras and not padroes:
        raise cu.ErroCurva("sem_curva")

    avisos: List[Tuple[str, Dict[str, Any]]] = []
    res: Dict[str, Any] = dict(externa=None, adicoes=[], amostras=[], avisos=avisos, alpha=alpha, peso=peso, brancos=brancos)

    if padroes:
        r = cu.ajustar_reta([p["conc"] for p in padroes], [p["sinal"] for p in padroes], peso, alpha)
        lof = cu.falta_de_ajuste(r)
        lim = cu.limites(r, brancos)
        faixa = (float(r.x.min()), float(r.x.max()))
        _diagnosticos(r, lof, ("Curva externa", "External curve"), avisos)
        for cod in lim.avisos:
            avisos.append((cod, dict(n=lim.n_brancos)))
        positivos = r.x[r.x > 0]
        if lim.loq is not None and len(positivos) and lim.loq > positivos.min():
            avisos.append(("lod_acima_padrao", dict(loq=lim.loq, menor=float(positivos.min()))))
        dp = {v: float(np.std(r.y[r.x == v], ddof=1)) for v in np.unique(r.x) if (r.x == v).sum() >= 3}
        if peso == "nenhum" and len(dp) >= 2:
            baixo, alto = dp[min(dp)], dp[max(dp)]
            if baixo > 0 and alto / baixo > 5:
                avisos.append(("heterocedastico", dict(razao=alto / baixo)))
                avisos[:] = [("ponto_suspeito_disperso", d) if c == "ponto_suspeito" and d["onde"][0] == "Curva externa" else (c, d)
                             for c, d in avisos]
        reprovada = _reprovada(r, lof)
        if (lim.lod_branco is not None and lim.lod_residuo is not None and len(brancos) >= 3
                and lim.lod_branco > 3 * lim.lod_residuo):
            avisos.append(("brancos_dispersos", {}))
        res["externa"] = dict(reta=r, lof=lof, limites=lim, faixa=faixa, reprovada=reprovada, brancos=brancos)
        for nome, suas in _por_amostra(amostras).items():
            dil = _diluicao(suas, nome)
            sinais = [a["sinal"] for a in suas]
            est = cu.estimar_amostra(r, sinais, dil)
            situacao = _situacao(est.conc / dil, lim, faixa, reprovada)
            if cu.preparacoes_discordam(r, sinais):
                avisos.append(("amostra_dispersa", dict(amostra=nome)))
                situacao = "preparacoes_discordam"
            res["amostras"].append(dict(amostra=nome, metodo="externa", est=est, diluicao=dil,
                                        sinal=float(np.mean(sinais)), lod=lim.lod, situacao=situacao))

    if adicoes and len(brancos) == 0:
        avisos.append(("sem_branco_adicao", {}))
    elif adicoes and len(brancos) == 1:
        avisos.append(("um_branco", {}))
    for nome, suas in _por_amostra(adicoes).items():
        dil = _diluicao(suas, nome)
        onde = (f"Adicao {nome}", f"Addition {nome}")
        try:
            r, est = cu.adicao_padrao([a["conc"] for a in suas], [a["sinal"] for a in suas], brancos, dil, alpha)
        except cu.ErroCurva as e:
            e.dados.setdefault("onde", onde)
            raise
        lof = cu.falta_de_ajuste(r)
        _diagnosticos(r, lof, onde, avisos)
        if r.x.min() > 0:
            avisos.append(("sem_zero", dict(onde=onde)))
        lim = cu.limites(r, brancos)
        if "sem_ruido" in lim.avisos and all(c != "sem_ruido" for c, _ in avisos):
            avisos.append(("sem_ruido", {}))
        if est.ic_sup < 0:
            avisos.append(("intercepto_negativo", dict(onde=onde)))
        if est.conc / dil > 5 * float(r.x.max()):
            avisos.append(("adicao_pequena", dict(onde=onde)))
        reprovada = _reprovada(r, lof)
        razao = None
        if res["externa"] is not None:
            razao = r.b / res["externa"]["reta"].b
        res["adicoes"].append(dict(amostra=nome, reta=r, lof=lof, limites=lim, reprovada=reprovada, razao_inclinacao=razao))
        res["amostras"].append(dict(amostra=nome, metodo="adicao", est=est, diluicao=dil, sinal=None, lod=lim.lod,
                                    situacao=_situacao(est.conc / dil, lim, None, reprovada)))
    return res


# ------------------------------------------------------------------ saida
def _texto_reta(r: cu.Reta, lof: cu.FaltaDeAjuste, lim: cu.Limites, en: bool, un: str) -> List[str]:
    pct = int(round(100 * (1 - r.alpha)))
    ic_b, ic_a = r.ic_b(), r.ic_a()
    out = [f"  {_t(('sinal', 'signal'), en)} = a + b * {_t(('concentracao', 'concentration'), en)}",
           f"  b = {r.b:.6g}   ({_t(('IC', 'CI'), en)} {pct}%: {ic_b[0]:.6g} .. {ic_b[1]:.6g})",
           f"  a = {r.a:.6g}   ({_t(('IC', 'CI'), en)} {pct}%: {ic_a[0]:.6g} .. {ic_a[1]:.6g})",
           f"  s = {r.s:.4g}   n = {r.n}   R2 = {r.r2:.5f}   {_t(('peso', 'weight'), en)}: {r.peso}"]
    if lof.computavel:
        veredito = _t(("reta REPROVADA", "line REJECTED"), en) if lof.p is not None and lof.p < r.alpha else _t(
            ("sem evidencia de curvatura", "no evidence of curvature"), en)
        out.append(f"  {_t(('Falta de ajuste', 'Lack of fit'), en)}: F = {lof.F:.3g} (gl {lof.gl_falta}, {lof.gl_puro}), "
                   f"p = {lof.p:.3g}: {veredito}")
    else:
        out.append(f"  {_t(('Falta de ajuste: nao testada', 'Lack of fit: not tested'), en)}")
    if lim.lod is None:
        out.append("  LOD / LOQ: " + _t(("nao calculados", "not computed"), en))
    else:
        fonte = _t(("desvio dos brancos", "blank standard deviation") if lim.fonte == "branco"
                   else ("desvio residual da reta", "residual standard deviation"), en)
        out.append(f"  LOD = {lim.lod:.4g}{un}   LOQ = {lim.loq:.4g}{un}   (3,3 e 10 sigma/b; sigma: {fonte})"
                   if not en else f"  LOD = {lim.lod:.4g}{un}   LOQ = {lim.loq:.4g}{un}   (3.3 and 10 sigma/b; sigma: {fonte})")
        if lim.lod_branco is not None and lim.lod_residuo is not None:
            out.append(f"    {_t(('LOD pelos brancos', 'LOD from blanks'), en)} {lim.lod_branco:.4g}{un}; "
                       f"{_t(('pelo residuo', 'from residuals'), en)} {lim.lod_residuo:.4g}{un} "
                       f"({_t(('usado o maior', 'the larger one is used'), en)})")
    return out


def relatorio(res: Dict[str, Any], en: bool, unidade: str = "") -> str:
    un = f" {unidade}" if unidade else ""
    pct = int(round(100 * (1 - res["alpha"])))
    out = [_t(("GUARACI -- curva de calibracao univariada", "GUARACI -- univariate calibration curve"), en), ""]
    ext = res["externa"]
    if ext is not None:
        out.append(_t(("Curva externa", "External curve"), en)
                   + f" ({ext['faixa'][0]:g} .. {ext['faixa'][1]:g}{un})")
        out += _texto_reta(ext["reta"], ext["lof"], ext["limites"], en, un) + [""]
    for ad in res["adicoes"]:
        out.append(_t(("Adicao de padrao", "Standard addition"), en) + f": {ad['amostra']}")
        out += _texto_reta(ad["reta"], ad["lof"], ad["limites"], en, un)
        if ad["razao_inclinacao"] is not None:
            out.append(f"  {_t(('Inclinacao na amostra / na curva externa', 'Slope in the sample / in the external curve'), en)}: "
                       f"{ad['razao_inclinacao']:.3f} "
                       f"({_t(('longe de 1 indica efeito de matriz', 'far from 1 suggests a matrix effect'), en)})")
        out.append("")
    if res["amostras"]:
        out.append(_t(("Resultados", "Results"), en) + f" ({_t(('IC', 'CI'), en)} {pct}%)")
        for a in res["amostras"]:
            e, sit = a["est"], a["situacao"]
            metodo = _t(("curva externa", "external curve") if a["metodo"] == "externa" else ("adicao de padrao", "standard addition"), en)
            if sit == "abaixo_lod":
                valor = f"< LOD ({a['lod'] * a['diluicao']:.4g}{un})"
            else:
                valor = f"{e.conc:.4g}{un}  [{e.ic_inf:.4g} .. {e.ic_sup:.4g}]"
            dil = f", {_t(('diluicao', 'dilution'), en)} x{a['diluicao']:g}" if a["diluicao"] != 1 else ""
            out.append(f"  {a['amostra']} ({metodo}, {_t(('preparacoes', 'preparations'), en) if a['metodo'] == 'externa' else _t(('pontos', 'points'), en)}"
                       f" {e.m}{dil}): {valor}  -- {_t(_SITUACAO[sit], en)}")
        out.append("")
    if res["avisos"]:
        out.append(_t(("AVISOS", "WARNINGS"), en))
        out += [f"  - {_formatar(_AVISOS[c], d, en)}" for c, d in res["avisos"]]
        out.append("")
    out.append(_t(("Limites deste calculo", "Limits of this calculation"), en))
    out += [f"  - {x}" for x in REQUISITOS["en" if en else "pt"][4:]]
    out.append("  - " + _t((
        "Os intervalos sao a aproximacao usual (erro so' no sinal, variancia como o peso escolhido) e nao incluem o erro dos padroes nem da diluicao.",
        "Intervals are the usual approximation (error in the signal only, variance as the chosen weight) and exclude errors of standards and dilution."), en))
    return "\n".join(out) + "\n"


def _gravar_csv(res: Dict[str, Any], caminho: str) -> None:
    import csv
    with open(caminho, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["amostra", "metodo", "n", "diluicao", "concentracao", "erro_padrao", "ic_inf", "ic_sup", "situacao"])
        for a in res["amostras"]:
            e = a["est"]
            nome = a["amostra"]
            if nome[:1] in "=+-@":           # planilha nao deve interpretar o nome como formula
                nome = "'" + nome
            w.writerow([nome, a["metodo"], e.m, a["diluicao"], f"{e.conc:.10g}", f"{e.ep:.10g}",
                        f"{e.ic_inf:.10g}", f"{e.ic_sup:.10g}", a["situacao"]])


def _json_reta(r: cu.Reta, lof: cu.FaltaDeAjuste, lim: cu.Limites) -> Dict[str, Any]:
    return dict(a=r.a, b=r.b, s=r.s, n=r.n, r2=r.r2, peso=r.peso, ep_a=r.ep_a, ep_b=r.ep_b, g=r.g,
                falta_de_ajuste_F=lof.F if lof.F is None or np.isfinite(lof.F) else None, falta_de_ajuste_p=lof.p,
                lod=lim.lod, loq=lim.loq, lod_fonte=lim.fonte, lod_branco=lim.lod_branco, lod_residuo=lim.lod_residuo)


def _nome_arquivo(texto: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", texto).strip("_")[:60] or "amostra"


def _figura(r: cu.Reta, destino: str, titulo: str, en: bool, unidade: str, amostras: Sequence[Dict[str, Any]] = (),
            x_e: Optional[float] = None, rotulo_y: str = "") -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.0, 6.2), dpi=200)
    FigureCanvasAgg(fig)
    ax, res_ax = fig.subplots(2, 1, sharex=False, gridspec_kw=dict(height_ratios=[3, 1.2]))
    esq = min(0.0, -x_e * 1.08 if x_e is not None else 0.0)
    xs = np.linspace(esq, float(r.x.max()) * 1.05, 100)
    ax.plot(xs, r.a + r.b * xs, color="#1f4e79", lw=1.4, label=_t(("reta ajustada", "fitted line"), en))
    ax.plot(r.x, r.y, "o", color="#1f4e79", ms=5, label=_t(("padroes", "standards") if x_e is None else ("adicoes", "additions"), en))
    if amostras:                              # uma chamada so': milhares de amostras nao travam
        ax.errorbar([a["est"].conc / a["diluicao"] for a in amostras], [a["sinal"] for a in amostras],
                    xerr=[(a["est"].ic_sup - a["est"].conc) / a["diluicao"] for a in amostras], fmt="s", color="#c55a11",
                    ms=5, capsize=3, label=_t(("amostras", "samples"), en))
    if x_e is not None:
        ax.axhline(0, color="#999999", lw=0.8)
        ax.plot([-x_e], [0], "D", color="#c55a11", ms=6, label=_t(("-concentracao da amostra", "-sample concentration"), en))
    h, rot = ax.get_legend_handles_labels()
    unicos = dict(zip(rot, h))
    ax.legend(unicos.values(), unicos.keys(), fontsize=9, frameon=False)
    ax.set_title(titulo, fontsize=11)
    un = f" ({unidade})" if unidade else ""
    eixo_x = _t(("Concentracao" if x_e is None else "Concentracao adicionada", "Concentration" if x_e is None else "Added concentration"), en)
    ax.set_xlabel(eixo_x + un)
    ax.set_ylabel(rotulo_y or _t(("Sinal", "Signal"), en))
    res_ax.axhline(0, color="#999999", lw=0.8)
    res_ax.plot(r.x, (r.y - (r.a + r.b * r.x)) * np.sqrt(r.w), "o", color="#1f4e79", ms=4)
    res_ax.set_ylabel(_t(("Residuo", "Residual") if r.peso == "nenhum" else ("Residuo ponderado", "Weighted residual"), en))
    res_ax.set_xlabel(eixo_x + un)
    fig.tight_layout()
    fig.savefig(destino)


def gravar(res: Dict[str, Any], saida: str, en: bool, unidade: str = "", figuras: bool = True) -> str:
    os.makedirs(saida, exist_ok=True)
    if figuras and len(res["adicoes"]) > MAX_FIGURAS:
        res["avisos"].append(("figuras_limitadas", dict(n=MAX_FIGURAS)))
    texto = relatorio(res, en, unidade)
    with open(os.path.join(saida, "resumo_curva.txt"), "w", encoding="utf-8") as fh:
        fh.write(texto)
    if res["amostras"]:
        _gravar_csv(res, os.path.join(saida, "amostras.csv"))
    params: Dict[str, Any] = dict(alpha=res["alpha"], unidade=unidade, adicoes=[
        dict(amostra=a["amostra"], razao_inclinacao=a["razao_inclinacao"], **_json_reta(a["reta"], a["lof"], a["limites"]))
        for a in res["adicoes"]])
    ext = res["externa"]
    if ext is not None:
        params["externa"] = _json_reta(ext["reta"], ext["lof"], ext["limites"])
    with open(os.path.join(saida, "parametros.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2, ensure_ascii=False)
    if figuras:
        if ext is not None:
            _figura(ext["reta"], os.path.join(saida, "curva_externa.png"), _t(("Curva de calibracao", "Calibration curve"), en),
                    en, unidade, [a for a in res["amostras"] if a["metodo"] == "externa"])
        for i, ad in enumerate(res["adicoes"][:MAX_FIGURAS], 1):
            r = ad["reta"]
            _figura(r, os.path.join(saida, f"adicao_{i:02d}_{_nome_arquivo(ad['amostra'])}.png"),
                    _t(("Adicao de padrao", "Standard addition"), en) + f": {ad['amostra']}", en, unidade, x_e=r.a / r.b,
                    rotulo_y=_t(("Sinal menos o branco", "Signal minus blank"), en) if res["brancos"] else "")
    return texto


def gerar_exemplo(pasta: str, seed: int = 5) -> str:
    """CSV sintetico: curva externa com brancos e 2 preparos por nivel, 2 amostras e 1 adicao de padrao."""
    rng = np.random.default_rng(seed)
    os.makedirs(pasta, exist_ok=True)
    linhas = ["tipo,concentracao,sinal,amostra"]

    def y(c: float, inclinacao: float = 0.052) -> float:
        return 0.004 + inclinacao * c + rng.normal(0, 0.0025)

    linhas += [f"branco,,{y(0):.4f}," for _ in range(7)]
    for c in (1, 2, 4, 6, 8, 10):
        linhas += [f"padrao,{c},{y(c):.4f}," for _ in range(2)]
    linhas += [f"amostra,,{y(c):.4f},{nome}" for nome, c in (("agua_A", 3.0), ("agua_B", 7.5)) for _ in range(3)]
    linhas += [f"adicao,{c},{y(c + 2.5, 0.041):.4f},extrato_C" for c in (0, 2, 4, 6) for _ in range(2)]
    caminho = os.path.join(pasta, "curva.csv")
    with open(caminho, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(linhas) + "\n")
    return caminho


def executar(argv: Sequence[str]) -> int:
    from guaraci.erros_entrada import idioma
    args = list(argv)
    lang = idioma()
    if "--idioma" in args:
        i = args.index("--idioma")
        lang = args[i + 1].lower() if i + 1 < len(args) else lang
    en = lang == "en"
    req = REQUISITOS["en" if en else "pt"]
    p = argparse.ArgumentParser(
        prog="guaraci curva", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=_t(("Curva de calibracao univariada e adicao de padrao.", "Univariate calibration curve and standard addition."), en),
        epilog=_t(("Requisitos e limites:", "Requirements and limits:"), en) + "\n" + "\n".join("  - " + x for x in req))
    p.add_argument("csv")
    p.add_argument("--peso", default="nenhum", choices=tuple(cu.PESOS))
    p.add_argument("--unidade", default="")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--saida", default="")
    p.add_argument("--sem-figuras", action="store_true")
    p.add_argument("--idioma", choices=("pt", "en"))
    try:
        ns = p.parse_args(args)
    except SystemExit as e:
        return int(e.code or 0)
    try:
        res = analisar(ns.csv, ns.peso, ns.alpha)
    except cu.ErroCurva as e:
        print(("Error: " if en else "Erro: ") + _msg_erro(e, en), file=sys.stderr)
        return 1
    saida = ns.saida or os.path.join(os.path.dirname(os.path.abspath(ns.csv)), PASTA_SAIDA[lang])
    print(gravar(res, saida, en, ns.unidade, not ns.sem_figuras))
    print(("Files written to: " if en else "Arquivos em: ") + os.path.abspath(saida))
    return 0
