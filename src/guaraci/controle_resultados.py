# -*- coding: utf-8 -*-
"""controle_resultados.py -- o modelo continua acertando? Predito contra referencia, depois de em uso.

`monitorar` olha o espectro (saiu do dominio?). Um desvio pequeno na direcao do analito passa por ele. Aqui se
compara a predicao com o valor do metodo de referencia em amostras de conferencia:

- vies medio e teste t (H0: vies = 0), com intervalo e o menor vies que o teste enxergaria com este n;
- inclinacao da reta referencia x predito e teste t (H0: inclinacao = 1);
- regiao de confianca conjunta de intercepto e inclinacao (EJCR) nas DUAS direcoes (ver abaixo);
- SEP (desvio dos residuos sem o vies);
- cartas EWMA (Roberts, 1959) e CUSUM tabular (Page, 1954) das diferencas, contra o SEP da validacao que o
  usuario declara.

Uma linha por amostra fisica: replicas da mesma amostra nao sao conferencias independentes.
"Nao significativo" nao prova ausencia de vies; com poucas amostras o teste enxerga pouco.

Por que duas regioes conjuntas. A EJCR da literatura ajusta predito = a + b * referencia e supoe a referencia sem
erro. Um modelo que encolhe as predicoes para a media (o PLS com ruido faz isso) e' reprovado por ela mesmo quando
a referencia, dado o predito, nao tem desvio nenhum. A regiao inversa (referencia = a + b * predito) tem o
problema oposto: reprova um modelo sem encolhimento e ruidoso. Sem saber qual lado carrega o ruido, so' ha' erro
sistematico demonstrado quando o vies medio ou as duas regioes acusam; uma so' vira [ATENCAO] com a explicacao.
"""
from __future__ import annotations

import argparse
import csv
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np
from scipy import stats

__all__ = ["vies_e_inclinacao", "carta_ewma", "carta_cusum", "executar"]

N_MINIMO = 3
N_RECOMENDADO = 20


def vies_e_inclinacao(referencia: Sequence[float], predito: Sequence[float], *, alfa: float = 0.05,
                      poder: float = 0.8) -> Dict[str, Any]:
    """Vies (predito - referencia), SEP, teste do vies e da inclinacao."""
    y = np.asarray(referencia, dtype=float)
    p = np.asarray(predito, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("referencia e predito precisam ter o mesmo numero de amostras")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("ha' valor vazio ou nao numerico em referencia ou predito")
    n = y.size
    if n < N_MINIMO:
        raise ValueError(f"sao precisas pelo menos {N_MINIMO} amostras; vieram {n}")
    d = p - y
    vies = float(d.mean())
    sep = float(d.std(ddof=1))
    ep = sep / np.sqrt(n)
    t_crit = float(stats.t.ppf(1 - alfa / 2, n - 1))
    p_vies = float(2 * stats.t.sf(abs(vies) / ep, n - 1)) if ep > 0 else (1.0 if vies == 0 else 0.0)
    # menor vies detectado com o poder pedido: aproximacao (t_crit + t_poder) * erro padrao
    detectavel = float((t_crit + stats.t.ppf(poder, n - 1)) * ep)
    res: Dict[str, Any] = {
        "n": n, "vies": vies, "sep": sep, "ic_vies": (vies - t_crit * ep, vies + t_crit * ep), "p_vies": p_vies,
        "vies_detectavel": detectavel, "rmsep": float(np.sqrt(np.mean(d ** 2))), "alfa": alfa,
        "inclinacao": None, "intercepto": None, "p_inclinacao": None, "ic_inclinacao": None,
        "conjunta": regiao_conjunta(y, p, alfa=alfa),
        "conjunta_inversa": regiao_conjunta(p, y, alfa=alfa) if np.ptp(y) > 0 else None,
    }
    sxx = float(np.sum((p - p.mean()) ** 2))
    if sxx > 0 and np.ptp(y) > 0:       # um teor so' nao define reta
        b = float(np.sum((p - p.mean()) * (y - y.mean())) / sxx)
        a = float(y.mean() - b * p.mean())
        s2 = float(np.sum((y - a - b * p) ** 2) / (n - 2))
        eb = np.sqrt(s2 / sxx)
        res.update(inclinacao=b, intercepto=a, ic_inclinacao=(b - t_crit * eb, b + t_crit * eb),
                   p_inclinacao=float(2 * stats.t.sf(abs(b - 1) / eb, n - 2)) if eb > 0
                   else (1.0 if b == 1 else 0.0))
    return res


def veredito_conjunto(r: Dict[str, Any]) -> str:
    """'erro' (as duas regioes rejeitam), 'predito' (so' predito x referencia), 'inversa' (so' referencia x
    predito), 'nada' ou 'sem' (nao calculavel)."""
    d, i = r.get("conjunta"), r.get("conjunta_inversa")
    if d is None and i is None:
        return "sem"
    rd = d is not None and d["p"] < r["alfa"]
    ri = i is not None and i["p"] < r["alfa"]
    if d is None or i is None:      # um lado constante: nao ha' como cruzar
        return "predito" if rd else ("inversa" if ri else "nada")
    return "erro" if rd and ri else ("predito" if rd else ("inversa" if ri else "nada"))


def regiao_conjunta(referencia: Any, predito: Any, *,
                    alfa: float = 0.05) -> Optional[Dict[str, Any]]:
    """Regiao de confianca conjunta (elipse, EJCR) de predito = a + b * referencia: o metodo passa se o ponto
    (a, b) = (0, 1) esta' dentro. Minimos quadrados comuns: supoe o erro da referencia desprezivel.
    `None` se todas as referencias forem iguais."""
    x = np.asarray(referencia, dtype=float)
    y = np.asarray(predito, dtype=float)
    n = x.size
    sxx = float(np.sum((x - x.mean()) ** 2))
    if n < 3 or sxx == 0:
        return None
    b = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    a = float(y.mean() - b * x.mean())
    s2 = float(np.sum((y - a - b * x) ** 2) / (n - 2))
    da, db = a, b - 1.0
    forma = n * da ** 2 + 2 * x.sum() * da * db + np.sum(x ** 2) * db ** 2
    f = float(forma / (2 * s2)) if s2 > 0 else (0.0 if forma == 0 else float("inf"))
    f_crit = float(stats.f.ppf(1 - alfa, 2, n - 2))
    # sombra da elipse em cada eixo: o quanto de intercepto e inclinacao o teste ainda aceita
    meia_a = float(np.sqrt(2 * f_crit * s2 * np.sum(x ** 2) / (n * sxx)))
    meia_b = float(np.sqrt(2 * f_crit * s2 / sxx))
    return {"intercepto": a, "inclinacao": b, "F": f, "p": float(stats.f.sf(f, 2, n - 2)),
            "faixa_intercepto": (a - meia_a, a + meia_a), "faixa_inclinacao": (b - meia_b, b + meia_b)}


def carta_ewma(diferencas: Sequence[float], sigma: float, *, lam: float = 0.2, L: float = 3.0,
               alvo: float = 0.0) -> Dict[str, Any]:
    """EWMA com limites exatos (dependentes de i). `sigma` e' o desvio em controle, declarado."""
    x = np.asarray(diferencas, dtype=float)
    if not sigma > 0:
        raise ValueError("sigma precisa ser maior que zero")
    if not 0 < lam <= 1:
        raise ValueError("lambda precisa estar em (0, 1]")
    z = np.empty_like(x)
    anterior = alvo
    for i, v in enumerate(x):
        anterior = lam * v + (1 - lam) * anterior
        z[i] = anterior
    ordem = np.arange(1, x.size + 1)
    meia = L * sigma * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * ordem)))
    return {"z": z, "lic": alvo - meia, "lsc": alvo + meia,
            "alarmes": np.flatnonzero(np.abs(z - alvo) > meia)}


def carta_cusum(diferencas: Sequence[float], sigma: float, *, k: float = 0.5, h: float = 5.0,
                alvo: float = 0.0) -> Dict[str, Any]:
    """CUSUM tabular em unidades de sigma: C+ acumula desvios acima de alvo + k*sigma, C- abaixo."""
    x = np.asarray(diferencas, dtype=float)
    if not sigma > 0:
        raise ValueError("sigma precisa ser maior que zero")
    alto = np.empty_like(x)
    baixo = np.empty_like(x)
    cp = cm = 0.0
    for i, v in enumerate(x):
        u = (v - alvo) / sigma
        cp = max(0.0, cp + u - k)
        cm = max(0.0, cm - u - k)
        alto[i], baixo[i] = cp, cm
    return {"alto": alto, "baixo": baixo, "h": h, "alarmes": np.flatnonzero((alto > h) | (baixo > h))}


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


class _Uso(ValueError):
    """Entrada que nao permite a conferencia."""


def _ler(caminho: str, ref: str, pred: str, amostra: str, ordem: str) -> Any:
    from guaraci.csv_robusto import ler_csv
    try:
        t = ler_csv(caminho)
    except (OSError, ValueError) as e:
        raise _Uso(_pt(f"nao consegui ler {caminho}: {e}", f"could not read {caminho}: {e}")) from e
    faltam = [c for c in (ref, pred, amostra, ordem) if c and c not in t.columns]
    if faltam:
        cols = ", ".join(str(c) for c in t.columns)
        raise _Uso(_pt(f"coluna(s) {', '.join(faltam)} nao existe(m). Colunas: {cols}",
                       f"column(s) {', '.join(faltam)} not found. Columns: {cols}"))
    for c in (ref, pred):
        texto = t[c].astype(str).str.strip().str.replace(",", ".", regex=False)
        try:
            t[c] = texto.astype(float)
        except ValueError as e:
            raise _Uso(_pt(f"a coluna {c} tem valor que nao e' numero: {e}",
                           f"column {c} has a non-numeric value: {e}")) from e
    if ordem:
        t = t.sort_values(ordem, kind="stable")
    if amostra:     # replicas viram uma linha: a media, na posicao da primeira leitura
        t = t.groupby(amostra, sort=False, as_index=False)[[ref, pred]].mean()
    return t


def _figura(destino: str, d: np.ndarray, sigma: float, ewma: Dict[str, Any], cusum: Dict[str, Any]) -> None:
    from matplotlib.figure import Figure
    i = np.arange(1, d.size + 1)
    fig = Figure(figsize=(8, 7), layout="constrained")
    a, b, c = fig.subplots(3, 1, sharex=True)
    a.plot(i, d, "o-", color="#1f4e79")
    for y, estilo in ((0.0, "-"), (3 * sigma, "--"), (-3 * sigma, "--")):
        a.axhline(y, color="#666666", ls=estilo, lw=1)
    a.set_ylabel(_pt("predito - referencia", "predicted - reference"))
    b.plot(i, ewma["z"], "o-", color="#1f4e79")
    b.plot(i, ewma["lsc"], "--", color="#b00020")
    b.plot(i, ewma["lic"], "--", color="#b00020")
    b.set_ylabel("EWMA")
    c.plot(i, cusum["alto"], "o-", color="#1f4e79", label=_pt("acima", "high"))
    c.plot(i, cusum["baixo"], "s-", color="#b36b00", label=_pt("abaixo", "low"))
    c.axhline(cusum["h"], color="#b00020", ls="--")
    c.set_ylabel(_pt("CUSUM (em SEP)", "CUSUM (in SEP)"))
    c.set_xlabel(_pt("conferencia (ordem)", "check (order)"))
    c.legend()
    fig.savefig(destino, dpi=150)


def _relatorio(r: Dict[str, Any], sep_ref: Optional[float], ewma: Any, cusum: Any) -> int:
    n, alarme = r["n"], False
    print(_pt(f"Conferencia contra o metodo de referencia: {n} amostra(s)",
              f"Check against the reference method: {n} sample(s)"))
    print(_pt(f"  vies (predito - referencia): {r['vies']:+.4g}  IC {100 * (1 - r['alfa']):.0f} % "
              f"[{r['ic_vies'][0]:+.4g}; {r['ic_vies'][1]:+.4g}]  p = {r['p_vies']:.3g}",
              f"  bias (predicted - reference): {r['vies']:+.4g}  {100 * (1 - r['alfa']):.0f} % CI "
              f"[{r['ic_vies'][0]:+.4g}; {r['ic_vies'][1]:+.4g}]  p = {r['p_vies']:.3g}"))
    print(f"  SEP = {r['sep']:.4g}   RMSEP = {r['rmsep']:.4g}")
    if r["p_vies"] < r["alfa"]:
        alarme = True
        print(_pt("  [ALERTA] ha' vies: o modelo erra para o mesmo lado. Investigue antes de usar o resultado.",
                  "  [ALERT] there is bias: the model errs to the same side. Investigate before using results."))
    else:
        print(_pt(f"  vies nao detectado. Com {n} amostras, um vies menor que ~{r['vies_detectavel']:.3g} passaria "
                  "despercebido: nao e' prova de que ele nao existe.",
                  f"  no bias detected. With {n} samples a bias below ~{r['vies_detectavel']:.3g} would go "
                  "unnoticed: this does not prove there is none."))
    if r["inclinacao"] is None:
        print(_pt("  inclinacao e regioes conjuntas: nao calculadas (um so' valor de referencia ou de predicao). "
                  "Confira amostras em mais de um teor.",
                  "  slope and joint regions: not computed (a single reference or predicted value). "
                  "Check samples at more than one content level."))
    else:
        print(_pt(f"  inclinacao (referencia x predito): {r['inclinacao']:.4g}  p(=1) = {r['p_inclinacao']:.3g}",
                  f"  slope (reference vs predicted): {r['inclinacao']:.4g}  p(=1) = {r['p_inclinacao']:.3g}"))
    conj, inv = r.get("conjunta"), r.get("conjunta_inversa")
    if conj is not None:
        (a0, a1), (b0, b1) = conj["faixa_intercepto"], conj["faixa_inclinacao"]
        print(_pt(f"  teste conjunto (EJCR, predito x referencia): intercepto {conj['intercepto']:.4g}, "
                  f"inclinacao {conj['inclinacao']:.4g}, p = {conj['p']:.3g}",
                  f"  joint test (EJCR, predicted vs reference): intercept {conj['intercepto']:.4g}, "
                  f"slope {conj['inclinacao']:.4g}, p = {conj['p']:.3g}"))
        print(_pt(f"    a elipse aceita intercepto de {a0:.3g} a {a1:.3g} e inclinacao de {b0:.3g} a {b1:.3g}; "
                  "elipse larga passa mesmo com modelo ruim",
                  f"    the ellipse allows intercept {a0:.3g} to {a1:.3g} and slope {b0:.3g} to {b1:.3g}; "
                  "a wide ellipse passes even with a poor model"))
    if inv is not None:
        print(_pt(f"  teste conjunto inverso (referencia x predito): intercepto {inv['intercepto']:.4g}, "
                  f"inclinacao {inv['inclinacao']:.4g}, p = {inv['p']:.3g}",
                  f"  inverse joint test (reference vs predicted): intercept {inv['intercepto']:.4g}, "
                  f"slope {inv['inclinacao']:.4g}, p = {inv['p']:.3g}"))
    veredito = veredito_conjunto(r)
    if veredito == "erro":
        alarme = True
        print(_pt("  [ALERTA] os dois testes conjuntos rejeitam (0, 1): ha' erro sistematico que muda com o teor.",
                  "  [ALERT] both joint tests reject (0, 1): there is systematic error that changes with content."))
    elif veredito == "predito":
        print(_pt("  [ATENCAO] so' o teste predito x referencia rejeita. Pode ser o encolhimento normal de um modelo "
                  "com ruido (teores baixos saem altos e altos saem baixos). Se o erro do metodo de referencia for "
                  "bem menor que o SEP, esse desvio por teor e' real: confira com `guaraci validar-metodo`.",
                  "  [WARNING] only the predicted vs reference test rejects. This can be the normal shrinkage of a "
                  "noisy model (low contents come out high, high come out low). If the reference method error is much "
                  "smaller than the SEP, that level-dependent bias is real: check with `guaraci validar-metodo`."))
    elif veredito == "inversa":
        print(_pt("  [ATENCAO] so' o teste inverso (referencia x predito) rejeita. Pode ser ruido da predicao ou da "
                  "referencia; os dados nao separam as duas causas. Amostras em faixa de teor mais larga ajudam.",
                  "  [WARNING] only the inverse test (reference vs predicted) rejects. It may come from noise in the "
                  "prediction or in the reference; the data cannot separate the two. A wider content range helps."))
    if n < N_RECOMENDADO:
        print(_pt(f"  [ATENCAO] menos de {N_RECOMENDADO} amostras: os testes enxergam pouco.",
                  f"  [WARNING] fewer than {N_RECOMENDADO} samples: the tests have little power."))
    if sep_ref is None:
        print(_pt("  cartas de controle: nao geradas. Informe --sep (o erro da validacao do modelo); limites tirados "
                  "destes mesmos dados esconderiam o desvio.",
                  "  control charts: not drawn. Give --sep (the model's validation error); limits taken from these "
                  "same data would hide the drift."))
    else:
        for nome, carta in (("EWMA", ewma), ("CUSUM", cusum)):
            if carta["alarmes"].size:
                alarme = True
                print(_pt(f"  [ALERTA] {nome}: primeiro alarme na conferencia {int(carta['alarmes'][0]) + 1}.",
                          f"  [ALERT] {nome}: first alarm at check {int(carta['alarmes'][0]) + 1}."))
            else:
                print(_pt(f"  {nome}: sem alarme.", f"  {nome}: no alarm."))
    return 1 if alarme else 0


def executar(args: Sequence[str]) -> int:
    """`guaraci vies`: 0 sem alerta, 1 com alerta, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci vies", exit_on_error=False, description=_pt(
        "Compara a predicao com o metodo de referencia: vies, inclinacao, SEP e cartas EWMA/CUSUM.",
        "Compares predictions with the reference method: bias, slope, SEP and EWMA/CUSUM charts."))
    p.add_argument("tabela", nargs="?", help=_pt("CSV com uma linha por conferencia", "CSV with one row per check"))
    p.add_argument("--ref", default="", help=_pt("coluna do valor de referencia", "reference value column"))
    p.add_argument("--pred", default="", help=_pt("coluna do valor predito", "predicted value column"))
    p.add_argument("--amostra", default="", help=_pt("coluna da amostra (faz a media das replicas)",
                                                     "sample column (averages replicates)"))
    p.add_argument("--ordem", default="", help=_pt("coluna que ordena no tempo (padrao: ordem das linhas)",
                                                   "column giving time order (default: row order)"))
    p.add_argument("--sep", type=float, default=None, help=_pt("erro da validacao do modelo (SEP ou RMSEP)",
                                                               "model validation error (SEP or RMSEP)"))
    p.add_argument("--figura", default="", help=_pt("PNG das cartas (exige --sep)", "chart PNG (needs --sep)"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci vies: {e}", file=sys.stderr)
        return 2
    if not (a.tabela and a.ref and a.pred):
        p.print_help()
        return 2
    try:
        t = _ler(a.tabela, a.ref, a.pred, a.amostra, a.ordem)
        r = vies_e_inclinacao(t[a.ref].to_numpy(), t[a.pred].to_numpy())
        ewma = cusum = None
        if a.sep is not None:
            d = t[a.pred].to_numpy() - t[a.ref].to_numpy()
            ewma, cusum = carta_ewma(d, a.sep), carta_cusum(d, a.sep)
            if a.figura:
                _figura(a.figura, d, a.sep, ewma, cusum)
        codigo = _relatorio(r, a.sep, ewma, cusum)
    except (ValueError, OSError, csv.Error) as e:   # csv.Error: arquivo vazio
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
    return codigo
