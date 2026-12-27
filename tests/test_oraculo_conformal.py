# -*- coding: utf-8 -*-
"""Oraculos externos para o conformal (split/inductive): `MAPIE` 1.6.0 e `crepes` 0.9.1 (ambos BSD).

Referencias gravadas por `tests/oraculos_python/gen_oraculo_conformal.py` (versoes no JSON); a CI so' le o JSON.
Os casos sao sem agrupamento: o colapso por replica fisica (`groups`/`mae_id`) e' do Guaraci e nao tem
equivalente direto nas duas bibliotecas; ele so' muda QUAIS escores entram, nao o quantil.

O que foi achado ao gerar (2026-12-26):
- regressao e classificacao (LAC) batem com o MAPIE em todos os casos que o MAPIE aceita;
- o MAPIE recusa calibrar quando n_cal <= 1/alpha (ex.: n=19 com alpha=0,05). O Guaraci aceita n=19,
  que e' exatamente o minimo da conta k = ceil((n+1)(1-alpha)) <= n; a recusa do MAPIE e' mais rigida
  que a teoria, nao uma divergencia de resultado;
- o crepes da' uma margem MAIOR em n=19 com alpha=0,1 e 0,2. A causa e' do crepes: ele calcula o posto
  com int((1-confidence)*(n+1)), e (1-0,9)*20 da' 1,9999999999999996 em ponto flutuante, truncado
  para 1 (pega o maior residuo em vez do segundo maior). O Guaraci usa ceil((n+1)*(1-alpha)), que bate
  com a conta em fracao exata para todo n <= 2000 e alpha em {0,01; 0,025; 0,05; 0,1; 0,15; 0,2;
  0,25; 0,3} (conferido abaixo);
- one-class: a decisao bate com o valor-p do crepes (sem suavizacao) em todos os casos, menos quando o
  alpha pedido nao e' alcancavel (n=9, alpha=0,05). Ai' o crepes aceita tudo (todo valor-p >= 1/10) e o
  Guaraci, de proposito, nao aceita nada e devolve `alcancavel=False` (ver `ConformalOneClass.predict`).
"""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from guaraci.conformal import (ConformalOneClass, conformal_margin_classification,
                               conformal_margin_regression, conformal_prediction_set)

ORACULO = json.loads((Path(__file__).parent / "oraculos_python" / "oraculo_conformal.json").read_text(encoding="utf-8"))
REG = [(c, r) for c in ORACULO["regressao"] for r in c["resultados"]]
CLS = [(c, r) for c in ORACULO["classificacao"] for r in c["resultados"]]
OC = [(c, a) for c in ORACULO["one_class"] for a in c["alphas"]]


def _indice_do_crepes(n: int, alpha: float) -> int:
    """Posto (0 = maior residuo) que o crepes 0.9.1 usa: int((1-confidence)*(n+1)) - 1 (crepes/base.py)."""
    return int((1 - (1 - alpha)) * (n + 1)) - 1


@pytest.mark.parametrize("c,r", REG, ids=[f"{c['id']}-a{r['alpha']}" for c, r in REG])
def test_margem_de_regressao_igual_ao_mapie_e_ao_crepes(c, r):
    y, yhat = np.asarray(c["y_cal"], float), np.asarray(c["yhat_cal"], float)
    g = conformal_margin_regression(y, yhat, alpha=r["alpha"])
    if r["crepes_meia_largura"] is None:              # alpha inalcancavel: o crepes da' intervalo infinito
        assert not g["alcancavel"] and math.isnan(g["limiar"])
        assert r["mapie_meia_largura"] is None
        return
    assert g["alcancavel"]
    if r["mapie_meia_largura"] is not None:
        assert g["limiar"] == pytest.approx(r["mapie_meia_largura"], rel=1e-12)
    else:
        assert "too low" in r["mapie_recusa"] and len(y) <= 1 / r["alpha"]
    residuos_desc = np.sort(np.abs(y - yhat))[::-1]
    n = len(y)
    if _indice_do_crepes(n, r["alpha"]) == n - g["k"]:   # posto do crepes = posto exato
        assert g["limiar"] == pytest.approx(r["crepes_meia_largura"], rel=1e-12)
    else:
        # o crepes truncou o posto em ponto flutuante: confere que ele pegou o residuo do posto truncado
        assert r["crepes_meia_largura"] == pytest.approx(residuos_desc[_indice_do_crepes(n, r["alpha"])], rel=1e-12)
        assert r["crepes_meia_largura"] > g["limiar"]


def test_divergencias_com_o_crepes_sao_so_as_do_posto_truncado():
    divergentes = sorted((c["id"], r["alpha"]) for c, r in REG
                         if r["crepes_meia_largura"] is not None
                         and not math.isclose(r["crepes_meia_largura"],
                                              conformal_margin_regression(np.asarray(c["y_cal"]), np.asarray(c["yhat_cal"]),
                                                                          alpha=r["alpha"])["limiar"], rel_tol=1e-12))
    assert divergentes == [("n19", 0.1), ("n19", 0.2)]


def test_posto_do_guaraci_e_exato_em_fracao():
    for a in ("0.01", "0.025", "0.05", "0.1", "0.15", "0.2", "0.25", "0.3"):
        for n in range(1, 2001):
            assert math.ceil((n + 1) * (1.0 - float(a))) == math.ceil((n + 1) * (1 - Fraction(a)))


@pytest.mark.parametrize("c,r", CLS, ids=[f"{c['id']}-a{r['alpha']}" for c, r in CLS])
def test_conjunto_lac_igual_ao_mapie_e_ao_crepes(c, r):
    classes = np.asarray(c["classes"])
    g = conformal_margin_classification(np.asarray(c["y_cal"]), np.asarray(c["P_cal"], float), classes,
                                        alpha=r["alpha"])
    assert g["alcancavel"]
    conj = conformal_prediction_set(np.asarray(c["P_teste"], float), classes, g["limiar"])
    M = np.array([[str(k) in s for k in classes] for s in conj], dtype=int)
    assert M.tolist() == r["mapie_conjuntos"]
    assert M.tolist() == r["crepes_conjuntos"]


@pytest.mark.parametrize("c,a", OC, ids=[f"{c['id']}-a{a}" for c, a in OC])
def test_one_class_igual_ao_valor_p_do_crepes(c, a):
    s_cal, s_te = np.asarray(c["escores_cal"], float), np.asarray(c["escores_teste"], float)
    m = ConformalOneClass(alpha=a, unidade="grupo").fit(s_cal, mae_id=None)
    aceita = m.predict(s_te)
    ref = np.asarray(c["crepes_p"]) > a
    if m.info_["alcancavel"]:
        assert aceita.tolist() == ref.tolist()
    else:
        # alpha abaixo de 1/(n+1): o crepes aceita tudo; o Guaraci recusa decidir
        assert len(s_cal) + 1 < 1 / a and ref.all() and not aceita.any()


def test_versoes_registradas():
    assert ORACULO["versoes"]["crepes"] == "0.9.1" and ORACULO["versoes"]["mapie"] == "1.6.0"
