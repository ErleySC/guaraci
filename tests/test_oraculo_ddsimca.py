# -*- coding: utf-8 -*-
"""Oraculo externo para o DD-SIMCA: o pacote `ddsimca` 1.1.0 (MIT), dos autores do metodo.

Referencias gravadas por `tests/oraculos_python/gen_oraculo_ddsimca.py` (versao no JSON); a CI so' le o JSON.

O `DDSimca` do Guaraci difere da referencia em DUAS escolhas deliberadas, documentadas na classe:
  1. o Q de calibracao de cada espectro de treino e' leave-one-out (leave-one-GROUP-out com `mae_id`),
     nao o residuo do proprio ajuste. A referencia usa o residuo in-sample;
  2. Nh e Nq saem do metodo dos momentos SEM arredondar. A referencia arredonda para inteiro e limita
     a [1, 250].
Os testes abaixo isolam essas duas escolhas: com elas trocadas pelas da referencia (monkeypatch, so'
aqui), o resto do caminho (PCA centrada sem escala, T2, Q de objeto novo, h0, q0, distancia combinada,
valor critico e decisao) tem de bater com o `ddsimca` objeto a objeto. Um teste a parte mede quanto as
duas escolhas mudam a decisao nos mesmos dados, para que a diferenca fique registrada e nao escondida.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from guaraci import classificadores
from guaraci.chemometric_stats import combined_distance, mean_and_dof_moments
from guaraci.classificadores import DDSimca

ORACULO = json.loads((Path(__file__).parent / "oraculos_python" / "oraculo_ddsimca.json").read_text(encoding="utf-8"))
ALPHA = ORACULO["alpha"]
PARES = [(c, r) for c in ORACULO["casos"] for r in c["resultados"]]
IDS = [f"{c['id']}-a{r['ncomp']}" for c, r in PARES]


def _momentos_como_ddsimca(valores):
    """Convencao da referencia: N arredondado e limitado a [1, 250]."""
    media, n = mean_and_dof_moments(valores)
    return media, float(min(max(np.round(n), 1.0), 250.0))


def _q_in_sample(Xc, n_comp, groups=None):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_comp).fit(Xc)
    return np.sum((Xc - pca.inverse_transform(pca.transform(Xc))) ** 2, axis=1)


def _ajustar(c, r, convencao_referencia: bool, monkeypatch=None) -> DDSimca:
    if convencao_referencia:
        monkeypatch.setattr(classificadores, "mean_and_dof_moments", _momentos_como_ddsimca)
        monkeypatch.setattr(DDSimca, "_q_residuals_loo", staticmethod(_q_in_sample))
    Xtr = np.asarray(c["X_treino"], float)
    m = DDSimca(n_components=r["ncomp"], alpha=ALPHA)
    m.avisar = False
    m.fit(Xtr, np.array(["alvo"] * len(Xtr)))
    assert m._modelos["alvo"]["n_comp"] == r["ncomp"]
    return m


@pytest.mark.parametrize("c,r", PARES, ids=IDS)
def test_t2_e_q_de_objeto_novo_iguais_a_h_e_q_do_ddsimca(c, r):
    """H do `ddsimca` = soma t^2/lambda com lambda = variancia amostral do escore, o mesmo T2 do Guaraci;
    Q = soma dos quadrados do residuo. Sem nenhuma troca de convencao."""
    m = _ajustar(c, r, convencao_referencia=False)
    T2, Q = m._t2_q(np.asarray(c["X_teste"], float), "alvo")
    np.testing.assert_allclose(T2, r["H_teste"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(Q, r["Q_teste"], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("c,r", PARES, ids=IDS)
def test_momentos_iguais_a_referencia_a_menos_do_arredondamento(c, r):
    """Sobre as MESMAS distancias de treino, h0/q0 sao identicos e o N do Guaraci arredondado e limitado
    a [1, 250] e' o N da referencia."""
    for dist, u0, Nu in (("H_treino", "h0", "Nh"), ("Q_treino", "q0", "Nq")):
        media, n = mean_and_dof_moments(np.asarray(r[dist], float))
        assert media == pytest.approx(r[u0], rel=1e-12)
        assert min(max(round(n), 1), 250) == r[Nu]


@pytest.mark.parametrize("c,r", PARES, ids=IDS)
def test_decisao_igual_ao_ddsimca_com_as_duas_convencoes_da_referencia(c, r, monkeypatch):
    m = _ajustar(c, r, convencao_referencia=True, monkeypatch=monkeypatch)
    mod = m._modelos["alvo"]
    assert mod["h0"] == pytest.approx(r["h0"], rel=1e-8)
    assert mod["q0"] == pytest.approx(r["q0"], rel=1e-8)
    assert (mod["Nh"], mod["Nq"]) == (r["Nh"], r["Nq"])
    assert mod["f_crit"] == pytest.approx(r["f_crit"], rel=1e-12)
    Xte = np.asarray(c["X_teste"], float)
    f = m.score_matrix(Xte)["alvo"]["f"]
    np.testing.assert_allclose(f, r["f_teste"], rtol=1e-7)
    dentro = m.predict(Xte) == "alvo"
    # a referencia decide com f < f_crit e o Guaraci com f <= f_crit: so' diverge em empate exato
    assert dentro.tolist() == r["dentro_teste"]


def test_padrao_do_guaraci_diverge_da_referencia_so_pelas_duas_convencoes():
    """Registro (nao tolerancia): com o padrao do Guaraci (Q de treino leave-one-out, N sem arredondar)
    o Q de calibracao e' maior que o in-sample da referencia em todos os casos -- a direcao esperada, ja'
    que o espectro deixado de fora nao ajudou a ajustar a PCA -- e a decisao sobre os 30 objetos de teste
    de cada caso muda em poucos objetos. Os numeros medidos ficam em docs/cientifico/validacao_numerica.md."""
    divergencias = []
    for c, r in PARES:
        m = _ajustar(c, r, convencao_referencia=False)
        mod = m._modelos["alvo"]
        assert mod["q0"] > r["q0"]
        dentro = m.predict(np.asarray(c["X_teste"], float)) == "alvo"
        ref = np.asarray(r["dentro_teste"])
        divergencias.append(int(np.sum(dentro != ref)))
        # o Q leave-one-out nunca aceita MENOS membros novos que a referencia (os 15 primeiros sao membros)
        assert dentro[:15].sum() >= ref[:15].sum()
    assert divergencias == ORACULO_DIVERGENCIAS_PADRAO


def test_combined_distance_e_a_eq3_da_referencia():
    c, r = PARES[0]
    f = combined_distance(np.asarray(r["H_teste"]), np.asarray(r["Q_teste"]), r["h0"], r["q0"], r["Nh"], r["Nq"])
    np.testing.assert_allclose(f, r["f_teste"], rtol=1e-12)


def test_versoes_registradas():
    assert ORACULO["versoes"]["ddsimca"] == "1.1.0" and len(PARES) == 8


# Medido em 2026-12-26 com o JSON deste diretorio (objetos de teste, de 30, com decisao diferente da
# referencia; um numero por par caso/ncomp, na ordem de PARES). Trocar so' o arredondamento de N nao muda
# nenhuma decisao; trocar so' o Q de treino para in-sample zera todas as diferencas. Ou seja, a divergencia
# inteira vem do Q leave-one-out. Nos casos n20_p200 com 3 e 4 componentes a referencia aceita 3 de 15
# membros novos e o Guaraci 14 e 15 de 15; em n30_p40 o Guaraci aceita 1 a 2 estranhos a mais.
ORACULO_DIVERGENCIAS_PADRAO = [2, 1, 4, 0, 11, 12, 0, 4]
