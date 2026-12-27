# -*- coding: utf-8 -*-
"""Oraculo externo em R para Kennard-Stone: pacote `prospectr` 0.2.11 (CRAN, MIT), compilado do espelho no GitHub.

Referencias gravadas por `tests/oraculos_r/gen_oraculo_prospectr.R` (versao e commit no JSON); a CI so' le o JSON.

- Kennard-Stone (`dados_io.kennard_stone`, metrica euclidiana): a ordem de selecao e' a do `kenStone`
  em todas as posicoes; so' o par inicial sai em ordem trocada (o Guaraci poe primeiro o menor indice do
  par mais distante, o `prospectr` o maior), o que nao muda nenhum conjunto. O `kenStone` com k = n devolve
  n - 1 amostras; compara-se o prefixo.
- DUPLEX: o `duplex` do `prospectr` NAO serve de oraculo. A segunda semente (o par mais distante entre as
  amostras que sobraram, que vai para o teste) sai errada: ele procura o maximo em `D[, -id]`, uma matriz
  n x (n-2), mas converte o indice com dimensoes (n-2) x (n-2). Em n31_p3 ele escolhe um par a 1,44 de
  distancia quando o maior par restante esta' a 6,54. O teste abaixo registra isso com o JSON gravado e
  confere que a semente do Guaraci e' a correta. O resto do DUPLEX do Guaraci e' conferido contra uma
  implementacao independente escrita aqui (distancia ao PROPRIO conjunto; corrigido em 2026-12-26).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from guaraci.dados_io import _par_mais_distante, duplex_split, kennard_stone

ORACULO = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_prospectr.json").read_text(encoding="utf-8"))
CASOS = ORACULO["casos"]


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_kennard_stone_igual_ao_kenstone(c):
    X = np.asarray(c["X"], float)
    ref = np.asarray(c["ks_ordem"])
    assert len(ref) == len(X) - 1
    ks = kennard_stone(X, len(X))
    assert set(ks[:2]) == set(ref[:2])                     # o par inicial: mesmo par, ordem por convencao
    assert ks[2:len(ref)].tolist() == ref[2:].tolist()
    for k in (2, 5, len(X) // 2):                          # um prefixo e' o conjunto pedido com k menor
        assert set(kennard_stone(X, k)) == set(ref[:k])


@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_duplex_do_prospectr_erra_a_segunda_semente_e_o_guaraci_nao(c):
    X = np.asarray(c["X"], float)
    D = cdist(X, X)
    modelo, teste = c["duplex_modelo"], c["duplex_teste"]
    i, j = np.unravel_index(np.argmax(D), D.shape)
    assert set(modelo[:2]) == {i, j}                       # a primeira semente o prospectr acerta
    restantes = np.array(sorted(set(range(len(X))) - {i, j}))
    a, b = _par_mais_distante(X[restantes])
    certo = {int(restantes[a]), int(restantes[b])}
    assert D[teste[0], teste[1]] < D[tuple(certo)] - 1e-9   # a segunda nao e' o par mais distante
    _treino, val = duplex_split(X, 0.5)
    assert certo <= set(val.tolist())                       # no Guaraci a semente da validacao e' o par certo


def test_versoes_registradas():
    v = ORACULO["versoes"]
    assert v["prospectr"] == "0.2.11" and len(v["prospectr_commit"]) == 40 and len(CASOS) == 4


def _duplex_snee(X: np.ndarray, frac: float):
    """DUPLEX escrito a partir da descricao do proprio `duplex_split` (e do laco do `prospectr`): cada ponto
    novo e' o mais distante do PROPRIO conjunto que o recebe; sementes = par mais distante (treino) e par
    mais distante entre os que sobraram (validacao)."""
    D = cdist(X, X)
    n = len(X)
    a, b = _par_mais_distante(X)
    treino = [a, b]
    resto = np.array(sorted(set(range(n)) - set(treino)))
    a, b = _par_mais_distante(X[resto])
    val = [int(resto[a]), int(resto[b])]
    restantes = set(range(n)) - set(treino) - set(val)
    while restantes:
        cand = np.array(sorted(restantes))
        alvo = treino if len(treino) / (len(treino) + len(val)) < frac else val
        e = int(cand[np.argmax(D[np.ix_(alvo, cand)].min(axis=0))])
        alvo.append(e)
        restantes.discard(e)
    return sorted(treino), sorted(val)


@pytest.mark.parametrize("frac", [0.5, 0.7])
@pytest.mark.parametrize("c", CASOS, ids=[c["id"] for c in CASOS])
def test_duplex_usa_a_distancia_ao_proprio_conjunto(c, frac):
    X = np.asarray(c["X"], float)
    treino, val = duplex_split(X, frac)
    ref_t, ref_v = _duplex_snee(X, frac)
    assert treino.tolist() == ref_t and val.tolist() == ref_v
