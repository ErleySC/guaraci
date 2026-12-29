"""Tres falhas achadas pelo sorteio de cenarios sujos (2026-12-28): a trava de 10 no holdout contava espectros, a
autenticacao de uma especie terminava como rodada incompleta, e o DD-SIMCA contava espectros como puros."""
from __future__ import annotations

import numpy as np

from guaraci import pipeline as pq
from guaraci.auditoria_delineamento import check_classe_unica
from guaraci.resultados_io import motivo_teste_nao_publicavel


class _Media:
    def predict(self, X):
        return np.full(len(X), 1.0)


def test_trava_do_holdout_conta_amostras_e_nao_espectros():
    assert "6 amostras" in motivo_teste_nao_publicavel({"n": 18, "n_amostras": 6}, 0.9, "PT")
    assert motivo_teste_nao_publicavel({"n": 30, "n_amostras": 10}, 0.9, "PT") == ""


def test_holdout_por_especie_conta_amostras():
    grupos = np.repeat(["a", "b", "c", "d"], 3)
    r = pq.avaliar_quantificacao_holdout({"A": {"pipeline": _Media()}}, np.zeros((12, 2)), np.array(["A"] * 12),
                                         np.repeat([0.0, 1.0, 2.0, 3.0], 3), grupos=grupos)
    assert (r["n"], r["n_amostras"]) == (12, 4)


def test_uma_especie_so_nao_e_critica_quando_o_dd_simca_e_o_resultado():
    r = np.array(["A"] * 6)
    autentica = pq.Config(level="N2", run_ddsimca=True, ddsimca_train_on="puros")
    assert check_classe_unica(r, autentica).severidade == "aviso"
    assert pq._autentica_uma_especie(autentica, r)
    for outro in (pq.Config(level="N1", run_ddsimca=True), pq.Config(level="N2", run_ddsimca=False),
                  pq.Config(level="N2", run_ddsimca=True, ddsimca_train_on="todos")):
        assert check_classe_unica(r, outro).severidade == "critico"
        assert not pq._autentica_uma_especie(outro, r)


def test_resumo_de_uma_classe_nao_mostra_acerto():
    from guaraci.resultados_io import _texto_resumo
    info = {"Total classes": 1, "Method": "PLS-DA", "Holdout accuracy": 1.0, "BCa Holdout Accuracy": "1.0 [1, 1]",
            "  Acc CLA": 1.0, "Holdout n": 2}
    for lang in (None, "pt", "en"):
        assert "1.0" not in "\n".join(l for l in _texto_resumo(info, lang).splitlines() if "Holdout" in l or "Acc" in l
                                      or "Acur" in l)
    info["Total classes"] = 3
    assert "1.0000" in _texto_resumo(info)
