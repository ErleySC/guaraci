"""Tres defeitos achados rodando conjuntos publicos (2026-12-27)."""
import numpy as np
import pytest

from guaraci.preprocessamento import segmentos_do_eixo
from guaraci.saturacao import detectar_saturacao


@pytest.mark.parametrize("passo,casas", [(1.25, 0), (2.4, 0), (1.93, 1), (0.482, 2), (1.02, 0)])
def test_eixo_arredondado_nao_vira_uma_fileira_de_buracos(passo, casas):
    eixo = np.round(428 + passo * np.arange(500), casas)
    assert segmentos_do_eixo(eixo) is None


def test_buraco_de_verdade_continua_detectado():
    eixo = np.round(428 + 1.25 * np.arange(500))
    assert segmentos_do_eixo(np.r_[eixo[:200], eixo[220:]]) == (200, 280)
    exato = np.arange(4000.0, 6000.0, 8.0)
    assert segmentos_do_eixo(np.delete(exato, 100)) == (100, 149)


def test_picos_altos_nao_fazem_a_linha_de_base_virar_saturacao():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.01, (40, 600))
    X[:, 100] += 50 * rng.random(40)
    d = detectar_saturacao(X, np.arange(600.0))
    assert not d["inutilizavel"] and d["espectros_removidos"] == 0


def test_mir_que_so_encosta_em_4000_usa_o_eixo_inteiro(pq):
    cfg = pq.Config()
    pq._abrir_faixa_padrao_se_fora_do_eixo(cfg, (600.0, 4000.0))
    assert (cfg.wn_min, cfg.wn_max) == (600.0, 4000.0)
    nir = pq.Config()
    pq._abrir_faixa_padrao_se_fora_do_eixo(nir, (3800.0, 12000.0))
    assert (nir.wn_min, nir.wn_max) == (4000.0, 10000.0)


@pytest.mark.parametrize("n,r2cv,pode", [(3, -0.4, False), (30, 0.3, False), (5, 0.9, False), (12, 0.9, True)])
def test_holdout_so_e_publicavel_com_teste_e_cv_que_sustentam(n, r2cv, pode):
    from guaraci.resultados_io import motivo_teste_nao_publicavel
    assert (motivo_teste_nao_publicavel({"n": n, "r2": 0.96}, r2cv, "PT") == "") is pode
