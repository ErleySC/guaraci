"""Quando o GUARACI nao entrega um numero (ou entrega um que nao vale), ele diz por que e o que fazer."""
import numpy as np

from guaraci.predicao import aviso_do_modelo_de_teor
from guaraci.resultados_io import motivo_sem_lod, selo_do_holdout


def test_motivo_sem_lod_separa_modelo_fraco_de_falta_de_replica():
    assert motivo_sem_lod(0.3, 0.9, "pt") == ""
    fraco = motivo_sem_lod(float("nan"), -0.95, "pt")
    assert "R2cv = -0.95" in fraco and "O que fazer" in fraco
    sem_replica = motivo_sem_lod(float("nan"), 0.99, "pt")
    assert "replicas" in sem_replica and "O que fazer" in sem_replica
    assert "What to do" in motivo_sem_lod(None, None, "en")


def test_amostra_nova_avisa_modelo_de_teor_nao_validado():
    assert "nao use este teor" in aviso_do_modelo_de_teor({"r2cv": -0.95, "lod": None})
    assert aviso_do_modelo_de_teor({"r2cv": 0.99, "lod": np.float64(0.2)}) == ""
    assert "LOD_LOQ" in aviso_do_modelo_de_teor({"r2cv": 0.99, "lod": None})
    # pacote salvo antes da 1.1.0: sem r2cv nao ha' como julgar o modelo
    assert aviso_do_modelo_de_teor({"lod": 0.2}) == ""


def test_tela_da_rodada_nao_chama_de_publicavel_um_teste_pequeno():
    pequeno = selo_do_holdout({"n": 12, "n_amostras": 4}, 0.99, "pt")
    assert pequeno.startswith("NAO publicavel") and "4 amostras" in pequeno
    assert selo_do_holdout({"n": 36, "n_amostras": 12}, 0.99, "pt") == "numero publicavel"
