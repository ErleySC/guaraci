# -*- coding: utf-8 -*-
"""Opcao que depende de outra: liga a etapa-mae (com registro) ou avisa que ficou sem efeito, nos varios modos."""
from __future__ import annotations

import itertools

import pytest

from guaraci import assistente_regras as ar
from guaraci import catalogo
from guaraci import contexto as cx
from guaraci.catalogo_opcoes import OPCOES
from guaraci.config import Config
from guaraci.config_io import _CONFIG_SPEC

_SPEC = {s["key"] for s in _CONFIG_SPEC}


def test_tabelas_de_dependencia_so_citam_opcoes_que_existem():
    chaves = set(cx.PARAMETRO_DE) | set(cx.PARAMETRO_DE.values()) | set(cx.SO_OBJETIVO)
    chaves |= {k for t in cx.LIGAR_MAE for k in t[:2]}
    assert chaves <= set(OPCOES) and chaves <= _SPEC


@pytest.mark.parametrize("modo,nivel", list(itertools.product(
    ["dx", "csv", "opus", "eem", "hsi", "imagem", "multielementar", "sintetico", "rmn", "hplc"], ["N1", "N2", "N3"])))
def test_configuracao_padrao_nao_gera_aviso_em_nenhum_modo(modo, nivel):
    c = Config()
    c.mode, c.level = modo, nivel
    assert cx.sem_efeito(c) == []
    assert cx.a_ligar(c) == []


def test_ligar_spa_liga_a_selecao_de_variaveis_e_registra():
    c = Config()
    c.run_spa = True
    r = cx.aplicar(c)
    assert c.executar_etapa4 is True
    aj = [a for a in r.ajustes if a.campo == "selecao_variaveis_etapa4"]
    assert aj and "selecao_spa" in aj[0].motivo and "selecao_spa" in aj[0].desfazer
    assert any(d["campo"] == "selecao_variaveis_etapa4" for d in c.ajustes_automaticos)
    cx.desfazer(c)
    assert c.executar_etapa4 is False                    # o cfg do usuario volta ao que ele escolheu


@pytest.mark.parametrize("filho,mae", [("run_shap", "run_benchmark"), ("monte_carlo_include_all", "run_monte_carlo"),
                                       ("executar_ag", "executar_etapa4"), ("run_uve", "executar_etapa4"),
                                       ("run_cars", "executar_etapa4")])
def test_cada_metodo_liga_a_sua_etapa(filho, mae):
    c = Config()
    setattr(c, filho, True)
    cx.aplicar(c)
    assert getattr(c, mae) is True


def test_sem_ajuste_automatico_nao_liga_e_avisa():
    c = Config()
    c.run_spa, c.auto_adjust = True, False
    cx.aplicar(c)
    assert c.executar_etapa4 is False
    e = {x["chave"]: x for x in cx.sem_efeito(c)}
    assert "selecao_spa" in e and "selecao_variaveis_etapa4" in e["selecao_spa"]["motivo"]


def test_na_quantificacao_spa_nao_liga_nada_e_aparece_fora_do_objetivo():
    c = Config()
    c.level, c.run_spa = "N3", True
    cx.aplicar(c)
    assert c.executar_etapa4 is False
    e = {x["chave"]: x for x in cx.sem_efeito(Config(level="N3", run_spa=True))}
    assert e["selecao_spa"]["estado"] == "fora_do_objetivo"


def test_parametro_mudado_com_a_etapa_desligada_fica_sem_efeito():
    c = Config()
    c.n_ortho_opls, c.despike_limiar = 3, 9.0
    chaves = {x["chave"] for x in cx.sem_efeito(c)}
    assert {"opls_ortogonais", "raios_cosmicos_limiar"} <= chaves
    c.run_opls = True
    assert "opls_ortogonais" not in {x["chave"] for x in cx.sem_efeito(c)}


def test_opcao_de_outro_modo_ligada_e_apontada():
    c = Config()
    c.mode, c.eem_raman = "dx", True
    e = {x["chave"]: x for x in cx.sem_efeito(c)}
    assert e["eem_raman"]["estado"] == "fora_do_modo"


def test_misturas_suspeitas_na_classificacao_fica_fora_do_objetivo():
    c = Config()
    c.misturas_suspeitas = True
    assert "misturas_suspeitas" in {x["chave"] for x in cx.sem_efeito(c)}


def test_estado_nao_muda_o_cfg():
    c = Config()
    c.run_spa = True
    cx.estado_opcoes(c)
    cx.sem_efeito(c)
    cx.a_ligar(c)
    assert c.executar_etapa4 is False and not getattr(c, "ajustes_automaticos", [])


@pytest.mark.parametrize("lang", ["PT", "EN"])
def test_assistente_avisa_no_pre_voo(lang):
    c = Config()
    c.run_spa, c.n_ortho_opls = True, 3
    ids = {a.id: a for a in ar.avaliar(c, lang=lang, momentos=["config"])}
    assert "opls_ortogonais" in ids["opcoes_sem_efeito"].mensagem
    assert "selecao_variaveis_etapa4" in ids["etapas_ligadas_por_dependencia"].mensagem
    if lang == "EN":
        assert "precisa" not in ids["opcoes_sem_efeito"].mensagem


def test_ajuda_diz_o_que_a_opcao_precisa():
    assert "selecao_variaveis_etapa4" in catalogo.ajuda_texto("selecao_spa")
    assert "Needs:" in catalogo.ajuda_texto("opls_ortogonais", "EN")
    assert "Precisa de" not in catalogo.ajuda_texto("max_lvs")


def test_terminal_avisa_ao_mudar_o_campo_e_a_revisao_mostra_o_estado(cli):
    import guaraci.guaraci as g
    c = Config()
    c.run_spa, c.n_ortho_opls = True, 3
    g._avisar_dependencias(c, "selecao_spa")
    g._avisar_dependencias(c, "opls_ortogonais")
    cli.dizer("")
    g._guaraci_revisar_config(c)
    saida = cli.saida()
    assert "Sera ligada ao rodar" in saida and "Sem efeito agora" in saida
    assert "Etapas e opcoes nesta execucao" in saida and "Sem efeito: opls_ortogonais" in saida
    assert "OPLS-DA desativado" not in saida         # a linha antiga, escrita a mao, nao existe mais


def test_resumo_cientifico_mostra_o_modelo_do_objetivo(cli):
    import re

    import guaraci.guaraci as g
    g._print_resumo(Config(level="N3"))
    q = re.sub(r"\s+", " ", cli.saida())
    assert "PLS-R" in q and "OPLS-DA" not in q and "DD-SIMCA" not in q
    g._print_resumo(Config(level="N1", classificador="plslda"))
    assert "PLS-LDA" in cli.saida()


def test_opcao_do_leitor_dx_com_entrada_csv_e_apontada():
    e = {x["chave"]: x for x in cx.sem_efeito(Config(mode="csv", class_part=2))}
    assert e["dx_parte_classe"]["estado"] == "fora_do_modo"
    assert {x["chave"]: x for x in cx.estado_opcoes(Config(mode="csv"))}["dx_ler_titulo"]["estado"] == "fora_do_modo"


def test_comparar_hca_liga_figuras_detalhadas_na_classificacao():
    c = Config(compare_hca_pipelines=True)
    assert [a.campo for a in cx.a_ligar(c)] == ["figuras_detalhadas"]
    cx.aplicar(c)
    assert c.detailed_figures is True
    assert "figuras_detalhadas" in cx.requisitos("comparar_hca")


def test_comparar_hca_no_exploratorio_roda_sem_figuras_detalhadas():
    c = Config(objective="exploratorio", compare_hca_pipelines=True)
    assert cx.a_ligar(c) == [] and cx.sem_efeito(c) == []


@pytest.mark.parametrize("kw,chave", [
    (dict(level="N3", detailed_figures=True), "figuras_detalhadas"),
    (dict(robustness_protocol=True), "protocolo_robustez"),
    (dict(objective="exploratorio", executar_etapa4=True), "selecao_variaveis_etapa4"),
])
def test_opcao_fora_do_objetivo_e_apontada(kw, chave):
    e = {x["chave"]: x for x in cx.sem_efeito(Config(**kw))}
    assert e[chave]["estado"] == "fora_do_objetivo"
