# -*- coding: utf-8 -*-
"""Ajuda de item de menu: explica o que a frase curta da linha nao diz, e "No seu caso" com a configuracao atual."""
from __future__ import annotations

import pytest

import guaraci.guaraci as g
from guaraci import catalogo as cat
from guaraci import catalogo_ajuda_itens as ai
from guaraci import exemplos as ex


def _todos():
    out = []
    for k, v in cat.PERFIS_OBJETIVO.items():
        out.append(("perfis", k, v["faz"]))
    for k, v in cat.PERFIS_RIGOR.items():
        out.append(("perfis", k, v["faz"]))
    out += [("perfis", k, ("", "")) for k in ("gravar", "carregar", "apagar")]
    out += [("exemplo", k, v["faz"]) for k, v in ex.EXEMPLOS.items()]
    out += [("codificacao", str(i), ("", "")) for i in range(1, 6)]
    out += [("hardware", "1", ("", "")), ("ajuda", "N", ("", "")), ("ajuda", "0", ("", "")), ("ajuda", "txt", ("", ""))]
    out += [("sobre", str(i), ("", "")) for i in range(1, 5)]
    out += [("tecnicas_avancadas", k, g._FAZ_TEC_AVANCADAS[k]) for k in g._FAZ_TEC_AVANCADAS]
    return out


@pytest.mark.parametrize("tid,chave,faz", _todos(), ids=lambda v: v if isinstance(v, str) else "")
def test_todo_item_de_menu_explica_alem_da_linha(tid, chave, faz):
    it = ai.item(tid, chave)
    assert it, f"sem ajuda de item: {tid}/{chave}"
    for campo in ("explica", "use", "depois"):
        assert campo in it and all(x.strip() for x in it[campo]), (tid, chave, campo)
    for L in (0, 1):
        assert it["explica"][L].strip() != faz[L].strip()            # nao repete a frase da linha
    assert set(it) <= set(ai.CAMPOS)


def test_ajuda_do_item_de_perfil_mostra_explicacao_e_no_seu_caso(cli):
    n = list(cat.PERFIS_OBJETIVO).index("quantificar") + 1
    cfg = g.Config(mode="csv")
    cli.dizer("?", str(n), "0")
    g._menu_profiles(cfg)
    s = " ".join(cli.saida().split())
    assert "Explica:" in s and "No seu caso:" in s and "Depois:" in s
    assert "coluna_concentracao" in s                                # avisa o que falta para quantificar em CSV
    assert cfg.level == "N1"                                         # olhar a ajuda nao muda a configuracao


def test_no_seu_caso_das_acoes_de_perfil_conta_os_salvos(cli):
    assert "nenhuma configuracao gravada" in g._caso_perfil(g.Config(), "apagar")
    cli.dizer("um", "")
    g._salvar_yaml(g.Config())
    assert g._caso_perfil(g.Config(), "carregar").startswith("1 ")


def test_rigor_maximo_so_liga_o_protocolo_de_robustez_na_quantificacao():
    c = g.Config()
    g.aplicar_perfil(c, "discriminar", "maximo")
    assert c.robustness_protocol is False
    c = g.Config()
    g.aplicar_perfil(c, "quantificar", "maximo")
    assert c.robustness_protocol is True


def test_nenhum_perfil_pronto_deixa_opcao_sem_efeito():
    from guaraci import contexto as cx
    for o in cat.PERFIS_OBJETIVO:
        if cat.PERFIS_OBJETIVO[o].get("comando"):
            continue
        for r in cat.PERFIS_RIGOR:
            c = g.Config()
            g.aplicar_perfil(c, o, r)
            assert cx.sem_efeito(c) == [], (o, r)


def test_ajuda_de_campo_diz_o_estado_agora(cli):
    cfg = g.Config(level="N3", run_spa=True)
    g._CFG_ATIVA[0] = cfg
    g._mostrar_ajuda("selecao_spa", pausar=False)
    s = " ".join(cli.saida().split())
    assert "No seu caso:" in s and "sem efeito agora" in s


def test_guaraci_comenta_depois_de_mudar_um_campo(cli):
    cfg = g.Config(n_permutations=30)
    g._avisar_dependencias(cfg, "n_permutacoes")
    assert "Guaraci comenta:" in cli.saida()
    cli.buffer.truncate(0)
    g._avisar_dependencias(g.Config(), "n_permutacoes")              # nada a dizer: nada aparece
    assert "Guaraci comenta" not in cli.saida()


def test_item_de_fluxo_usa_a_ficha_da_tela():
    it = g._item_da_tela("carregar_config")
    assert it["explica"][0] and it["use"][0] and it["depois"][0]
