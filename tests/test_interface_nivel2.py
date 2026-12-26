"""Nivel 2 da pesquisa de interface (2026-12-26): tela Dados enxuta, idioma pelo sistema, proximo passo da CLI,
aviso do config do menu e cartao de resultado."""
from __future__ import annotations

import pytest

from guaraci.cartao_resultado import montar_cartao


# ---- tela Dados: so' o que se aplica ao modo -------------------------------------------------------------------------

def test_tela_dados_esconde_o_que_nao_se_aplica_ao_modo_e_nao_perde_campo():
    from guaraci.app_tabs.dados import _DADOS_KEYS, blocos_visiveis
    blocos, ocultos = blocos_visiveis("csv")
    campos = [k for _p, _e, ks, _r in blocos for k in ks]
    assert "arquivo_csv" in campos and "coluna_grupo" in campos
    assert not any(k.startswith(("hsi_", "icp_", "eem_")) for k in campos)
    assert "pasta_dados" not in campos            # no modo csv a fonte e' o arquivo
    assert ocultos > 20
    assert blocos[0][0] == "Arquivo"               # o arquivo vem primeiro, nao no meio da lista
    for modo in ("dx", "csv", "hsi", "multielementar", "eem", "imagem", "sintetico", "hplc"):
        bl, n = blocos_visiveis(modo)
        vistos = [k for _p, _e, ks, _r in bl for k in ks]
        assert len(vistos) == len(set(vistos))     # nenhum campo em dois blocos
        assert len(vistos) + n == len(_DADOS_KEYS) - 1   # todo campo (menos o modo) aparece ou e' contado como oculto


def test_campo_de_dados_sem_bloco_cai_em_outras_opcoes():
    from guaraci.app_tabs.dados import blocos_visiveis
    bl, _ = blocos_visiveis("csv", ["modo_entrada", "arquivo_csv", "campo_novo_de_teste"])
    assert bl[-1][0] == "Outras opções" and bl[-1][2] == ["campo_novo_de_teste"]


# ---- idioma ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lang, esperado", [("pt_BR.UTF-8", "pt"), ("Portuguese_Brazil.1252", "pt"),
                                            ("en_US.UTF-8", None), ("C.UTF-8", None)])
def test_idioma_do_sistema_reconhece_portugues(monkeypatch, lang, esperado):
    import locale
    from guaraci import idioma_relatorio as ir
    for v in ("LC_ALL", "LC_MESSAGES"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("LANG", lang)
    monkeypatch.setattr(locale, "getlocale", lambda *a: (None, None))
    assert ir.idioma_do_sistema() == esperado


def test_sem_escolha_um_sistema_em_portugues_abre_em_portugues(monkeypatch, tmp_path):
    from guaraci import idioma_relatorio as ir
    monkeypatch.delenv("GUARACI_IDIOMA", raising=False)
    monkeypatch.setattr(ir, "idioma_escolhido", lambda: None)
    monkeypatch.setattr(ir, "idioma_do_sistema", lambda: "pt")
    assert ir.idioma() == "pt"
    monkeypatch.setattr(ir, "idioma_do_sistema", lambda: None)
    assert ir.idioma() == "en"
    monkeypatch.setattr(ir, "idioma_escolhido", lambda: "en")
    monkeypatch.setattr(ir, "idioma_do_sistema", lambda: "pt")
    assert ir.idioma() == "en"                     # a escolha gravada com [I] vence o sistema


# ---- CLI: config do menu x config da pasta ---------------------------------------------------------------------------

def test_run_sem_caminho_avisa_quando_o_menu_guarda_outro_config(monkeypatch, tmp_path, capsys):
    import guaraci.guaraci as g
    menu = tmp_path / "home_config.yaml"
    menu.write_text("modo_entrada: sintetico\n", encoding="utf-8")
    monkeypatch.setattr(g, "_CFG_PATH", menu)
    local = tmp_path / "config.yaml"
    g._aviso_config_do_menu(local, None, "pt")
    assert "guaraci run" in capsys.readouterr().err
    local.write_bytes(menu.read_bytes())
    g._aviso_config_do_menu(local, None, "pt")
    assert capsys.readouterr().err == ""           # mesmos bytes: nada a avisar
    g._aviso_config_do_menu(tmp_path / "outro.yaml", str(tmp_path / "outro.yaml"), "pt")
    assert capsys.readouterr().err == ""           # caminho explicito: a pessoa escolheu


# ---- cartao de resultado ---------------------------------------------------------------------------------------------

_RESUMO_CLASSIF = """  Grouping guarantee              : high
  N unidades independentes        : 40
  Balanced accuracy               : 0.9100
  BCa Balanced acc.               : 0.9100 [0.8500, 0.9600]
  Permutation p-value             : 0.0050
  Holdout n                       : 12
  Holdout balanced acc            : 0.8333
  BCa Holdout Bal.acc             : 0.8333 [0.7000, 0.9200]
"""


def test_cartao_usa_o_holdout_com_ic_e_sem_ressalva():
    c = montar_cartao(_RESUMO_CLASSIF, [], "PT")
    assert c["fonte"] == "holdout" and c["valor"] == "0,83" and c["n"] == "n = 12"
    assert "0,70 a 0,92" in c["ic"]
    assert c["veredito"] == "sem_ressalva_critica" and "validação externa" in c["veredito_txt"]
    assert montar_cartao(_RESUMO_CLASSIF, [], "EN")["valor"] == "0.83"


def test_cartao_rebaixa_por_critico_sem_grupo_acaso_e_acerto_perfeito():
    critico = [{"nome": "classe_unica", "severidade": "critico", "mensagem": "So' 1 classe."}]
    assert montar_cartao(_RESUMO_CLASSIF, critico)["veredito"] == "nao_citar"
    sem_grupo = _RESUMO_CLASSIF.replace("Grouping guarantee              : high",
                                        "Grouping guarantee              : none")
    assert montar_cartao(sem_grupo)["veredito"] == "exploratorio"
    acaso = _RESUMO_CLASSIF.replace("0.0050", "0.4000")
    c = montar_cartao(acaso)
    assert c["veredito"] == "ressalvas" and "acaso" in c["veredito_txt"]
    perfeito = (_RESUMO_CLASSIF.replace("0.8333 [0.7000, 0.9200]", "1.0000 [CI nao estimavel: sem variacao]")
                .replace("Holdout balanced acc            : 0.8333", "Holdout balanced acc            : 1.0000")
                .replace("N unidades independentes        : 40", "N unidades independentes        : 18"))
    c = montar_cartao(perfeito)
    assert c["veredito"] == "ressalvas" and "18 unidades" in c["veredito_txt"] and c["ic"] == "IC não estimável"


def test_cartao_sem_holdout_avisa_que_a_cv_e_otimista_e_aguenta_resumo_vazio():
    so_cv = "\n".join(l for l in _RESUMO_CLASSIF.splitlines() if "Holdout" not in l)
    c = montar_cartao(so_cv)
    assert c["fonte"] == "cv" and "otimista" in c["veredito_txt"]
    vazio = montar_cartao("")
    assert vazio["valor"] == "-" and vazio["veredito"] in ("ressalvas", "exploratorio")


def test_cartao_de_quantificacao_le_o_rmsep_do_holdout():
    resumo = ("  Grouping guarantee              : high\n"
              "PLS Regression — Analytical Figures of Merit\n"
              "    R2cv ......: 0.910\n    RMSECV ....: 0.420\n"
              "    RMSEP (holdout) : 0.510  n=9  R2=0.880  bias=-0.020\n")
    c = montar_cartao(resumo, [], "PT")
    assert c["tipo"] == "quantificacao" and c["fonte"] == "holdout" and c["valor"] == "0,510"
    assert "R² = 0,88" in c["ic"]
