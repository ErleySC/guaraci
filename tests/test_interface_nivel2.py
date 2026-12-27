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


# ---- explorar amostras e excluir_amostras ----------------------------------------------------------------------------

def test_pca_exploratoria_acha_o_pico_estreito_pelo_q_e_respeita_as_excluidas():
    import numpy as np
    from guaraci.exploracao import ids_das_amostras, pca_exploratoria
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, 200)
    X = np.array([np.exp(-((x - 0.3 - 0.1 * (i % 3)) / 0.1) ** 2) + rng.normal(0, 0.003, x.size) for i in range(60)])
    X[7] += 0.3 * np.exp(-((x - 0.8) / 0.01) ** 2)     # pico estreito: nao aparece em PC1 x PC2, aparece no Q
    r = pca_exploratoria(X, n_comp=2)
    assert int(np.argmax(r["Q"])) == 7 and r["Q"][7] > r["q_lim"]
    incl = np.ones(60, dtype=bool); incl[7] = False
    r2 = pca_exploratoria(X, n_comp=2, incluir=incl)
    assert r2["T"].shape == (60, 2) and r2["Q"][7] > r2["q_lim"]   # a excluida continua projetada
    assert ids_das_amostras(3) == ["#1", "#2", "#3"]


def test_carregar_para_explorar_usa_o_leitor_do_pipeline():
    from guaraci.config import Config
    from guaraci.exploracao import carregar_para_explorar
    d = carregar_para_explorar(Config(mode="sintetico"))
    assert d["X"].shape == d["X_bruto"].shape and len(d["ids"]) == d["n_total"] and d["grupos"] is not None


def _dados(n=10):
    import numpy as np
    return (np.arange(n * 4, dtype=float).reshape(n, 4), np.array(["a", "b"] * (n // 2)), None,
            np.array([f"g{i // 2}" for i in range(n)]), None)


def _item(X, k):
    from guaraci.pipeline import impressao_espectro
    return f"#{k}@{impressao_espectro(X[k - 1])}"


def test_excluir_amostras_tira_as_posicoes_e_registra():
    from guaraci import pipeline as pq
    from guaraci.config import Config
    dados = _dados()
    itens = (_item(dados[0], 2), _item(dados[0], 10))
    cfg = Config(exclude_samples=itens, exclude_samples_reason="bolha", exclude_samples_total=10)
    X, rot, conc, mae, meta = pq._excluir_amostras_marcadas(cfg, *dados)
    assert X.shape[0] == 8 and list(mae[:2]) == ["g0", "g1"] and X[1, 0] == 8.0
    assert cfg.exclusao_amostras_info == {"ids": list(itens), "n_total": 10, "motivo": "bolha"}
    vazio = Config()
    assert pq._excluir_amostras_marcadas(vazio, *_dados())[0].shape[0] == 10 and vazio.exclusao_amostras_info is None


def test_excluir_amostras_recusa_quando_a_ordem_muda_com_o_mesmo_total():
    """O defeito que a posicao sozinha tinha: mesma pasta, mesmo total, ordem trocada -> "#2" seria outra amostra."""
    import numpy as np
    from guaraci import pipeline as pq
    from guaraci.config import Config
    X, rot, conc, mae, meta = _dados()
    item = _item(X, 2)
    ordem = np.r_[1, 0, 2:10]                      # troca #1 e #2; total continua 10
    cfg = Config(exclude_samples=(item,), exclude_samples_reason="bolha", exclude_samples_total=10)
    with pytest.raises(ValueError, match=r"ordem de leitura mudou.*agora esta' em #1"):
        pq._excluir_amostras_marcadas(cfg, X[ordem], rot[ordem], conc, mae[ordem], meta)
    sumiu = X.copy(); sumiu[1] += 1.0              # a amostra foi trocada por outra medida
    with pytest.raises(ValueError, match="nao esta' mais nos dados"):
        pq._excluir_amostras_marcadas(cfg, sumiu, rot, conc, mae, meta)


def test_impressao_nao_depende_de_zero_negativo_nem_de_ruido_abaixo_de_1e9():
    import numpy as np
    from guaraci.pipeline import impressao_espectro
    a = np.array([0.0, 0.5, 1.25])
    assert impressao_espectro(a) == impressao_espectro(np.array([-0.0, 0.5 + 1e-12, 1.25]))
    assert impressao_espectro(a) != impressao_espectro(np.array([0.0, 0.5, 1.2500001]))
    assert len(impressao_espectro(a)) == 12


@pytest.mark.parametrize("kw, trecho", [
    (dict(exclude_samples=("#2@x",), exclude_samples_reason=""), "sem motivo"),
    (dict(exclude_samples=("#2@x",), exclude_samples_reason="x", exclude_samples_total=11), "mudaram"),
    (dict(exclude_samples=("#11@x",), exclude_samples_reason="x"), "fora da faixa"),
    (dict(exclude_samples=("doze",), exclude_samples_reason="x"), "nao e' um id"),
    (dict(exclude_samples=("#2",), exclude_samples_reason="x"), "sem a impressao"),
])
def test_excluir_amostras_recusa_lista_sem_motivo_total_diferente_ou_id_invalido(kw, trecho):
    from guaraci import pipeline as pq
    from guaraci.config import Config
    with pytest.raises(ValueError, match=trecho):
        pq._excluir_amostras_marcadas(Config(**kw), *_dados())


def test_explorar_entrega_a_mesma_impressao_que_o_motor_confere():
    import numpy as np
    from guaraci.config import Config
    from guaraci.dados_io import load_data
    from guaraci.exploracao import carregar_para_explorar
    from guaraci.pipeline import impressao_espectro
    cfg = Config(mode="sintetico")
    d = carregar_para_explorar(cfg)
    X = np.asarray(load_data(cfg)[1], dtype=float)
    assert list(d["impressoes"][:5]) == [impressao_espectro(x) for x in X[:5]]


def test_model_card_e_ficha_registram_a_exclusao():
    from types import SimpleNamespace
    from guaraci.assistente_vazamento import ficha
    from guaraci.resultados_io import _bloco_amostras_excluidas
    cfg = SimpleNamespace(exclusao_amostras_info={"ids": ["#3"], "n_total": 40, "motivo": "cubeta suja"},
                          exclude_samples=("#3",), exclude_samples_reason="cubeta suja")
    bloco = "\n".join(_bloco_amostras_excluidas(cfg, lambda pt, en: pt))
    assert "1 de 40" in bloco and "cubeta suja" in bloco and "vies de selecao" in bloco
    assert _bloco_amostras_excluidas(SimpleNamespace(), lambda pt, en: pt) == []
    assert "Amostras excluidas a mao" in ficha(cfg, None, None, "PT")
