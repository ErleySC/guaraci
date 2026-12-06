"""Telas-formulario do terminal: o motor (`tela_formulario`), o laco `_formulario`, o item 3.7, o estilo das figuras (5.1)
e a preferencia visual que agora chega a toda rota que desenha figura."""
from __future__ import annotations

import csv
import os

import pytest

import guaraci.guaraci as g
from conftest import form_seq
from guaraci import quantificacao_pares as qp
from guaraci import tela_formulario as tf


# ---- o motor ------------------------------------------------------------------------------------------------------------------------------


def test_campo_recusa_tipo_desconhecido_e_escolha_sem_opcoes():
    with pytest.raises(ValueError):
        tf.Campo("x", ("a", "b"), "inexistente")
    with pytest.raises(ValueError):
        tf.Campo("x", ("a", "b"), "escolha")


def test_converter_cada_tipo(tmp_path):
    arq = tmp_path / "a.csv"
    arq.write_text("x", encoding="utf-8")
    assert tf.converter(tf.Campo("c", ("a", "b"), "texto"), ' "oi" ') == (True, "oi", "")
    assert tf.converter(tf.Campo("c", ("a", "b"), "pasta"), str(tmp_path))[0]
    assert not tf.converter(tf.Campo("c", ("a", "b"), "pasta"), str(tmp_path / "nao"))[0]
    assert tf.converter(tf.Campo("c", ("a", "b"), "pasta", existe=False), str(tmp_path / "nova"))[0]
    assert tf.converter(tf.Campo("c", ("a", "b"), "arquivo"), str(arq))[0]
    ok, _v, msg = tf.converter(tf.Campo("c", ("a", "b"), "arquivo"), str(tmp_path / "x.csv"), en=True)
    assert not ok and "File not found" in msg
    assert tf.converter(tf.Campo("c", ("a", "b"), "numero", minimo=0, maximo=1), "0,5") == (True, 0.5, "")
    assert not tf.converter(tf.Campo("c", ("a", "b"), "numero", minimo=0, maximo=1), "2")[0]
    assert not tf.converter(tf.Campo("c", ("a", "b"), "numero", minimo=0.5), "0.1")[0]
    assert not tf.converter(tf.Campo("c", ("a", "b"), "numero"), "abc")[0]
    assert tf.converter(tf.Campo("c", ("a", "b"), "inteiro"), "3.0") == (True, 3, "")
    assert not tf.converter(tf.Campo("c", ("a", "b"), "inteiro"), "3.5")[0]
    assert tf.converter(tf.Campo("c", ("a", "b"), "simnao"), "Sim")[1] is True
    assert tf.converter(tf.Campo("c", ("a", "b"), "simnao"), "nao")[1] is False
    assert not tf.converter(tf.Campo("c", ("a", "b"), "simnao"), "talvez")[0]
    assert tf.converter(tf.Campo("c", ("a", "b"), "lista"), " a, b ,, c ")[1] == ["a", "b", "c"]
    esc = tf.Campo("c", ("a", "b"), "escolha", escolhas=(("x", "Xis", "Ex"), ("y", "Ipsilon", "Why")))
    assert tf.converter(esc, "y")[1] == "y" and tf.converter(esc, "1")[1] == "x" and tf.converter(esc, "why")[1] == "y"
    assert not tf.converter(esc, "3")[0] and not tf.converter(esc, "zzz")[0]


def test_faltando_visiveis_valores_iniciais_e_texto_valor():
    campos = [tf.Campo("a", ("A", "A"), obrigatorio=True), tf.Campo("b", ("B", "B"), "numero", padrao=2, obrigatorio=True),
              tf.Campo("c", ("C", "C"), "simnao", obrigatorio=True, padrao=False,
                       visivel=lambda v: v.get("a") == "mostra")]
    v = tf.valores_iniciais(campos, {"a": ""})
    assert v == {"a": "", "b": 2, "c": False}
    assert [c.chave for c in tf.faltando(campos, v)] == ["a"]                       # 'c' escondido nao e' cobrado
    v["a"] = "mostra"
    assert [c.chave for c in tf.visiveis(campos, v)] == ["a", "b", "c"]
    assert tf.faltando(campos, v) == []                                             # False e' resposta, nao falta
    assert tf.texto_valor(campos[0], "") == "—" and tf.texto_valor(campos[2], False) == "Nao"
    assert tf.texto_valor(campos[2], True, en=True) == "Yes"
    lst = tf.Campo("l", ("L", "L"), "lista")
    assert tf.texto_valor(lst, ["x", "y"]) == "x, y"


# ---- o laco do formulario -----------------------------------------------------------------------------------------------------------------


def _campos():
    return [tf.Campo("nome", ("Nome", "Name"), "texto", obrigatorio=True),
            tf.Campo("n", ("N", "N"), "inteiro", padrao=3, minimo=1),
            tf.Campo("liga", ("Liga", "On"), "simnao", padrao=False)]


_ACOES = [("Rodar", "Run", "faz", "does"), ("Exemplo", "Example", "faz", "does", False)]


def test_formulario_nao_roda_com_campo_obrigatorio_faltando_e_devolve_os_valores(cli):
    cfg = g.Config()
    cli.dizer("4", "", "1", "Ana", "2", "7", "3", "4")                 # 4 = acao sem o campo; vazio; preenche; liga; roda
    idx, v = g._formulario("planejamento", cfg, _campos(), _ACOES, chave="t1")
    assert idx == 0 and v == {"nome": "Ana", "n": 7, "liga": True}


def test_formulario_acao_que_dispensa_os_obrigatorios_roda_sem_eles(cli):
    idx, v = g._formulario("planejamento", g.Config(), _campos(), _ACOES, chave="t2") if cli.dizer("5") else None
    assert idx == 1 and v["nome"] == ""


def test_formulario_recusa_valor_ruim_mantem_o_campo_e_o_traco_apaga(cli):
    cfg = g.Config()
    cli.dizer("2", "abc", "", "2", "0", "", "1", "x", "1", "-", "1", "Beto", "")
    idx, v = g._formulario("planejamento", cfg, _campos(), _ACOES, chave="t3")
    assert v["n"] == 3 and v["nome"] == "Beto"                         # abc e 0 recusados; '-' num campo obrigatorio nao apaga
    assert "Numero invalido" in cli.saida() and "pelo menos 1" in cli.saida()


def test_formulario_lembra_o_que_foi_respondido_ao_reabrir_e_sai_com_zero(cli):
    cfg = g.Config()
    cli.dizer("1", "Caio", "0")
    assert g._formulario("planejamento", cfg, _campos(), _ACOES, chave="t4") is None
    cli.dizer("")
    idx, v = g._formulario("planejamento", cfg, _campos(), _ACOES, chave="t4")
    assert idx == 0 and v["nome"] == "Caio"


def test_formulario_sai_com_fim_da_entrada_em_vez_de_perguntar_para_sempre(cli):
    assert g._formulario("planejamento", g.Config(), _campos(), _ACOES, chave="t5") is None      # sem respostas: EOF


# ---- 3.7 ----------------------------------------------------------------------------------------------------------------------------------


def _tabela(caminho, desl=0.0, n=8):
    cab = ["especie", "adulterante", "lod", "rmsecv", "rmsep", "r2cv", "sinal_por_1pct", "ruido_replicas", "razao_sinal_ruido", "erro"]
    with open(caminho, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cab)
        for i in range(n):
            d = abs(10.0 + 12 * i - 130.0)
            w.writerow([f"E{i}", "S", 0.5 + 0.02 * d, 1 + 0.1 * i + desl + 0.01 * i * (desl > 0), "", 0.9,
                        0.001 * d, 0.01 * (1 + (i * 5) % 7), 0.1 * d, ""])


def _iodos(pasta):
    with open(pasta / "ie.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["especie", "iodo"])
        for i in range(8):
            w.writerow([f"E{i}", 10.0 + 12 * i])
    (pasta / "ia.csv").write_text("letra,iodo\nS,130\n", encoding="utf-8")
    return str(pasta / "ie.csv"), str(pasta / "ia.csv")


def test_comparar_varias_rodadas_refaz_o_holm_sobre_todas_as_comparacoes(tmp_path):
    for nome, d in (("a", 0.0), ("b", 0.3), ("c", 0.6)):
        _tabela(tmp_path / f"{nome}.csv", d)
    tabs = [qp._ler_tabela(str(tmp_path / f"{n}.csv")) for n in "abc"]
    itens = qp.comparar_varias_rodadas(tabs, ["A", "B", "C"])
    assert {i["rodada"] for i in itens} == {"B", "C"} and {i["referencia"] for i in itens} == {"A"}
    duas = qp.comparar_varias_rodadas(tabs[:2], ["A", "B"])
    por = {(i["rodada"], i["coluna"]): i for i in itens}
    assert por[("B", "rmsecv")]["p_holm"] >= duas[0]["p_holm"] if duas[0]["coluna"] == "rmsecv" else True
    p = [i["p"] for i in itens]
    assert all(i["p_holm"] >= i["p"] for i in itens if i["p"] == i["p"]) and len(p) == 8
    with pytest.raises(ValueError):
        qp.comparar_varias_rodadas(tabs[:1], ["A"])


def test_cli_comparar_tres_tabelas_grava_uma_figura_por_comparacao(tmp_path, capsys):
    for nome, d in (("a", 0.0), ("b", 0.3), ("c", 0.6)):
        _tabela(tmp_path / f"{nome}.csv", d)
    rc = qp.executar(["--comparar", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), str(tmp_path / "c.csv"),
                      "--saida", str(tmp_path / "fig"), "--idioma", "pt"])
    out = capsys.readouterr().out
    assert rc == 0 and out.count("[COMPARAR]") >= 2 and "vs" in out
    figs = sorted(os.listdir(tmp_path / "fig"))
    assert figs == ["Graficos"]
    figs = os.listdir(tmp_path / "fig" / "Graficos")
    assert any(f.startswith("fig_pares_comparar_1") for f in figs) and any(f.startswith("fig_pares_comparar_2") for f in figs)


def test_cli_iodo_sobre_tabela_pronta_nao_roda_modelo(tmp_path, capsys):
    _tabela(tmp_path / "tabela_pares.csv")
    ie, ia = _iodos(tmp_path)
    assert qp.executar(["--iodo-sobre", str(tmp_path / "tabela_pares.csv"), "--iodo-especies", ie,
                        "--iodo-adulterantes", ia, "--saida", str(tmp_path / "fig")]) == 0
    assert capsys.readouterr().out.strip() and os.listdir(tmp_path / "fig" / "Graficos")
    assert qp.executar(["--iodo-sobre", str(tmp_path / "tabela_pares.csv")]) == 2                  # falta o iodo
    assert qp.executar(["--iodo-sobre", str(tmp_path / "nao.csv"), "--iodo-especies", ie, "--iodo-adulterantes", ia]) != 0


def test_tela_37_mostra_tres_itens_e_o_iodo_roda_sobre_a_tabela_pronta(cli, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _tabela(tmp_path / "tabela_pares.csv")
    ie, ia = _iodos(tmp_path)
    cli.dizer("2")                                                    # item 2; os campos
    cli.fila.extend(form_seq(str(tmp_path / "tabela_pares.csv"), ie, ia, str(tmp_path / "fig")) + ["", "", "0"])
    g._menu_pares(g.Config())
    s = cli.saida()
    assert "Rodar os pares" in s and "Iodo sobre uma rodada pronta" in s and "Comparar rodadas" in s
    assert os.listdir(tmp_path / "fig" / "Graficos")


def test_tela_37_comparar_recusa_arquivo_ausente_e_compara_varias(cli, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for nome, d in (("a", 0.0), ("b", 0.3), ("c", 0.6)):
        _tabela(tmp_path / f"{nome}.csv", d)
    cli.dizer("3")
    cli.fila.extend(form_seq(str(tmp_path / "a.csv"), f"{tmp_path / 'b.csv'}, {tmp_path / 'nao.csv'}") + ["", "", "0"])
    g._menu_pares(g.Config())
    assert "Arquivo nao encontrado" in cli.saida()
    cli.dizer("3")
    cli.fila.extend(form_seq(str(tmp_path / "a.csv"), f"{tmp_path / 'b.csv'}, {tmp_path / 'c.csv'}", str(tmp_path / "fig")) + ["", "", "0"])
    g._menu_pares(g.Config())
    assert "[COMPARAR]" in cli.saida() and len(os.listdir(tmp_path / "fig" / "Graficos")) >= 2


def test_tela_37_rodar_recusa_so_um_csv_de_iodo(cli, tmp_path):
    ie, _ia = _iodos(tmp_path)
    cli.dizer("1")
    cli.fila.extend(form_seq(str(tmp_path), "", "", "", ie) + ["", "", "0"])
    g._menu_pares(g.Config())
    assert "os dois CSV de iodo" in cli.saida()


# ---- 5.1 estilo das figuras ---------------------------------------------------------------------------------------------------------------


def test_estilo_vira_valores_e_volta_validado():
    cfg = g.Config()
    cfg.estilo = {"paleta": ["black", "red"], "escala_fonte": 1.2, "grade": True, "trocar_cores": {"#2c6e9b": "black"}}
    v = g._estilo_para_valores(cfg.estilo)
    assert v["paleta"] == "black, red" and v["grade"] == "true" and v["trocar_cores"] == "#2c6e9b=black"
    base = {c.chave: c.padrao for c in g._campos_estilo()}
    assert g._valores_para_estilo(base) is None                                   # nenhum ajuste = padrao do programa
    est = g._valores_para_estilo({**base, **v})
    assert est["escala_fonte"] == 1.2 and est["paleta"] == ["black", "red"]
    with pytest.raises(ValueError):
        g._valores_para_estilo({**base, "paleta": "naoexiste"})
    with pytest.raises(ValueError):
        g._valores_para_estilo({**base, "trocar_cores": "semigual"})


def test_tela_estilo_aplica_recusa_e_volta_ao_padrao(cli, monkeypatch):
    cfg = g.Config()
    chaves = [c.chave for c in g._campos_estilo()]
    n = lambda k: str(chaves.index(k) + 1)                                         # noqa: E731 -- numero do campo na tela
    acao = len(chaves) + 1
    cli.dizer(n("paleta"), "naoexiste", str(acao), "",                             # cor invalida: nao aplica
              n("paleta"), "black, red, blue", n("escala_fonte"), "1.3", str(acao), "",
              "0")
    g._menu_estilo_figuras(cfg)
    assert cfg.estilo["escala_fonte"] == 1.3 and cfg.estilo["paleta"] == ["black", "red", "blue"]
    assert "Estilo aplicado" in cli.saida()
    cli.dizer(str(acao + 2), "", "0")
    g._menu_estilo_figuras(cfg)
    assert cfg.estilo is None


def test_figura_de_teste_do_estilo_grava_a_png_com_o_estilo_pedido(tmp_path):
    cfg = g.Config()
    cfg.estilo = {"paleta": ["black", "red", "blue", "green"], "marcadores": ["o", "s", "^", "D"]}
    caminho = g._figura_de_teste_estilo(cfg, str(tmp_path))
    assert os.path.isfile(caminho) and os.path.getsize(caminho) > 1000


# ---- as preferencias da tela Visualizacao chegam a toda rota ------------------------------------------------------------------------------


def test_preferencias_explicitas_so_valem_com_a_cli_ligada_e_so_as_gravadas(monkeypatch):
    import matplotlib.pyplot as plt

    from guaraci import preferencias_visuais as pv
    antes = plt.rcParams["font.size"]
    monkeypatch.setattr(pv, "ATIVAS", False)
    pv.aplicar_explicitas({"tamanho_fonte": "xl"})
    assert plt.rcParams["font.size"] == antes                                      # API e testes: nenhuma preferencia do computador
    monkeypatch.setattr(pv, "ATIVAS", True)
    pv.aplicar_explicitas({})
    assert plt.rcParams["font.size"] == antes                                      # nunca mexeu na tela: nada muda
    with plt.rc_context():
        pv.aplicar_explicitas({"tamanho_fonte": "xl"})
        assert plt.rcParams["font.size"] > antes
    with plt.rc_context():
        pv.aplicar_explicitas({"grid_major": True, "grid_style": "dashed", "grid_alpha": 0.9})
        assert plt.rcParams["axes.grid"] is True and plt.rcParams["grid.alpha"] == 0.9


def test_figura_de_pares_respeita_a_preferencia_de_fonte(tmp_path, monkeypatch):
    import hashlib

    from guaraci import figuras_pares as fp
    from guaraci import preferencias_visuais as pv
    _tabela(tmp_path / "a.csv")
    _tabela(tmp_path / "b.csv", 0.3)
    A, B = qp._ler_tabela(str(tmp_path / "a.csv")), qp._ler_tabela(str(tmp_path / "b.csv"))
    hashes = []
    monkeypatch.setattr(pv, "ATIVAS", True)
    for fonte in ("p", "xl"):
        monkeypatch.setattr(pv, "load_visual_config", lambda f=fonte: {"tamanho_fonte": f})
        cam = fp.figura_comparar(A, B, str(tmp_path / f"o_{fonte}"), cfg=None)
        hashes.append(hashlib.sha256(open(cam, "rb").read()).hexdigest())
    assert hashes[0] != hashes[1]


# ---- 3.5 tecnicas especiais ---------------------------------------------------------------------------------------------------------------


def test_tela_vip_monta_os_argumentos_do_cli_so_com_o_que_foi_preenchido(cli, tmp_path, monkeypatch):
    from guaraci import vip_cli
    tab = tmp_path / "t.csv"
    tab.write_text("classe,amostra,v1\na,x,1\n", encoding="utf-8")
    chamadas = []
    monkeypatch.setattr(vip_cli, "executar", lambda args: chamadas.append(args) or 0)
    # campos: 1 tabela, 2 alvo, 3 grupo, 4 componentes, 5 limiar, 6 divisoes, 7 repeticoes, 8 variaveis, 9 semente, 10 sem figuras
    cli.dizer("1", str(tab), "2", "r:teor", "3", "amostra", "4", "3", "9", "7", "10", "", "")
    g._menu_tec_vip(g.Config(), True)
    args = chamadas[0]
    assert args[0] == str(tab) and args[1:3] == ["--resposta", "teor"] and "--grupo" in args
    assert args[args.index("--componentes") + 1] == "3" and args[args.index("--semente") + 1] == "7"
    assert "--limiar" not in args and "--sem-figuras" in args                                # limiar vazio nao vai; o interruptor foi ligado


def test_tela_vip_nao_roda_sem_a_tabela_e_a_coluna_alvo(cli, monkeypatch):
    from guaraci import vip_cli
    chamadas = []
    monkeypatch.setattr(vip_cli, "executar", lambda args: chamadas.append(args) or 0)
    cli.dizer("11", "")                                                                       # acao sem campos preenchidos
    g._menu_tec_vip(g.Config(), True)
    assert chamadas == [] and "Falta preencher" in cli.saida()


def test_tela_transferir_so_mostra_a_janela_no_pds_e_passa_o_metodo(cli, tmp_path, monkeypatch):
    from guaraci import transferir_cli
    arqs = []
    for n in ("m", "e", "n"):
        (tmp_path / f"{n}.csv").write_text("a\n1\n", encoding="utf-8")
        arqs.append(str(tmp_path / f"{n}.csv"))
    chamadas = []
    monkeypatch.setattr(transferir_cli, "executar", lambda args: chamadas.append(args) or 1)    # 1: nao desenha figura
    # campos: 1 mestre, 2 escravo, 3 novos, 4 metodo, 5 janela (so no pds), 6 regularizacao
    cli.dizer("1", arqs[0], "2", arqs[1], "3", arqs[2], "4", "ds", "")
    g._menu_tec_transferir(g.Config(), True)
    a = chamadas[0]
    assert a[a.index("--metodo") + 1] == "ds" and "--janela" not in a
    cli.dizer("1", arqs[0], "2", arqs[1], "3", arqs[2], "5", "7", "")
    g._menu_tec_transferir(g.Config(), True)
    b = chamadas[1]
    assert b[b.index("--metodo") + 1] == "pds" and b[b.index("--janela") + 1] == "7"


def test_tela_fusao_multibloco_so_pede_classe_e_teor_no_modo_csv(cli):
    cli.dizer("")                                                                             # sem nada: entra e sai por EOF
    g._menu_tec_fusao_multibloco(g.Config(), True)
    assert "Bloco 1: pasta ou CSV" in cli.saida() and "coluna de classe" not in cli.saida()
    cli.dizer("2", "csv", "")
    g._menu_tec_fusao_multibloco(g.Config(), True)
    assert "coluna de classe" in cli.saida()
