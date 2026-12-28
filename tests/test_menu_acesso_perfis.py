"""Acesso e clareza do menu do terminal: fonte de dados por modo, rotulo da tecnica, perfis prontos e
rotulos de progresso (achados de uso como iniciante, 2026-12-27)."""
from __future__ import annotations

import pytest

from guaraci import app_logic
from guaraci import catalogo as cat
from guaraci import guaraci as g


@pytest.mark.parametrize("modo", ["imagem", "eem", "gcms", "hplc", "rmn", "opus"])
def test_pasta_com_arquivos_conta_como_dados_apontados(tmp_path, modo):
    (tmp_path / "amostra.dat").write_text("1")
    cfg = g.Config(mode=modo, input_folder=str(tmp_path))
    assert g._fonte_de_dados_ok(cfg)
    assert g._proximo_passo(cfg)[0] == "R"


def test_multielementar_e_hsi_usam_o_proprio_campo(tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("a,b\n1,2\n")
    assert g._fonte_de_dados_ok(g.Config(mode="multielementar", csv_file=str(csv)))
    assert g._fonte_de_dados_ok(g.Config(mode="hsi", hsi_dataset_folder=str(tmp_path)))
    assert not g._fonte_de_dados_ok(g.Config(mode="hsi", hsi_dataset_folder=str(tmp_path / "nao_existe")))
    vazia = tmp_path / "vazia"
    vazia.mkdir()
    assert not g._fonte_de_dados_ok(g.Config(mode="eem", input_folder=str(vazia)))


@pytest.mark.parametrize("modo", ["gcms", "eem", "multielementar", "csv"])
def test_cabecalho_nao_chama_de_ftnir_o_que_nao_e(monkeypatch, modo):
    monkeypatch.setitem(g._TECNICA_SELECIONADA, "nome", "")
    assert "FT-NIR" not in g._rotulo_tecnica_efetivo(g.Config(mode=modo))


@pytest.mark.parametrize("objetivo", ["explorar", "autenticar", "discriminar", "quantificar"])
def test_rigor_escolhido_nao_herda_o_anterior(objetivo):
    direto, depois = g.Config(), g.Config()
    g.aplicar_perfil(direto, objetivo, "padrao")
    g.aplicar_perfil(depois, objetivo, "maximo")
    g.aplicar_perfil(depois, objetivo, "padrao")
    assert direto == depois


def test_todos_os_rigores_definem_as_mesmas_opcoes_de_saida():
    for r in cat.PERFIS_RIGOR.values():
        assert {"n_monte_carlo", "dpi", "formato_figura", "protocolo_robustez"} <= set(r["cfg"])


def test_perfil_sem_configuracao_aponta_para_uma_tela_que_existe():
    for chave, p in cat.PERFIS_OBJETIVO.items():
        assert p["cfg"] or p["tela"] in cat.TELAS, chave


def test_quem_sai_do_perfil_de_imagem_e_avisado():
    cfg = g.Config()
    g.aplicar_perfil(cfg, "imagem", "padrao")
    g.aplicar_perfil(cfg, "quantificar", "padrao")
    assert "imagem" in g._aviso_modo_imagem(cfg, "quantificar", False)
    assert not g._aviso_modo_imagem(cfg, "imagem", False)


def test_rotulo_de_progresso_no_idioma_da_sessao():
    rotulo = app_logic.log_progress("[7/7] x\n[7d/7] dominio")[1]
    assert app_logic._etapa_em_portugues(rotulo).startswith("Dominio de aplicabilidade")
    assert app_logic._etapa_em_portugues("Starting...") == "Iniciando..."
