"""Editar um campo explica o que e', o valor atual, as opcoes, como mudar e o efeito."""
import pytest

from guaraci import catalogo_explicacao as expl
from guaraci import guaraci as g
from guaraci.config import Config


@pytest.fixture
def tabela(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("amostra_id;lote;fazenda;classe;1000;1002\nA1;L1;Norte;x;0,1;0,2\nA2;L2;Sul;y;0,3;0,1\n",
                 encoding="utf-8")
    return str(p)


def _responder(monkeypatch, *respostas):
    fila = iter(respostas)
    monkeypatch.setattr("builtins.input", lambda *a: next(fila, ""))


def test_colunas_sao_as_da_tabela_sem_os_numeros_de_onda(tabela):
    assert [c for c, _ in expl.colunas_da_tabela(tabela)] == ["amostra_id", "lote", "fazenda", "classe"]
    assert expl.colunas_da_tabela("nao_existe.csv") == []


@pytest.mark.parametrize("idioma", ["PT", "EN"])
def test_coluna_grupo_lista_as_colunas_e_aceita_o_numero(tabela, monkeypatch, capsys, idioma):
    monkeypatch.setattr(g, "_lang", lambda: idioma)
    cfg = Config()
    cfg.csv_file = tabela
    _responder(monkeypatch, "3", "s")
    assert g._editar_campo(cfg, "coluna_grupo")
    saida = capsys.readouterr().out
    assert cfg.group_column == "fazenda"
    for coluna in ("amostra_id", "lote", "fazenda"):
        assert coluna in saida
    assert ("Como mudar" if idioma == "PT" else "Change") in saida
    assert ("Replica:" if idioma == "PT" else "Replicate:") in saida


@pytest.mark.parametrize("idioma", ["PT", "EN"])
def test_todo_campo_de_configuracao_tem_o_que_e_e_efeito(monkeypatch, idioma):
    for spec in g._CONFIG_SPEC:
        h = g._HELP_DB[spec["key"]][idioma]
        assert h.get("desc") and expl.efeito(h.get("impacto", "")), spec["key"]


def test_formulario_aceita_numero_de_coluna_com_prefixo_de_resposta(tabela):
    colunas = expl.colunas_da_tabela(tabela)
    assert expl.coluna_escolhida("r:2", colunas) == "r:lote"
    assert expl.coluna_escolhida("9", colunas) is None


def test_toda_opcao_de_efeito_de_formulario_tem_os_dois_idiomas():
    assert all(pt and en for pt, en in expl.OPCOES_FORMULARIO.values())
