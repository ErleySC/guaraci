"""Assistente do operador: achar rodadas, proximos passos, dicas e as telas A/E/L/D."""
from __future__ import annotations

import os
from types import SimpleNamespace

from conftest import entradas

from guaraci import assistente_operador as op
from guaraci import guaraci as g
from guaraci.config import Config


def _rodada(raiz, nome, quando, subpasta="Relatorios"):
    rel = raiz / nome / subpasta
    rel.mkdir(parents=True)
    resumo = rel / "resumo_modelo.txt"
    resumo.write_text("Total samples: 30\n", encoding="utf-8")
    os.utime(resumo, (quando, quando))
    return str(raiz / nome)


def _leitura(ident, nivel, texto=""):
    return SimpleNamespace(id=ident, nivel=nivel, titulo=ident, numero="1", texto=texto)


def test_achar_rodadas_da_mais_nova_para_a_mais_antiga(tmp_path):
    velha = _rodada(tmp_path, "a", 1_000)
    nova = _rodada(tmp_path / "x" / "y", "b", 2_000, "Reports")
    (tmp_path / "sem_resumo" / "Relatorios").mkdir(parents=True)
    assert [r.pasta for r in op.achar_rodadas([str(tmp_path), str(tmp_path), "", "nao_existe"])] == [nova, velha]
    assert op.eh_rodada(velha) and not op.eh_rodada(str(tmp_path))


def test_plano_com_problema_critico_nao_sugere_relatorio():
    pi = SimpleNamespace(tipo="classificacao", leituras=[_leitura("auditoria:x", "ruim"), _leitura("r2", "ok")])
    assert [p.tela for p in op.plano(pi)] == ["auditoria"]


def test_plano_sem_problema_sugere_relatorio_e_amostras_novas():
    pi = SimpleNamespace(tipo="quantificacao", leituras=[_leitura("r2", "ok")])
    assert [p.tela for p in op.plano(pi)] == ["relatorios", "predicao"]


def test_plano_usa_a_acao_da_regra_e_nao_repete():
    pi = SimpleNamespace(tipo="classificacao", leituras=[
        _leitura("regra:a", "medio", "faca isto"), _leitura("regra:b", "medio", "faca isto"),
        _leitura("fora_DModX_discorda", "inconclusivo")])
    textos = [p.texto for p in op.plano(pi)]
    assert textos.count("faca isto") == 1 and any("T² e Q" in t for t in textos)


def test_plano_sem_rodada_pede_os_dados_primeiro():
    cfg = Config()
    cfg.mode, cfg.input_folder, cfg.csv_file = "csv", "", ""
    assert [p.tela for p in op.plano_sem_rodada(cfg)] == ["dados", "exemplo"]
    cfg.mode = "sintetico"
    assert op.plano_sem_rodada(cfg, "EN")[-1].tela == "rodar"


def test_dica_dos_100_por_cento_so_quando_o_acerto_e_perfeito():
    cfg = Config()
    pi = SimpleNamespace(tipo="classificacao", leituras=[])
    assert not any("100 %" in d for d in op.dicas(cfg, pi))
    pi.leituras = [_leitura("regra:acuracia_perfeita", "medio")]
    assert any("100 %" in d for d in op.dicas(cfg, pi))


def test_telas_do_assistente_leem_a_rodada_escolhida(tmp_path, monkeypatch, capsys):
    pasta = _rodada(tmp_path / "resultados", "PLSDA_x", 1_000)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(g, "_cls", lambda: None)
    monkeypatch.setattr("builtins.input", entradas("1", "1", "?1", "", "v", "2", "1", "1", "", "v", "4", "", "v"))
    g._abrir_assistente("teste", Config())
    saida = capsys.readouterr().out
    assert "PLSDA_x" in saida
    assert os.path.isfile(os.path.join(pasta, "Relatorios", "pre_interpretacao.md"))


def test_escolher_rodada_recusa_pasta_sem_resumo_e_aceita_voltar(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("builtins.input", entradas(str(tmp_path), ""))
    assert g._escolher_rodada(Config()) == ""
    _rodada(tmp_path / "resultados", "r", 1_000)
    monkeypatch.setattr("builtins.input", entradas("v"))
    assert g._escolher_rodada(Config()) == ""
    monkeypatch.setattr("builtins.input", entradas())     # fim da entrada: nao escolhe nada
    assert g._escolher_rodada(Config()) == ""


def test_explicacao_diz_o_que_e_o_termo_e_o_motivo_nos_dois_idiomas():
    x = SimpleNamespace(id="rpd", nivel="medio", titulo="Erro relativo (RPD)", numero="RPD 2,1", criterio="faixa de uso",
                        fonte="Williams", texto="", figuras=[])
    pt, en = op.explicar_item(x), op.explicar_item(x, "", "EN")
    assert "rpd:" in pt and "Por quê: faixa de uso" in pt and "Why: faixa de uso" in en and "O que é" not in en
    assert op.o_que_e("Amostras acima do limite de DModX", "EN")[0].startswith("DModX: distance")
