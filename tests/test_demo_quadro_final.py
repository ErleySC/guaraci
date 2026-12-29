"""`guaraci demo` fecha com um quadro que diz que os dados sao inventados e nao provam desempenho. Os dados do
demo nao confundem classe x sessao, entao o quadro nao fala mais de avisos criticos (falha 9 da 1.0.1).
"""
import os
import subprocess

from guaraci import guaraci as g


def test_demo_fecha_com_o_quadro_de_leitura(tmp_path, monkeypatch, capsys):
    def executar_falso(cfg):
        os.makedirs(os.path.join(cfg.output_root_folder, "demo", "PLSDA_OE_falso"), exist_ok=True)

    monkeypatch.setattr(g.pq, "executar", executar_falso)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(os, "startfile", lambda *a, **k: None, raising=False)
    monkeypatch.chdir(tmp_path)
    g._comando_demo()
    saida = " ".join(capsys.readouterr().out.split())
    assert "Como ler esta demonstracao" in saida and "[AUDITORIA][CRITICO]" not in saida
    assert "nenhum numero daqui prova o desempenho" in saida and "1,000" not in saida
    assert saida.index("Demo concluida") < saida.index("Como ler esta demonstracao")


def test_demo_em_ingles_fecha_com_o_quadro_em_ingles(tmp_path, monkeypatch, capsys):
    def executar_falso(cfg):
        print("[INFO] Truncamento espectral [400, 4001]: 0/300 variaveis removidas, restam 300 (400.0-4001.0).")
        os.makedirs(os.path.join(cfg.output_root_folder, "demo", "PLSDA_OE_falso"), exist_ok=True)

    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    monkeypatch.setattr(g.pq, "executar", executar_falso)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(os, "startfile", lambda *a, **k: None, raising=False)
    monkeypatch.chdir(tmp_path)
    g._comando_demo()
    saida = " ".join(capsys.readouterr().out.split())
    assert "Spectral truncation [400, 4001]: 0/300 variables removed" in saida
    assert "Demo finished." in saida and "no number here proves the performance" in saida
    assert "Demo concluida" not in saida and "variaveis removidas" not in saida
