# -*- coding: utf-8 -*-
"""Servidor MCP (servidor_mcp.py): limites (raiz, nunca pickle, so' texto) e uma sessao stdio de verdade com o SDK."""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guaraci import servidor_mcp as sm
from guaraci.model_export import load_portable_json, predict_portable, save_portable_json
from tests.test_model_export import _pacote_minimo


@pytest.fixture
def raiz_com_modelo(tmp_path):
    pkg, X_raw, wn = _pacote_minimo("snv_sg_mc")
    (tmp_path / "res").mkdir()
    save_portable_json(pkg, str(tmp_path / "res" / "modelo.portatil.json"))
    rng = np.random.default_rng(3)
    X_novos = X_raw[:5] + rng.normal(scale=0.01, size=(5, X_raw.shape[1]))
    df = pd.DataFrame(X_novos, columns=[f"{w:.4f}" for w in wn])
    df.insert(0, "amostra", [f"n{i}" for i in range(5)])
    df.to_csv(tmp_path / "novos.csv", index=False)
    return sm.Raiz(str(tmp_path)), X_novos, wn


def test_raiz_recusa_caminho_fora_dela_inclusive_por_link(tmp_path):
    dentro = tmp_path / "raiz"
    dentro.mkdir()
    (tmp_path / "segredo.txt").write_text("x", encoding="utf-8")
    raiz = sm.Raiz(str(dentro))
    for caminho in (str(tmp_path / "segredo.txt"), "../segredo.txt", "/etc/passwd"):
        with pytest.raises(sm.ForaDaRaiz):
            raiz.resolver(caminho)
    if hasattr(os, "symlink"):
        os.symlink(tmp_path / "segredo.txt", dentro / "atalho.txt")
        with pytest.raises(sm.ForaDaRaiz):
            sm.ferramenta_ler_arquivo(raiz, "atalho.txt")


def test_prever_bate_com_predict_portable(raiz_com_modelo):
    raiz, X_novos, wn = raiz_com_modelo
    r = sm.ferramenta_prever(raiz, "res/modelo.portatil.json", "novos.csv")
    ref = predict_portable(load_portable_json(str(raiz.pasta / "res" / "modelo.portatil.json")), X_novos, wn)
    assert r["n_amostras"] == 5 and [a["amostra"] for a in r["amostras"]] == ["n0", "n1", "n2", "n3", "n4"]
    assert [a["classe_pred"] for a in r["amostras"]] == ref["classe_pred"]
    np.testing.assert_allclose([a["confianca_%"] for a in r["amostras"]], ref["confianca_%"], atol=1e-3)
    json.dumps(r)                                                    # o resultado vira JSON para o protocolo


def test_prever_nunca_abre_pickle(tmp_path):
    """Um .joblib que executaria codigo ao carregar e' recusado antes de qualquer leitura."""
    alvo = tmp_path / "executou.txt"

    class Armadilha:
        def __reduce__(self):
            return (Path.write_text, (alvo, "pickle carregado"))

    with open(tmp_path / "modelo.joblib", "wb") as f:
        pickle.dump(Armadilha(), f)
    (tmp_path / "x.csv").write_text("a,1.0\n", encoding="utf-8")
    raiz = sm.Raiz(str(tmp_path))
    for nome in ("modelo.joblib",):
        with pytest.raises(ValueError, match="pickle"):
            sm.ferramenta_prever(raiz, nome, "x.csv")
        with pytest.raises(ValueError, match="pickle"):
            sm.ferramenta_descrever_modelo(raiz, nome)
    # e um pickle renomeado para .json nao vira modelo: o leitor e' json.load, que nao executa nada
    (tmp_path / "disfarce.json").write_bytes((tmp_path / "modelo.joblib").read_bytes())
    with pytest.raises(ValueError):
        sm.ferramenta_descrever_modelo(raiz, "disfarce.json")
    assert not alvo.exists()


def test_descrever_modelo(raiz_com_modelo):
    raiz, _, _ = raiz_com_modelo
    d = sm.ferramenta_descrever_modelo(raiz, "res/modelo.portatil.json")
    assert d["formato"] == "guaraci-modelo-portatil" and d["preset"] == "snv_sg_mc" and len(d["classes"]) == 3


def test_ler_arquivo_so_texto_e_com_limite(tmp_path):
    raiz = sm.Raiz(str(tmp_path))
    (tmp_path / "a.md").write_bytes(b"# resumo\n")                  # bytes: no Windows write_text grava \r\n
    (tmp_path / "b.bin").write_bytes(b"\x00\x01")
    (tmp_path / "grande.txt").write_text("x" * (sm.LIMITE_LEITURA + 10), encoding="utf-8")
    assert sm.ferramenta_ler_arquivo(raiz, "a.md")["texto"] == "# resumo\n"
    with pytest.raises(ValueError, match="texto"):
        sm.ferramenta_ler_arquivo(raiz, "b.bin")
    g = sm.ferramenta_ler_arquivo(raiz, "grande.txt")
    assert g["cortado"] and len(g["texto"]) == sm.LIMITE_LEITURA


def test_rodar_analise_exige_yaml_e_fica_na_raiz(tmp_path):
    raiz = sm.Raiz(str(tmp_path))
    (tmp_path / "x.txt").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="config.yaml"):
        sm.ferramenta_rodar_analise(raiz, "x.txt")
    with pytest.raises(sm.ForaDaRaiz):
        sm.ferramenta_rodar_analise(raiz, "../outro/config.yaml")


def test_rodar_analise_devolve_pasta_e_relatorios_com_subprocesso_falso(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("modo_entrada: sintetico\n", encoding="utf-8")
    exec_ = tmp_path / "res" / "exec1"
    (exec_ / "Models").mkdir(parents=True)
    (exec_ / "Models" / "m.portatil.json").write_text("{}", encoding="utf-8")
    (exec_ / "Reports").mkdir()
    (exec_ / "Reports" / "ficha_vazamento.md").write_text("#", encoding="utf-8")
    chamadas = []

    def falso(args, cwd, tempo):
        chamadas.append((args, tempo))
        return {"codigo_saida": 0, "segundos": 1.0, "saida": f"log\n[GUARACI] Done. Output in: {exec_}\n",
                "saida_cortada": False}

    monkeypatch.setattr(sm, "_subprocesso", falso)
    r = sm.ferramenta_rodar_analise(sm.Raiz(str(tmp_path)), "config.yaml", tempo_maximo_s=10**9)
    assert chamadas[0][0][0] == "run" and chamadas[0][1] == 6 * 3600         # teto de 6 h
    assert r["pasta_execucao"] == os.path.join("res", "exec1")
    assert sorted(r["arquivos_principais"]) == [os.path.join("res", "exec1", "Models", "m.portatil.json"),
                                                 os.path.join("res", "exec1", "Reports", "ficha_vazamento.md")]


def test_comando_sem_o_extra_explica_e_sai_com_1(tmp_path, monkeypatch, capsys):
    def sem_sdk(raiz):
        raise ImportError("No module named 'mcp'")
    monkeypatch.setattr(sm, "criar_servidor", sem_sdk)
    assert sm.executar(["--raiz", str(tmp_path)]) == 1
    assert '.[mcp]' in capsys.readouterr().err
    assert sm.executar(["--outra"]) == 2
    assert sm.executar(["--raiz", str(tmp_path / "nao_existe")]) == 1


def test_sessao_stdio_real_lista_ferramentas_e_prediz(raiz_com_modelo):
    """Ponta a ponta pelo protocolo: o cliente oficial inicia `python -m guaraci mcp` como processo filho. Se algo do
    GUARACI escrevesse no stdout, a sessao quebraria aqui."""
    pytest.importorskip("mcp")
    import anyio
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    raiz, _, _ = raiz_com_modelo
    src = str(Path(sm.__file__).resolve().parents[1])
    env = {"PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", ""), "GUARACI_IDIOMA": "pt"}
    params = StdioServerParameters(command=sys.executable, args=["-m", "guaraci", "mcp", "--raiz", str(raiz.pasta)],
                                   env=env, cwd=str(raiz.pasta))

    async def sessao():
        async with Client(params, read_timeout_seconds=120) as c:
            nomes = sorted(t.name for t in (await c.list_tools()).tools)
            r = await c.call_tool("prever", {"modelo": "res/modelo.portatil.json", "espectros": "novos.csv"})
            fora = await c.call_tool("ler_arquivo", {"caminho": "/etc/passwd"})
            return nomes, r, fora

    nomes, r, fora = anyio.run(sessao)
    assert nomes == ["checar_config", "descrever_modelo", "ler_arquivo", "listar", "prever", "rodar_analise"]
    assert not r.is_error and r.structured_content["n_amostras"] == 5
    assert fora.is_error and "fora da raiz" in fora.content[0].text


@pytest.mark.slow
def test_rodar_analise_de_verdade_e_prever_com_o_modelo_que_ela_gravou(tmp_path):
    """Exemplo sintetico de classificacao: checar, rodar, achar o *.portatil.json listado e predizer com ele."""
    from guaraci import exemplos
    exemplos.gerar("classificar", str(tmp_path / "ex"))
    raiz = sm.Raiz(str(tmp_path))
    chk = sm.ferramenta_checar_config(raiz, "ex/config.yaml")
    assert chk["codigo_saida"] in (0, 1), chk["saida"]
    r = sm.ferramenta_rodar_analise(raiz, "ex/config.yaml", tempo_maximo_s=900)
    assert r["codigo_saida"] == 0, r["saida"]
    modelos = [a for a in r["arquivos_principais"] if a.endswith(".portatil.json")]
    assert modelos and any(a.endswith("ficha_vazamento.md") for a in r["arquivos_principais"])
    p = sm.ferramenta_prever(raiz, modelos[0], "ex/dados.csv", max_linhas=3)
    assert p["n_amostras"] > 3 and p["linhas_devolvidas"] == 3 and "classe_pred" in p["amostras"][0]
