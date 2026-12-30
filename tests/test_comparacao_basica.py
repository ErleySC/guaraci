"""PCR, kNN e escalas (comparacao_basica.py).

Oraculo: R (`scale`, `prcomp` + `lm`, `class::knn`), saida gravada por `tests/oraculos_r/gen_oraculo_basicos.R`."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guaraci import comparacao_basica as cb

ORACULO = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_basicos.json").read_text(encoding="utf-8"))
X, XN, Y = np.array(ORACULO["X"]), np.array(ORACULO["Xn"]), np.array(ORACULO["y"])
CL = np.array(ORACULO["cl"])


@pytest.mark.parametrize("modo", cb.ESCALAS)
def test_escala_pcr_e_knn_iguais_ao_r(modo):
    ref = ORACULO["escalas"][modo]
    np.testing.assert_allclose(cb.Escala(modo).fit(X).transform(XN), ref["Zn"], rtol=1e-9)
    for a, esperado in ref["pcr"].items():
        np.testing.assert_allclose(cb.ajustar_e_prever("pcr", X, Y, XN, int(a), modo), esperado, rtol=1e-8)
    for k, esperado in ref["knn"].items():
        assert list(cb.ajustar_e_prever("knn", X, CL, XN, int(k), modo)) == esperado


def test_variavel_constante_nao_divide_por_zero():
    Z = cb.Escala("pareto").fit(np.c_[np.ones(5), np.arange(5.0)]).transform([[1.0, 2.0]])
    assert np.isfinite(Z).all() and Z[0, 0] == 0


def _espectros(classe: bool, amostras=24, replicas=3, semente=0, ruido_rotulo=False):
    rng = np.random.default_rng(semente)
    w = np.linspace(0, 1, 40)
    teor = rng.uniform(0, 10, amostras)
    rot = rng.permutation(np.repeat(["a", "b"], amostras // 2))
    linhas = []
    for i in range(amostras):
        base = teor[i] * 0.02 * np.exp(-((w - 0.4) / 0.08) ** 2)
        if classe and not ruido_rotulo:
            base = base + (rot[i] == "b") * 0.2 * np.exp(-((w - 0.7) / 0.08) ** 2)
        if ruido_rotulo:
            base = base + rng.normal(0, 0.05, w.size)     # cada amostra tem a sua assinatura, sem relacao com a classe
        for _ in range(replicas):
            linhas.append([f"S{i}", rot[i] if classe else f"{teor[i]:.4f}"] + list(base + rng.normal(0, 0.002, w.size)))
    return pd.DataFrame(linhas, columns=["amostra", "alvo"] + [f"{v:.4f}" for v in w])


def test_replicas_nao_vazam_entre_dobras():
    """Rotulos sem relacao com o espectro: por amostra o kNN fica perto do acaso, e nao perto de 100 % como se as
    replicas da mesma amostra pudessem cair no treino."""
    certos = []
    for s in range(6):
        t = _espectros(True, semente=s, ruido_rotulo=True)
        g, y = t.amostra.to_numpy(), t.alvo.to_numpy(dtype=str)
        r = cb.avaliar_basicos(t.iloc[:, 2:].to_numpy(dtype=float), y, g, True)
        certos.append(np.mean(cb._por_amostra(g, (r["knn"]["predito"] == y).astype(float)) > 0.5))
    assert np.mean(certos) < 0.7


@pytest.mark.parametrize("classe", [False, True])
def test_comando_compara_e_grava_predicoes(tmp_path, capsys, monkeypatch, classe):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    f, saida = tmp_path / "e.csv", tmp_path / "p.csv"
    _espectros(classe).to_csv(f, index=False, sep=";", decimal=",")
    args = [str(f), "--alvo", "alvo", "--amostra", "amostra", "--saida", str(saida), "--escala", "pareto"]
    assert cb.executar(args) == 0
    texto = capsys.readouterr().out
    nomes = ("PLS-DA", "kNN") if classe else ("PLS:", "PCR:")
    assert all(n in texto for n in nomes) and "No model was saved" in texto
    assert len(pd.read_csv(saida)) == 72


def test_entradas_que_nao_sustentam_a_conta_sao_recusadas(tmp_path, capsys):
    f = tmp_path / "e.csv"
    base = [str(f), "--alvo", "alvo", "--amostra", "amostra"]
    _espectros(False, amostras=6).to_csv(f, index=False)
    assert cb.executar(base) == 2
    t = _espectros(False)
    t.loc[0, "alvo"] = "99"
    t.to_csv(f, index=False)
    assert cb.executar(base) == 2
    assert cb.executar(base[:-1] + ["nao_existe"]) == 2


def test_simca_aceita_as_da_classe_e_recusa_as_de_fora():
    rng = np.random.default_rng(1)
    w = np.linspace(0, 1, 60)
    def classe(n, centro):
        return rng.uniform(0.8, 1.2, (n, 1)) * np.exp(-((w - centro) / 0.08) ** 2) + rng.normal(0, 0.01, (n, 60))
    treino = classe(100, 0.4)
    assert cb.simca_aceita(treino, classe(400, 0.4), 1, "centrar").mean() > 0.85
    assert cb.simca_aceita(treino, classe(100, 0.5), 1, "centrar").mean() == 0


def test_comando_mostra_o_simca_por_classe(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    f = tmp_path / "e.csv"
    _espectros(True).to_csv(f, index=False)
    assert cb.executar([str(f), "--alvo", "alvo", "--amostra", "amostra"]) == 0
    texto = capsys.readouterr().out
    assert "Classical SIMCA" in texto and "specificity" in texto


@pytest.mark.parametrize("classe", [False, True])
def test_conjunto_de_teste_separado(tmp_path, capsys, monkeypatch, classe):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    t = _espectros(classe, amostras=40)
    treino, teste = tmp_path / "c.csv", tmp_path / "t.csv"
    t.iloc[:90].to_csv(treino, index=False)
    t.iloc[90:].to_csv(teste, index=False)
    saida = tmp_path / "p.csv"
    assert cb.executar([str(treino), "--alvo", "alvo", "--amostra", "amostra", "--teste", str(teste),
                        "--saida", str(saida)]) == 0
    texto = capsys.readouterr().out
    assert "Separate test set: 10 sample(s)" in texto and "share a sample name" not in texto
    assert ("Classical SIMCA" in texto) if classe else ("RMSEP" in texto)
    assert len(pd.read_csv(saida)) == 30
    assert cb.executar([str(treino), "--alvo", "alvo", "--amostra", "amostra", "--teste", str(treino)]) == 0
    assert "share a sample name" in capsys.readouterr().out


def test_simca_contra_o_mdatools():
    """Oraculo tests/oraculos_r/gen_oraculo_simca.R (mdatools, lim.type="chisq"). As distancias T2 e Q coincidem; o
    limite de T2 daqui e' o de observacao nova, (n+1)/n vezes o do mdatools; o limite de Q usa os graus de liberdade sem
    arredondar. A decisao de aceitar coincide nestes casos."""
    d = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_simca.json").read_text(encoding="utf-8"))
    X, Z = np.array(d["treino"]), np.array(d["novos"])
    for caso in d["casos"]:
        t2, q, lim_t2, lim_q = cb.simca_distancias(X, Z, caso["componentes"], "centrar")
        np.testing.assert_allclose(t2, caso["t2"], rtol=1e-9)
        np.testing.assert_allclose(q, caso["q"], rtol=1e-9)
        assert lim_t2 == pytest.approx(caso["limite_t2"] * (len(X) + 1) / len(X), rel=1e-9)
        assert lim_q == pytest.approx(caso["limite_q"], rel=0.15)
        assert ((t2 <= lim_t2) & (q <= lim_q)).tolist() == caso["aceita"]
