"""Planejamento de experimentos (planejamento_experimentos.py).

Referencias independentes: coeficientes e estatisticas conhecidos por construcao; a falta de ajuste contra
`scipy.stats.f_oneway`/F calculado a mao; fora da suite, os coeficientes, erros padrao, p e R2 ajustado de um
composto central foram comparados com o OLS do statsmodels (nao e' dependencia)."""
import numpy as np
import pandas as pd
import pytest

from guaraci import planejamento_experimentos as pe


def test_formas_dos_planejamentos():
    f = pe.fatorial_completo(3, centrais=2)
    assert f.shape == (10, 3) and len({tuple(r) for r in f[:8]}) == 8 and not f[8:].any()
    c = pe.composto_central(3, centrais=4)
    assert c.shape == (8 + 6 + 4, 3) and np.abs(c).max() == 1
    r = pe.composto_central(2, alfa="rotacional")
    assert np.abs(r).max() == pytest.approx(2 ** 0.5)
    # rotacional: momento de quarta ordem puro = 3 vezes o misto
    assert np.sum(r[:, 0] ** 4) == pytest.approx(3 * np.sum(r[:, 0] ** 2 * r[:, 1] ** 2))


def _superficie(C, ruido=0.0, semente=0):
    a, b = C[:, 0], C[:, 1]
    rng = np.random.default_rng(semente)
    return 50 + 3 * a - 2 * b + 1.5 * a * b - 4 * a ** 2 - 5 * b ** 2 + rng.normal(0, ruido, len(C))


def test_recupera_a_superficie_e_o_maximo():
    C = pe.composto_central(2)
    r = pe.ajustar(C, _superficie(C), ["A", "B"])
    assert r["coeficientes"] == pytest.approx([50, 3, -2, 1.5, -4, -5])
    e = r["estacionario"]
    assert e["natureza"] == "maximo" and e["dentro"]
    B = np.array([[-4, 0.75], [0.75, -5]])
    assert e["codificado"] == pytest.approx(np.linalg.solve(2 * B, -np.array([3, -2])))


def test_falta_de_ajuste_aparece_quando_o_modelo_e_curto():
    C = pe.composto_central(2, centrais=5)
    y = _superficie(C, ruido=0.1)
    linear = pe.ajustar(C, y, ["A", "B"], "linear")
    quad = pe.ajustar(C, y, ["A", "B"], "quadratico")
    assert linear["falta_de_ajuste"]["p"] < 0.001 < quad["falta_de_ajuste"]["p"]
    assert quad["r2_predicao"] > 0.95 > linear["r2_predicao"]


def test_recusa_o_que_o_planejamento_nao_separa():
    C = pe.fatorial_completo(2, centrais=5)
    with pytest.raises(ValueError, match="nao separa"):
        pe.ajustar(C, _superficie(C), ["A", "B"])          # dois quadrados puros nao se separam num fatorial
    with pytest.raises(ValueError, match="sobra nada"):
        pe.ajustar(pe.fatorial_completo(2, 0), [1, 2, 3, 4], ["A", "B"], "interacoes")


def test_comando_gera_e_analisa(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    plano = tmp_path / "p.csv"
    fatores = "temp:20:60,time:5:25"
    assert pe.executar(["gerar", "--fatores", fatores, "--saida", str(plano), "--resposta", "yield"]) == 0
    t = pd.read_csv(plano)
    assert sorted(t["ordem"]) == list(range(1, 13)) and t["temp"].between(20, 60).all()
    C = np.column_stack([(t["temp"] - 40) / 20, (t["time"] - 15) / 10])
    t["yield"] = _superficie(C, ruido=0.05)
    t.to_csv(plano, index=False)
    capsys.readouterr()
    assert pe.executar(["analisar", str(plano), "--fatores", fatores, "--resposta", "yield"]) == 0
    saida = capsys.readouterr().out
    assert "stationary point (maximum)" in saida and "temp = 4" in saida
    assert pe.executar(["analisar", str(plano), "--fatores", "temp:60:20", "--resposta", "yield"]) == 2
