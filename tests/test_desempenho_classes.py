"""Sensibilidade e especificidade por amostra fisica (desempenho_classes.py).

Referencias independentes: `scipy.stats.binomtest(...).proportion_ci(method="wilson")` e contagem a mao. Fora da
suite (statsmodels nao e' dependencia): `statsmodels.stats.proportion.proportion_confint(method="wilson")` da' os
mesmos limites."""
import pandas as pd
import pytest
from scipy import stats

from guaraci import desempenho_classes as dc


def _tabela():
    # 3 amostras de "pura" (a 3a errada por maioria), 2 de "mix" (a 2a empatada)
    leituras = {"o1": ("pura", ["pura", "pura", "pura"]), "o2": ("pura", ["pura", "pura", "mix"]),
                "o3": ("pura", ["mix", "mix", "pura"]), "m1": ("mix", ["mix", "mix"]), "m2": ("mix", ["mix", "pura"])}
    return pd.DataFrame([(a, r, p) for a, (r, ps) in leituras.items() for p in ps], columns=["id", "real", "pred"])


def test_conta_amostras_por_maioria_e_empate_vai_contra_o_modelo():
    mix, pura = dc.avaliar_classes(_tabela(), "real", "pred", "id")
    assert (pura["vp"], pura["n_pos"], pura["vn"], pura["n_neg"]) == (2, 3, 1, 2)
    assert (mix["vp"], mix["n_pos"], mix["vn"], mix["n_neg"]) == (1, 2, 2, 3)
    assert pura["empates"] == mix["empates"] == 1


def test_intervalo_igual_ao_do_scipy():
    for r in dc.avaliar_classes(_tabela(), "real", "pred", "id"):
        for k, n, ic in ((r["vp"], r["n_pos"], r["ic_sensibilidade"]), (r["vn"], r["n_neg"], r["ic_especificidade"])):
            ref = stats.binomtest(k, n).proportion_ci(method="wilson")
            assert ic == pytest.approx((ref.low, ref.high), abs=1e-12)


def test_entrada_contraditoria_ou_vazia_e_recusada():
    t = _tabela()
    t.loc[0, "real"] = "mix"
    with pytest.raises(ValueError, match="classes reais diferentes"):
        dc.avaliar_classes(t, "real", "pred", "id")
    t = _tabela()
    t.loc[0, "pred"] = None
    with pytest.raises(ValueError, match="vazio"):
        dc.avaliar_classes(t, "real", "pred", "id")
    with pytest.raises(ValueError, match="nenhuma amostra"):
        dc.avaliar_classes(_tabela(), "real", "pred", "id", positiva="outra")


def test_comando_e_autenticacao_de_uma_classe(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    f = tmp_path / "c.csv"
    _tabela().to_csv(f, index=False, sep=";")
    base = [str(f), "--real", "real", "--pred", "pred", "--amostra", "id"]
    saida = tmp_path / "s.csv"
    assert dc.executar(base + ["--classe", "pura", "--saida", str(saida)]) == 0
    texto = capsys.readouterr().out
    assert "2/3 = 67 %" in texto and "fewer than 10 samples" in texto and "half its readings" in texto
    assert list(pd.read_csv(saida)["classe"]) == ["pura"]
    assert dc.executar(base[:-1] + ["nao_existe"]) == 2


def test_so_uma_classe_nao_inventa_especificidade(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    t = _tabela()
    f = tmp_path / "c.csv"
    t[t.real == "pura"].to_csv(f, index=False)
    assert dc.executar([str(f), "--real", "real", "--pred", "pred", "--amostra", "id"]) == 0
    assert "no specificity" in capsys.readouterr().out


def test_nomes_de_amostra_numericos_continuam_distintos(tmp_path, capsys):
    f = tmp_path / "c.csv"
    f.write_text("id,real,pred\n1,a,a\n01,a,b\n2,b,b\n", encoding="utf-8")
    assert dc.executar([str(f), "--real", "real", "--pred", "pred", "--amostra", "id"]) == 0
    assert "3 amostra(s)" in capsys.readouterr().out


def test_tela_do_menu_passa_os_campos_para_o_comando(monkeypatch):
    from guaraci import guaraci as g
    chamadas = []
    valores = {"tabela": "c.csv", "real": "r", "pred": "p", "amostra": "a", "classe": "", "saida": None}
    monkeypatch.setattr(g, "_formulario", lambda *a, **k: (0, valores))
    monkeypatch.setattr(g, "_pause", lambda: None)
    monkeypatch.setattr(dc, "executar", lambda args: chamadas.append(args) or 0)
    g._menu_sensibilidade()
    assert chamadas == [["c.csv", "--real", "r", "--pred", "p", "--amostra", "a"]]
