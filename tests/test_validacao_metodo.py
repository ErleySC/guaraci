"""Validacao por nivel (validacao_metodo.py).

Referencias independentes: `scipy.stats.f_oneway` (razao entre os quadrados medios) e
`scipy.stats.binomtest(...).proportion_ci(method="wilson")`. Fora da suite (statsmodels nao e'
dependencia): num delineamento balanceado, s_r e s_ip coincidem com o REML ate' a 5a casa; num desbalanceado os
estimadores diferem (s_ip 0,72 pela ANOVA contra 0,68 pelo REML no caso testado)."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from guaraci import validacao_metodo as vm


def _uma_amostra(k=4, n=5, s_entre=0.6, s_dentro=0.3, semente=3):
    rng = np.random.default_rng(semente)
    grupos = [10 + rng.normal(0, s_entre) + rng.normal(0, s_dentro, n) for _ in range(k)]
    y = np.concatenate(grupos)
    return grupos, y, ["A"] * y.size, np.repeat(np.arange(k), n)


def test_componentes_batem_com_a_anova_de_um_fator():
    grupos, y, a, s = _uma_amostra()
    r = vm.componentes_de_precisao(y, a, s)
    msw = np.mean([g.var(ddof=1) for g in grupos])
    msb = msw * stats.f_oneway(*grupos).statistic
    assert r["s_r"] == pytest.approx(np.sqrt(msw))
    assert r["s_ip"] == pytest.approx(np.sqrt(msw + max(0.0, (msb - msw) / 5)))


def test_amostras_diferentes_nao_contam_como_imprecisao():
    _, y, _a, s = _uma_amostra()
    dobro = vm.componentes_de_precisao(np.r_[y, y + 100], ["A"] * y.size + ["B"] * y.size, np.r_[s, s])
    so = vm.componentes_de_precisao(y, ["A"] * y.size, s)
    assert (dobro["s_r"], dobro["s_ip"]) == pytest.approx((so["s_r"], so["s_ip"]))


def test_sem_replica_ou_sem_sessao_nao_inventa():
    assert vm.componentes_de_precisao([1, 2], ["A", "A"], [1, 2])["s_r"] is None
    assert vm.componentes_de_precisao([1, 2], ["A", "A"], [1, 1])["s_ip"] is None


@pytest.mark.parametrize("k,n", [(0, 5), (3, 10), (10, 10), (17, 40)])
def test_wilson_igual_ao_scipy(k, n):
    ref = stats.binomtest(k, n).proportion_ci(method="wilson")
    assert vm.intervalo_wilson(k, n) == pytest.approx((ref.low, ref.high), abs=1e-12)


def _tabela():
    linhas = []
    for nivel, desvio in ((0.0, 0.1), (5.0, 0.8)):
        for a in range(4):
            for dia in (1, 2):
                for rep in (0, 1):
                    linhas.append((f"N{nivel:.0f}-{a}", nivel, nivel + desvio + 0.05 * rep + 0.02 * dia + 0.01 * a, dia))
    return pd.DataFrame(linhas, columns=["amostra", "ref", "pred", "dia"])


def test_por_nivel_usa_a_amostra_como_unidade():
    zero, cinco = vm.avaliar(_tabela(), "ref", "pred", "amostra", "dia", limite=1.0)
    assert zero["n_amostras"] == 4 and zero["n_leituras"] == 16
    assert zero["recuperacao"] is None and zero["acima"] == 0 and cinco["acima"] == 4
    assert cinco["vies"] == pytest.approx(0.8 + 0.025 + 0.03 + 0.015)
    assert cinco["erro_total"] == pytest.approx(np.hypot(cinco["vies"], cinco["s_ip"]))


def test_referencia_contraditoria_e_recusada():
    t = _tabela()
    t.loc[0, "ref"] = 3.0
    with pytest.raises(ValueError, match="referencia diferentes"):
        vm.avaliar(t, "ref", "pred", "amostra")


def test_comando_julga_so_pelo_criterio_declarado(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    f = tmp_path / "v.csv"
    _tabela().to_csv(f, index=False)
    base = [str(f), "--ref", "ref", "--pred", "pred", "--amostra", "amostra", "--sessao", "dia"]
    assert vm.executar(base) == 0 and "does not judge" in capsys.readouterr().out
    assert vm.executar(base + ["--aceite-vies", "0.5"]) == 1
    assert "bias @ 5" in capsys.readouterr().out
    saida = tmp_path / "t.csv"
    assert vm.executar(base + ["--aceite-vies", "2", "--saida", str(saida), "--limite-deteccao", "1"]) == 0
    assert len(pd.read_csv(saida)) == 2
    assert vm.executar(base[:-1] + ["nao_existe"]) == 2
