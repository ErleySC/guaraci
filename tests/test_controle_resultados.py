"""Vies, inclinacao e cartas (controle_resultados.py), contra referencias independentes:
`scipy.stats.ttest_1samp` e `linregress` para os testes; `scipy.signal.lfilter` para a recursao do EWMA; o CUSUM
contra a sua forma fechada (maximo das somas de sufixo)."""
import numpy as np
import pytest
from scipy import signal, stats

from guaraci import controle_resultados as cr

RNG = np.random.default_rng(7)
Y = RNG.uniform(5, 20, 25)
P = 0.3 + 1.02 * Y + RNG.normal(0, 0.4, 25)


def test_vies_igual_ao_teste_t_de_uma_amostra():
    r = cr.vies_e_inclinacao(Y, P)
    ref = stats.ttest_1samp(P - Y, 0.0)
    ic = ref.confidence_interval()
    assert r["p_vies"] == pytest.approx(ref.pvalue, rel=1e-10)
    assert r["ic_vies"] == pytest.approx((ic.low, ic.high), rel=1e-10)
    assert r["sep"] == pytest.approx(np.std(P - Y, ddof=1))


def test_inclinacao_igual_ao_linregress():
    r = cr.vies_e_inclinacao(Y, P)
    ref = stats.linregress(P, Y)
    assert (r["inclinacao"], r["intercepto"]) == pytest.approx((ref.slope, ref.intercept), rel=1e-10)
    t = (ref.slope - 1) / ref.stderr
    assert r["p_inclinacao"] == pytest.approx(2 * stats.t.sf(abs(t), 23), rel=1e-10)


def test_poder_do_vies_detectavel():
    """O menor vies informado e' detectado em cerca de 80 % de repeticoes simuladas."""
    n, sep = 20, 0.5
    delta = cr.vies_e_inclinacao(np.zeros(n), sep * stats.zscore(np.arange(n), ddof=1))["vies_detectavel"]
    rng = np.random.default_rng(1)
    d = rng.normal(delta, sep, (20000, n))
    poder = np.mean(stats.ttest_1samp(d, 0.0, axis=1).pvalue < 0.05)
    assert 0.77 < poder < 0.83


def test_ewma_e_cusum():
    d = RNG.normal(0.2, 1.0, 40)
    ewma = cr.carta_ewma(d, 1.0, lam=0.2)
    assert ewma["z"] == pytest.approx(signal.lfilter([0.2], [1, -0.8], d))
    assert ewma["lsc"][0] == pytest.approx(3 * 0.2)            # no primeiro ponto, L * lambda * sigma
    cusum = cr.carta_cusum(d, 1.0)
    for i in range(d.size):
        assert cusum["alto"][i] == pytest.approx(max(0.0, max((d[j:i + 1] - 0.5).sum() for j in range(i + 1))))
        assert cusum["baixo"][i] == pytest.approx(max(0.0, max((-d[j:i + 1] - 0.5).sum() for j in range(i + 1))))


def test_entradas_recusadas():
    with pytest.raises(ValueError):
        cr.vies_e_inclinacao([1, 2], [1, 2])
    with pytest.raises(ValueError):
        cr.vies_e_inclinacao([1, 2, np.nan], [1, 2, 3])
    with pytest.raises(ValueError):
        cr.carta_cusum([1.0], 0.0)


def _csv(tmp_path, linhas):
    f = tmp_path / "c.csv"
    f.write_text("amostra;ref;pred\n" + "".join(linhas), encoding="utf-8")
    return str(f)


def test_comando_alerta_vies_com_virgula_decimal_e_replicas(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    linhas = [f"A{i};{str(v).replace('.', ',')};{str(round(v + 0.8 + 0.1 * (-1) ** i, 3)).replace('.', ',')}\n"
              for i in range(10) for v in [5 + i] for _ in range(2)]
    fig = tmp_path / "c.png"
    rc = cr.executar([_csv(tmp_path, linhas), "--ref", "ref", "--pred", "pred", "--amostra", "amostra",
                      "--sep", "0.3", "--figura", str(fig)])
    saida = capsys.readouterr().out
    assert rc == 1 and "10 amostra(s)" in saida and "ha' vies" in saida and "CUSUM: primeiro alarme" in saida
    assert fig.stat().st_size > 10000


def test_sem_sep_nao_desenha_carta(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    linhas = [f"A{i};{i};{i + 0.1 * (-1) ** i}\n" for i in range(8)]
    assert cr.executar([_csv(tmp_path, linhas), "--ref", "ref", "--pred", "pred"]) == 0
    saida = capsys.readouterr().out
    assert "control charts: not drawn" in saida and "no bias detected" in saida
    assert cr.executar([_csv(tmp_path, linhas), "--ref", "x", "--pred", "pred"]) == 2


def test_tela_do_menu_passa_os_campos_para_o_comando(monkeypatch):
    from guaraci import guaraci as g
    chamadas = []
    valores = {"tabela": "c.csv", "ref": "r", "pred": "p", "amostra": "", "ordem": "", "sep": 0.4, "figura": None}
    monkeypatch.setattr(g, "_formulario", lambda *a, **k: (0, valores))
    monkeypatch.setattr(g, "_pause", lambda: None)
    monkeypatch.setattr(cr, "executar", lambda args: chamadas.append(args) or 0)
    g._menu_vies()
    assert chamadas == [["c.csv", "--ref", "r", "--pred", "p", "--sep", "0.4"]]


@pytest.mark.parametrize("semente", [0, 1, 2, 3])
def test_elipse_conjunta_contra_modelos_aninhados(semente):
    """A referencia independente e' o F de modelos aninhados: residuos do modelo preso em predito = referencia
    contra os do ajuste livre (`np.polyfit`). Nao usa a forma quadratica da elipse."""
    rng = np.random.default_rng(semente)
    x = rng.uniform(1, 15, 20)
    y = 0.3 * semente + (1 - 0.02 * semente) * x + rng.normal(0, 0.3, 20)
    conj = cr.regiao_conjunta(x, y)
    livre = float(np.sum((y - np.polyval(np.polyfit(x, y, 1), x)) ** 2))
    preso = float(np.sum((y - x) ** 2))
    f = ((preso - livre) / 2) / (livre / 18)
    assert conj["F"] == pytest.approx(f, rel=1e-9)
    assert conj["p"] == pytest.approx(stats.f.sf(f, 2, 18), rel=1e-8)


def test_elipse_pega_erro_proporcional_e_fixo_que_se_cancelam():
    """Vies medio zero (os dois erros se compensam), mas o ponto (0, 1) fica fora da elipse."""
    x = np.linspace(1, 15, 30)
    y = 1.6 + 0.8 * x + np.random.default_rng(5).normal(0, 0.1, 30)
    r = cr.vies_e_inclinacao(x, y)
    assert abs(r["vies"]) < 0.1 and r["p_vies"] > 0.05
    assert r["conjunta"]["p"] < 1e-6
    assert cr.regiao_conjunta(np.ones(10), y[:10]) is None


def _rejeicoes(gera, n=30, repeticoes=600):
    """Fracao das simulacoes em que cada regra acusa, para um gerador (rng, n) -> (referencia, predito)."""
    rng = np.random.default_rng(11)
    conta = np.zeros(3)
    for _ in range(repeticoes):
        r = cr.vies_e_inclinacao(*gera(rng, n))
        ver = cr.veredito_conjunto(r)
        conta += [r["conjunta"]["p"] < 0.05, ver == "erro", r["p_vies"] < 0.05 or ver == "erro"]
    return conta / repeticoes


def _encolhido(rng, n):       # referencia = predito + erro: o que um modelo calibrado com ruido entrega
    p = rng.normal(10, 3 * np.sqrt(0.8), n)
    return p + rng.normal(0, 3 * np.sqrt(0.2), n), p


def _ruidoso(rng, n):         # predito = teor + erro, sem encolher
    y = rng.normal(10, 3, n)
    return y, y + rng.normal(0, 1.2, n)


def _deslocado(rng, n):
    y, p = _ruidoso(rng, n)
    return y, p + 1.0


@pytest.mark.parametrize("modelo_bom", [_encolhido, _ruidoso])
def test_modelo_sem_erro_sistematico_nao_dispara_alerta(modelo_bom):
    _classica, erro, alerta = _rejeicoes(modelo_bom)
    assert erro < 0.08 and alerta < 0.10


def test_so_a_elipse_classica_reprova_o_modelo_encolhido():
    """O motivo de cruzar as duas regioes: a EJCR sozinha acusa o modelo encolhido na maioria das vezes."""
    assert _rejeicoes(_encolhido)[0] > 0.5


def test_vies_simulado_continua_sendo_pego():
    assert _rejeicoes(_deslocado)[2] > 0.95


def test_so_um_lado_vira_atencao_e_nao_alerta(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    y, p = _encolhido(np.random.default_rng(3), 200)
    linhas = [f"A{i};{a:.5f};{b:.5f}\n" for i, (a, b) in enumerate(zip(y, p))]
    assert cr.executar([_csv(tmp_path, linhas), "--ref", "ref", "--pred", "pred"]) == 0
    saida = capsys.readouterr().out
    assert "[WARNING] only the predicted vs reference test rejects" in saida and "[ALERT]" not in saida


def test_um_so_teor_nao_inventa_reta():
    r = cr.vies_e_inclinacao([5.0] * 6, [5.1, 5.2, 5.0, 5.15, 5.05, 5.1])
    assert r["inclinacao"] is None and r["conjunta"] is None and r["conjunta_inversa"] is None
    assert cr.veredito_conjunto(r) == "sem"
