"""LOD/LOQ de calibracao multivariada (Allegrini & Olivieri 2014) contra duas referencias independentes da
implementacao: o LOD univariado classico (caso de 1 variavel) e a dispersao de brancos simulados."""
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci.chemometric_stats import regression_figures_of_merit

LAMBDA = np.linspace(0.0, 1.0, 40)
ANALITO = np.exp(-((LAMBDA - 0.35) / 0.08) ** 2)
INTERFERENTE = np.exp(-((LAMBDA - 0.55) / 0.12) ** 2)


def _replicas(x_sem_ruido, sigma, rng, n=3):
    return [x + rng.normal(0.0, sigma, (n, x.size)) for x in x_sem_ruido]


def _calibracao(rng, sigma=0.005, erro_ref=0.0, faixa=(0.0, 10.0), n=30):
    c = rng.uniform(*faixa, n)
    u = rng.uniform(0.0, 10.0, n)
    puro = np.outer(c, ANALITO) + np.outer(u, INTERFERENTE)
    X = puro + rng.normal(0.0, sigma, puro.shape)
    y = c + rng.normal(0.0, erro_ref, n)
    return X, y, PLSRegression(n_components=2, scale=False).fit(X, y), _replicas(puro, sigma, rng)


def test_uma_variavel_e_o_lod_univariado_classico():
    rng = np.random.default_rng(1)
    c = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
    x = (0.2 * c + rng.normal(0, 0.01, c.size))[:, None]
    modelo = PLSRegression(n_components=1, scale=False).fit(x, c)
    grupos = [np.array([[v], [v + 0.01], [v - 0.01]]) for v in x[:, 0]]
    # formula classica nao tem termo de concentracao: valor desprezivel para nao cair no RMSEC
    r = regression_figures_of_merit(modelo, x, grupos, y_cal=c, erro_referencia=1e-12)
    delta, b, n = 0.01, float(np.ravel(modelo.coef_)[0]), c.size
    h_branco = c.mean() ** 2 / np.sum((c - c.mean()) ** 2)
    esperado = 3.3 * delta * abs(b) * np.sqrt(1 + 1 / n + h_branco)     # formula classica da IUPAC
    assert r["lod_min"] == pytest.approx(esperado, rel=1e-9)
    assert r["loq"] == pytest.approx(r["lod"] * 10 / 3.3)


@pytest.mark.parametrize("erro_ref", [0.0, 0.2])
def test_contem_a_dispersao_de_brancos_simulados(erro_ref):
    """DP das predicoes de brancos, em calibracoes repetidas, fica entre LODmin/3,3 e LODmax/3,3."""
    preditos, baixos, altos = [], [], []
    rng = np.random.default_rng(7)
    for _ in range(400):
        X, y, modelo, reps = _calibracao(rng, erro_ref=erro_ref)
        r = regression_figures_of_merit(modelo, X, reps, y_cal=y, erro_referencia=erro_ref)
        branco = rng.uniform(0, 10) * INTERFERENTE + rng.normal(0, 0.005, LAMBDA.size)
        preditos.append(float(np.ravel(modelo.predict(branco[None, :]))[0]))
        baixos.append(r["lod_min"] / 3.3)
        altos.append(r["lod"] / 3.3)
    dp = np.std(preditos)
    assert 0.9 * np.mean(baixos) <= dp <= 1.1 * np.mean(altos), (np.mean(baixos), dp, np.mean(altos))


def test_erro_informado_aumenta_o_lod_e_sem_ele_usa_o_rmsec():
    X, y, modelo, reps = _calibracao(np.random.default_rng(2))
    sem = regression_figures_of_merit(modelo, X, reps, y_cal=y)
    com = regression_figures_of_merit(modelo, X, reps, y_cal=y, erro_referencia=0.5)
    assert com["lod"] > sem["lod"] > 0
    rmsec = np.sqrt(np.sum((y - np.ravel(modelo.predict(X))) ** 2) / (y.size - 2 - 1))
    assert sem["erro_concentracao_origem"] == "rmsec" and com["erro_concentracao_origem"] == "informado"
    assert sem["erro_concentracao_usado"] == pytest.approx(rmsec)
    assert com["erro_concentracao_usado"] == 0.5
    assert sem["lod_formula"] == "allegrini_olivieri" and sem["lod_min"] <= sem["lod"]


def test_replicas_nao_contam_como_amostras_novas():
    X, y, modelo, reps = _calibracao(np.random.default_rng(3))
    ind = np.repeat(np.arange(y.size), 3)
    triplo = regression_figures_of_merit(modelo, np.repeat(X, 3, axis=0), reps, y_cal=np.repeat(y, 3), grupos_cal=ind)
    simples = regression_figures_of_merit(modelo, X, reps, y_cal=y)
    assert triplo["lod"] == pytest.approx(simples["lod"])
    assert triplo["n_amostras_cal"] == y.size


def test_calibracao_longe_de_zero_tem_lod_maior():
    rng = np.random.default_rng(4)
    X, y, modelo, reps = _calibracao(rng)
    perto = regression_figures_of_merit(modelo, X, reps, y_cal=y)
    longe_d = _calibracao(rng, faixa=(50.0, 60.0))
    longe = regression_figures_of_merit(longe_d[2], longe_d[0], longe_d[3], y_cal=longe_d[1])
    assert longe["h0_min"] > 10 * perto["h0_min"]
    assert longe["lod"] > 2 * perto["lod"]


def test_sem_teores_de_calibracao_declara_que_e_so_ruido():
    X, _, modelo, reps = _calibracao(np.random.default_rng(5))
    r = regression_figures_of_merit(modelo, X, reps)
    assert r["lod_formula"] == "so_ruido"
    assert r["lod"] == pytest.approx(3.3 * r["delta_x_ruido"] / r["sensibilidade"])


# Tabela 1 do artigo (sistema simulado, secao "Simulated Data"): ruido no sinal, incerteza da concentracao,
# LODmin e LODmax publicados. As linhas com incerteza de concentracao 0,01 e sinal 0 ou 0,01 ficam de fora:
# os valores publicados nao escalam com a de 0,005 como a eq. 12 exige (ver docs/cientifico/metodo_lod.md).
@pytest.mark.parametrize("sx, sy, lod_min, lod_max", [
    (0.005, 0.0, 0.0067, 0.0069), (0.0, 0.005, 0.0033, 0.0052), (0.005, 0.005, 0.0075, 0.0086),
    (0.01, 0.0, 0.013, 0.014), (0.008, 0.001, 0.0106, 0.0108)])
def test_reproduz_a_tabela_1_do_artigo(sx, sy, lod_min, lod_max):
    j = np.arange(1, 101)
    puros = np.vstack([np.exp(-4 * np.log(2) * ((j - c) / 24) ** 2) for c in (50, 40, 20)])
    rng = np.random.default_rng(1)
    baixos, altos = [], []
    for _ in range(100):
        conc = rng.uniform(0, 1, (100, 3))
        limpo = conc @ puros
        X = limpo + rng.normal(0, sx, limpo.shape)
        y = conc[:, 0] + rng.normal(0, sy, 100)
        modelo = PLSRegression(3, scale=False).fit(X, y)
        reps = [x + rng.normal(0, max(sx, 1e-9), (3, 100)) for x in limpo]
        # sy=0 no artigo quer dizer sem incerteza: informa um valor desprezivel para nao cair no RMSEC
        r = regression_figures_of_merit(modelo, X, reps, y_cal=y, erro_referencia=max(sy, 1e-9))
        baixos.append(r["lod_min"])
        altos.append(r["lod"])
    assert np.mean(baixos) == pytest.approx(lod_min, rel=0.07)
    assert np.mean(altos) == pytest.approx(lod_max, rel=0.07)
