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
    r = regression_figures_of_merit(modelo, x, grupos, y_cal=c)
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


def test_erro_da_referencia_aumenta_o_lod_e_zero_o_omite():
    X, y, modelo, reps = _calibracao(np.random.default_rng(2))
    sem = regression_figures_of_merit(modelo, X, reps, y_cal=y)
    com = regression_figures_of_merit(modelo, X, reps, y_cal=y, erro_referencia=0.5)
    assert com["lod"] > sem["lod"] > 0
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
