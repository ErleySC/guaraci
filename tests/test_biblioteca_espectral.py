"""Busca em biblioteca (biblioteca_espectral.py), com dados sinteticos.

Referencia independente para a semelhanca: `scipy.spatial.distance.correlation` (1 - Pearson)."""
import numpy as np
import pandas as pd
import pytest
from scipy.signal import savgol_filter
from scipy.spatial.distance import correlation

from guaraci import biblioteca_espectral as be

X = np.linspace(400, 1800, 300)


def _material(centros, rng, n):
    base = sum(np.exp(-((X - c) / 25.0) ** 2) for c in centros)
    return [base * rng.uniform(0.8, 1.2) + rng.uniform(0, 0.3) + rng.normal(0, 0.005, X.size) for _ in range(n)]


def _biblioteca(n=4, semente=0):
    rng = np.random.default_rng(semente)
    materiais = {"A": (600, 1000), "B": (800, 1500), "C": (700, 1200, 1700)}
    linhas, nomes = [], []
    for nome, centros in materiais.items():
        linhas += _material(centros, rng, n)
        nomes += [nome] * n
    return np.array(linhas), np.array(nomes), rng


def test_semelhanca_e_a_correlacao_de_pearson():
    M, _, _ = _biblioteca()
    S = be.semelhanca(be.preparar(M[:2]), be.preparar(M))
    D = savgol_filter(M, 11, 2, deriv=1, axis=1)
    D = (D - D.mean(1, keepdims=True)) / D.std(1, keepdims=True)
    for j in range(len(M)):
        assert S[1, j] == pytest.approx(1 - correlation(D[1], D[j]), abs=1e-10)


def test_reconhece_o_presente_e_recusa_o_ausente():
    M, nomes, rng = _biblioteca()
    P = be.preparar(M)
    aval = be.avaliar_biblioteca(P, nomes)
    assert aval["reconhecidos"] >= 0.9 and aval["falsos_conhecidos"] == 0.0
    presente, ausente = be.identificar(be.preparar(np.array(_material((800, 1500), rng, 1)
                                                            + _material((500, 1350), rng, 1))),
                                       P, nomes, aval["limite"])
    assert presente["aceito"] is True and presente["candidatos"][0][0] == "B"
    assert ausente["aceito"] is False


def test_biblioteca_com_materiais_iguais_confessa_o_falso_conhecido():
    rng = np.random.default_rng(1)
    M = np.array(_material((600,), rng, 4) + _material((600,), rng, 4))
    aval = be.avaliar_biblioteca(be.preparar(M), np.array(["X"] * 4 + ["Y"] * 4))
    assert aval["falsos_conhecidos"] > 0.5


def test_sem_replica_nao_ha_limite_nem_aceitacao():
    M, nomes, _ = _biblioteca(n=1)
    aval = be.avaliar_biblioteca(be.preparar(M), nomes)
    assert aval["limite"] is None
    assert be.identificar(be.preparar(M[:1]), be.preparar(M), nomes, None)[0]["aceito"] is None


def _csv(caminho, M, nomes, eixo=X):
    t = pd.DataFrame(M, columns=[f"{v:.3f}" for v in eixo])
    t.insert(0, "material", nomes)
    t.to_csv(caminho, index=False)
    return str(caminho)


def test_comando_interpola_e_recusa_faixa_curta(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    M, nomes, rng = _biblioteca()
    lib = _csv(tmp_path / "lib.csv", M, nomes)
    fino = np.linspace(400, 1800, 700)
    am = _csv(tmp_path / "am.csv", np.stack([np.interp(fino, X, M[0])]), ["?"], fino)
    saida = tmp_path / "r.csv"
    assert be.executar([lib, am, "--material", "material", "--saida", str(saida)]) == 0
    texto = capsys.readouterr().out
    assert "resembles A" in texto and "interpolated" in texto and "ABSENT compound" in texto
    assert pd.read_csv(saida).loc[0, "material_1"] == "A"
    curto = _csv(tmp_path / "curto.csv", M[:1, :100], ["?"], X[:100])
    assert be.executar([lib, curto, "--material", "material"]) == 2
