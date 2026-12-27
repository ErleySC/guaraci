"""Dois resultados que nao valiam (2026-12-26): T2 sempre zero com uma unica classe, e DD-SIMCA "respondendo"
sem nenhuma amostra de treino."""
import glob
import os

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

from guaraci import config_io, pipeline
from guaraci.idioma_relatorio import valor_resumo
from guaraci.pre_interpretacao import _leituras_outliers
from guaraci.predicao import predict_samples


def _dados(tmp_path, especies):
    rng = np.random.default_rng(7)
    wn = np.linspace(4000, 10000, 120)
    linhas = []
    for e, especie in enumerate(especies):
        base = np.exp(-((wn - 5200 - 1500 * e) / 300) ** 2) + 0.5
        for g in range(12):
            teor = float(1 + g % 6)
            amostra = base + 0.02 * teor * np.exp(-((wn - 7000) / 200) ** 2) + rng.normal(0, 0.02) * wn / 10000
            for _ in range(2):
                y = amostra + rng.normal(0, 0.002, wn.size)
                linhas.append([f"{especie}_{g:02d}", especie, teor, *y])
    caminho = tmp_path / "dados.csv"
    pd.DataFrame(linhas, columns=["grupo", "classe", "teor", *[f"{v:.1f}" for v in wn]]).to_csv(caminho,
                                                                                               index=False)
    return caminho, wn


def _rodar(tmp_path, especies, **extra):
    csv, wn = _dados(tmp_path, especies)
    ajustes = dict(modo_entrada="csv", arquivo_csv=str(csv), coluna_classe="classe", coluna_grupo="grupo",
                   coluna_concentracao="teor", pasta_saida=str(tmp_path / "saida"), n_permutacoes=20,
                   n_bootstrap_bca=20, n_bootstrap_vip=0, max_lvs=4, graficos=["outliers_t2q"])
    ajustes.update(extra)
    yaml_cfg = tmp_path / "config.yaml"
    yaml_cfg.write_text(yaml.safe_dump(ajustes, allow_unicode=True), encoding="utf-8")
    pipeline.executar(config_io.load_config(str(yaml_cfg)))
    achar = lambda nome: glob.glob(os.path.join(str(tmp_path / "saida"), "**", nome), recursive=True)  # noqa: E731
    return achar, wn


def test_uma_especie_mede_t2_na_pca_e_a_predicao_acusa_amostra_extrema(tmp_path):
    achar, wn = _rodar(tmp_path, ["especie_A"], objetivo="quantificacao", nivel="N3")

    tabela = pd.read_csv(achar("amostras_identificadores.csv")[0], sep=";", decimal=",")
    assert "PC1" in tabela.columns and "LV1" not in tabela.columns
    assert tabela["T2"].max() > 0
    assert "PCA, " in open(achar("resumo_modelo.txt")[0], encoding="utf-8").read()

    linhas = {"Total samples": 24, "N outliers T2": 0, "Espaco de T2/Q": "PCA, 2 PCs"}
    assert "modelo PCA" in _leituras_outliers(linhas, [], True)[0].titulo

    pacote = joblib.load(achar("modelo_plsda.joblib")[0])
    assert "t2q_pca" in pacote
    normal = np.asarray(pacote["t2q_pca"]["media"])
    extrema = normal + 40 * np.asarray(pacote["t2q_pca"]["cargas"])[0]   # longe, DENTRO do plano da PCA
    x = np.vstack([normal, extrema])
    # entrada ja' pre-processada: troca o preprocessador por identidade so' para montar o caso
    class _Identidade:
        def transform(self, X):
            return X
    pacote["preprocessador"] = _Identidade()
    saida = predict_samples(pacote, x, pacote["wavenumbers"])
    assert saida["T2"].iloc[0] == pytest.approx(0, abs=1e-6)
    assert saida["T2"].iloc[1] > saida["T2_ucl"].iloc[1]
    assert not saida["aceito"].iloc[1]


def test_duas_especies_continuam_no_espaco_pls(tmp_path):
    achar, _ = _rodar(tmp_path, ["especie_A", "especie_B"], objetivo="quantificacao", nivel="N3")

    tabela = pd.read_csv(achar("amostras_identificadores.csv")[0], sep=";", decimal=",")
    assert "LV1" in tabela.columns
    assert "t2q_pca" not in joblib.load(achar("modelo_plsda.joblib")[0])


def test_ddsimca_sem_amostra_pura_nao_classifica_ninguem(tmp_path):
    achar, _ = _rodar(tmp_path, ["especie_A", "especie_B"], objetivo="classificacao", nivel="N2",
                      modo_ddsimca="puros")

    resumo = open(achar("resumo_modelo.txt")[0], encoding="utf-8").read()
    assert "NAO calibrado" in resumo
    assert "n_desconhecidos" not in resumo and "DD-SIMCA: desconhecidas" not in resumo


def test_texto_do_ddsimca_nao_calibrado_em_ingles():
    texto = valor_resumo("NAO calibrado: " + pipeline._motivo_ddsimca_sem_modelo("puros"), lang="en")
    assert texto.startswith("NOT calibrated: no class has enough pure samples")
