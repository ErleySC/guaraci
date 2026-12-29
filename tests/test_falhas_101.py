"""Falhas achadas no teste da 1.0.1: modelo de um material sem teor na predicao, numeros fabricados no resumo, notas de
metodos que nao rodaram, RPD/LOD otimistas, virgula decimal, `guaraci prever` e a demonstracao."""
import glob

import numpy as np
import pandas as pd
import pytest

from guaraci import dados_io, predicao, prever_cli, resultados_io
from guaraci.config import Config
from tests._resumo import canonico

WN = np.linspace(4000, 9000, 200)


def _g(c, largura):
    return np.exp(-((WN - c) / largura) ** 2)


def _dados(semente, n, sinal=True):
    r = np.random.default_rng(semente)
    linhas = []
    for k in range(n):
        teor = float(r.uniform(1, 15))
        corpo = (_g(5200, 300) + .6 * _g(7600, 400)) * (1 + r.normal(0, .01)) + (0.012 * teor * _g(6900, 180) if sinal else 0)
        for _ in range(3):
            linhas.append(["ClasseA", round(teor, 3), f"M{k:03d}", *(corpo + r.normal(0, .001, WN.size) + r.normal(0, .002))])
    return pd.DataFrame(linhas, columns=["classe", "teor", "amostra_id", *[f"{v:.3f}" for v in WN]])


def _treinar(pasta, sinal):
    from guaraci import pipeline
    _dados(1, 30, sinal).to_csv(pasta / "treino.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.chdir(pasta)
    try:
        pipeline.executar(Config(mode="csv", csv_file=str(pasta / "treino.csv"), class_column="classe", conc_column="teor",
                                 group_column="amostra_id", objective="quantificacao", output_root_folder=str(pasta / "o"),
                                 n_permutations=3, show_plots=False))
    finally:
        mp.undo()
    return (glob.glob(str(pasta / "o" / "**" / "modelo_plsda.joblib"), recursive=True)[0],
            canonico(next((pasta / "o").rglob("resumo_modelo.txt"))),
            next((pasta / "o").rglob("model_card.md")).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bom(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("um")
    return (pasta, *_treinar(pasta, True))


@pytest.fixture(scope="module")
def sem_sinal(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("ruim")
    return (pasta, *_treinar(pasta, False))


def test_um_material_o_resumo_nao_tem_bloco_de_classificacao(bom):
    _, _, resumo, card = bom
    for proibido in ("PLS-DA Model Summary", "Accuracy", "R2X", "R2Y", "Q2  ", "Acc ClasseA", "Kappa", "CV-ANOVA", "SHAP",
                     "Benchmark hyperparameters", "classe_unica: Only"):
        assert proibido not in resumo, proibido
    assert "PLS-R Model Summary" in resumo and "N3" in resumo and "RMSEP" in resumo
    assert "R2X" not in card and "SHAP" not in card and "PLS-R" in card
    assert "CRITIC" not in card.upper().split("##")[1]


def test_um_material_prever_pelo_comando_devolve_o_teor(bom, tmp_path, monkeypatch, capsys):
    _, modelo, _, _ = bom
    novas = _dados(2, 6)
    novas.drop(columns="amostra_id").to_csv(tmp_path / "novas.csv", index=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(predicao, "_verificar_manifesto", lambda c: open(c, "rb").read())   # HOME isolado: outra chave
    assert prever_cli.executar([modelo, "novas.csv"]) == 0
    saida = pd.read_csv("predicao_resultados.csv", sep=";", decimal=",")
    assert np.abs(saida["teor_estimado"] - novas["teor"]).max() < 1.0
    assert "18" in capsys.readouterr().out


def test_prever_recusa_modelo_sem_manifesto(tmp_path, capsys):
    (tmp_path / "x.joblib").write_bytes(b"nada")
    assert prever_cli.executar([str(tmp_path / "x.joblib"), "novas.csv"]) == 1
    assert "manifest" in capsys.readouterr().err


def test_sem_sinal_o_lod_nao_e_um_numero_e_o_rpd_do_teste_vem_primeiro(sem_sinal):
    _, modelo, resumo, card = sem_sinal
    assert "not estimable" in resumo.lower() or "nao estimavel" in resumo
    linha = next(x for x in resumo.splitlines() if x.strip().startswith("LOD .."))
    assert linha.split(":")[1].strip() == "n/a"
    assert resumo.index("RPD (holdout)") < resumo.index("RPD .......")
    assert "estim" in card
    import joblib
    info = joblib.load(modelo)["regressao_por_especie"]["ClasseA"]
    assert info["lod"] is None and info["loq"] is None


def test_lod_so_e_anulado_abaixo_do_corte():
    fom = {"lod": 1.0, "loq": 3.0, "sensibilidade": 2.0}
    assert resultados_io.sem_lod_em_modelo_fraco(fom, 0.9) is fom
    assert resultados_io.sem_lod_em_modelo_fraco(fom, float("nan")) is fom
    ruim = resultados_io.sem_lod_em_modelo_fraco(fom, 0.1)
    assert np.isnan(ruim["lod"]) and np.isnan(ruim["loq"]) and ruim["sensibilidade"] == 2.0


def test_csv_separado_por_virgula_com_teor_entre_aspas(tmp_path):
    df = _dados(3, 4)
    df["teor"] = [f"{v:.2f}".replace(".", ",") for v in df["teor"]]
    df.to_csv(tmp_path / "q.csv", index=False)
    conc = dados_io.load_csv_com_grupos(str(tmp_path / "q.csv"), "classe", "teor", "amostra_id")[3]
    assert conc.dtype == float and 1 <= conc.min() <= conc.max() <= 15


def test_demonstracao_nao_abre_com_alerta_critico():
    from guaraci.auditoria_delineamento import check_class_session_confounding, check_unidade_independente
    cfg = Config(mode="sintetico", synthetic_scenario="demonstracao", level="N2", n_per_class=15,
                 n_synthetic_points=200, synthetic_adulterants=("S", "M", "A"))
    *_, rotulos, _conc, mae = dados_io.generate_synthetic_data(cfg)
    assert check_unidade_independente(rotulos, mae).severidade == "ok"
    assert check_class_session_confounding(rotulos, mae).severidade == "ok"
    assert {dados_io.adulterant_from_mae_id(m) for m in mae} - {None} != set()
