"""Teor de amostra nova pelo modelo da classe prevista (tela 3.3), com o erro herdado da classe exposto.

Dados sinteticos: tres especies (A e B quase iguais, para o classificador errar), adulterante com sensibilidade propria
por especie, grupo por amostra fisica. As amostras de predicao sao fisicas NOVAS, fora do treino."""
import glob

import numpy as np
import pandas as pd
import pytest

from guaraci import guaraci as g
from guaraci import predicao as P
from guaraci.config import Config

WN = np.linspace(4000, 9000, 200)


def _g(centro, largura):
    return np.exp(-((WN - centro) / largura) ** 2)


ESPECIE = {"A": _g(5200, 300) + 0.6 * _g(7600, 400),
           "B": _g(5200, 300) + 0.6 * _g(7600, 400) + 0.05 * _g(4600, 200),
           "C": _g(5900, 250) + 0.9 * _g(8300, 300)}
SENS = {"A": 0.012, "B": 0.006, "C": 0.010}


def _gerar(semente, n):
    rng = np.random.default_rng(semente)
    linhas = []
    for e, base in ESPECIE.items():
        for k in range(n):
            teor = 0.0 if k % 5 == 0 else float(rng.uniform(1, 30))
            corpo = (base * (1 + rng.normal(0, 0.03)) + rng.normal(0, 0.02) * _g(4600, 200)
                     + SENS[e] * teor * _g(6900, 180))
            for _ in range(2):
                y = corpo + rng.normal(0, 0.002, WN.size) + rng.normal(0, 0.003)
                linhas.append([e, teor, f"{e}{k:03d}", *y])
    return pd.DataFrame(linhas, columns=["classe", "teor", "amostra_id", *[f"{v:.3f}" for v in WN]])


@pytest.fixture(scope="module")
def rodada(tmp_path_factory):
    """Treina uma quantificacao de verdade e devolve (pasta, caminho do modelo, pacote)."""
    from guaraci import pipeline
    pasta = tmp_path_factory.mktemp("teor")
    _gerar(7, 30).to_csv(pasta / "treino.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.chdir(pasta)
    try:
        pipeline.executar(Config(mode="csv", csv_file=str(pasta / "treino.csv"), class_column="classe",
                                 conc_column="teor", group_column="amostra_id", objective="quantificacao"))
    finally:
        mp.undo()
    modelo = glob.glob(str(pasta / "**" / "modelo_plsda.joblib"), recursive=True)[0]
    return pasta, modelo, P.load_model(modelo, confiar=True)


def _prever(pkg, df_novo, tmp_path):
    df_novo.drop(columns=["amostra_id"]).to_csv(tmp_path / "novas.csv", index=False)
    X, wn, meta = P.load_prediction_csv(str(tmp_path / "novas.csv"))
    return P.quantificar_por_classe(pkg, X, wn, P.predict_samples(pkg, X, wn)), meta


def test_pacote_guarda_faixa_de_teor_e_erro_de_classe(rodada):
    _, _, pkg = rodada
    assert not pkg.get("identification_ensemble")   # ids de grupo "A000" nao viram adulterante
    for info in pkg["regressao_por_especie"].values():
        assert info["teor_min"] <= 0.0 < info["teor_max"] <= 30.0
    erro = pkg["erro_de_classe_no_treino"]
    assert sum(e["n"] for e in erro.values()) > 0
    assert 0 < sum(e["n_errada"] for e in erro.values()) < sum(e["n"] for e in erro.values())


def test_teor_de_amostras_fora_do_treino_e_o_erro_herdado_da_classe(rodada, tmp_path):
    _, _, pkg = rodada
    df, meta = _prever(pkg, _gerar(1234, 20), tmp_path)
    resumo = P.resumir_erro_herdado(df, meta["classe"], meta["teor"])
    assert resumo["n_classe_errada"] > 0
    assert resumo["n_teor"] == len(df)
    # classe certa: o teor presta; classe errada: o erro e' muito maior -- e e' isso que a tela mostra separado
    assert resumo["rmse_classe_certa"] < 2.0
    assert resumo["rmse_classe_errada"] > 3 * resumo["rmse_classe_certa"]
    assert set(df["teor_classe_usada"]) <= {"A", "B", "C"}
    assert (df["teor_se_outra_classe"].str.count(":") == 2).all()
    assert df["classe_errada_no_treino"].str.match(r"\d+ de \d+$").all()


def test_espectro_saturado_ou_fora_do_treino_e_classe_sem_modelo_nao_recebem_teor(rodada, tmp_path):
    _, _, pkg = rodada
    df, _ = _prever(pkg, _gerar(5, 2), tmp_path)
    X, wn, _ = P.load_prediction_csv(str(tmp_path / "novas.csv"))
    base = P.predict_samples(pkg, X, wn)
    base["saturado"] = False
    base["sinal_fora_do_treino"] = ""
    base.loc[0, "saturado"] = True
    base.loc[1, "sinal_fora_do_treino"] = "sinal alto"
    sem_a = dict(pkg, regressao_por_especie={k: v for k, v in pkg["regressao_por_especie"].items()
                                             if k != base.loc[2, "classe_pred"]})
    out = P.quantificar_por_classe(sem_a, X, wn, base)
    assert list(out["quantificacao_motivo_bloqueio"][:3]) == [
        "espectro_saturado", "sinal_fora_do_treino", "sem_modelo_de_regressao_para_especie"]
    assert out["teor_estimado"][:3].isna().all()


def test_pacote_sem_regressao_volta_igual_e_sem_referencia_nao_ha_resumo():
    df = pd.DataFrame({"classe_pred": ["A"]})
    assert P.quantificar_por_classe({}, np.zeros((1, 2)), np.array([1.0, 2.0]), df) is df
    assert P.resumir_erro_herdado(df, [None], [None]) is None
    assert P.resumir_erro_herdado(pd.DataFrame({"x": [1]}), ["A"], [1.0]) is None


def test_com_ensemble_vale_o_bloqueio_do_fluxo_cego_validado_ou_nao(rodada, tmp_path):
    from guaraci.identificacao import CoverageStatus
    _, _, pkg = rodada
    df, _ = _prever(pkg, _gerar(5, 2), tmp_path)
    X, wn, _ = P.load_prediction_csv(str(tmp_path / "novas.csv"))
    cego = P.predict_samples(pkg, X, wn).assign(classe_identificada=None, teor_estimado=None)
    for status in (CoverageStatus.NOT_VALIDATED_N1, CoverageStatus.VALIDATED):
        com = dict(pkg, identification_ensemble={("A", "x"): {"cobertura_status": status}})
        assert P.quantificar_por_classe(com, X, wn, cego) is cego


def _escrever_dx(caminho, titulo, y):
    pontos = "\n".join(f"{x:.3f}, {v:.6f}" for x, v in zip(WN, y))
    caminho.write_text(f"##TITLE={titulo}\n##JCAMP-DX=4.24\n##XFACTOR=1\n##YFACTOR=1\n##NPOINTS={WN.size}\n"
                       f"##XYPOINTS=(XY..XY)\n{pontos}\n##END=\n", encoding="ascii")


def test_pasta_dx_le_referencia_do_titulo_e_avisa_arquivo_ruim(tmp_path):
    y = ESPECIE["A"]
    _escrever_dx(tmp_path / "s1.dx", "ESB-03-01-2099_T1", y)
    _escrever_dx(tmp_path / "s2.dx", "qualquer nome", y)
    (tmp_path / "ruim.dx").write_text("##TITLE=x\n##END=\n", encoding="ascii")
    lotes, ignorados = P.carregar_pasta_predicao(str(tmp_path))
    assert [n for n, _ in ignorados] == ["ruim.dx"]
    (X, wn, meta), = lotes
    assert X.shape == (2, WN.size) and wn.size == WN.size
    assert list(meta["arquivo"]) == ["s1.dx", "s2.dx"]
    assert meta.loc[0, "teor_referencia"] == 0.0 and meta.loc[0, "classe_referencia"]
    assert pd.isna(meta.loc[1, "teor_referencia"])


def test_pasta_dx_com_unidades_misturadas_e_recusada_como_no_treino(tmp_path):
    for nome, unidade in (("a.dx", "ABSORBANCE"), ("b.dx", "TRANSMITTANCE")):
        _escrever_dx(tmp_path / nome, nome, ESPECIE["A"])
        texto = (tmp_path / nome).read_text(encoding="ascii")
        (tmp_path / nome).write_text(texto.replace("##XFACTOR", f"##YUNITS={unidade}\n##XFACTOR"), encoding="ascii")
    with pytest.raises(ValueError, match="misturam unidades"):
        P.carregar_pasta_predicao(str(tmp_path))


def test_pasta_sem_espectro_ou_so_com_arquivo_ruim_e_recusada(tmp_path):
    with pytest.raises(ValueError, match="Nenhum espectro"):
        P.carregar_pasta_predicao(str(tmp_path))
    (tmp_path / "ruim.dx").write_text("##END=\n", encoding="ascii")
    with pytest.raises(ValueError, match="Nenhum arquivo"):
        P.carregar_pasta_predicao(str(tmp_path))


@pytest.mark.parametrize("lang", ["PT", "EN"])
def test_menu_preve_pasta_dx_e_mostra_o_erro_de_classe(rodada, cli, tmp_path, monkeypatch, lang):
    _, modelo, pkg = rodada
    # a chave de assinatura do HOME isolado do teste nao e' a do treino: a carga (testada a' parte) e' substituida
    monkeypatch.setattr(g, "_carregar_modelo_cli", lambda cam, pt: pkg)
    monkeypatch.setitem(g._STATE, "lang", lang)
    pasta = tmp_path / "novas"
    (pasta / "A").mkdir(parents=True)
    novo = _gerar(99, 2)
    for i, linha in novo[novo["classe"] == "A"].iterrows():
        _escrever_dx(pasta / "A" / f"a{i}.dx", f"a{i}", linha.iloc[3:].to_numpy(float))
    cli.form(modelo, str(pasta), "").dizer("s", "")
    g._menu_prediction(Config())
    saida = " ".join(cli.saida().split())
    assert ("Teor das amostras novas" if lang == "PT" else "Content of the new samples") in saida
    assert ("classe PREVISTA" if lang == "PT" else "PREDICTED class") in saida
    assert ("Classe errada em" if lang == "PT" else "Wrong class in") in saida
    res = pd.read_csv(tmp_path / "novas_predicao.csv", sep=";", decimal=",")
    assert {"arquivo", "teor_estimado", "teor_alerta", "teor_se_outra_classe", "classe_errada_no_treino"} <= set(res.columns)
