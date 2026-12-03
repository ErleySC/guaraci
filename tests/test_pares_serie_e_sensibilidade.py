# -*- coding: utf-8 -*-
"""PCA da serie, figuras novas dos pares (espectros dos puros, PCA da serie, pares divergentes), valor-p da regressao
por postos, nomes dos adulterantes e a leitura das misturas suspeitas para a analise de sensibilidade."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np
import pytest

from guaraci import figuras_pares as fp
from guaraci import quantificacao_pares as qp
from guaraci.config import NOME_TABELAS, pasta_execucao
from guaraci.diagnostico_pares import diagnosticos, pca_serie


def _serie(n_niveis: int = 8, reps: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    teor = np.repeat(np.linspace(0.0, 15.0, n_niveis), reps)
    grupos = np.repeat([f"m{i}" for i in range(n_niveis)], reps)
    base = np.sin(np.linspace(0, 6, 200))
    dir_ = np.cos(np.linspace(0, 9, 200))
    X = base + np.outer(teor, dir_) * 0.01 + rng.normal(0, 1e-4, (teor.size, 200))
    return X, teor, grupos


def test_pca_serie_acompanha_o_teor_e_orienta_o_sinal():
    X, teor, g = _serie()
    r = pca_serie(X, teor, g)
    assert r["rho"] > 0.99 and r["var_pc1"] > 0.9
    assert len(r["pc1"]) == teor.size and r["grupo"][0] == "m0"
    # o sinal da PCA e' arbitrario: com o eixo invertido a PC1 ainda cresce com o teor
    r2 = pca_serie(-X, teor, g)
    assert r2["rho"] > 0.99
    assert np.corrcoef(r["pc1"], teor)[0, 1] > 0 and np.corrcoef(r2["pc1"], teor)[0, 1] > 0


def test_pca_serie_vazia_sem_dado():
    assert pca_serie(np.zeros((2, 5)), [0, 1])["pc1"] == []
    assert pca_serie(np.ones((5, 5)), [0, 1, 2, 3, 4])["pc1"] == []          # variancia nula
    assert pca_serie(np.zeros((4, 5)), [0, 1, 2])["pc1"] == []               # tamanhos diferentes


def test_mistura_trocada_fica_fora_da_linha_da_pc1():
    X, teor, g = _serie(n_niveis=10)
    rotulo = teor.copy()
    rotulo[g == "m3"] = 14.0                    # mistura rotulada errado: o espectro e' de ~5 %
    r = pca_serie(X, rotulo, g)
    pc1 = np.asarray(r["pc1"])
    resid = pc1 - np.polyval(np.polyfit(rotulo, pc1, 1), rotulo)
    assert np.argmax(np.abs(resid)) in np.where(g == "m3")[0]


def test_diagnosticos_devolvem_a_pca_da_serie():
    from guaraci.config import Config
    X, teor, g = _serie()
    cfg = Config()
    cfg.preprocessing = "Personalizado"
    out = diagnosticos(X, teor, g, cfg, teor, 0.5, 2)
    assert out["pca_serie"] is not None and len(out["pca_serie"]["pc1"]) == teor.size


def _par_gravado(tmp_path: Path, suspeita: str = "m3"):
    X, teor, g = _serie()
    r = pca_serie(X, teor, g)
    pasta = tmp_path / "CLA_S" / "run1"
    tab = Path(pasta_execucao(str(pasta), NOME_TABELAS))
    tab.mkdir(parents=True)
    with open(tab / "pca_serie.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["grupo", "teor", "pc1", "var_pc1", "spearman_pc1_teor"])
        for gi, ti, pi in zip(r["grupo"], r["teor"], r["pc1"]):
            w.writerow([gi, ti, pi, r["var_pc1"], r["rho"]])
    with open(tab / "misturas_suspeitas.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["modelo", "grupo", "teor", "n_espectros", "erro_medio", "limiar", "suspeita"])
        w.writerow(["pooled", suspeita, "6.4", "3", "4.0", "1.0", "True"])
        w.writerow(["pooled", "m1", "2.1", "3", "0.1", "1.0", "False"])
        w.writerow(["CLA", "m5", "10.7", "3", "4.0", "1.0", "True"])        # outro modelo: nao conta
    return {"especie": "CLA", "adulterante": "S", "pasta": os.path.relpath(pasta, tmp_path), "erro": ""}


def test_figura_da_pca_da_serie_vai_para_a_pasta_do_par(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    linha = _par_gravado(tmp_path)
    f = fp.fig_pca_serie(linha, str(tmp_path), nomes_adulterantes={"S": "adulterante S"})
    assert f and os.path.isfile(f)
    assert os.path.commonpath([f, str(tmp_path / "CLA_S")]) == str(tmp_path / "CLA_S")
    assert fp.fig_pca_serie({"pasta": "", "especie": "X", "adulterante": "S"}, str(tmp_path)) is None


def test_suspeitas_do_par_le_so_o_modelo_pooled(tmp_path):
    linha = _par_gravado(tmp_path)
    assert qp.misturas_suspeitas_do_par(str(tmp_path), linha) == ["m3"]
    assert qp.misturas_suspeitas_do_par(str(tmp_path), dict(linha, erro="falhou")) == []


def test_pares_divergentes_e_numeracao(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    linhas = []
    for i in range(20):
        r2t = 0.95 if i % 5 else -2.4 + i * 0.1
        linhas.append(dict(especie=f"E{i:02d}", adulterante="SAM"[i % 3], r2cv="0.97" if i != 7 else "0.3",
                           r2_holdout=str(r2t), erro="", rmsecv=str(0.1 + i * 0.05),
                           razao_sinal_ruido=str(1.0 + i), pasta=""))
    div = fp.pares_divergentes(linhas)
    nomes = {r["especie"] for r in div}
    assert {"E00", "E05", "E10", "E15", "E07"} == nomes
    assert [fp._num(r, "r2_holdout") for r in div] == sorted((fp._num(r, "r2_holdout") for r in div), reverse=True)
    f = fp.fig_r2cv_r2teste(linhas, str(tmp_path), nomes_adulterantes={"S": "s"})
    assert f and os.path.isfile(f)
    assert fp.fig_sinal_ruido(linhas, str(tmp_path)) is not None


def _dx(caminho: Path, y: np.ndarray, x0: float = 4000.0, x1: float = 10000.0) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    n = y.size
    linhas = ["##TITLE=teste", "##JCAMP-DX=4.24", "##XUNITS=1/CM", "##YUNITS=ABSORBANCE",
              f"##FIRSTX={x0}", f"##LASTX={x1}", f"##NPOINTS={n}", "##XFACTOR=1", "##YFACTOR=1",
              "##XYPOINTS=(XY..XY)"]
    xs = np.linspace(x0, x1, n)
    linhas += [f"{a:.4f}, {b:.6f}" for a, b in zip(xs, y)]
    linhas.append("##END=")
    caminho.write_text("\n".join(linhas), encoding="latin-1")


def test_espectros_dos_puros_com_faixas_e_saturacao(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    from guaraci.config import Config
    x = np.linspace(4000, 10000, 600)
    pares = {}
    for k, esp in enumerate(("CLA", "CLB")):
        arqs = []
        for t in range(3):
            y = 0.5 + 0.1 * k + 0.01 * t + np.exp(-((x - 8300) / 80) ** 2)
            y[(x > 5700) & (x < 5900)] = 3.0                         # plato de saturacao
            p = tmp_path / "dados" / esp / f"{esp}-01-01-2020-T_{t}.dx"
            _dx(p, y)
            arqs.append(str(p))
        pares[(esp, "S")] = {"misturas": [], "puros": arqs}
    cfg = Config()
    cfg.wn_min, cfg.wn_max = 5950.0, 9500.0
    cfg.exclude_ranges = ("7000-7100",)
    f = fp.fig_espectros_puros(pares, [], str(tmp_path / "saida"), cfg)
    assert f and os.path.isfile(f)
    tab = Path(pasta_execucao(str(tmp_path / "saida"), NOME_TABELAS)) / "espectros_medios_puros.csv"
    with open(tab, encoding="utf-8") as fh:
        cab = next(csv.reader(fh))
    assert cab == ["numero_de_onda_cm-1", "CLA", "CLB"]
    assert fp.fig_espectros_puros({}, [], str(tmp_path / "vazio"), cfg) is None


def test_regressao_por_postos_tem_valor_p():
    rng = np.random.default_rng(1)
    linhas, ie, ia = [], {}, {"S": 130.0}
    for i in range(20):
        ie[f"E{i}"] = 40.0 + 5 * i
        ruido = float(rng.uniform(0.1, 1.0))
        linhas.append({"especie": f"E{i}", "adulterante": "S", "rmsecv": str(1.0 / (1 + abs(ie[f'E{i}'] - 130)) +
                                                                          0.001 * ruido),
                       "ruido_replicas": str(ruido)})
    r = qp.regressao_por_postos(linhas, ie, ia)
    assert 0.0 <= r["p_delta_iodo"] < 0.01
    assert 0.0 <= r["p_ruido"] <= 1.0
    curto = qp.regressao_por_postos(linhas[:4], ie, ia)
    assert np.isnan(curto["p_delta_iodo"]) and curto["aviso"]


def test_ler_nomes_dos_adulterantes(tmp_path):
    p = tmp_path / "nomes.csv"
    p.write_text("letra,nome\nS,adulterante S\nA,adulterante A\n\n", encoding="utf-8")
    assert qp._ler_nomes(str(p)) == {"S": "adulterante S", "A": "adulterante A"}


def test_uso_documenta_as_opcoes_novas():
    for txt in (qp.USO, qp._USO_EN):
        assert "--sem-suspeitas" in txt and "--nomes-adulterantes" in txt


@pytest.mark.parametrize("arg", ["--sem-suspeitas", "--nomes-adulterantes"])
def test_cli_aceita_as_opcoes_novas(arg, tmp_path, capsys):
    extra = [str(tmp_path / "x.csv")] if arg == "--nomes-adulterantes" else []
    # pasta inexistente: o argparse aceita a opcao e a recusa vem da pasta (codigo 2), nao da opcao
    assert qp.executar([str(tmp_path / "nao_existe"), arg, *extra]) == 2
    assert "unrecognized" not in capsys.readouterr().err


def test_pca_da_serie_inclui_o_teste_externo_so_na_pca():
    from guaraci.config import Config
    X, teor, g = _serie(n_niveis=10)
    ho = np.isin(g, ["m4", "m7"])
    cfg = Config()
    out = diagnosticos(X[~ho], teor[~ho], g[~ho], cfg, teor[~ho], 0.5, 2, pca_extra=(X[ho], teor[ho], g[ho]))
    r = out["pca_serie"]
    assert len(r["pc1"]) == teor.size
    assert r["conjunto"].count("teste") == int(ho.sum())
    assert set(np.asarray(r["grupo"])[np.asarray(r["conjunto"]) == "teste"]) == {"m4", "m7"}
    # sem o extra, so' o conjunto do modelo
    assert len(diagnosticos(X[~ho], teor[~ho], g[~ho], cfg, teor[~ho], 0.5, 2)["pca_serie"]["pc1"]) == int((~ho).sum())
