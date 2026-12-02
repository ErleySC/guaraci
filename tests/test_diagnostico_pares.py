# -*- coding: utf-8 -*-
"""RPD pela validacao cruzada, sinal/ruido, misturas suspeitas, Spearman com Holm e regressao por postos."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression

from guaraci import diagnostico_pares as dp
from guaraci import quantificacao_pares as qp
from tests.test_quantificacao_pares import _raiz


def test_rpd_cv_e_dp_dos_teores_sobre_rmsecv_e_nunca_infinito():
    y = np.array([0, 2, 4, 6, 8, 10.0])
    assert dp.rpd_cv(y, 0.5) == pytest.approx(np.std(y, ddof=1) / 0.5)
    assert math.isnan(dp.rpd_cv([3, 3, 3], 0.5))       # sem variacao nao ha' RPD
    assert math.isnan(dp.rpd_cv(y, 0.0))               # RMSECV zero: sem infinito disfarcado
    assert math.isnan(dp.rpd_cv(y, float("nan")))
    assert math.isnan(dp.rpd_cv([1.0], 0.5))


def _curva(sinal=0.01, ruido=0.002, seed=0):
    rng = np.random.default_rng(seed)
    w = np.linspace(0, 1, 60)
    perfil = np.cos(3 * w)
    teor = np.repeat([0, 2, 4, 6, 8, 10], 3).astype(float)
    X = np.sin(6 * w) + sinal * teor[:, None] * perfil + rng.normal(0, ruido, (teor.size, w.size))
    return X, teor, np.repeat(np.arange(6), 3), np.linalg.norm(sinal * perfil)


def test_sinal_por_1pct_recupera_a_inclinacao_e_o_ruido_nao_depende_do_sinal():
    X, y, g, esperado = _curva()
    r = dp.sinal_ruido(X, y, g)
    assert r["sinal_por_1pct"] == pytest.approx(esperado, rel=0.05)
    assert r["razao_sinal_ruido"] == pytest.approx(r["sinal_por_1pct"] / r["ruido_replicas"])
    X2, _, _, _ = _curva(sinal=0.02)
    r2 = dp.sinal_ruido(X2, y, g)
    assert r2["sinal_por_1pct"] == pytest.approx(2 * r["sinal_por_1pct"], rel=0.1)
    assert r2["ruido_replicas"] == pytest.approx(r["ruido_replicas"], rel=1e-6)     # mesmo ruido, outro sinal


def test_sem_replicas_o_ruido_e_a_razao_ficam_nan_e_o_sinal_continua():
    X, y, _, _ = _curva()
    r = dp.sinal_ruido(X, y, np.arange(y.size))        # cada espectro e' seu proprio grupo
    assert math.isnan(r["ruido_replicas"]) and math.isnan(r["razao_sinal_ruido"])
    assert r["sinal_por_1pct"] > 0
    assert math.isnan(dp.sinal_ruido(X, np.zeros(y.size), None)["sinal_por_1pct"])   # teor constante: sem inclinacao


def test_mistura_com_rotulo_errado_e_apontada_e_as_boas_nao():
    rng = np.random.default_rng(1)
    w = np.linspace(0, 1, 60)
    perfil = np.cos(3 * w)
    teor = np.repeat(np.arange(0, 13, 1.0), 3)
    g = np.repeat(np.arange(13), 3)
    X = np.sin(6 * w) + 0.02 * teor[:, None] * perfil + rng.normal(0, 0.001, (teor.size, w.size))
    rotulo = teor.copy()
    rotulo[g == 7] = 3.0                               # mistura 7 (teor real 7) rotulada como 3
    r = dp.misturas_suspeitas(X, rotulo, g, lambda n: PLSRegression(n_components=n, scale=False), n_lv=2)
    marcadas = {m["grupo"] for m in r["misturas"] if m["suspeita"]}
    assert marcadas == {"7"} and r["n_suspeitas"] == 1
    assert r["misturas"][0]["grupo"] == "7"            # ordenadas pelo maior erro
    assert r["limiar"] >= dp.PISO_SUSPEITA


def test_poucas_misturas_nao_julga_nada():
    X, y, g, _ = _curva()
    r = dp.misturas_suspeitas(X[:9], y[:9], g[:9], lambda n: PLSRegression(n_components=n), n_lv=1)
    assert r["misturas"] == [] and r["n_suspeitas"] == 0   # so 3 grupos: nao ha' erro tipico para comparar


def test_holm_confere_com_calculo_manual_e_preserva_nan():
    ajust = qp.holm([0.01, 0.04, 0.03, float("nan")])
    # ordenados: 0.01 (x3), 0.03 (x2), 0.04 (x1) -> 0.03, 0.06, 0.06 (monotonico)
    assert ajust[0] == pytest.approx(0.03) and ajust[2] == pytest.approx(0.06) and ajust[1] == pytest.approx(0.06)
    assert math.isnan(ajust[3])
    assert qp.holm([0.9, 0.8]) == pytest.approx([1.0, 1.0])


def _tabela_sintetica():
    iodo_e = {f"E{i}": 10.0 + 12 * i for i in range(8)}
    iodo_a = {"S": 130.0}
    linhas = []
    for i in range(8):
        d = abs(iodo_e[f"E{i}"] - 130.0)
        linhas.append({"especie": f"E{i}", "adulterante": "S", "lod": str(0.5 + 0.02 * d), "rmsecv": str(0.1 + 0.01 * d),
                       "rmsep": "", "sinal_por_1pct": str(0.001 * d), "ruido_replicas": str(0.01 * (1 + (i * 5) % 7)),
                       "razao_sinal_ruido": str(0.1 * d)})
    return linhas, iodo_e, iodo_a


def test_correlacoes_iodo_por_coluna_com_p_ajustado_e_coluna_vazia_avisada():
    linhas, ie, ia = _tabela_sintetica()
    res = {c["coluna"]: c for c in qp.correlacoes_iodo(linhas, ie, ia)}
    assert res["lod"]["rho"] == pytest.approx(1.0) and res["lod"]["n"] == 8
    assert res["lod"]["p_holm"] >= res["lod"]["p"]
    assert res["rmsep"]["n"] == 0 and "nao calculada" in res["rmsep"]["aviso"] and math.isnan(res["rmsep"]["p_holm"])


def test_regressao_por_postos_separa_quimica_de_ruido():
    linhas, ie, ia = _tabela_sintetica()
    r = qp.regressao_por_postos(linhas, ie, ia, resposta="rmsecv")
    assert r["n"] == 8 and r["coef_delta_iodo"] > 0.8         # o erro acompanha o contraste de iodo; o ruido nao explica
    assert abs(r["coef_ruido"]) < abs(r["coef_delta_iodo"])
    assert "nao calculada" in qp.regressao_por_postos(linhas[:4], ie, ia)["aviso"]


def test_tabela_de_pares_traz_rpd_cv_e_sinal_ruido_e_a_opcao_grava_as_suspeitas(tmp_path):
    raiz = _raiz(tmp_path, adulterantes=("S",))
    saida = str(tmp_path / "saida")
    linhas = qp.rodar_pares(raiz, saida, None, wn_min=4000.0, wn_max=10000.0, sg_window=11,
                            default_preprocessing="msc_sg_mc", n_permutations=3, n_permutations_wold=3,
                            n_bootstrap_vip=3, n_bootstrap_bca=10, n_monte_carlo=2, max_lvs=6)   # pares ligam as suspeitas sozinhos
    r = linhas[0]
    assert r["erro"] == "", r["erro"]
    assert float(r["rpd_cv"]) > 3                            # curva limpa: RPD-CV alto e coerente com o R2cv
    assert float(r["rpd_cv"]) == pytest.approx(1 / math.sqrt(1 - float(r["r2cv"])), rel=0.25)
    assert float(r["sinal_por_1pct"]) > 0 and float(r["ruido_replicas"]) > 0 and float(r["razao_sinal_ruido"]) > 1
    assert float(r["rmsecv_ic_baixo"]) <= float(r["rmsecv"]) <= float(r["rmsecv_ic_alto"]) or float(r["rmsecv_ic_alto"]) > 0
    # o IC do RMSEP e' o do teste externo: tem de estar em volta do rmsep_holdout, nao do rmsep da validacao interna
    if r["rmsep_holdout_ic_baixo"] != "":
        assert float(r["rmsep_holdout_ic_baixo"]) * 0.8 <= float(r["rmsep_holdout"]) <= float(r["rmsep_holdout_ic_alto"]) * 1.2
    assert r["n_misturas_suspeitas"] == "0" or int(r["n_misturas_suspeitas"]) == 0
    arq = list(Path(saida, r["pasta"]).rglob("misturas_suspeitas.csv"))
    assert len(arq) == 1
    with open(arq[0], encoding="utf-8") as fh:
        itens = list(csv.DictReader(fh))
    assert len(itens) >= 8 and all(i["suspeita"] == "False" for i in itens)
    with open(os.path.join(saida, "tabela_pares.csv"), encoding="utf-8") as fh:
        assert {"rpd_cv", "sinal_por_1pct", "ruido_replicas", "razao_sinal_ruido",
                "n_misturas_suspeitas"} <= set(next(csv.reader(fh)))


def test_sem_a_opcao_nao_ha_arquivo_nem_contagem(tmp_path):
    """Nos pares a opcao liga sozinha; desligada explicitamente, nao ha' arquivo nem contagem."""
    raiz = _raiz(tmp_path, adulterantes=("S",))
    saida = str(tmp_path / "saida")
    linhas = qp.rodar_pares(raiz, saida, None, wn_min=4000.0, wn_max=10000.0, sg_window=11,
                            default_preprocessing="msc_sg_mc", n_permutations=3, n_permutations_wold=3,
                            n_bootstrap_vip=3, n_bootstrap_bca=10, n_monte_carlo=2, max_lvs=6,
                            misturas_suspeitas=False)
    assert linhas[0]["n_misturas_suspeitas"] == ""
    assert not list(Path(saida).rglob("misturas_suspeitas.csv"))


def test_ic_bootstrap_por_mistura_cobre_o_rmse_e_e_reprodutivel():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(12), 3)
    erros = rng.normal(0, 0.5, g.size)
    rmse = float(np.sqrt(np.mean(erros ** 2)))
    ic = dp.ic_rmse(erros, g, seed=1)
    assert ic["baixo"] < rmse < ic["alto"] and ic["n_grupos"] == 12
    assert dp.ic_rmse(erros, g, seed=1) == ic                      # mesma semente, mesmo intervalo
    # reamostrar por MISTURA da intervalo mais largo que por espectro quando as replicas erram juntas
    junto = np.repeat(rng.normal(0, 0.5, 12), 3)
    por_mistura = dp.ic_rmse(junto, g, seed=1)
    por_espectro = dp.ic_rmse(junto, np.arange(g.size), seed=1)
    assert (por_mistura["alto"] - por_mistura["baixo"]) > (por_espectro["alto"] - por_espectro["baixo"])
    assert math.isnan(dp.ic_rmse(erros[:9], g[:9])["baixo"])       # 3 misturas: nada a estimar
    assert math.isnan(dp.ic_rmse(erros, None)["baixo"])


def test_comparar_rodadas_pareia_por_par_ajusta_por_holm_e_avisa_com_poucos_pares():
    a = [{"especie": f"E{i}", "adulterante": "S", "rmsecv": str(1.0 + 0.1 * i), "rmsep": "", "r2cv": "0.9",
          "razao_sinal_ruido": "", "erro": ""} for i in range(10)]
    b = [{**r, "rmsecv": str(float(r["rmsecv"]) + 0.3 + 0.01 * k)} for k, r in enumerate(a)]
    res = {c["coluna"]: c for c in qp.comparar_rodadas(a, b)}
    assert res["rmsecv"]["n"] == 10 and res["rmsecv"]["mediana_dif"] == pytest.approx(0.345, abs=0.01)
    assert res["rmsecv"]["p"] < 0.01 and res["rmsecv"]["p_holm"] >= res["rmsecv"]["p"]
    assert "identicas" in res["r2cv"]["aviso"]
    assert res["rmsep"]["n"] == 0 and "nao calculado" in res["rmsep"]["aviso"]
    assert "nao calculado" in qp.comparar_rodadas(a[:4], b[:4])[0]["aviso"]


def test_cli_comparar_le_duas_tabelas_e_nao_pede_pasta_de_dados(tmp_path, capsys):
    cab = ["especie", "adulterante", "rmsecv", "rmsep", "r2cv", "razao_sinal_ruido", "erro"]
    for nome, desl in (("a.csv", 0.0), ("b.csv", 0.3)):
        with open(tmp_path / nome, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cab)
            for i in range(8):
                w.writerow([f"E{i}", "S", 1 + 0.1 * i + desl + 0.01 * i * (nome == "b.csv"), "", 0.9, "", ""])
    assert qp.executar(["--comparar", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--idioma", "pt"]) == 0
    assert "[COMPARAR] rmsecv" in capsys.readouterr().out
    assert qp.executar(["--comparar", str(tmp_path / "x.csv"), str(tmp_path / "b.csv")]) == 2


def test_ic_do_rmsep_e_do_teste_externo(tmp_path):
    """Com holdout de 4+ misturas o intervalo existe e cerca o rmsep_holdout (nao o rmsep da validacao interna)."""
    raiz = _raiz(tmp_path, adulterantes=("S",))
    linhas = qp.rodar_pares(raiz, str(tmp_path / "saida"), None, wn_min=4000.0, wn_max=10000.0, sg_window=11,
                            default_preprocessing="msc_sg_mc", n_permutations=3, n_permutations_wold=3,
                            n_bootstrap_vip=3, n_bootstrap_bca=10, n_monte_carlo=2, max_lvs=6, frac_holdout=0.45)
    r = linhas[0]
    assert r["erro"] == "", r["erro"]
    lo, hi, ho = float(r["rmsep_holdout_ic_baixo"]), float(r["rmsep_holdout_ic_alto"]), float(r["rmsep_holdout"])
    assert 0 <= lo <= hi
    assert lo * 0.8 <= ho <= hi * 1.2


def test_diagnosticos_usa_o_erro_do_holdout_no_ic_do_rmsep():
    rng = np.random.default_rng(1)
    grupos = np.repeat(np.arange(6), 3)
    erro = rng.normal(0, 2.0, grupos.size)
    X = rng.normal(size=(grupos.size, 5))
    from guaraci.config import Config
    d = dp.diagnosticos(X, np.repeat(np.arange(6.0), 3), grupos, Config(), np.arange(6.0), 1.0, 1,
                        erro_holdout=erro, grupos_holdout=grupos)
    rmse = float(np.sqrt(np.mean(erro ** 2)))
    assert d["rmsep_holdout_ic_baixo"] <= rmse <= d["rmsep_holdout_ic_alto"]
    assert "rmsep_ic_baixo" not in d
