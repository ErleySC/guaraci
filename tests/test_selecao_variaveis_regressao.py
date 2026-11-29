"""Selecao de variaveis na QUANTIFICACAO (antes a chave era ignorada em silencio na regressao) e RPD do holdout.

Verdades de construcao: o teor so' aparece num trecho conhecido do eixo; com rotulos sorteados nenhum metodo
pode passar do acaso se a selecao for de fato aninhada.
"""
from __future__ import annotations

import csv
import os

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from guaraci import pipeline as pl
from guaraci.config import NOME_TABELAS, Config, pasta_execucao
from guaraci.resultados_io import COLUNAS_MERITO
from guaraci.selecao_variaveis_regressao import selecao_regressao_aninhada


def _mc():
    return Pipeline([("mc", StandardScaler(with_std=False))])


def _dados(n=48, p=200, seed=0, sinal=True, k=0.5):
    rng = np.random.default_rng(seed)
    eixo = np.linspace(4000.0, 10000.0, p)
    conc = np.repeat(np.linspace(0, 15, n // 3), 3)
    mae = np.repeat(np.arange(n // 3), 3).astype(str)
    X = rng.normal(0, 1.0, (n, p))                                   # ruido forte em todo o eixo
    if sinal:
        banda = np.exp(-0.5 * ((eixo - 5000) / 60) ** 2)              # so' aqui ha' teor
        X += conc[:, None] * banda[None, :] * k
    return X, conc, mae, eixo


def test_ipls_acha_o_trecho_do_sinal_e_vence_o_full_aninhado():
    X, y, mae, eixo = _dados(k=0.2)                                 # sinal fraco: o ruido do resto atrapalha o Full
    r = selecao_regressao_aninhada(X, y, _mc, grupos=mae, eixo=eixo, lv_max=5, n_intervalos=20, n_splits=4)
    t = {x["metodo"]: x for x in r["tabela"]}
    assert t["iPLS"]["rmsecv_aninhado"] < 0.85 * t["Full (todas)"]["rmsecv_aninhado"]
    a, b = (float(v) for v in t["iPLS"]["faixa_mais_escolhida"].split("-"))
    assert a <= 5000 <= b and t["iPLS"]["vezes_escolhida"] == t["iPLS"]["n_dobras"]
    assert r["melhor"] in ("iPLS", "VIP>=1") and "otimista" in r["aviso"]


def test_com_resposta_sorteada_nenhum_metodo_aninhado_passa_do_acaso():
    """Sem sinal: uma selecao que vazasse (mascara escolhida com todos os dados) daria R2cv > 0.
    Aninhada, todos ficam em torno de zero ou abaixo."""
    X, y, mae, eixo = _dados(sinal=False, seed=3)
    y = np.random.default_rng(9).permutation(y)
    r = selecao_regressao_aninhada(X, y, _mc, grupos=mae, eixo=eixo, lv_max=4, n_intervalos=10, n_splits=4)
    for linha in r["tabela"]:
        assert linha["r2cv_aninhado"] < 0.15, linha


def test_grupos_nunca_se_dividem_entre_treino_e_teste_das_dobras():
    from guaraci.selecao_variaveis_regressao import _dobras
    mae = np.repeat(np.arange(12), 3).astype(str)
    for tr, te in _dobras(len(mae), mae, 4, 0):
        assert not set(mae[tr]) & set(mae[te])


def _rodar_pooled(tmp_path, etapa4: bool, com_holdout=True):
    X, conc, mae, eixo = _dados(n=36, p=80)
    cfg = Config(seed=0, max_lvs=4, n_splits_cv=3, frac_cal=0.7, default_preprocessing="mc",
                 output_format="png", objective="quantificacao", executar_etapa4=etapa4)
    kw = {}
    if com_holdout:
        Xh, ch, *_ = _dados(n=12, p=80, seed=7)
        kw = {"X_holdout": Xh, "conc_holdout": ch}
    logs = tmp_path / "Logs"
    os.makedirs(logs, exist_ok=True)
    r = pl.pls_regressao_pooled(X, conc, np.array(["A"] * len(conc)), mae, cfg, str(tmp_path), str(logs),
                                n_splits=3, wavenumbers=eixo, **kw)
    return r, cfg


def test_regressao_com_a_chave_ligada_grava_a_tabela_e_a_figura_de_merito_leva_o_resultado(tmp_path):
    r, cfg = _rodar_pooled(tmp_path, etapa4=True)
    assert r["selecao"]["melhor"] in ("Full (todas)", "iPLS", "VIP>=1")
    cam = os.path.join(pasta_execucao(str(tmp_path), NOME_TABELAS), "selecao_variaveis_regressao.csv")
    with open(cam, encoding="utf-8") as fh:
        linhas = list(csv.DictReader(fh))
    assert [x["metodo"] for x in linhas] == ["Full (todas)", "iPLS", "VIP>=1"]


def test_regressao_com_a_chave_desligada_nao_roda_a_selecao(tmp_path):
    r, _ = _rodar_pooled(tmp_path, etapa4=False)
    assert "selecao" not in r
    assert not os.path.exists(os.path.join(pasta_execucao(str(tmp_path), NOME_TABELAS),
                                           "selecao_variaveis_regressao.csv"))


def test_rpd_do_holdout_e_o_desvio_do_holdout_sobre_o_sep_do_holdout(tmp_path):
    from guaraci.chemometric_stats import rpd_rer
    r, _ = _rodar_pooled(tmp_path, etapa4=False)
    ho = r["holdout"]
    assert ho is not None and np.isfinite(ho["rpd"]) and ho["rpd"] != pytest.approx(r["rpd"])
    Xh, ch, *_ = _dados(n=12, p=80, seed=7)
    # verdade independente: SD(y_holdout, ddof=1) / SEP (residuos sem bias, ddof=1)
    sep = ho["sep"]
    assert ho["rpd"] == pytest.approx(float(np.std(ch, ddof=1)) / sep, rel=1e-12)
    assert rpd_rer(ch, ch + 1.0)["sep"] == pytest.approx(0.0)


def test_colunas_novas_estao_na_tabela_de_merito():
    for c in ("sep_holdout", "rpd_holdout", "rer_holdout", "selecao_melhor", "rmsecv_selecao",
              "rmsecv_full_aninhado", "faixa_selecao"):
        assert c in COLUNAS_MERITO
