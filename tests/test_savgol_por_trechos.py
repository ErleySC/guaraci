"""Savitzky-Golay por trecho contiguo do eixo (faixas excluidas e saturacao deixam buracos).

Antes, `faixas_excluir` tirava as colunas ANTES do pre-processamento e o SG rodava sobre o espectro
emendado: a janela atravessava o buraco e a derivada ligava variaveis que nao sao vizinhas. As
verdades daqui vem da construcao: retas por trecho (derivada constante conhecida), buracos sabidos,
e um oraculo que e' o proprio `savgol_filter` aplicado a cada trecho isolado.
"""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.signal import savgol_filter
from sklearn.base import clone

from guaraci import preprocessamento as pp
from guaraci.config import Config


def _eixo_com_buraco():
    eixo = np.arange(4000.0, 10000.0, 4.0)                       # 1500 pontos, passo 4
    fica = pp.mascara_fora_das_faixas(eixo, ["5647-5950", "7000-7004"])
    return eixo, eixo[fica]


def test_segmentos_achados_sao_exatamente_os_buracos_das_faixas():
    eixo, ef = _eixo_com_buraco()
    seg = pp.segmentos_do_eixo(ef)
    assert seg is not None and sum(seg) == ef.size and len(seg) == 3
    a = int((ef < 5647).sum()); b = int(((ef > 5950) & (ef < 7000)).sum())
    assert seg == (a, b, ef.size - a - b)


def test_eixo_sem_buraco_nem_eixo_de_passo_variavel_viram_um_trecho():
    assert pp.segmentos_do_eixo(np.arange(0.0, 100.0, 0.5)) is None
    # nm -> cm-1: passo muda ~5x ao longo do eixo, mas devagar; nao e' buraco
    assert pp.segmentos_do_eixo(1e7 / np.linspace(1000.0, 2500.0, 1501)) is None
    # eixo decrescente (cm-1 de FTIR) com um buraco
    e = np.arange(10000.0, 4000.0, -4.0)
    e = e[(e > 7000) | (e < 6000)]
    assert pp.segmentos_do_eixo(e) == (int((e > 7000).sum()), int((e < 6000).sum()))
    # um unico ponto removido tambem e' buraco (passo 2x o local)
    e1 = np.delete(np.arange(100.0), 40)
    assert pp.segmentos_do_eixo(e1) == (40, 59)


def test_derivada_por_trecho_nao_cria_degrau_na_juncao():
    """Retas com inclinacoes e niveis diferentes em cada trecho: a 1a derivada certa e' a inclinacao
    de cada trecho, constante ate a borda. O SG emendado cria um pico na juncao."""
    n1, n2 = 60, 80
    x = np.concatenate([0.5 * np.arange(n1), 100.0 - 0.2 * np.arange(n2)])[None, :]
    certo = pp.savgol_por_segmentos(x, 15, 2, 1, (n1, n2))
    np.testing.assert_allclose(certo[0, :n1], 0.5, atol=1e-10)
    np.testing.assert_allclose(certo[0, n1:], -0.2, atol=1e-10)
    emendado = savgol_filter(x, 15, 2, deriv=1, axis=1)
    assert np.abs(emendado[0, n1 - 7:n1 + 7]).max() > 1.0          # o artefato que deixou de existir


def test_por_trecho_igual_ao_savgol_de_cada_trecho_isolado_e_sem_trecho_igual_ao_antigo():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 200)).cumsum(axis=1)
    seg = (70, 9, 121)                                            # o do meio menor que a janela 15
    out = pp.savgol_por_segmentos(X, 15, 2, 1, seg)
    np.testing.assert_allclose(out[:, :70], savgol_filter(X[:, :70], 15, 2, deriv=1, axis=1))
    np.testing.assert_allclose(out[:, 70:79], savgol_filter(X[:, 70:79], 9, 2, deriv=1, axis=1))
    np.testing.assert_allclose(out[:, 79:], savgol_filter(X[:, 79:], 15, 2, deriv=1, axis=1))
    np.testing.assert_array_equal(pp.savgol_por_segmentos(X, 15, 2, 1, None),
                                  savgol_filter(X, 15, 2, deriv=1, axis=1))
    assert pp.trechos_curtos(seg, 15) == [9]


def test_trecho_sem_pontos_para_o_polinomio_zera_a_derivada_e_mantem_a_suavizacao():
    X = np.arange(30.0)[None, :] ** 2
    d = pp.savgol_por_segmentos(X, 11, 2, 1, (27, 2, 1))
    assert np.all(d[0, 27:] == 0.0)
    s = pp.savgol_por_segmentos(X, 11, 2, 0, (27, 2, 1))
    np.testing.assert_array_equal(s[0, 27:], X[0, 27:])


def test_segmentos_errados_sao_recusados():
    with pytest.raises(ValueError, match="somam"):
        pp.savgol_por_segmentos(np.zeros((2, 10)), 5, 2, 1, (4, 4))


@pytest.mark.parametrize("preset", ["snv_sg_mc", "msc_sg_mc", "airpls_sg_mc"])
def test_preprocessador_da_execucao_leva_os_trechos_e_o_clone_tambem(preset):
    cfg = Config(default_preprocessing=preset)
    cfg.segmentos_eixo = (50, 70)
    pipe = pp.build_preprocessor(cfg)
    assert pipe.named_steps["sg"].segmentos == (50, 70)
    assert clone(pipe).named_steps["sg"].segmentos == (50, 70)
    assert pp.build_preprocessor(Config(default_preprocessing=preset)).named_steps["sg"].segmentos is None


def test_modelo_antigo_sem_o_atributo_continua_aplicando_o_sg_de_sempre():
    sg = pp.SavGol(11, 2, 1)
    del sg.segmentos                                              # objeto gravado antes da mudanca
    X = np.random.default_rng(0).normal(size=(3, 40))
    np.testing.assert_array_equal(sg.fit(X).transform(X), savgol_filter(X, 11, 2, deriv=1, axis=1))


def test_json_portatil_aplica_os_mesmos_trechos_que_o_joblib():
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import LabelBinarizer

    import guaraci.predicao as pr
    from guaraci.model_export import export_portable_json, predict_portable

    eixo, ef = _eixo_com_buraco()
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 30)
    picos = np.exp(-0.5 * ((eixo - 5400) / 60) ** 2) + np.exp(-0.5 * ((eixo - 6100) / 60) ** 2)
    X = 1.0 + 0.002 * (eixo - 4000) / 6 + y[:, None] * 0.3 * picos + rng.normal(0, 0.01, (30, eixo.size))
    # dentro da faixa excluida o sinal muda muito: com o SG emendado isso vazaria para as bordas
    X[:, (eixo >= 5647) & (eixo <= 5950)] += rng.uniform(0, 50, (30, 1))
    fica = pp.mascara_fora_das_faixas(eixo, ["5647-5950", "7000-7004"])
    cfg = Config(default_preprocessing="snv_sg_mc")
    cfg.segmentos_eixo = pp.segmentos_do_eixo(ef)
    pre = pp.build_preprocessor(cfg).fit(X[:, fica])
    lb = LabelBinarizer().fit(y)
    pls = PLSRegression(2, scale=False).fit(pre.transform(X[:, fica]), np.asarray(lb.transform(y), float))
    pkg = {"preprocessador": pre, "pls_final": pls, "label_binarizer": lb, "classes": list(lb.classes_),
           "wavenumbers": ef, "preset": "snv_sg_mc", "wn_min": 4000.0, "wn_max": 10000.0,
           "faixas_excluir": ["5647-5950", "7000-7004"], "normalizacao": "nenhuma", "ims_rip_janela": None}
    portatil = json.loads(json.dumps(export_portable_json(pkg)))
    passo_sg = [p for p in portatil["passos_preprocessamento"] if p["tipo"] == "SavGol"][0]
    assert passo_sg["segmentos"] == list(cfg.segmentos_eixo)
    novos = X[:8]
    via_json = predict_portable(portatil, novos, eixo)
    X_ref = pr._interpolate_to_reference(pkg, novos, eixo)
    Y = np.asarray(pls.predict(pre.transform(X_ref)), float)
    Yn = np.clip(Y, 0, 1); Yn = Yn / np.where(Yn.sum(1, keepdims=True) < 1e-12, 1, Yn.sum(1, keepdims=True))
    assert via_json["classe_pred"] == [str(pkg["classes"][i]) for i in Yn.argmax(1)]
    np.testing.assert_allclose(via_json["confianca_%"], Yn.max(1) * 100, atol=1e-6)
    # sem os trechos no JSON (o comportamento antigo) a resposta muda: o teste tem poder
    sem = json.loads(json.dumps(portatil)); [p.pop("segmentos", None) for p in sem["passos_preprocessamento"]]
    assert not np.allclose(predict_portable(sem, novos, eixo)["confianca_%"], via_json["confianca_%"], atol=1e-6)
