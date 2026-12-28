"""Curva de calibracao univariada: contra R (lm, chemCal, investr) e contra as recusas."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from guaraci import curva_cli as cc
from guaraci import curva_univariada as cu

REF = json.loads((Path(__file__).parent / "oraculos_r" / "oraculo_curva.json").read_text(encoding="utf-8"))
D = REF["dados"]


@pytest.mark.parametrize("peso", ["nenhum", "1/x", "1/x2"])
def test_reta_falta_de_ajuste_e_regressao_inversa_iguais_ao_r(peso):
    ref = REF[peso]
    r = cu.ajustar_reta(D["x"], D["y"], peso)
    np.testing.assert_allclose([r.a, r.b], ref["coef"], rtol=1e-10)
    np.testing.assert_allclose([r.ep_a, r.ep_b], ref["ep"], rtol=1e-10)
    np.testing.assert_allclose(r.s, ref["s"][0], rtol=1e-10)
    lof = cu.falta_de_ajuste(r)
    np.testing.assert_allclose([lof.F, lof.p], [ref["F"][0], ref["p"][0]], rtol=1e-8)
    e = cu.estimar_amostra(r, D["amostra"])
    np.testing.assert_allclose([e.conc, e.ep], [ref["conc"][0], ref["ep_conc"][0]], rtol=1e-10)
    np.testing.assert_allclose([e.ic_inf, e.ic_sup], ref["ic"], rtol=1e-8)


def test_adicao_de_padrao_igual_ao_investr():
    _r, e = cu.adicao_padrao(D["xa"], D["ya"])
    np.testing.assert_allclose(e.conc, REF["adicao"]["conc"][0], rtol=1e-4)    # invest acha a raiz numericamente
    np.testing.assert_allclose(e.ep, REF["adicao"]["ep"][0], rtol=1e-4)


def test_branco_descontado_e_diluicao_na_adicao():
    _r, base = cu.adicao_padrao(D["xa"], D["ya"])
    _r2, com = cu.adicao_padrao(D["xa"], np.array(D["ya"]) + 0.5, brancos=[0.5, 0.5], diluicao=10)
    np.testing.assert_allclose(com.conc, 10 * base.conc, rtol=1e-10)


@pytest.mark.parametrize("x,y,peso,codigo", [
    ([1, 1, 2, 2], [1, 1, 2, 2], "nenhum", "poucos_niveis"),
    ([1, 2, 3, 4], [5, 5, 5, 5], "nenhum", "sem_inclinacao"),
    ([1, 2, 3, 4], [1.0, 1.4, 0.9, 1.2], "nenhum", "sem_inclinacao"),
    ([0, 1, 2, 3], [0, 1, 2, 3.1], "1/x", "peso_com_zero"),
    ([1, 2, float("nan")], [1, 2, 3], "nenhum", "nao_finito"),
])
def test_recusas(x, y, peso, codigo):
    with pytest.raises(cu.ErroCurva) as e:
        cu.ajustar_reta(x, y, peso)
    assert e.value.codigo == codigo


def test_sinal_que_cai_na_adicao_e_recusado():
    with pytest.raises(cu.ErroCurva) as e:
        cu.adicao_padrao([0, 1, 2, 3], [3.0, 2.0, 1.0, 0.0])
    assert e.value.codigo == "adicao_inclinacao_negativa"


def test_lod_usa_o_menos_favoravel_e_com_peso_exige_brancos():
    r = cu.ajustar_reta(D["x"], D["y"])
    quieto = cu.limites(r, [0.010, 0.0101, 0.0099])
    assert quieto.fonte == "residuo" and quieto.lod == quieto.lod_residuo and "poucos_brancos" in quieto.avisos
    ruidoso = cu.limites(r, [0.0, 0.05, 0.1, 0.0, 0.05, 0.1, 0.05])
    assert ruidoso.fonte == "branco" and ruidoso.lod > ruidoso.lod_residuo
    assert ruidoso.loq == pytest.approx(ruidoso.lod * 10 / 3.3)
    sem = cu.limites(cu.ajustar_reta(D["x"], D["y"], "1/x2"))
    assert sem.lod is None and "lod_nao_calculado" in sem.avisos


def test_cobertura_do_intervalo_por_simulacao():
    """O IC de 95 % de uma amostra cobre o valor verdadeiro perto de 95 % das vezes (modelo correto)."""
    rng = np.random.default_rng(0)
    x = np.repeat([1.0, 2, 4, 6, 8, 10], 2)
    dentro = 0
    for _ in range(2000):
        r = cu.ajustar_reta(x, 0.01 + 0.05 * x + rng.normal(0, 0.004, x.size))
        e = cu.estimar_amostra(r, 0.01 + 0.05 * 3.0 + rng.normal(0, 0.004, 3))
        dentro += e.ic_inf <= 3.0 <= e.ic_sup
    assert 0.935 < dentro / 2000 < 0.965


def _csv(tmp_path, linhas, cab="tipo,concentracao,sinal,amostra"):
    p = tmp_path / "d.csv"
    p.write_text(cab + "\n" + "\n".join(linhas) + "\n", encoding="utf-8")
    return str(p)


PADROES = [f"padrao,{c},{0.01 + 0.05 * c + d}," for c in (1, 2, 4, 8, 10) for d in (0.001, -0.001)]


def test_situacoes_abaixo_do_lod_e_fora_da_faixa(tmp_path):
    arq = _csv(tmp_path, PADROES + ["amostra,,0.0105,nada", "amostra,,0.95,alta", "amostra,,0.26,meio"])
    res = cc.analisar(arq)
    assert {a["amostra"]: a["situacao"] for a in res["amostras"]} == {
        "nada": "abaixo_lod", "alta": "fora_da_faixa", "meio": "ok"}
    texto = cc.relatorio(res, en=False)
    assert "nada (curva externa" in texto and "< LOD (" in texto


def test_reta_reprovada_marca_as_amostras(tmp_path):
    curva = [f"padrao,{c},{0.05 * c - 0.002 * c * c + d}," for c in (1, 2, 4, 8, 10) for d in (0.0005, -0.0005)]
    res = cc.analisar(_csv(tmp_path, curva + ["amostra,,0.2,x"]))
    assert res["amostras"][0]["situacao"] == "curva_reprovada"
    assert "a RETA NAO DESCREVE OS DADOS" in cc.relatorio(res, en=False)


def test_releituras_com_preparo_contam_uma_vez(tmp_path):
    cab = "tipo,concentracao,sinal,amostra,preparo"
    linhas = [f"padrao,{c},{0.05 * c + d},,p{c}" for c in (1, 2, 4, 8, 10) for d in (0.001, -0.001, 0.0)]
    res = cc.analisar(_csv(tmp_path, linhas, cab))
    assert res["externa"]["reta"].n == 5 and not res["externa"]["lof"].computavel
    assert any(c == "sem_replica" for c, _ in res["avisos"])


def test_ponto_e_virgula_com_virgula_decimal_e_cabecalho_em_ingles(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("type;concentration;signal;sample\n" + "".join(
        f"standard;{c};{str(0.05 * c + 0.001 * (c % 2)).replace('.', ',')};\n" for c in (1, 2, 3, 4, 5))
        + "sample;;0,125;a\n", encoding="utf-8")
    res = cc.analisar(str(p))
    assert res["amostras"][0]["est"].conc == pytest.approx(2.5, abs=0.05)


@pytest.mark.parametrize("linhas,codigo", [
    (["amostra,,0.1,a"], "vazio"),
    (["padrao,1,abc,"], "numero"),
    (["padrao,-1,0.1,"], "conc_negativa"),
    (["outro,1,0.1,"], "tipo"),
    (["amostra,,0.1,"], "sem_nome"),
])
def test_csv_ruim_e_recusado_com_a_linha(tmp_path, linhas, codigo):
    with pytest.raises(cu.ErroCurva) as e:
        cc.analisar(_csv(tmp_path, linhas))
    assert e.value.codigo == codigo


def test_comando_grava_arquivos_nos_dois_idiomas(tmp_path, capsys):
    arq = cc.gerar_exemplo(str(tmp_path))
    for idioma, titulo in (("pt", "curva de calibracao univariada"), ("en", "univariate calibration curve")):
        saida = tmp_path / idioma
        assert cc.executar([arq, "--idioma", idioma, "--saida", str(saida), "--unidade", "mg/L"]) == 0
        assert titulo in capsys.readouterr().out
        for nome in ("resumo_curva.txt", "amostras.csv", "parametros.json", "curva_externa.png",
                     "adicao_01_extrato_C.png"):
            assert (saida / nome).stat().st_size > 0
    en = (tmp_path / "en" / "resumo_curva.txt").read_text(encoding="utf-8")
    assert "Addition extrato_C" in en and "Adicao" not in en and "Curva externa" not in en
    assert cc.executar([str(tmp_path / "nao_existe.csv"), "--idioma", "en"]) == 1
    assert "File not found" in capsys.readouterr().err


def test_todas_as_mensagens_existem_nos_dois_idiomas():
    for tabela in (cc._ERROS, cc._AVISOS, cc._SITUACAO):
        assert all(len(v) == 2 and v[0] and v[1] for v in tabela.values())
    assert len(cc.REQUISITOS["pt"]) == len(cc.REQUISITOS["en"])


@pytest.mark.parametrize("lang,requisitos,pasta", [("pt", "Requisitos e limites (leia antes de rodar)", "resultados_curva"),
                                                   ("en", "Requirements and limits (read before running)", "curve_results")])
def test_tela_3_8_mostra_requisitos_e_roda_o_exemplo(tmp_path, lang, requisitos, pasta):
    """A tela do menu, pela entrada padrao: abre em 3.8, mostra os requisitos e a acao 7 roda o exemplo."""
    env = dict(os.environ, GUARACI_IDIOMA=lang, COLUMNS="110", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", "guaraci"], input="3.8\n7\n\n\nV\nQ\ns\n", capture_output=True,
                       text=True, encoding="utf-8", cwd=tmp_path, env=env, timeout=240)
    assert requisitos in r.stdout, r.stdout[-3000:] + r.stderr[-3000:]
    assert "Traceback" not in r.stdout + r.stderr
    assert (tmp_path / "GUARACI_Exemplo" / "curva" / pasta / "amostras.csv").stat().st_size > 0
