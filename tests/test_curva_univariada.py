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
    np.testing.assert_allclose([e.ic_inf, e.ic_sup], REF["adicao"]["ic"], rtol=1e-4)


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


# ---------------------------------------------------------------- exemplos publicados com resposta conhecida
PUB = json.loads((Path(__file__).parent / "oraculos_publicados" / "curva_publicados.json").read_text(encoding="utf-8"))


def test_nist_norris_valores_certificados():
    n = PUB["norris"]
    r = cu.ajustar_reta(n["x"], n["y"])
    np.testing.assert_allclose([r.a, r.b, r.ep_a, r.ep_b, r.s, r.r2],
                               [n[k] for k in ("a", "b", "ep_a", "ep_b", "s", "r2")], rtol=1e-11)


def test_massart_exemplo_7_regressao_inversa():
    m = PUB["massart_ex7"]
    r = cu.ajustar_reta(m["x"], m["y"])
    for caso in m["casos"]:
        e = cu.estimar_amostra(r, caso["sinais"])
        assert (round(e.conc, 1), round(e.ic_sup - e.conc, 1)) == (caso["conc"], caso["meio_ic"])


def test_din_32645_meio_intervalo():
    d = PUB["din32645"]
    e = cu.estimar_amostra(cu.ajustar_reta(d["x"], d["y"], alpha=d["alpha"]), [d["sinal"]])
    assert round(e.ic_sup - e.conc, 5) == d["meio_ic"]


def test_adicao_de_padrao_publicada_nandrolona():
    n = PUB["nandrolona"]
    r, e = cu.adicao_padrao(n["x"], n["y"])
    assert int(r.b) == n["b"] and round(e.conc, 2) == n["conc"]
    assert [round(e.ic_inf, 2), round(e.ic_sup, 2)] == n["ic"]


@pytest.mark.parametrize("n_brancos,ruido_branco", [(2, 1), (3, 1), (7, 1), (3, 3)])
def test_cobertura_da_adicao_com_branco_por_simulacao(n_brancos, ruido_branco):
    """A parcela do branco nao tem referencia externa: a conferencia e' a cobertura do IC de 95 %."""
    rng = np.random.default_rng(1)
    x, sinais_sem_branco = np.arange(6.0), []
    dentro = 0
    for _ in range(3000):
        y = 10 + (2.0 + x) + rng.normal(0, 0.1, x.size)
        brancos = 10 + rng.normal(0, 0.1 * ruido_branco, n_brancos)
        _r, e = cu.adicao_padrao(x, y, brancos)
        dentro += e.ic_inf <= 2.0 <= e.ic_sup
        _r, s = cu.adicao_padrao(x, y - brancos.mean())                     # mesma conta sem a parcela
        sinais_sem_branco.append(s.ic_inf <= 2.0 <= s.ic_sup)
    assert 0.935 < dentro / 3000 < 0.970
    assert dentro / 3000 > np.mean(sinais_sem_branco)


# ---------------------------------------------------------------- dados ruins
@pytest.mark.parametrize("escala", [1e-12, 1e-10, 1.0, 1e9])
def test_escala_da_concentracao_nao_muda_o_resultado(escala):
    """mol/L: arredondar a casas decimais fixas juntava todas as concentracoes em uma."""
    x = np.array([1.0, 1, 2, 2, 4, 4, 8, 8])
    y = 0.01 + 0.05 * x + 0.001 * np.tile([1, -1], 4)
    ref = cu.ajustar_reta(x, y)
    r = cu.ajustar_reta(x * escala, y)
    lof = cu.falta_de_ajuste(r)
    assert lof.niveis == 4 and lof.F == pytest.approx(cu.falta_de_ajuste(ref).F)
    assert cu.estimar_amostra(r, [0.16]).conc == pytest.approx(cu.estimar_amostra(ref, [0.16]).conc * escala)


def test_curvatura_detectada_com_sinal_pequeno():
    """Sinal em amperes: a tolerancia absoluta antiga declarava 'sem falta de ajuste' para qualquer curva."""
    x = np.repeat([1.0, 2, 4, 6, 8], 2)
    y = (1 - np.exp(-0.4 * x)) * 1e-12 + np.tile([1, -1], 5) * 1e-15
    lof = cu.falta_de_ajuste(cu.ajustar_reta(x, y))
    assert lof.computavel and lof.p < 1e-6


def test_pontos_exatos_nao_viram_lod_zero(tmp_path):
    res = cc.analisar(_csv(tmp_path, [f"padrao,{c},{2 * c + 1}," for c in (1, 2, 4, 6, 8)] + ["amostra,,9,a"]))
    assert res["externa"]["limites"].lod is None
    codigos = [c for c, _ in res["avisos"]]
    assert "sem_ruido" in codigos and "lod_nao_calculado" not in codigos


def test_cabecalho_e_tipo_com_acento(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("Tipo;Concentração;Sinal;Amostra;Diluição\n" + "".join(
        f"Padrão;{c};{0.05 * c + 0.001 * (c % 2)};;\n" for c in (1, 2, 3, 4, 5)) + "Amostra;;0,125;água;2\n",
        encoding="latin-1")
    res = cc.analisar(str(p))
    assert res["amostras"][0]["diluicao"] == 2


@pytest.mark.parametrize("linhas,aviso", [
    (["branco,,0.9,", "branco,,0.91,"] + [f"adicao,{c},{0.2 + 0.05 * c + 0.001 * (c % 3)},b" for c in (0, 2, 4, 6)],
     "intercepto_negativo"),
    ([f"adicao,{c},{5 + 0.05 * c + 0.0005 * (i % 2)},b" for i, c in enumerate((0, 0.5, 1, 1.5, 2))], "adicao_pequena"),
])
def test_avisos_de_adicao_suspeita(tmp_path, linhas, aviso):
    assert aviso in [c for c, _ in cc.analisar(_csv(tmp_path, linhas))["avisos"]]


def test_linha_incompleta_e_informada_sem_nan(tmp_path):
    with pytest.raises(cu.ErroCurva) as e:
        cc.analisar(_csv(tmp_path, ["padrao,1"]))
    assert e.value.codigo == "numero" and e.value.dados["valor"] == ""


# ---------------------------------------------------------------- diagnosticos (cenarios aleatorios)
@pytest.mark.parametrize("peso", ["nenhum", "1/x2"])
def test_mandel_e_ponto_suspeito_iguais_ao_r(peso):
    r = cu.ajustar_reta(D["x"], D["y"], peso)
    ref = REF["diag_" + peso]
    np.testing.assert_allclose(cu.teste_curvatura(r), ref["mandel"][0], rtol=1e-8)
    i, p = cu.ponto_suspeito(r)
    assert i == ref["indice"][0]
    np.testing.assert_allclose(p, ref["p"][0], rtol=1e-8)


def test_curvatura_e_ponto_discrepante_sao_avisados_sem_replica(tmp_path):
    curva = [f"adicao,{c},{0.05 * (c + 3) - 0.0006 * (c + 3) ** 2 + 0.0002 * (-1) ** c},a" for c in range(8)]
    res = cc.analisar(_csv(tmp_path, curva))
    assert "curvatura" in [c for c, _ in res["avisos"]] and res["amostras"][0]["situacao"] == "curva_reprovada"
    errado = [f"padrao,{c},{0.05 * c + 0.0005 * (-1) ** c + (0.08 if c == 5 else 0)}," for c in range(1, 10)]
    avisos = dict(cc.analisar(_csv(tmp_path, errado))["avisos"])
    assert avisos["ponto_suspeito"]["x"] == 5


def test_preparacoes_que_discordam_nao_saem_como_ok(tmp_path):
    res = cc.analisar(_csv(tmp_path, PADROES + ["amostra,,0.16,a", "amostra,,0.161,a", "amostra,,0.41,a"]))
    assert res["amostras"][0]["situacao"] == "preparacoes_discordam"
    assert "NAO CONFIAVEL (preparacoes discordam)" in cc.relatorio(res, en=False)


def test_alarme_falso_em_dado_limpo_fica_baixo(tmp_path):
    """Dado linear com ruido constante: quantas vezes um detector reclama sem motivo (semente fixa)."""
    rng = np.random.default_rng(5)
    x = np.repeat([1.0, 2, 4, 6, 8, 10], 2)
    alarmes = 0
    for _ in range(1000):
        r = cu.ajustar_reta(x, 0.01 + 0.05 * x + rng.normal(0, 0.004, x.size))
        lof = cu.falta_de_ajuste(r)
        alarmes += bool(lof.p < 0.05 or cu.teste_curvatura(r) < 0.05 or cu.ponto_suspeito(r)[1] < 0.01)
    assert alarmes / 1000 < 0.13


def test_muitas_amostras_e_adicoes_nao_travam(tmp_path):
    linhas = PADROES + [f"amostra,,0.16,s{i}" for i in range(3000)]
    linhas += [f"adicao,{c},{0.05 * (c + 3)},x{i}" for i in range(60) for c in (0, 2, 4)]
    res = cc.analisar(_csv(tmp_path, linhas))
    assert len(res["amostras"]) == 3060
    texto = cc.gravar(res, str(tmp_path / "s"), en=True)
    assert len(list((tmp_path / "s").glob("adicao_*.png"))) == cc.MAX_FIGURAS and "Only the first 50" in texto


def test_numeros_absurdos_sao_recusados_sem_estourar():
    with pytest.raises(cu.ErroCurva):
        cu.ajustar_reta([1, 2, 3], [1e200, 2e200, 3.1e200])


def test_ponto_suspeito_com_dispersao_crescente_manda_testar_o_peso(tmp_path):
    """Ruido proporcional e nenhum erro grosseiro: sem peso o topo "destoa"; a mensagem aponta o peso, que resolve."""
    z = np.random.default_rng(0).standard_normal((5, 4))
    linhas = [(x, 2.0 * x * (1 + 0.08 * z[i, k])) for i, x in enumerate((1, 5, 25, 100, 500)) for k in range(4)]
    p = tmp_path / "c.csv"
    p.write_text("tipo,concentracao,sinal,amostra\n" + "".join(f"padrao,{x},{y},\n" for x, y in linhas), encoding="utf-8")
    sem_peso = {c for c, _ in cc.analisar(str(p))["avisos"]}
    assert {"heterocedastico", "ponto_suspeito_disperso"} <= sem_peso and "ponto_suspeito" not in sem_peso
    assert not {"ponto_suspeito", "ponto_suspeito_disperso"} & {c for c, _ in cc.analisar(str(p), "1/x2")["avisos"]}
