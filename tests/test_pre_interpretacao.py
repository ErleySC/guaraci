"""Pre-interpretacao da rodada (src/guaraci/pre_interpretacao.py).

Rodadas montadas a mao (resumo canonico, auditoria, tabelas): cada teste fixa um numero e confere o nivel, o
criterio e a fonte que saem, e que a leitura nao contradiz as regras do assistente nem o alerta do resumo."""
from __future__ import annotations

import json
import os

import pytest

from guaraci import pre_interpretacao as pi
from guaraci.assistente_regras import avaliar, resultado_de_resumo

AUD_OK = [{"nome": "agrupamento", "severidade": "aviso", "mensagem": "Garantia de agrupamento: medium."},
          {"nome": "duplicatas", "severidade": "ok", "mensagem": "Nenhuma duplicata."}]
AUD_CRIT = AUD_OK + [{"nome": "unidade_independente", "severidade": "critico",
                      "mensagem": "Cada sessao tem UMA classe so'."}]


def _classif(ba_h="1.0000", n_h="18", total="54", unidades="18", perm="0.0050", t2="0", q="0", dmodx="1",
             acc=("1.0000", "1.0000", "1.0000"), garantia="medium", k="3"):
    linhas = [
        "  Input mode                    : csv",
        f"  Grouping guarantee            : {garantia}",
        f"  Total samples                 : {total}",
        f"  Total classes                 : {k}",
        "  Method                        : PLS-DA",
        f"  N unidades independentes      : {unidades}",
        "  Nivel                         : N1 (Classificacao por especie)",
        "  Accuracy (CV)                 : 1.0000",
        "  Balanced accuracy             : 1.0000",
        "  R2Y                           : 1.0000",
        "  Q2                            : 0.9900",
        f"  N outliers T2                 : {t2}",
        f"  N outliers Q                  : {q}",
        f"  N samples outside DModX       : {dmodx}",
        f"  Permutation p-value           : {perm}",
        f"  Holdout n                     : {n_h}",
        f"  Holdout balanced acc          : {ba_h}",
        "  BCa Holdout Bal.acc           : 0.9000 [0.8000, 1.0000]",
        "  --- Accuracy por classe ---   : ",
    ]
    for i, a in enumerate(acc):
        linhas.append(f"    Acc classe_{i}                : {a}")
    return "\n".join(linhas) + "\n"


QUANT = """  Grouping guarantee            : high
  Total samples                 : 48
  N unidades independentes      : 16
  Nivel                         : N3 (Quantificacao de teor)

============================================================
  PLS Regression — Analytical Figures of Merit
============================================================

  Pooled metrics:
    RMSECV ....: {rmsecv}
    R2cv ......: 0.9900
    RMSEP (holdout) : {rmsep}   n=12  R2={r2}  bias=0.010   <- numero publicavel

  Per-species figures of merit:
    Species            LVs   RMSEP  R2val     LOD     LOQ     SEN    SEL
    --------------------------------------------------------------------
    especie_A            3    0.48  0.990    0.06    {loq} 0.00821  0.670
      IC(95%): LOD [0.04-0.10]  LOQ [0.12-0.31]  |  validacao: [1.84, 12.50] DP=5.05
      Intervalo de predicao: NAO_VALIDADO (3 grupo(s) de validacao, minimo 19 p/ alpha=0.05)
"""


def _rodada(tmp_path, resumo, auditoria=AUD_OK, figuras=(), csv_merito=None, pca=None, ids=None):
    pasta = tmp_path / "rodada"
    rel = pasta / "Relatorios"
    rel.mkdir(parents=True)
    (rel / "resumo_modelo.txt").write_text(resumo, encoding="utf-8")
    if auditoria is not None:
        (rel / "auditoria_delineamento.json").write_text(json.dumps(auditoria), encoding="utf-8")
    for f in figuras:
        p = pasta / "Graficos" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"png")
    tab = pasta / "Tabelas"
    tab.mkdir()
    if csv_merito:
        (tab / "regressao_figuras_de_merito.csv").write_text(csv_merito, encoding="utf-8")
    if pca is not None:
        (tab / pi.NOME_RESUMO_PCA).write_text(json.dumps(pca), encoding="utf-8")
    if ids:
        (tab / "amostras_identificadores.csv").write_text(ids, encoding="utf-8")
    return str(pasta)


def _item(res, ident):
    achado = [x for x in res.leituras if x.id == ident or x.id.startswith(ident + "_")]
    assert achado, [x.id for x in res.leituras]
    return achado[0]


# ------------------------------------------------------------------ classificacao
def test_holdout_acima_do_acaso_conta_unidades_e_cita_fonte(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(), figuras=("06_validacao/fig_extra_holdout.png",)))
    x = _item(res, "holdout_vs_acaso")
    assert x.nivel == "ok"
    assert "~6 unidades em 18 leituras" in x.numero        # 18 leituras x 18 unidades / 54 leituras
    assert "doi.org" in x.fonte
    assert any(f.endswith("fig_extra_holdout.png") for f in x.figuras)


def test_holdout_com_intervalo_que_inclui_o_acaso_e_intermediario(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(ba_h="0.6000", n_h="6", total="54", unidades="54")))
    assert _item(res, "holdout_vs_acaso").nivel == "medio"


def test_holdout_no_acaso_e_fora_do_indicado(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(ba_h="0.3000", n_h="30", total="54", unidades="54")))
    assert _item(res, "holdout_vs_acaso").nivel == "ruim"
    assert res.nivel_geral == "ruim"
    assert "✗" in res.manchete


def test_pior_classe_e_nomeada(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(acc=("1.0000", "0.6000", "0.9500"))))
    x = _item(res, "acerto_por_classe")
    assert x.nivel == "medio" and "classe_1" in x.texto
    assert "heurístico" in x.criterio


def test_achados_de_resultado_sao_os_do_assistente(tmp_path):
    """Nada na pre-interpretacao pode dizer o contrario da Leitura do resultado: os achados sao os mesmos."""
    resumo = _classif(perm="0.2000")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo))
    esperados = {a.id for a in avaliar(None, None, resultado_de_resumo(resumo), "PT", momentos=["resultado"])
                 if a.id != "auditoria_critica"}
    obtidos = {x.id.split(":", 1)[1] for x in res.leituras if x.id.startswith("regra:")}
    assert esperados == obtidos and "permutacao_nao_significativa" in obtidos
    assert _item(res, "regra:permutacao_nao_significativa").nivel == "ruim"
    assert res.manchete.startswith("Não cite")


def test_auditoria_critica_poe_teto_na_leitura(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(), auditoria=AUD_CRIT))
    assert res.manchete.startswith("Não cite")
    assert not [x for x in res.leituras if x.nivel == "ok" and x.secao != "delineamento"]
    assert "Rebaixado" in _item(res, "holdout_vs_acaso").texto


def test_sem_auditoria_nao_e_lido_como_sem_problema(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(), auditoria=None))
    assert _item(res, "sem_auditoria").nivel == "inconclusivo"


# ------------------------------------------------------------------ amostras fora do modelo
def test_excesso_de_amostras_fora_do_limite_pela_binomial(tmp_path):
    ids = "ID;indice;T2_outlier;Q_outlier\nS1;0;True;False\nS2;1;True;False\n" + "".join(
        f"S{i};{i};{'True' if i < 12 else 'False'};False\n" for i in range(3, 54))
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(t2="11", q="1", dmodx="2"), ids=ids))
    t2 = _item(res, "fora_T²")
    assert t2.nivel == "medio" and "S1, S2" in t2.texto          # 11/54 >> 5 %
    assert _item(res, "fora_Q").nivel == "ok"                      # 1/54 e' acaso


def test_q_e_dmodx_discordando_vira_nao_da_para_concluir(tmp_path):
    res = pi.interpretar_execucao(_rodada(tmp_path, _classif(q="0", dmodx="18")))
    d = _item(res, "fora_DModX")
    assert d.nivel == "inconclusivo" and "discordam" in d.texto
    assert not any("fora do DModX" in c for c in res.conversas)


# ------------------------------------------------------------------ quantificacao
CSV = ("modelo,n_lv,rmsecv,rpd,rpd_cv,rpd_holdout\n"
       "pooled,,0.40,,,\n"
       "especie_A,3,0.50,,{rpd_cv},\n")


@pytest.mark.parametrize("rmsep,r2,nivel", [("0.500", "0.970", "ok"), ("0.900", "0.900", "medio"), ("0.900", "-0.50", "ruim")])
def test_holdout_da_regressao_usa_o_mesmo_alerta_do_resumo(tmp_path, rmsep, r2, nivel):
    from guaraci.resultados_io import alerta_holdout_regressao
    resumo = QUANT.format(rmsecv="0.400", rmsep=rmsep, r2=r2, loq="0.17")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo, csv_merito=CSV.format(rpd_cv="4.0")))
    x = _item(res, "holdout_vs_cv")
    assert x.nivel == nivel
    alerta = alerta_holdout_regressao({"rmsep": float(rmsep), "r2": float(r2), "n": 12}, 0.4, "pt")
    assert (alerta in x.texto) if alerta else nivel == "ok"


@pytest.mark.parametrize("rpd,nivel,faixa", [(1.5, "ruim", "não utilizável"), (2.7, "medio", "triagem"),
                                             (4.0, "medio", "controle de qualidade")])
def test_rpd_usa_a_faixa_do_programa(tmp_path, rpd, nivel, faixa):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.500", r2="0.97", loq="0.17")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo, csv_merito=CSV.format(rpd_cv=rpd)))
    x = _item(res, "rpd")
    assert x.nivel == nivel and faixa in x.numero
    assert "Esbensen" in x.fonte


def test_rpd_so_recebe_visto_quando_medido_no_teste(tmp_path):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.500", r2="0.97", loq="0.17")
    csv = CSV.format(rpd_cv=4.0).replace("pooled,,0.40,,,", "pooled,,0.40,,,4.0")
    x = _item(pi.interpretar_execucao(_rodada(tmp_path, resumo, csv_merito=csv)), "rpd")
    assert x.nivel == "ok" and "teste" in x.numero


def test_loq_acima_do_menor_teor_validado(tmp_path):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.500", r2="0.97", loq="2.50")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo))
    assert _item(res, "loq").nivel == "medio"
    assert _item(res, "intervalo_predicao").nivel == "inconclusivo"


@pytest.mark.parametrize("rmsep,loq,nivel", [("0.829", "0.17", "inconclusivo"), ("0.170", "0.17", "inconclusivo"),
                                             ("0.100", "0.17", "ok")])
def test_loq_menor_que_o_erro_do_teste_nao_sai_como_bom(tmp_path, rmsep, loq, nivel):
    resumo = QUANT.format(rmsecv="0.400", rmsep=rmsep, r2="0.97", loq=loq)
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo))
    x = _item(res, "loq")
    assert x.nivel == nivel and "RMSEP" in x.numero
    if nivel == "inconclusivo":
        assert "baixo demais" in x.texto


def test_r2_alto_com_rpd_baixo_conversa(tmp_path):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.500", r2="0.97", loq="0.17")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo, csv_merito=CSV.format(rpd_cv="1.5")))
    assert any("R² × RPD" in c for c in res.conversas)


# ------------------------------------------------------------------ PCA
def test_resumo_pca_mede_o_que_o_grafico_mostra():
    import numpy as np
    rng = np.random.default_rng(0)
    S = np.vstack([rng.normal(0, 0.1, (10, 3)), rng.normal(5, 0.1, (10, 3))])
    d = pi.resumo_pca(S, [70.0, 20.0, 5.0], ["a"] * 10 + ["b"] * 10)
    assert d["fracao_centro_proprio"] == 1.0 and d["var_pct"][:2] == [70.0, 20.0]
    misturado = pi.resumo_pca(rng.normal(0, 1, (40, 2)), [50.0, 30.0], ["a", "b"] * 20)
    assert misturado["fracao_centro_proprio"] < 0.9


def test_exploratorio_sem_validacao_nao_cobra_garantia_de_grupo(tmp_path):
    resumo = _classif().replace("N1 (Classificacao por especie)", "N1")
    pasta = _rodada(tmp_path / "Exploratory", resumo, pca={"var_pct": [60.0, 20.0], "fracao_centro_proprio": 0.7,
                                                           "fracao_por_classe": {"a": 0.5, "b": 0.9}},
                    figuras=("02_exploracao_PCA_HCA/fig1_pca_scores.png",))
    # sem config_efetiva.yaml o tipo vem da pasta-mae ("Exploratory/...")
    os.rename(pasta, os.path.join(os.path.dirname(pasta), "PCA_x"))
    pasta = os.path.join(os.path.dirname(pasta), "PCA_x")
    res = pi.interpretar_execucao(pasta)
    assert res.tipo == "exploratorio"
    assert _item(res, "pca_separacao").nivel == "medio"
    assert not [x for x in res.leituras if x.id == "garantia_agrupamento"]
    assert not [x for x in res.leituras if x.secao == "outliers"]      # T2/Q do resumo sao do PLS-DA


# ------------------------------------------------------------------ geral
def test_todo_veredito_traz_criterio_e_fonte_ou_marca_de_heuristico(tmp_path):
    resumo = _classif(acc=("1.0000", "0.6000", "0.9500"), t2="11")
    for res in (pi.interpretar_execucao(_rodada(tmp_path / "c", resumo)),
                pi.interpretar_execucao(_rodada(tmp_path / "q", QUANT.format(rmsecv="0.4", rmsep="0.9", r2="0.9", loq="2.5"),
                                                csv_merito=CSV.format(rpd_cv="2.2")))):
        for x in res.leituras:
            if x.nivel in ("ok", "medio", "ruim"):
                assert x.criterio, x.id
                assert x.fonte or "heurístico" in x.criterio or x.id.startswith("regra:"), x.id


def test_sem_resumo_nao_quebra(tmp_path):
    pasta = tmp_path / "vazia"
    pasta.mkdir()
    res = pi.interpretar_execucao(str(pasta))
    assert _item(res, "sem_resumo").nivel == "inconclusivo"


def test_grava_markdown_nos_dois_idiomas(tmp_path):
    pasta = _rodada(tmp_path, _classif())
    destino, res = pi.gravar_pre_interpretacao(pasta, "PT")
    texto = open(destino, encoding="utf-8").read()
    assert destino.endswith(os.path.join("Relatorios", pi.NOME_ARQUIVO))
    assert texto.startswith("# Pré-interpretação") and "Limites desta leitura" in texto
    _d, en = pi.gravar_pre_interpretacao(pasta, "EN")
    md = pi.formatar_markdown(en)
    assert md.startswith("# Preliminary interpretation") and "Critério" not in md and "Próximo" not in md
    assert pi.formatar_terminal(en).startswith("Preliminary interpretation (summary)")


def test_tela_validacao_da_web_mostra_a_pre_interpretacao(tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    def _validacao():
        from guaraci.app_logic import list_figures, load_summary
        from guaraci.app_tabs import validacao
        from tests._web_apoio import TOKENS
        validacao.render(lambda s: s, lambda: TOKENS, load_summary, list_figures)

    pasta = _rodada(tmp_path, _classif(ba_h="0.3000", n_h="30", total="54", unidades="54"))
    at = AppTest.from_function(_validacao, default_timeout=60)
    at.session_state["ultima_pasta"] = pasta
    at.session_state["lang"] = "PT"
    at.run()
    assert not at.exception, [str(e.value) for e in at.exception]
    texto = "\n".join(str(e.value) for e in at.markdown)
    assert "Acerto no teste (holdout) comparado ao acaso" in texto and "✗" in texto


def test_execucao_pela_web_grava_a_pre_interpretacao(tmp_path):
    """A gravacao da web engole erros (e' complemento); sem este teste um nome errado passava calado."""
    pytest.importorskip("streamlit")
    from types import SimpleNamespace

    from guaraci.app_logic import LogThreadSafe
    from guaraci.app_tabs import modelo

    pasta = _rodada(tmp_path, _classif())
    estado: dict = {}
    modelo._rodar_worker(SimpleNamespace(executar=lambda cfg: None), SimpleNamespace(output_folder=pasta),
                         LogThreadSafe(), estado)
    assert estado["erro"] is None
    assert os.path.isfile(os.path.join(pasta, "Relatorios", pi.NOME_ARQUIVO))


# ------------------------------------------------------------------ idioma e explicacoes (sem o portugues forcado do conftest)
def _todas_as_situacoes(tmp_path):
    ids = "ID;indice;T2_outlier;Q_outlier\n" + "".join(f"S{i};{i};{'True' if i < 12 else 'False'};False\n" for i in range(54))
    yield _rodada(tmp_path / "c", _classif(t2="12", dmodx="18", acc=("1.0000", "0.6000", "0.9500")), auditoria=AUD_CRIT, ids=ids,
                  figuras=("06_validacao/fig_extra_holdout.png",))
    yield _rodada(tmp_path / "q", QUANT.format(rmsecv="0.4", rmsep="0.9", r2="0.3", loq="2.5"), csv_merito=CSV.format(rpd_cv="1.5"))
    yield _rodada(tmp_path / "p", _classif(), pca={"var_pct": [60.0, 20.0], "fracao_centro_proprio": 0.5,
                                                    "fracao_por_classe": {"a": 0.4, "b": 0.6}})


@pytest.mark.parametrize("lang", ["PT", "EN"])
def test_todo_item_explica_o_termo_e_a_marca(tmp_path, monkeypatch, lang):
    monkeypatch.setenv("GUARACI_IDIOMA", lang.lower())
    for pasta in _todas_as_situacoes(tmp_path):
        res = pi.interpretar_execucao(pasta, lang)
        for x in res.leituras:
            assert pi.explicar(x.id, lang == "PT"), x.id
            assert x.porque or x.secao == "exploracao" and x.nivel == "info", x.id
        md = pi.formatar_markdown(res)
        assert ("Termos usados nesta rodada" if lang == "PT" else "Terms used in this run") in md
        assert ("O que não permite concluir" if lang == "PT" else "What it does not allow you to conclude") in md
        assert ("O que significam as marcas" if lang == "PT" else "What the marks mean") in md


def test_ingles_nao_tem_portugues_e_portugues_nao_tem_ingles(tmp_path, monkeypatch):
    from guaraci.idioma_relatorio import vazamentos
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    for pasta in _todas_as_situacoes(tmp_path):
        md = pi.formatar_markdown(pi.interpretar_execucao(pasta, "EN"))
        termos = pi.formatar_terminal(pi.interpretar_execucao(pasta, "EN"))
        # nomes de arquivo e de pasta da rodada de teste (criada com nomes em portugues) nao contam
        limpo = "\n".join(l for l in (md + termos).splitlines() if "Graficos" not in l and "Tabelas" not in l)
        limpo = limpo.replace("PLS-DA", "").replace("pre_interpretacao.md", "").replace("resumo_modelo.txt", "").replace("Cada sessao tem UMA classe so'.", "")
        assert vazamentos(limpo, "en") == [], vazamentos(limpo, "en")
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    for pasta in _todas_as_situacoes(tmp_path / "pt"):
        md = pi.formatar_markdown(pi.interpretar_execucao(pasta, "PT"))
        assert "medium" not in md and "Why" not in md and vazamentos(md, "pt") == [], vazamentos(md, "pt")


def test_web_grava_no_idioma_da_tela_mesmo_com_o_ambiente_no_outro(tmp_path, monkeypatch):
    pytest.importorskip("streamlit")
    from types import SimpleNamespace

    from guaraci.app_logic import LogThreadSafe
    from guaraci.app_tabs import modelo

    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    pasta = _rodada(tmp_path, _classif())
    modelo._rodar_worker(SimpleNamespace(executar=lambda cfg: None), SimpleNamespace(output_folder=pasta),
                         LogThreadSafe(), {}, "PT")
    with open(os.path.join(pasta, "Relatorios", pi.NOME_ARQUIVO), encoding="utf-8") as fh:
        assert fh.read().startswith("# Pré-interpretação")


def test_texto_das_regras_sai_acentuado_em_portugues():
    from guaraci.assistente_regras import REGRAS
    for r in REGRAS:
        if r.momento == "resultado":
            texto = pi._acentos(f"{r.causa[0]} {r.fazer[0]}")
            sobras = [w for w in ("nao", "Nao", "selecao", "sessao", "validacao", "metricas", "metrica", "numero", "quimica")
                      if f" {w} " in f" {texto} "]
            assert not sobras, (r.id, sobras)


@pytest.mark.parametrize("lang,esperado,proibido", [("PT", "Não cite", "Utilizável"), ("EN", "Do not cite", "Usable")])
def test_quantificacao_que_nao_rodou_nao_sai_como_utilizavel(tmp_path, lang, esperado, proibido):
    """Teste de estresse de 2026-12-27: sem regressao (ETAPAS_COM_FALHA.txt) a manchete dizia 'utilizavel'."""
    from guaraci.cartao_resultado import ler_falhas_etapa, montar_cartao
    pasta = _rodada(tmp_path, _classif())
    with open(os.path.join(pasta, "ETAPAS_COM_FALHA.txt"), "w", encoding="utf-8") as fh:
        fh.write("Esta execucao terminou SEM parte do resultado principal.\n\n"
                 "- Regressao PLS nao rodou: todos os teores sao iguais (variancia ~ 0).\n")
    res = pi.interpretar_execucao(pasta, lang)
    assert res.manchete.startswith(esperado) and proibido not in res.manchete
    assert _item(res, "etapa_falhou").nivel == "ruim"
    cartao = montar_cartao(_classif(), [], lang, ler_falhas_etapa(pasta))
    assert cartao["veredito"] == "nao_citar" and proibido not in cartao["veredito_txt"]


# ------------------------------------------------------------------ avisos da rodada
def test_coleta_guarda_aviso_de_log_e_warning_e_solta_ao_sair():
    import logging
    import warnings

    from guaraci import coleta_avisos
    log = logging.getLogger("guaraci.teste_coleta")
    logging.getLogger("guaraci").setLevel("INFO")
    with coleta_avisos.coletar() as avisos:
        log.warning("  [AVISO] primeiro")
        log.info("  [ALERTA] segundo")
        log.info("linha comum")
        with warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn("terceiro", UserWarning)
    log.warning("depois")
    assert avisos == ["[AVISO] primeiro", "[ALERTA] segundo", "terceiro"]


@pytest.mark.parametrize("lang,rotulo,fazer", [("PT", "Avisos que o programa emitiu", "Colete mais amostras"),
                                              ("EN", "Warnings the program raised", "Collect more independent")])
def test_avisos_gravados_saem_no_relatorio_com_orientacao_so_quando_ha_base(tmp_path, lang, rotulo, fazer):
    from guaraci import coleta_avisos
    pasta = _rodada(tmp_path, _classif())
    coleta_avisos.gravar(pasta, ["[AVISO] alpha=0.05 NAO e' alcancavel com 6 amostra(s)", "[AVISO] mensagem sem orientacao",
                                 "[AVISO] mensagem sem orientacao"])
    res = pi.interpretar_execucao(pasta, lang)
    meus = [a for a in res.avisos if "alpha=0.05" in a.mensagem or "sem orienta" in a.mensagem]
    assert len(meus) == 2 and meus[0].fazer.startswith(fazer)
    assert not meus[1].fazer and not meus[1].pode_indicar
    md = pi.formatar_markdown(res)
    assert rotulo in md and "alpha=0.05" in md


def test_todo_termo_tem_os_tres_textos_nos_dois_idiomas():
    from guaraci.pre_interpretacao_guia import TERMOS
    for t in TERMOS:
        for par in (t.nome, t.o_que_e, t.como_ler, t.nao_diz):
            assert par[0] and par[1], t.chave


@pytest.mark.parametrize("lang,titulo", [("PT", "Termos dos resultados"), ("EN", "Result terms")])
def test_tela_de_termos_do_menu_abre_um_termo_e_volta(monkeypatch, lang, titulo):
    from guaraci import guaraci as g
    teclas = iter(["2", "v"])
    monkeypatch.setattr(g, "_lang", lambda: lang)
    monkeypatch.setattr(g, "_input", lambda *a, **k: next(teclas))
    monkeypatch.setattr(g, "_pause", lambda *a, **k: None)
    monkeypatch.setattr(g, "_cls", lambda: None)
    with g.console.capture() as cap:
        g._menu_termos()
    texto = cap.get()
    assert titulo in texto and "holdout" in texto.lower()


@pytest.mark.parametrize("lang,titulo,ressalva", [("PT", "Antes de citar os números:", "não o cite como desempenho"),
                                                  ("EN", "Before citing the numbers:", "do not cite it as performance")])
def test_resumo_da_tela_nao_aprova_rpd_que_o_teste_desmente(tmp_path, lang, titulo, ressalva):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.900", r2="0.97", loq="0.17")
    res = pi.interpretar_execucao(_rodada(tmp_path, resumo, csv_merito=CSV.format(rpd_cv="10.0")), lang)
    assert _item(res, "rpd").nivel == "medio"
    assert not any("R² × RPD" in c for c in res.conversas)      # o RPD e' alto: a ressalva e' outra
    tela = pi.formatar_terminal(res)
    antes, depois = tela.split(titulo)[1].split("\n\n", 1)
    assert "RPD" in antes and ressalva in antes                 # a ressalva fica no bloco das ressalvas
    assert "may indicate" not in tela and "pode indicar" not in tela   # o texto longo fica no arquivo


@pytest.mark.parametrize("lang,titulo", [("PT", "# Resumo da pré-interpretação"), ("EN", "# Preliminary interpretation: summary")])
def test_grava_resumo_de_uma_pagina_separado_do_completo(tmp_path, lang, titulo):
    resumo = QUANT.format(rmsecv="0.400", rmsep="0.900", r2="0.97", loq="0.17")
    pasta = _rodada(tmp_path, resumo, csv_merito=CSV.format(rpd_cv="10.0"))
    completo, _res = pi.gravar_pre_interpretacao(pasta, lang)
    curto = open(os.path.join(os.path.dirname(completo), "pre_interpretacao_resumo.md"), encoding="utf-8").read()
    assert curto.startswith(titulo) and pi.NOME_ARQUIVO in curto and "RPD" in curto
    assert len(curto.split()) < len(open(completo, encoding="utf-8").read().split()) / 2
    assert "doi.org" not in curto          # criterio e fonte ficam no completo
    if lang == "EN":
        from guaraci.idioma_relatorio import vazamentos
        limpo = curto.replace("PLS-DA", "").replace("pre_interpretacao.md", "")
        assert vazamentos(limpo, "en") == [], vazamentos(limpo, "en")
