"""app_tabs/validacao.py — Tela (Validation): figuras e métricas da última
execução. Extraído de app_quimiometria.py (item 18).
"""
from __future__ import annotations

import os
from typing import Callable, Dict

import pandas as pd
import streamlit as st

from guaraci import web_seguranca as _ws

from guaraci.resumo_parse import parse_accuracy_by_class
from guaraci.config import NOME_TABELAS, pasta_execucao

_CATS = {
    "All":              "",
    "PCA":              "pca",
    "PLS-DA scores":    "plsda",
    "Outliers (T²/Q)":  "outlier",
    "Confusion":        "confus",
    "ROC / AUC":        "roc",
    "VIP / SR":         "vip",
    "Loading":          "loading",
    "HCA":              "hca",
    "OPLS-DA":          "opls",
    "DD-SIMCA":         "ddsimca",
    "Cooman's Plot":    "cooman",
    "S-Plot":           "splot",
    "Permutation":      "permut",
    "Wold":             "wold",
    "Benchmark":        "benchmark",
    "Monte Carlo CV":   "monte_carlo",
    "DET curves":       "fig_det",
    "SHAP":             "fig_shap",
}


#: R5-20 (revisao cega 2026-09-26): legenda/texto alternativo das figuras. Antes
#: era o nome do arquivo (o que o leitor de tela anunciava). Chave = trecho do
#: nome do arquivo; valor = (PT, EN).
_LEGENDAS_FIG = [
    ("espectros_medios", ("Espectros médios por classe (dado bruto)", "Mean spectra per class (raw data)")),
    ("pca_scores", ("Scores da PCA: agrupamento natural das amostras", "PCA scores: natural grouping of the samples")),
    ("plsda_scores", ("Scores do PLS-DA: separação entre classes", "PLS-DA scores: class separation")),
    ("outliers", ("T² de Hotelling × resíduo Q: amostras atípicas", "Hotelling T² vs Q residual: atypical samples")),
    ("confusao", ("Matriz de confusão e métricas por classe", "Confusion matrix and per-class metrics")),
    ("vip", ("Importância das variáveis (VIP) com intervalo bootstrap", "Variable importance (VIP) with bootstrap interval")),
    ("selecao_lvs", ("Escolha do número de variáveis latentes", "Choice of the number of latent variables")),
    ("benchmark", ("Comparação entre classificadores", "Classifier comparison")),
    ("det_curvas", ("Curvas DET (erros de detecção)", "DET curves (detection errors)")),
    ("holdout", ("Validação cruzada × holdout", "Cross-validation vs holdout")),
    ("roc", ("Curvas ROC por classe", "ROC curves per class")),
    ("sr_vip", ("Razão de seletividade e VIP ao longo do espectro", "Selectivity ratio and VIP along the spectrum")),
    ("pls_regressao", ("Regressão PLS: previsto × referência", "PLS regression: predicted vs reference")),
    ("merito", ("Figuras de mérito da quantificação", "Quantification figures of merit")),
    ("wold", ("Teste de permutação de Wold", "Wold permutation test")),
    ("splot", ("S-plot do OPLS-DA", "OPLS-DA S-plot")),
    ("ddsimca", ("Aceitação do DD-SIMCA por classe", "DD-SIMCA acceptance per class")),
    ("opls_scores", ("Scores do OPLS-DA", "OPLS-DA scores")),
]


def legenda_figura(nome_arquivo: str, pt: bool) -> str:
    """Descricao legivel da figura (legenda e texto alternativo)."""
    base = nome_arquivo.lower()
    for chave, (t_pt, t_en) in _LEGENDAS_FIG:
        if chave in base:
            return t_pt if pt else t_en
    return nome_arquivo


def _mostrar_pre_interpretacao(T: Callable[[str], str], pasta: str) -> None:
    pt = st.session_state.get("lang") == "PT"
    try:
        from guaraci import pre_interpretacao as pi
        res = pi.interpretar_execucao(pasta, "PT" if pt else "EN")
    except Exception:  # noqa: BLE001 -- complemento de leitura; a tela continua sem ele
        return
    with st.expander(T("🧭 Preliminary interpretation (pre_interpretacao.md)"), expanded=True):
        st.markdown(f"**{res.manchete}**")
        for frase in res.conversas:
            st.markdown(f"- {frase}")
        for x in res.leituras:
            simbolo, rot_pt, rot_en = pi.NIVEIS[x.nivel]
            detalhe = [pi.explicar(x.id, pt), f"**{'Marca' if pt else 'Mark'} {simbolo}:** {pi.SIGNIFICADO_NIVEL[x.nivel][0 if pt else 1]}"]
            if x.numero:
                detalhe.append(f"**{'Número' if pt else 'Number'}:** {x.numero}")
            if x.criterio:
                detalhe.append(f"**{'Critério' if pt else 'Criterion'}:** {x.criterio}")
            if x.fonte:
                detalhe.append(f"**{'Fonte' if pt else 'Source'}:** {x.fonte}")
            linhas = [f"{simbolo} **{x.titulo}** · *{rot_pt if pt else rot_en}*"]
            if x.porque and x.porque != x.titulo:
                linhas.append(f"{'Por que' if pt else 'Why'}: {x.porque}")
            partes = (("O que significa", "What it means", x.texto), ("Pode indicar", "It may indicate", x.pode_indicar),
                      ("Não permite concluir", "Does not allow concluding", x.nao_permite), ("O que fazer", "What to do", x.fazer))
            linhas += [f"**{rp if pt else re_}:** {v}" for rp, re_, v in partes if v and v != x.titulo]
            st.markdown("  \n".join(linhas), help="\n\n".join(d for d in detalhe if d))
        if res.avisos:
            st.markdown("**" + ("Avisos que o programa emitiu nesta rodada" if pt else "Warnings raised in this run") + "**")
            for a in res.avisos:
                extra = [f"*{rp if pt else re_}:* {v}" for rp, re_, v in
                         (("Pode indicar", "May indicate", a.pode_indicar), ("O que fazer", "What to do", a.fazer)) if v]
                st.markdown("  \n".join([f"- {a.origem}: {a.mensagem}"] + extra))
        for limite in res.limites:
            st.caption(limite)


def render(T: Callable[[str], str], tok: Callable[[], Dict[str, str]],
           load_summary: Callable[[str], str], list_figures: Callable[[str], list]) -> None:
    """Renderiza a aba Validation. `load_summary`/`list_figures` são as
    versões cacheadas (@st.cache_data) definidas em app_quimiometria.py."""
    st.subheader(T("Validation Results"))
    pt = st.session_state.get("lang") == "PT"   # mesmo padrao de _T: sem idioma na sessao, ingles
    st.caption("📊 Figuras e métricas da última execução (tela Modelo)." if pt else
               "📊 Figures and metrics generated by the last pipeline run (Model screen).")
    pasta_v = st.session_state.get("ultima_pasta")

    if not pasta_v or not os.path.isdir(pasta_v):
        st.info(T("No results yet. Run the pipeline in the Model tab."))
        return

    # Manchete primeiro (W3, pesquisa de 2026-12-26): metrica do teste, intervalo e veredito. O resumo bruto
    # continua logo abaixo, recolhido.
    from guaraci.app_tabs import cartao as _cartao
    _cartao.render(pasta_v, tok)
    st.caption(("Pasta: " if pt else "Folder: ") + f"`{os.path.abspath(pasta_v)}`")

    # Pre-interpretacao: a mesma do arquivo pre_interpretacao.md, no idioma da tela; o "?" de cada item explica o termo
    _mostrar_pre_interpretacao(T, pasta_v)

    # Numeric summary
    resumo_txt = load_summary(pasta_v)          # chaves fixas: so' para extrair numeros
    from guaraci.app_logic import load_summary_text
    exibir = load_summary_text(pasta_v) or resumo_txt   # o .txt no idioma da execucao
    if exibir:
        with st.expander(T("📋 Model summary (resumo_modelo.txt)"), expanded=False):
            # Split into main section and notes section for cleaner display
            marca = next((m for m in ("Methodological Notes", "Notas metodologicas") if m in exibir), None)
            if marca:
                notes_part = exibir[exibir.find(marca):].strip()
                main_part = exibir[:exibir.find(marca)].rstrip().rstrip("-").strip()
                st.code(main_part, language="text")
                with st.expander(T("📋 Methodological Notes (for peer review)"), expanded=False):
                    st.code(notes_part, language="text")
            else:
                st.code(exibir, language="text")

    # ── Per-Class Accuracy table (extracted from summary) ───────────────
    if resumo_txt:
        acc_map = parse_accuracy_by_class(resumo_txt)
        if acc_map:
            with st.expander(T("📊 Accuracy by Class"), expanded=True):
                _df_acc = pd.DataFrame(
                    list(acc_map.items()), columns=["Class", "Accuracy (recall)"]
                ).sort_values("Accuracy (recall)")
                # Color: red < 0.7, yellow 0.7-0.9, green >= 0.9
                # Cores vindas dos design tokens do tema ativo → contraste
                # correto em claro E escuro (não mais hex claros fixos).
                _tkc = tok()
                def _cor_acc(v: object) -> str:  # Scalar compat
                    fv = float(v)  # type: ignore[arg-type]    # a coluna so' traz acuracias numericas (parse_accuracy_by_class)
                    if fv >= 0.90:
                        return (f"background-color:{_tkc['success_bg']};"
                                f"color:{_tkc['success']}")
                    if fv >= 0.70:
                        return (f"background-color:{_tkc['warn_bg']};"
                                f"color:{_tkc['warn']}")
                    return (f"background-color:{_tkc['error_bg']};"
                            f"color:{_tkc['error']}")
                st.dataframe(
                    _df_acc.style.map(
                        _cor_acc, subset=["Accuracy (recall)"]),
                    use_container_width=True, hide_index=True, height=min(400, 35 * len(_df_acc) + 38))

    # ── Benchmark and MC CV tables (if they exist) ───────────────────
    _bench_csv_v = os.path.join(pasta_execucao(pasta_v, NOME_TABELAS),
                                "benchmark_classifiers.csv")
    _mc_csv_v    = os.path.join(pasta_execucao(pasta_v, NOME_TABELAS), "monte_carlo_cv.csv")
    if os.path.exists(_bench_csv_v) or os.path.exists(_mc_csv_v):
        with st.expander(T("🏅 Classifier Benchmark"), expanded=False):
            if os.path.exists(_bench_csv_v):
                try:
                    _df_b = pd.read_csv(_bench_csv_v, sep=";", decimal=",")
                    st.markdown(T("**Auto-Benchmark — Balanced Accuracy by model (GroupKFold)**"))
                    st.dataframe(_df_b, use_container_width=True)
                except (pd.errors.ParserError, OSError, UnicodeDecodeError) as _e_b:
                    st.warning(f"Error reading benchmark CSV: {_ws.msg_segura(_e_b)}")
            if os.path.exists(_mc_csv_v):
                try:
                    _df_mc = pd.read_csv(_mc_csv_v, sep=";", decimal=",")
                    st.markdown(T("**Monte Carlo CV — 95% CI by percentile**"))
                    st.dataframe(_df_mc, use_container_width=True)
                except (pd.errors.ParserError, OSError, UnicodeDecodeError) as _e_mc:
                    st.warning(f"Error reading MC CV CSV: {_ws.msg_segura(_e_mc)}")

    # Gallery filtered by figure category
    imgs_v = list_figures(pasta_v)
    if imgs_v:
        st.markdown(f"**{len(imgs_v)} figuras geradas**" if pt else f"**{len(imgs_v)} figures generated**")
        filtro_v = st.selectbox(
            T("Filter by category"), list(_CATS.keys()), key="filtro_valid",
            help="Show only figures of one analysis type (e.g. PCA scores, "
                 "confusion matrix, DD-SIMCA acceptance). 'All' shows every "
                 "figure generated by the run.")
        token_v  = _CATS[filtro_v].lower()
        imgs_filt = [im for im in imgs_v
                     if token_v in os.path.basename(im).lower()] \
                    if token_v else imgs_v

        if imgs_filt:
            cols_v = st.columns(2)
            for j, img in enumerate(imgs_filt):
                with cols_v[j % 2]:
                    st.image(img, caption=legenda_figura(
                                 os.path.basename(img),
                                 st.session_state.get("lang") == "PT"),
                             use_container_width=True)
        else:
            st.info(T("No figures found for '{f}'.").format(f=filtro_v))
    else:
        st.info(T("Figures saved in non-displayable format (PDF/SVG). "
                  "Use the download button in the Reports tab."))
