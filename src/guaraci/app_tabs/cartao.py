"""app_tabs/cartao.py -- cartao "Resultado" no topo das telas Validacao e Inicio.

O conteudo vem de `guaraci.cartao_resultado.montar_cartao` (puro, testado sem Streamlit); aqui so' o desenho.
Cores dos design tokens do tema ativo, como o resto do app.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, Optional

import streamlit as st

from guaraci.app_logic import load_summary
from guaraci.cartao_resultado import ler_falhas_etapa, montar_cartao
from guaraci.config import NOME_RELATORIOS, pasta_execucao


# textos do "?" (PT, EN): o que e' e por que importa, curto
_AJUDA_VEREDITO = (
    "O veredito é conservador. 'Não cite': a auditoria achou problema crítico. 'Só exploratório': não há garantia de "
    "que réplicas ficaram juntas. 'Com ressalvas': o número vale, mas leia os avisos. 'Sem ressalva crítica': nenhum "
    "problema detectado, o que não prova que o modelo generaliza.",
    "The verdict is conservative. 'Do not cite': the audit found a critical problem. 'Exploratory only': no guarantee "
    "that replicates stayed together. 'With caveats': the number holds, but read the warnings. 'No critical caveat': "
    "nothing detected, which does not prove the model generalises.")
_AJUDA_METRICA = (
    "Calculado no conjunto de teste (holdout), que o modelo não viu. Sem teste, é a validação cruzada, que é otimista. "
    "Acurácia balanceada: média do acerto de cada classe, para uma classe grande não esconder as pequenas. "
    "RMSE: erro típico do teor, na unidade dos seus dados.",
    "Computed on the test set (holdout), which the model did not see. Without a test set it is cross-validation, which "
    "is optimistic. Balanced accuracy: mean hit rate per class, so a large class cannot hide small ones. "
    "RMSE: typical content error, in your data's units.")
_AJUDA_INTERVALO = (
    "O intervalo mostra quanto o número pode variar com outra amostragem: largo significa pouca evidência. n é o número "
    "de unidades independentes (amostras físicas), não de leituras; é ele que sustenta o resultado.",
    "The interval shows how much the number could change with another sampling: wide means little evidence. n counts "
    "independent units (physical samples), not readings; that is what supports the result.")


def dados_do_cartao(pasta: str, lang: str) -> Optional[Dict]:
    """Cartao da execucao em `pasta`, ou None se ela nao tem resumo (execucao falhou ou e' de outro tipo, ex.: HSI)."""
    resumo = load_summary(pasta)
    if not resumo:
        return None
    from guaraci.resultados_io import load_design_audit
    achados = load_design_audit(pasta_execucao(pasta, NOME_RELATORIOS))
    return montar_cartao(resumo, achados, lang, ler_falhas_etapa(pasta))


def render(pasta: str, tok: Callable[[], Dict[str, str]], compacto: bool = False) -> None:
    """Desenha o cartao. `compacto`: so' a manchete e o veredito (tela Inicio)."""
    pt = st.session_state.get("lang") == "PT"   # mesmo padrao de _T: sem idioma na sessao, ingles
    c = dados_do_cartao(pasta, "PT" if pt else "EN")
    if c is None:
        return
    del tok   # componentes nativos (container, metric, success/warning/error) ja' seguem o tema ativo
    aviso = {"error": st.error, "warn": st.warning}.get(c["cor"], st.success)
    with st.container(border=True):
        st.markdown("**" + ("Resultado" if pt else "Result") + "**", help=_AJUDA_VEREDITO[0 if pt else 1])
        st.metric(c.get("rotulo") or "-", c.get("valor") or "-", help=_AJUDA_METRICA[0 if pt else 1])
        detalhe = " · ".join(x for x in (c.get("ic"), c.get("n")) if x)
        if detalhe:
            st.caption(detalhe, help=_AJUDA_INTERVALO[0 if pt else 1])
        aviso(c["veredito_txt"])
        if not compacto:
            if c.get("criticos"):
                st.markdown(("**Problemas críticos:**" if pt else "**Critical problems:**") + "\n"
                            + "\n".join(f"- {m}" for m in c["criticos"]))
            if c.get("ic_motivo"):
                st.caption(c["ic_motivo"])
    if not compacto:
        rel = pasta_execucao(pasta, NOME_RELATORIOS)
        ficha = os.path.join(rel, "ficha_vazamento.md")
        if os.path.isfile(ficha):
            with st.expander("Ficha anti-vazamento" if pt else "Leakage sheet", expanded=False):
                try:
                    with open(ficha, encoding="utf-8") as fh:
                        st.markdown(fh.read())
                except OSError:
                    st.caption("-")
