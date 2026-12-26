"""app_tabs/cartao.py -- cartao "Resultado" no topo das telas Validacao e Inicio.

O conteudo vem de `guaraci.cartao_resultado.montar_cartao` (puro, testado sem Streamlit); aqui so' o desenho.
Cores dos design tokens do tema ativo, como o resto do app.
"""
from __future__ import annotations

import html
import os
from typing import Callable, Dict, Optional

import streamlit as st

from guaraci.app_logic import load_summary
from guaraci.cartao_resultado import montar_cartao
from guaraci.config import NOME_RELATORIOS, pasta_execucao


def dados_do_cartao(pasta: str, lang: str) -> Optional[Dict]:
    """Cartao da execucao em `pasta`, ou None se ela nao tem resumo (execucao falhou ou e' de outro tipo, ex.: HSI)."""
    resumo = load_summary(pasta)
    if not resumo:
        return None
    from guaraci.resultados_io import load_design_audit
    achados = load_design_audit(pasta_execucao(pasta, NOME_RELATORIOS))
    return montar_cartao(resumo, achados, lang)


def render(pasta: str, tok: Callable[[], Dict[str, str]], compacto: bool = False) -> None:
    """Desenha o cartao. `compacto`: so' a manchete e o veredito (tela Inicio)."""
    pt = st.session_state.get("lang") == "PT"   # mesmo padrao de _T: sem idioma na sessao, ingles
    c = dados_do_cartao(pasta, "PT" if pt else "EN")
    if c is None:
        return
    tk = tok()
    cor, fundo = tk.get(c["cor"], tk.get("text", "#000")), tk.get(c["cor"] + "_bg", "transparent")
    e = html.escape
    titulo = "RESULTADO" if pt else "RESULT"
    linhas_extra = ""
    if not compacto:
        if c.get("criticos"):
            itens = "".join(f"<li>{e(m)}</li>" for m in c["criticos"])
            linhas_extra += (f'<div style="margin-top:.5rem"><b>{"Problemas críticos" if pt else "Critical problems"}'
                             f':</b><ul style="margin:.2rem 0 0 1.1rem">{itens}</ul></div>')
        if c.get("ic_motivo"):
            linhas_extra += f'<div style="font-size:.8rem;opacity:.8;margin-top:.3rem">{e(c["ic_motivo"])}</div>'
    st.markdown(
        f'<div role="region" aria-label="{titulo}" style="border:1px solid {cor};border-left:6px solid {cor};'
        f'border-radius:12px;padding:14px 18px;margin:.2rem 0 1rem;background:rgba(128,128,128,.045)">'
        f'<div style="font-size:.72rem;font-weight:800;letter-spacing:.08em">{titulo}</div>'
        f'<div style="display:flex;flex-wrap:wrap;align-items:baseline;gap:.4rem 1.2rem;margin:.2rem 0">'
        f'<span style="font-size:2.1rem;font-weight:800;line-height:1.1">{e(c.get("valor", "-"))}</span>'
        f'<span style="font-weight:600">{e(c.get("rotulo", ""))}</span>'
        f'<span style="opacity:.85">{e(c.get("ic", ""))}{" · " + e(c["n"]) if c.get("n") else ""}</span></div>'
        f'<div style="display:inline-block;background:{fundo};color:{cor};font-weight:700;border-radius:8px;'
        f'padding:.2rem .6rem">{e(c["veredito_txt"])}</div>{linhas_extra}</div>',
        unsafe_allow_html=True)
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
