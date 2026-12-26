"""app_tabs/explorar.py -- Tela "Explorar amostras": quatro graficos ligados por uma selecao so'.

Scores da PCA, T2 x Q (influencia), espectros e loadings. Marcar pontos com laco ou caixa em scores ou em T2 x Q
destaca as mesmas amostras em todos os graficos e lista-as numa tabela com o identificador. O T2 x Q e'
obrigatorio aqui: um espectro com pico estreito anomalo pode nao aparecer em PC1 x PC2 e so' sair no Q
(achado do prototipo da pesquisa de interface, 2026-12-26).

A exclusao de amostras por esta tela depende da chave `excluir_amostras` no nucleo (config + pipeline), que ainda
espera decisao do autor (nucleo congelado). Enquanto a Config nao tiver `exclude_samples`, a tela so' mostra e marca;
a secao de exclusao some e um aviso diz como tirar uma amostra hoje. A secao volta sozinha quando a chave existir.

Calculo em `guaraci.exploracao` (testado sem Streamlit).
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, List

import numpy as np
import streamlit as st

from guaraci import web_seguranca as _ws

#: A exclusao pela tela so' aparece quando o nucleo aceita a chave (`excluir_amostras` -> `Config.exclude_samples`).
def _exclusao_disponivel() -> bool:
    from guaraci.config import Config
    return hasattr(Config(), "exclude_samples")


_COR_SEL = "#C24A00"     # laranja da marca (design_tokens: primary)
_MAX_PONTOS_EIXO = 800   # espectros desenhados com no maximo isto de pontos (so' desenho; o calculo usa o eixo todo)


def _pt() -> bool:
    return st.session_state.get("lang") != "EN"


def _tx(pt: str, en: str) -> str:
    return pt if _pt() else en


@st.cache_data(show_spinner=False, max_entries=4)
def _carregar(_cfg, chave: str):
    from guaraci.exploracao import carregar_para_explorar
    del chave   # so' para invalidar o cache quando a configuracao muda
    return carregar_para_explorar(_cfg)


def _chave_cfg(cfg) -> str:
    """Assinatura da configuracao que muda o que a tela carrega."""
    campos = ("mode", "input_folder", "csv_file", "class_column", "group_column", "group_file", "wn_min", "wn_max",
              "exclude_ranges", "exclude_classes", "preprocessing", "file_data_variable", "file_axis_variable")
    return repr([getattr(cfg, c, None) for c in campos])


def _paleta(n: int) -> List[str]:
    try:
        from guaraci.paleta_cores import PALETA
        base = list(PALETA)
    except (ImportError, AttributeError):
        base = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    return [base[i % len(base)] for i in range(n)]


def _selecionados(evento) -> List[int]:
    try:
        pts = evento.selection.points if evento else []
    except AttributeError:
        return []
    out = []
    for p in pts or []:
        cd = p.get("customdata")
        if isinstance(cd, (list, tuple)):
            cd = cd[0] if cd else None
        if cd is not None:
            try:
                out.append(int(cd))
            except (TypeError, ValueError):
                continue
    return out


def render(T: Callable[[str], str], tok: Callable[[], Dict[str, str]]) -> None:
    del T, tok
    try:
        import plotly.graph_objects as go
    except ImportError:
        st.info(_tx("Esta tela precisa do Plotly: `pip install \".[web]\"`.",
                    "This screen needs Plotly: `pip install \".[web]\"`."))
        return
    cfg = st.session_state.get("cfg_base")
    if cfg is None:
        st.info(_tx("Configure os dados na tela Dados.", "Set up the data on the Data screen."))
        return
    st.caption(_tx(
        "PCA exploratória de todos os espectros (calibração e teste juntos), com a faixa e o pré-processamento "
        "escolhidos. Serve para achar amostras estranhas antes de modelar. Não é o modelo nem a validação: nenhum "
        "número desta tela vale como desempenho.",
        "Exploratory PCA of all spectra (calibration and test together), with the chosen range and preprocessing. "
        "It helps find odd samples before modelling. It is not the model nor the validation: no number on this "
        "screen counts as performance."))

    ok, msg = True, ""
    try:
        import guaraci.pipeline as pq
        ok, msg = pq.validar_fonte_de_dados(cfg)
    except Exception as e:  # noqa: BLE001 -- so' para decidir se ha' o que carregar
        ok, msg = False, str(e)
    if not ok:
        st.warning(_tx("Fonte de dados ainda não está pronta: ", "Data source is not ready yet: ")
                   + (_ws.ocultar_caminhos(msg) if _ws.modo_servidor() else msg))
        return

    if not st.session_state.get("_explorar_ligado"):
        if st.button(_tx("🔎 Carregar e calcular a PCA", "🔎 Load and compute the PCA"), type="primary",
                     key="btn_explorar_carregar"):
            st.session_state["_explorar_ligado"] = True
            st.rerun()
        return

    try:
        with st.spinner(_tx("Lendo os espectros...", "Reading the spectra...")):
            d = _carregar(cfg, _chave_cfg(cfg))
    except Exception as e:  # noqa: BLE001 -- erro de leitura vira mensagem na tela, nao traceback
        st.error(_tx("Não foi possível ler os dados: ", "Could not read the data: ") + _ws.msg_segura(e))
        return
    if d["aviso_preproc"]:
        st.caption(_tx("O pré-processamento escolhido não pôde ser aplicado aqui (", "The chosen preprocessing could not "
                       "be applied here (") + d["aviso_preproc"][:160] + _tx("); a PCA usa os espectros centrados.",
                                                                           "); the PCA uses mean-centred spectra."))

    ids = list(d["ids"])
    n = len(ids)
    excl_cfg = {str(x) for x in (getattr(cfg, "exclude_samples", None) or [])}
    incluir = np.array([i not in excl_cfg for i in ids], dtype=bool)
    if int(incluir.sum()) < 3:
        st.warning(_tx("Sobram menos de 3 amostras: reinclua amostras para calcular a PCA.",
                       "Fewer than 3 samples left: re-include samples to compute the PCA."))
        incluir[:] = True

    from guaraci.exploracao import pca_exploratoria
    c1, c2, c3 = st.columns([1, 1, 2])
    n_comp = int(c1.number_input(_tx("Componentes", "Components"), 2, 10, 5, key="explorar_ncomp"))
    r = pca_exploratoria(d["X"], n_comp=n_comp, incluir=incluir)
    k = r["n_comp"]
    pcs = [f"PC{i + 1} ({100 * r['expl'][i]:.1f}%)" for i in range(k)]
    ix = c2.selectbox(_tx("Eixo x", "x axis"), range(k), index=0, format_func=lambda i: pcs[i], key="explorar_px")
    iy = c3.selectbox(_tx("Eixo y", "y axis"), range(k), index=min(1, k - 1), format_func=lambda i: pcs[i],
                      key="explorar_py")
    cor_por = "classe"
    if d["grupos"] is not None:
        cor_por = st.radio(_tx("Cor por", "Colour by"), ["classe", "grupo"], horizontal=True, key="explorar_cor",
                           format_func=lambda v: {"classe": _tx("classe", "class"), "grupo": _tx("grupo", "group")}[v])
    cat = d["rotulos"] if cor_por == "classe" else d["grupos"]
    niveis = list(dict.fromkeys(cat))
    cores = dict(zip(niveis, _paleta(len(niveis))))
    T2, Q = r["T2"], r["Q"]

    def _hover(i: int) -> str:
        nome = f" · {d['nomes'][i]}" if d["nomes"][i] and not _ws.modo_servidor() else ""
        grp = f" · {_tx('grupo', 'group')} {d['grupos'][i]}" if d["grupos"] is not None else ""
        return f"{ids[i]}{nome}<br>{d['rotulos'][i]}{grp}"

    # selecao feita no rerun anterior (o Streamlit guarda o evento na chave do grafico): os dois graficos de
    # pontos marcam a mesma selecao, nao so' o grafico onde ela foi feita
    sel_antes = sorted(set(_selecionados(st.session_state.get("explorar_scores")))
                       | set(_selecionados(st.session_state.get("explorar_t2q"))))

    def _dispersao(x, y, titulo_x, titulo_y, chave, linhas=None):
        f = go.Figure()
        for nv in niveis:
            idx = [i for i in range(n) if cat[i] == nv and incluir[i]]
            if idx:
                f.add_scattergl(x=x[idx], y=y[idx], mode="markers", name=str(nv), customdata=idx,
                                text=[_hover(i) for i in idx], hovertemplate="%{text}<extra></extra>",
                                marker=dict(color=cores[nv], size=8, line=dict(width=0.5, color="white")))
        idx_ex = [i for i in range(n) if not incluir[i]]
        if idx_ex:
            f.add_scattergl(x=x[idx_ex], y=y[idx_ex], mode="markers", name=_tx("excluídas", "excluded"),
                            customdata=idx_ex, text=[_hover(i) for i in idx_ex],
                            hovertemplate="%{text}<extra></extra>",
                            marker=dict(color="rgba(140,140,140,.35)", size=8, symbol="x"))
        if sel_antes:
            f.add_scattergl(x=x[sel_antes], y=y[sel_antes], mode="markers", name=_tx("marcadas", "selected"),
                            customdata=sel_antes, hoverinfo="skip",
                            marker=dict(color="rgba(0,0,0,0)", size=15, line=dict(width=2.5, color=_COR_SEL)))
        for tipo, v in (linhas or []):
            if v != v:   # nan = sem limite
                continue
            if tipo == "v":
                f.add_vline(x=v, line_dash="dash", line_color="#999")
            else:
                f.add_hline(y=v, line_dash="dash", line_color="#999")
        f.update_layout(dragmode="lasso", height=400, margin=dict(t=10, b=40, l=50, r=10),
                        xaxis_title=titulo_x, yaxis_title=titulo_y, legend=dict(orientation="h", y=-0.2))
        return st.plotly_chart(f, on_select="rerun", selection_mode=("points", "lasso", "box"), key=chave,
                               use_container_width=True)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(f"**{_tx('Scores', 'Scores')}** · " + _tx("arraste para marcar", "drag to select"))
        ev1 = _dispersao(r["T"][:, ix], r["T"][:, iy], pcs[ix], pcs[iy], "explorar_scores")
    with g2:
        st.markdown("**T² × Q** · " + _tx("influência: fora das linhas = atípica", "influence: beyond the lines = atypical"))
        ev2 = _dispersao(T2, Q, "T² (Hotelling)", _tx("Q (resíduo)", "Q (residual)"), "explorar_t2q",
                         linhas=[("v", r["t2_lim"]), ("h", r["q_lim"])])
    # redesenhar o grafico com o anel das marcadas pode zerar o evento devolvido nesta passada; a selecao
    # guardada na chave (sel_antes) continua valendo ate' a pessoa limpar o laco (duplo clique no grafico)
    sel = sorted(set(sel_antes) | set(_selecionados(ev1)) | set(_selecionados(ev2)))

    # espectros: nao selecionados num traco so' (rapido), selecionados por cima em destaque
    wn = d["wn"]
    passo = max(1, int(np.ceil(len(wn) / _MAX_PONTOS_EIXO)))
    g3, g4 = st.columns(2)
    with g3:
        bruto = st.toggle(_tx("Espectros brutos", "Raw spectra"), value=False, key="explorar_bruto")
        Xs = (d["X_bruto"] if bruto else d["X"])[:, ::passo]
        w = wn[::passo]
        fs = go.Figure()
        xs, ys = [], []
        for i in range(n):
            if i not in sel:
                xs.extend([float(v) for v in w] + [None]); ys.extend([float(v) for v in Xs[i]] + [None])
        fs.add_scatter(x=xs, y=ys, mode="lines", line=dict(width=0.6, color="rgba(120,120,120,.35)"),
                         hoverinfo="skip", showlegend=False)
        for i in sel:
            fs.add_scatter(x=w.tolist(), y=Xs[i].tolist(), mode="lines", line=dict(width=2.2, color=_COR_SEL), name=ids[i],
                             hovertemplate=f"{ids[i]}<extra></extra>", showlegend=False)
        # numero de onda (cm-1) por convencao cresce para a esquerda; nm e ppm ficam como estao
        inverte = dict(autorange="reversed") if len(wn) and float(np.nanmax(wn)) > 3000 else {}
        fs.update_layout(height=360, margin=dict(t=10, b=40, l=50, r=10),
                         xaxis_title=_tx("eixo espectral", "spectral axis"), xaxis=inverte)
        st.markdown(f"**{_tx('Espectros', 'Spectra')}** · "
                    + _tx(f"{len(sel)} marcada(s) em destaque", f"{len(sel)} selected highlighted"))
        st.plotly_chart(fs, use_container_width=True, key="explorar_espectros")
    with g4:
        il = st.selectbox(_tx("Loadings de", "Loadings of"), range(k), index=ix, format_func=lambda i: pcs[i],
                          key="explorar_pl")
        fl = go.Figure()
        fl.add_scatter(x=wn.tolist(), y=r["P"][:, il].tolist(), mode="lines", line=dict(width=1.4, color="#1A2B22"),
                         hovertemplate="%{x}: %{y:.3g}<extra></extra>", showlegend=False)
        fl.add_hline(y=0, line_color="#bbb")
        fl.update_layout(height=360, margin=dict(t=10, b=40, l=50, r=10),
                         xaxis_title=_tx("eixo espectral", "spectral axis"), xaxis=inverte)
        st.markdown(f"**Loadings** · {pcs[il]}")
        st.plotly_chart(fl, use_container_width=True, key="explorar_loadings")

    # tabela: as marcadas, ou as que passam dos limites quando nada esta' marcado
    import pandas as pd
    fora = [i for i in range(n) if (r["t2_lim"] == r["t2_lim"] and T2[i] > r["t2_lim"]) or Q[i] > r["q_lim"]]
    linhas = sel or fora
    st.markdown("**" + (_tx(f"Marcadas ({len(sel)})", f"Selected ({len(sel)})") if sel else
                        _tx(f"Fora dos limites de 95 % ({len(fora)})", f"Beyond the 95 % limits ({len(fora)})")) + "**")
    if linhas:
        tab = pd.DataFrame({
            "ID": [ids[i] for i in linhas],
            _tx("arquivo", "file"): [("" if _ws.modo_servidor() else d["nomes"][i]) for i in linhas],
            _tx("classe", "class"): [d["rotulos"][i] for i in linhas],
            _tx("grupo", "group"): [(d["grupos"][i] if d["grupos"] is not None else "") for i in linhas],
            "T²": [f"{t:.3g}" for t in T2[linhas]], "Q": [f"{q:.3g}" for q in Q[linhas]],
            _tx("excluída", "excluded"): [not incluir[i] for i in linhas]})
        st.dataframe(tab, hide_index=True, use_container_width=True)
    else:
        st.caption(_tx("Nenhuma amostra fora dos limites.", "No sample beyond the limits."))

    if _exclusao_disponivel():
        _render_exclusao(cfg, ids, sel, excl_cfg, d["n_total"])
    else:
        st.caption(_tx("Esta tela só mostra e marca: excluir amostras por aqui ainda não está disponível. Para tirar uma "
                       "amostra hoje, retire-a do arquivo de dados e anote o motivo no seu caderno.",
                       "This screen only shows and marks: excluding samples from here is not available yet. To leave a "
                       "sample out today, remove it from the data file and write down the reason in your notebook."))


def _render_exclusao(cfg, ids: List[str], sel: List[int], excl_cfg: set, n_total: int) -> None:
    """Grava a exclusao na configuracao, com motivo. Nada e' apagado do arquivo de dados."""
    st.divider()
    st.markdown("**" + _tx("Excluir amostras da análise", "Exclude samples from the analysis") + "**")
    if st.session_state.get("ultima_pasta"):
        st.warning(_tx(
            "Já existe um resultado nesta sessão. Excluir amostras depois de ver o resultado é risco de viés de "
            "seleção: a exclusão fica registrada no model card e na ficha anti-vazamento.",
            "A result already exists in this session. Excluding samples after seeing the result risks selection "
            "bias: the exclusion is recorded in the model card and the leakage sheet."))
    motivo = st.text_input(_tx("Motivo (obrigatório; vai para o model card)",
                               "Reason (required; goes into the model card)"),
                           value=str(getattr(cfg, "exclude_samples_reason", "") or ""), key="explorar_motivo")
    novos = [ids[i] for i in sel if ids[i] not in excl_cfg]
    b1, b2 = st.columns(2)
    if b1.button(_tx(f"Excluir {len(novos)} marcada(s)", f"Exclude {len(novos)} selected"),
                 disabled=not novos or not motivo.strip(), key="btn_explorar_excluir", use_container_width=True):
        _gravar(cfg, sorted(excl_cfg | set(novos), key=lambda s: int(s.lstrip("#"))), motivo.strip(), n_total)
    if b2.button(_tx("Reincluir todas", "Re-include all"), disabled=not excl_cfg, key="btn_explorar_reincluir",
                 use_container_width=True):
        _gravar(cfg, [], "", 0)
    if excl_cfg:
        st.caption(_tx("Excluídas na configuração: ", "Excluded in the configuration: ")
                   + ", ".join(sorted(excl_cfg, key=lambda s: int(s.lstrip("#") or 0))))
    elif novos and not motivo.strip():
        st.caption(_tx("Escreva o motivo para habilitar a exclusão.", "Write the reason to enable the exclusion."))


def _gravar(cfg, lista: List[str], motivo: str, n_total: int) -> None:
    novo = copy.deepcopy(cfg)
    novo.exclude_samples = list(lista)
    novo.exclude_samples_reason = motivo
    novo.exclude_samples_total = int(n_total) if lista else 0
    st.session_state.cfg_base = novo
    st.rerun()
