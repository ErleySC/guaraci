# -*- coding: utf-8 -*-
"""estilo_figuras.py -- estilo das figuras escolhido pelo usuario na secao `estilo:` do config.yaml.

Sem a secao (ou com ela vazia) NADA muda: `aplicar()` volta na primeira linha e as figuras saem byte a byte
iguais as de antes (tests/test_estilo_figuras.py confere). Isso e' requisito: figuras ja' usadas em texto
(tese, artigo) tem de ser reprodutiveis sem refazer a corrida.

Onde o estilo entra (dois pontos, para valer em TODA figura sem mexer em cada funcao de figura):

1. Na CRIACAO (paleta e marcadores por classe): `paleta_cores.color()`, `map_class_colors()` e
   `map_class_markers()` consultam o estilo ativo. E' o caminho de toda cor/simbolo de classe do programa.
2. Na GRAVACAO (`aplicar(fig)`, chamado por `figuras.save` e por `idioma_figuras.traduzir_figura`, que os
   poucos `savefig` diretos tambem chamam): fonte, tamanho do texto, espessura de linhas e marcadores,
   opacidade dos pontos, grade e troca de cores fixas (ex.: o azul `#2c6e9b` dos graficos de uma serie so').

Exemplo (config.yaml):

    estilo:
      paleta: ["#000000", "#E69F00", "#56B4E9", "#009E73"]
      marcadores: [o, s, ^, D]
      trocar_cores: {"#2c6e9b": "#000000", "#c0392b": "#D55E00"}
      fonte: DejaVu Serif
      escala_fonte: 1.2
      escala_linhas: 1.5
      escala_marcadores: 1.3
      opacidade_pontos: 0.8
      grade: true
      grade_estilo: ":"
      grade_opacidade: 0.4

Chave desconhecida ou valor invalido e' ERRO ao ler o config (mesma regra do resto do config.yaml):
estilo errado em silencio daria uma figura diferente da pedida sem ninguem perceber.
"""
from __future__ import annotations

from difflib import get_close_matches
from typing import Any, Dict, List, Optional

__all__ = ["CHAVES_ESTILO", "validar_estilo", "ativar", "estilo_ativo", "aplicar", "texto_yaml"]

#: chave -> explicacao curta (vai para o config.yaml gravado e para a mensagem de erro)
CHAVES_ESTILO: Dict[str, str] = {
    "paleta": "cores das classes/especies, na ordem (lista de cores: nome ou #RRGGBB)",
    "marcadores": "simbolos das classes, na ordem (o s ^ v D P X * < > h p 8 d)",
    "trocar_cores": "troca uma cor fixa do programa por outra ({\"#2c6e9b\": \"black\"})",
    "fonte": "familia da fonte de todo texto das figuras (precisa estar instalada)",
    "escala_fonte": "multiplica o tamanho de todo texto (1 = atual; 0.5 a 3)",
    "escala_linhas": "multiplica a espessura das linhas de dados (1 = atual; 0.2 a 5)",
    "escala_marcadores": "multiplica o tamanho dos simbolos (1 = atual; 0.2 a 5)",
    "opacidade_pontos": "opacidade fixa dos pontos (0.05 a 1; 1 = opaco)",
    "grade": "liga (true) ou desliga (false) a grade em todos os graficos",
    "grade_estilo": "estilo da linha da grade: - -- : -.",
    "grade_opacidade": "opacidade da grade (0.05 a 1)",
}

_FAIXAS = {"escala_fonte": (0.5, 3.0), "escala_linhas": (0.2, 5.0), "escala_marcadores": (0.2, 5.0),
           "opacidade_pontos": (0.05, 1.0), "grade_opacidade": (0.05, 1.0)}
_ESTILOS_GRADE = {"-": "-", "--": "--", ":": ":", "-.": "-.", "solid": "-", "dashed": "--", "dotted": ":",
                  "dashdot": "-.", "continua": "-", "tracejada": "--", "pontilhada": ":"}

_ATIVO: Optional[Dict[str, Any]] = None
_MARCA = "_guaraci_estilo_aplicado"


def _cor(valor: Any, onde: str) -> str:
    import matplotlib.colors as mcolors
    s = str(valor).strip()
    if not mcolors.is_color_like(s):
        raise ValueError(f"estilo.{onde}: '{s}' nao e' uma cor (use nome como 'black' ou #RRGGBB)")
    return s


def _hex(cor: Any) -> str:
    import matplotlib.colors as mcolors
    return mcolors.to_hex(cor, keep_alpha=False).lower()


def validar_estilo(valor: Any) -> Optional[Dict[str, Any]]:
    """Confere a secao `estilo:` e devolve o dicionario normalizado (ou None se vazia)."""
    if valor is None or valor == {} or valor == "":
        return None
    if not isinstance(valor, dict):
        raise ValueError("estilo: precisa ser uma secao com chaves (ex.: 'escala_fonte: 1.2'), nao um valor solto")
    erros: List[str] = []
    out: Dict[str, Any] = {}
    for chave, v in valor.items():
        k = str(chave).strip()
        try:
            if k not in CHAVES_ESTILO:
                dica = get_close_matches(k, list(CHAVES_ESTILO), n=1)
                raise ValueError(f"estilo.{k}: chave desconhecida" + (f" -- voce quis dizer '{dica[0]}'?" if dica else
                                 f" (validas: {', '.join(CHAVES_ESTILO)})"))
            if v is None:
                continue
            if k == "paleta":
                cores = [_cor(c, k) for c in (v if isinstance(v, (list, tuple)) else str(v).split(","))]
                if not cores:
                    raise ValueError("estilo.paleta: lista vazia")
                if len({_hex(c) for c in cores}) != len(cores):
                    raise ValueError("estilo.paleta: cor repetida -- duas classes ficariam com a mesma cor")
                out[k] = cores
            elif k == "marcadores":
                from matplotlib.markers import MarkerStyle
                lista = [str(m).strip() for m in (v if isinstance(v, (list, tuple)) else str(v).split(","))]
                for m in lista:
                    try:
                        MarkerStyle(m)
                    except ValueError:
                        raise ValueError(f"estilo.marcadores: '{m}' nao e' um simbolo do matplotlib") from None
                if not lista:
                    raise ValueError("estilo.marcadores: lista vazia")
                out[k] = lista
            elif k == "trocar_cores":
                if not isinstance(v, dict):
                    raise ValueError("estilo.trocar_cores: use pares 'cor_antiga: cor_nova'")
                out[k] = {_cor(a, k): _cor(b, k) for a, b in v.items()}
            elif k == "fonte":
                from matplotlib import font_manager
                nome = str(v).strip()
                try:
                    font_manager.findfont(font_manager.FontProperties(family=nome), fallback_to_default=False)
                except ValueError:
                    raise ValueError(f"estilo.fonte: fonte '{nome}' nao encontrada neste computador") from None
                out[k] = nome
            elif k == "grade":
                if isinstance(v, bool):
                    out[k] = v
                elif str(v).strip().lower() in ("true", "sim", "s", "yes", "1"):
                    out[k] = True
                elif str(v).strip().lower() in ("false", "nao", "não", "n", "no", "0"):
                    out[k] = False
                else:
                    raise ValueError(f"estilo.grade: '{v}' -- use true ou false")
            elif k == "grade_estilo":
                s = str(v).strip().lower()
                if s not in _ESTILOS_GRADE:
                    raise ValueError(f"estilo.grade_estilo: '{v}' -- use - -- : ou -.")
                out[k] = _ESTILOS_GRADE[s]
            else:
                x = float(v)
                lo, hi = _FAIXAS[k]
                if not lo <= x <= hi:
                    raise ValueError(f"estilo.{k}: {x:g} fora da faixa {lo:g} a {hi:g}")
                out[k] = x
        except (TypeError, ValueError) as e:
            erros.append(str(e) if str(e).startswith("estilo") else f"estilo.{k}: {e}")
    if erros:
        raise ValueError("; ".join(erros))
    return out or None


def ativar(estilo: Optional[Dict[str, Any]]) -> None:
    """Torna `estilo` o estilo das proximas figuras (None = nenhum: comportamento de sempre)."""
    global _ATIVO
    _ATIVO = dict(estilo) if estilo else None


def estilo_ativo() -> Optional[Dict[str, Any]]:
    return dict(_ATIVO) if _ATIVO else None


def _e_colorbar(ax: Any) -> bool:
    return bool(getattr(ax, "_colorbar", None)) or ax.get_label() == "<colorbar>"


def _trocar(cor: Any, mapa: Dict[str, str]) -> Any:
    """Cor nova se `cor` (sem o alfa) esta' no mapa; o alfa original e' mantido."""
    import matplotlib.colors as mcolors
    try:
        rgba = mcolors.to_rgba(cor)
    except (TypeError, ValueError):
        return cor
    nova = mapa.get(_hex(rgba))
    if nova is None:
        return cor
    r, g, b, _ = mcolors.to_rgba(nova)
    return (r, g, b, rgba[3])


def _trocar_array(cores: Any, mapa: Dict[str, str]) -> Any:
    import numpy as np
    arr = np.array(cores, dtype=float, copy=True)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return None
    mudou = False
    for i in range(arr.shape[0]):
        novo = _trocar(tuple(arr[i]), mapa)
        if novo != tuple(arr[i]):
            arr[i] = novo
            mudou = True
    return arr if mudou else None


def _artistas_de_dados(fig: Any):
    """Linhas, colecoes e retangulos de dados de cada eixo e das legendas (sem ticks nem bordas dos eixos)."""
    from matplotlib.legend import Legend
    for ax in fig.get_axes():
        if _e_colorbar(ax):
            continue
        yield from ax.lines
        yield from ax.collections
        yield from ax.patches
    for leg in fig.findobj(Legend):
        yield from leg.get_lines()
        yield from getattr(leg, "legend_handles", getattr(leg, "legendHandles", []))


def aplicar(fig: Any, estilo: Optional[Dict[str, Any]] = None) -> None:
    """Aplica o estilo (o dado ou o ativo) na figura pronta, uma vez so'. Sem estilo: nao toca na figura."""
    est = estilo if estilo else _ATIVO
    if not est or getattr(fig, _MARCA, False):
        return
    setattr(fig, _MARCA, True)
    import numpy as np
    from matplotlib.collections import Collection, PathCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    mapa = {_hex(a): b for a, b in (est.get("trocar_cores") or {}).items()}
    f_lin = float(est.get("escala_linhas", 1.0))
    f_mar = float(est.get("escala_marcadores", 1.0))
    alfa = est.get("opacidade_pontos")
    vistos = set()
    art: Any
    get: Any
    put: Any
    for art in _artistas_de_dados(fig):
        if id(art) in vistos:
            continue
        vistos.add(id(art))
        if isinstance(art, Line2D):
            if mapa:
                art.set_color(_trocar(art.get_color(), mapa))
                for get, put in ((art.get_markerfacecolor, art.set_markerfacecolor),
                                 (art.get_markeredgecolor, art.set_markeredgecolor)):
                    c = get()
                    if not (isinstance(c, str) and c in ("none", "auto")):
                        put(_trocar(c, mapa))
            if f_lin != 1.0:
                art.set_linewidth(art.get_linewidth() * f_lin)
            if f_mar != 1.0:
                art.set_markersize(art.get_markersize() * f_mar)
        elif isinstance(art, Collection):
            if mapa:
                for get, put in ((art.get_facecolor, art.set_facecolor), (art.get_edgecolor, art.set_edgecolor)):
                    novo = _trocar_array(get(), mapa)
                    if novo is not None:
                        put(novo)
            if isinstance(art, PathCollection):
                if f_mar != 1.0 and len(art.get_sizes()):
                    art.set_sizes(art.get_sizes() * f_mar ** 2)      # tamanho do scatter e' area
                fcs = np.atleast_2d(np.asarray(art.get_facecolor(), dtype=float))
                if alfa is not None and fcs.size and fcs[:, -1].max() > 0:
                    art.set_alpha(float(alfa))
            if f_lin != 1.0:
                lw = np.atleast_1d(np.asarray(art.get_linewidth(), dtype=float))
                if lw.size:
                    art.set_linewidth([float(w) * f_lin for w in lw])
        elif isinstance(art, Patch) and mapa:
            fc = art.get_facecolor()
            art.set_facecolor(_trocar(fc, mapa))
            art.set_edgecolor(_trocar(art.get_edgecolor(), mapa))
    if "fonte" in est or float(est.get("escala_fonte", 1.0)) != 1.0:
        f_txt = float(est.get("escala_fonte", 1.0))
        for t in fig.findobj(Text):
            if "fonte" in est:
                t.set_fontfamily(est["fonte"])
            if f_txt != 1.0:
                t.set_fontsize(t.get_fontsize() * f_txt)
    if "grade" in est or "grade_estilo" in est or "grade_opacidade" in est:
        import matplotlib as mpl
        ligar = est.get("grade", bool(mpl.rcParams["axes.grid"]))
        for ax in fig.get_axes():
            if _e_colorbar(ax) or not ax.get_visible() or not ax.axison:
                continue
            if ligar:
                ax.grid(True, linestyle=est.get("grade_estilo", mpl.rcParams["grid.linestyle"]),
                        alpha=est.get("grade_opacidade", mpl.rcParams["grid.alpha"]))
                ax.set_axisbelow(True)
            else:
                ax.grid(False)


def texto_yaml(estilo: Optional[Dict[str, Any]]) -> str:
    """Bloco `estilo:` para o config.yaml gravado (vazio quando nao ha' estilo: o arquivo fica igual ao de antes)."""
    if not estilo:
        return ""
    import yaml
    linhas = ["# Estilo das figuras (opcional; sem esta secao as figuras saem no padrao do programa).",
              "# Chaves: " + ", ".join(CHAVES_ESTILO) + ". Detalhes: manual do programa, secao 6.3."]
    return "\n".join(linhas) + "\n" + yaml.safe_dump({"estilo": estilo}, allow_unicode=True, sort_keys=False)
