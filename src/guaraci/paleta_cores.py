"""
paleta_cores.py — Paleta de cores e marcadores de máxima distintividade
perceptual para gráficos quimiométricos (classes/espécies).

Extraído de pipeline.py como parte da modularização (Fase H). Funções PURAS:
dependem só de matplotlib.colors/pyplot, sem acoplamento a Config. pipeline.py
reexporta estes nomes, então `pipeline.color(...)`, `pipeline.PALETA` etc.
continuam funcionando sem alteração.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

__all__ = [
    "PALETA",
    "MARCADORES",
    "ESTILOS_LINHA",
    "estilo_linha",
    "get_edge_color",
    "color",
    "map_class_colors",
    "map_class_markers",
    "set_active_palette",
    "get_active_palette",
]

# MAXIMUM PERCEPTUAL DISTINCTIVENESS palette (base: Trubetskoy "20 distinct
# colors" + Glasbey). Ordered by contrast on white background: strong/
# saturated colors first, light colors last. NO near-identical blues/greens.
# For printing/colorblindness the SHAPE channel (MARCADORES) complements color.
PALETA = [
    "#E6194B",  # red
    "#4363D8",  # blue
    "#3CB44B",  # green
    "#F58231",  # orange
    "#911EB4",  # purple
    "#42D4F4",  # cyan
    "#F032E6",  # magenta
    "#9A6324",  # brown
    "#469990",  # teal
    "#800000",  # maroon
    "#808000",  # olive
    "#000075",  # navy
    "#E6A000",  # amber/gold
    "#BFEF45",  # lime
    "#FABED4",  # light pink
    "#DCBEFF",  # lavender
    "#AAFFC3",  # mint
    "#FFD8B1",  # peach
    "#A9A9A9",  # gray
    "#FFE119",  # yellow
]

# Secondary channel: marker shapes (identity by SHAPE, robust to
# colorblindness/B&W printing). 14 distinct shapes before repeating.
# Terceiro canal (R5-13 da revisao cega 2026-09-26): figuras de LINHA (ROC,
# espectros medios) nao tem marcador; o estilo da linha distingue as classes em
# daltonismo e impressao P&B.
ESTILOS_LINHA = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)),
                 (0, (1, 3)), (0, (5, 5))]


def estilo_linha(i: int):
    """Estilo de linha da i-esima classe (cicla depois de 8; `estilos_linha` do `estilo:` vence)."""
    estilos = _do_estilo("estilos_linha") or ESTILOS_LINHA
    return estilos[i % len(estilos)]


MARCADORES = ["o", "s", "^", "D", "v", "P", "X", "*",
              "<", ">", "h", "p", "8", "d"]


# ── Paleta ATIVA escolhida pelo usuario (CLI menu Visualizacao / seletor da
# aba Modelo no app web) ────────────────────────────────────────────────────
# Ate' 2026-09-08 a escolha de paleta so' mexia em `plt.rcParams
# ["axes.prop_cycle"]` (guaraci.py, antes de rodar o pipeline) -- e NENHUMA
# figura do pipeline usa o ciclo padrao do matplotlib: todas passam
# `color=color(i)` / `map_class_colors()` explicitamente. Ou seja: o menu de
# paleta existia, confirmava a escolha e nao mudava cor nenhuma nas figuras.
# Registrar a escolha AQUI e' o que faz a paleta chegar de fato ao grafico.
#
# `None` (padrao) = comportamento historico intacto: PALETA de maxima
# distintividade. Nenhuma figura muda de cor sem escolha explicita.
_ATIVA: Optional[List[str]] = None


def set_active_palette(cores: Optional[Sequence[str]]) -> None:
    """Define a paleta ativa das figuras. `None` volta ao padrao (PALETA)."""
    global _ATIVA
    _ATIVA = list(cores) if cores else None


def get_active_palette() -> Optional[List[str]]:
    """Paleta ativa (copia), ou `None` se o padrao esta' em uso."""
    return list(_ATIVA) if _ATIVA else None


def _do_estilo(chave: str) -> Optional[List[str]]:
    """`paleta`/`marcadores` da secao `estilo:` do config.yaml (estilo_figuras), que vence a escolha da CLI."""
    from guaraci.estilo_figuras import estilo_ativo
    est = estilo_ativo()
    return list(est[chave]) if est and est.get(chave) else None


def _cores_por_classe() -> Dict[str, str]:
    from guaraci.estilo_figuras import estilo_ativo
    est = estilo_ativo()
    return dict(est.get("cores_classes") or {}) if est else {}


def _paleta_efetiva() -> Optional[List[str]]:
    return _do_estilo("paleta") or _ATIVA


# Opacidade fixa dos pontos por classe (preferencia [7] > [A] da CLI).
# `None` (padrao) = alfa automatico pela densidade de pontos
# (`figuras.adaptive_scatter_parameters`), comportamento historico intacto.
_ALPHA_PONTOS: Optional[float] = None

# Preferencia salva -> opacidade. "medio" = automatico (None).
ALPHA_PONTOS_PRESETS: Dict[str, Optional[float]] = {
    "baixo": 0.9, "medio": None, "alto": 0.35}


def set_point_alpha(valor: Optional[float]) -> None:
    """Fixa a opacidade dos pontos das figuras; `None` volta ao automatico.
    Valor fora de (0, 1] tambem volta ao automatico (nunca derruba figura)."""
    global _ALPHA_PONTOS
    _ALPHA_PONTOS = valor if valor is not None and 0.0 < valor <= 1.0 else None


def get_point_alpha() -> Optional[float]:
    from guaraci.estilo_figuras import estilo_ativo
    est = estilo_ativo()
    if est and est.get("opacidade_pontos") is not None:
        return float(est["opacidade_pontos"])
    return _ALPHA_PONTOS


def _paleta_externa(n: int) -> Optional[List[str]]:
    """Tries to generate a max-distinctiveness palette via optional libs (glasbey,
    colorcet). Returns a list of hex colors or None if none available."""
    try:
        import glasbey as _gb
        return list(_gb.create_palette(palette_size=n))
    except Exception as _e_gb:  # noqa: BLE001 -- lib opcional (nao no
        # requirements.txt padrao); caller cai p/ a PALETA fixa abaixo.
        logging.getLogger(__name__).debug("glasbey indisponivel: %s", _e_gb)
    try:
        import colorcet as _cc
        # `_cc.glasbey_category10` e' lista de triplas RGB em float, nao hex;
        # a versao hex fica em `palette[...]` (achado do mypy, 2026-10-02).
        base = _cc.palette["glasbey_category10"]
        return [base[i % len(base)] for i in range(n)]
    except Exception as _e_cc:  # noqa: BLE001 -- mesma logica de fallback.
        logging.getLogger(__name__).debug("colorcet indisponivel: %s", _e_cc)
    return None


def _luminancia(hex_cor: str) -> float:
    """Relative luminance (0=dark, 1=light) to decide edge color."""
    r, g, b = mcolors.to_rgb(hex_cor)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def get_edge_color(hex_cor: str) -> str:
    """Smart edge color: dark gray for light fills (visible on white
    background), white for dark fills."""
    return "0.25" if _luminancia(hex_cor) > 0.65 else "white"


def color(i: int) -> str:
    """Color i from the maximum-distinctiveness palette. Beyond palette size,
    uses external lib (if available) or cycles with slight luminance variation via HSV.

    Com uma paleta ativa escolhida pelo usuario (`set_active_palette`), os
    indices que ela cobre vem dela; alem do tamanho dela, cai no caminho
    padrao abaixo em vez de repetir cor (duas series com a MESMA cor num
    grafico cientifico e' pior que fugir da paleta escolhida)."""
    ativa = _paleta_efetiva()
    if ativa is not None and i < len(ativa):
        return ativa[i]
    if i < len(PALETA):
        return PALETA[i]
    ext = _paleta_externa(i + 1)
    if ext is not None and i < len(ext):
        return mcolors.to_hex(ext[i])
    # fallback: shifted tab20
    cmap = plt.get_cmap("tab20")
    return mcolors.to_hex(cmap(((i - len(PALETA)) % 20) / 20))


def map_class_colors(classes) -> Dict[str, str]:
    """Assigns color in alphabetical order from the maximum-distinctiveness
    palette. SEQUENTIAL (non-hash) assignment ensures adjacent classes
    receive well-separated colors — the palette is already ordered to
    maximize contrast between neighboring indices. Deterministic.

    Paleta ativa (`set_active_palette`) com MENOS cores que classes e'
    RECUSADA (volta ao padrao, com aviso no log): a alternativa seria duas
    especies com a mesma cor na mesma figura — um grafico que mente.
    """
    classes_sorted = sorted({str(c) for c in classes})
    n = len(classes_sorted)
    ativa = _paleta_efetiva()
    if ativa is not None and n > len(ativa):
        logging.getLogger(__name__).warning(
            "paleta escolhida tem %d cores para %d classes -- usando a paleta "
            "padrao de maxima distintividade para nao repetir cor entre "
            "classes", len(ativa), n)
        ativa = None
    fixas = _cores_por_classe()
    if fixas:
        # `cores_classes` do estilo: a classe nomeada tem a sua cor em qualquer corrida; as outras seguem a paleta,
        # pulando as cores ja' dadas (duas classes nunca ficam com a mesma cor)
        base = list(ativa) if ativa is not None else [PALETA[i] if i < len(PALETA) else color(i) for i in range(n + len(fixas))]
        usadas = {mcolors.to_hex(c).lower() for c in fixas.values()}
        livres = iter([c for c in base if mcolors.to_hex(c).lower() not in usadas]
                      + [color(len(PALETA) + j) for j in range(n)])
        return {cls: (fixas[cls] if cls in fixas else next(livres)) for cls in classes_sorted}
    if ativa is not None:
        return {cls: ativa[idx] for idx, cls in enumerate(classes_sorted)}
    externa = _paleta_externa(n) if n > len(PALETA) else None
    mapa: Dict[str, str] = {}
    for idx, cls in enumerate(classes_sorted):
        if externa is not None:
            mapa[cls] = mcolors.to_hex(externa[idx])
        else:
            mapa[cls] = PALETA[idx] if idx < len(PALETA) else color(idx)
    return mapa


def map_class_markers(classes) -> Dict[str, str]:
    """Assigns marker shape per class (secondary channel). Combined
    with color, ensures distinctiveness even in B&W/colorblindness and high density."""
    classes_sorted = sorted({str(c) for c in classes})
    marcadores = _do_estilo("marcadores") or MARCADORES
    return {cls: marcadores[i % len(marcadores)]
            for i, cls in enumerate(classes_sorted)}
