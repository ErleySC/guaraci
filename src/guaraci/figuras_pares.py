"""figuras_pares.py -- figuras de resumo do `guaraci pares` (uma figura para todos os pares).

Antes, a pasta dos pares so' tinha a `tabela_pares.csv`, e as figuras de resumo de um estudo (R2cv contra R2 do teste,
erro por par, sinal/ruido, VIP medio) eram feitas fora do programa. Aqui elas saem em `<saida>/Graficos/` (ou
`Figures/`), no idioma da sessao, sem subpastas:

- `fig_pares_r2cv_r2teste`: R2 da validacao cruzada contra R2 do teste, com a diagonal. Ponto bem abaixo da
  diagonal = par que passa na validacao cruzada e falha no teste.
- `fig_pares_rmsecv`: RMSECV de cada par com o intervalo de 95 % (bootstrap de misturas) e o RMSEP do teste.
- `fig_pares_sinal_ruido`: RMSECV contra a razao sinal/ruido (Spearman no titulo).
- `fig_pares_iodo` (com `--iodo-*`): contraste de iodo contra o sinal por 1 % e contra o ruido entre replicas.
- `fig_pares_vip_medio` + `Tabelas/vip_medio_pares.csv`: VIP medio dos pares por numero de onda (so' pares com o
  mesmo eixo).
- `fig_comparar_rmsecv` (`--comparar`): RMSECV de cada par nas duas rodadas, ligado por uma linha.
- `fig_pares_espectros_puros` + `Tabelas/espectros_medios_puros.csv`: espectro medio BRUTO dos puros de cada especie no
  eixo inteiro, com a parte fora da analise (faixa e exclusoes do config) e as regioes saturadas sombreadas, e o VIP
  medio embaixo.
- `fig_pca_serie` (na pasta de cada par): PC1 de uma PCA so' daquela serie contra o teor rotulado, com as misturas
  suspeitas destacadas (le `pca_serie.csv` e `misturas_suspeitas.csv` do par).

Cor e marcador por adulterante (paleta do programa); `nomes_adulterantes` ({letra: nome}) troca a letra pelo nome nas
legendas, que ficam FORA da area dos dados. Com muitos pares, a figura R2cv x R2 do teste numera so' os pares que
divergem, com a lista (nome, cor e marcador de cada um) ao lado do grafico.

Nenhuma figura recalcula modelo: todas leem a tabela de pares (e as tabelas gravadas por par). A excecao e' a dos
espectros dos puros, que le os arquivos brutos (so' para desenhar; nada entra em modelo).
"""
from __future__ import annotations

from guaraci import planilha_segura as _ps

import csv
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["gerar_figuras_pares", "figura_comparar", "vip_medio_pares", "fig_pca_serie", "fig_espectros_puros",
           "pares_divergentes", "LIMITE_DIVERGENCIA", "LIMITE_R2CV_FRACO", "MAX_ROTULOS"]

#: Pares com |R2cv - R2 do teste| acima disto, ou com R2cv abaixo de `LIMITE_R2CV_FRACO`, sao numerados na figura.
LIMITE_DIVERGENCIA = 0.3
LIMITE_R2CV_FRACO = 0.5
#: Ate' este numero de pares, cada ponto leva o nome; acima, so' os divergentes levam numero.
MAX_ROTULOS = 12


def _num(r: Dict[str, Any], k: str) -> float:
    try:
        v = float(r.get(k, ""))
    except (TypeError, ValueError):
        return float("nan")
    return v


def _nome_ad(ad: Any, nomes: Optional[Dict[str, str]] = None) -> str:
    return (nomes or {}).get(str(ad), str(ad))


def _rotulo(r: Dict[str, Any], nomes: Optional[Dict[str, str]] = None) -> str:
    return f"{r.get('especie', '')} + {_nome_ad(r.get('adulterante', ''), nomes)}"


def _estilo_ad(linhas: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Cor e marcador por adulterante, da paleta do programa (mesma ordem alfabetica em todas as figuras)."""
    from guaraci.paleta_cores import map_class_colors, map_class_markers
    ads = sorted({str(r.get("adulterante", "")) for r in linhas})
    return map_class_colors(ads), map_class_markers(ads)


def _legenda_ad(ax: Any, nomes: Optional[Dict[str, str]], **kw: Any) -> Any:
    """Legenda por adulterante FORA da area dos dados (a direita do grafico): dentro, ela cobria pontos."""
    from guaraci.idioma_relatorio import t
    opcoes = dict(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    opcoes.update(kw)
    return ax.legend(title=t("adulterante", "adulterant"), fontsize=8, title_fontsize=8, frameon=False,
                     alignment="left", **opcoes)


def _limpar(ax: Any) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def _eixo_log(ax: Any, eixo: str = "x") -> None:
    """Escala log com rotulos em numero simples (0,2  0,5  1  2  5), sem os rotulos menores 3x10^-1 que se
    sobrepunham aos maiores."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a = ax.xaxis if eixo == "x" else ax.yaxis
    (ax.set_xscale if eixo == "x" else ax.set_yscale)("log")
    a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def _texto_p(p: float) -> str:
    """Valor-p para titulo: 'p < 0.001' abaixo de 0,001 (a virgula entra na gravacao da figura em portugues)."""
    if not np.isfinite(p):
        return "p = n/d"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def pares_divergentes(linhas: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pares que passam na validacao cruzada e falham no teste (|R2cv - R2 teste| > `LIMITE_DIVERGENCIA`) ou que ja'
    falham na validacao cruzada (R2cv < `LIMITE_R2CV_FRACO`), do maior para o menor R2 do teste."""
    out = []
    for r in _validos(linhas):
        cv, te = _num(r, "r2cv"), _num(r, "r2_holdout")
        if np.isfinite(cv) and np.isfinite(te) and (abs(cv - te) > LIMITE_DIVERGENCIA or cv < LIMITE_R2CV_FRACO):
            out.append(r)
    return sorted(out, key=lambda r: -_num(r, "r2_holdout"))


def _cfg(cfg: Any) -> Any:
    if cfg is not None:
        return cfg
    from guaraci.config import Config
    return Config()


def _ativar_estilo(cfg: Any) -> None:
    """Secao `estilo:` do config (cores e simbolos por adulterante vem da paleta na criacao do grafico)."""
    if cfg is not None:
        from guaraci.estilo_figuras import ativar
        ativar(getattr(cfg, "estilo", None))
    from guaraci.preferencias_visuais import aplicar_explicitas
    aplicar_explicitas()      # `--comparar` e `--iodo-sobre` nao passam pelo pipeline: as preferencias entram aqui


def _salvar(fig: Any, nome: str, saida: str, cfg: Any) -> str:
    """Grava com corte justo (`bbox="tight"`): as legendas ficam FORA dos eixos e, sem o corte justo, saiam cortadas
    quando o estilo do pipeline nao estava ativo (ex.: `--comparar` ou figura refeita a partir das tabelas)."""
    import matplotlib

    from guaraci.figuras import save
    with matplotlib.rc_context({"savefig.bbox": "tight", "savefig.pad_inches": 0.1}):
        return save(fig, nome, saida, _cfg(cfg))


def _validos(linhas: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in linhas if not r.get("erro")]


def fig_r2cv_r2teste(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None,
                     nomes_adulterantes: Optional[Dict[str, str]] = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    rs = [r for r in _validos(linhas) if np.isfinite(_num(r, "r2cv")) and np.isfinite(_num(r, "r2_holdout"))]
    if len(rs) < 2:
        return None
    cores, marc = _estilo_ad(rs)
    x = np.array([_num(r, "r2cv") for r in rs])
    y = np.array([_num(r, "r2_holdout") for r in rs])
    # piso do eixo: mostra o valor real ate' -3 (R2 do teste muito negativo e' o achado, nao ruido); abaixo disso o
    # ponto vai para a borda com triangulo, para um par catastrofico nao esmagar os outros 29 num canto.
    piso = max(-3.0, min(-1.0, float(np.floor(y.min() * 2.0) / 2.0)))
    cortado = y < piso
    yv = np.maximum(y, piso)
    lo_x = min(0.0, float(x.min())) - 0.05
    lo_y = max(piso, float(yv.min())) - 0.08
    lo = min(lo_x, lo_y)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.plot([lo, 1.05], [lo, 1.05], color="0.6", lw=0.8, ls="--", zorder=0,
            label=t("R² teste = R² validação cruzada", "Test R² = cross-validation R²"))
    for ad in sorted(cores):
        sel = np.array([str(r.get("adulterante", "")) == ad for r in rs])
        ok, cut = sel & ~cortado, sel & cortado
        if ok.any():
            ax.scatter(x[ok], yv[ok], s=44, color=cores[ad], marker=marc[ad], edgecolor="white", lw=0.6, zorder=3,
                       label=_nome_ad(ad, nomes_adulterantes))
        if cut.any():
            ax.scatter(x[cut], yv[cut], s=50, color=cores[ad], marker="v", edgecolor="black", lw=0.6, zorder=3)
    if cortado.any():
        ax.scatter([], [], marker="v", color="0.5", edgecolor="black",
                   label=t(f"R² teste abaixo de {piso:g} (na borda)", f"Test R² below {piso:g} (at the edge)"))
    lista: List[Tuple[int, Dict[str, Any]]] = []
    if len(rs) <= MAX_ROTULOS:
        # pontos praticamente no mesmo lugar (dois pares com R2 iguais) dividem um rotulo, um nome por linha:
        # escritos um sobre o outro nenhum dos dois se le
        grupos: List[Tuple[float, float, List[str]]] = []
        for xi, yi, r in zip(x, yv, rs):
            nome = _rotulo(r, nomes_adulterantes)
            for px, py, nomes_g in grupos:
                if abs(px - xi) < 0.02 * (1.05 - lo_x) and abs(py - yi) < 0.03 * (1.05 - lo_y):
                    nomes_g.append(nome)
                    break
            else:
                grupos.append((float(xi), float(yi), [nome]))
        for px, py, nomes_g in grupos:
            ax.annotate("\n".join(nomes_g), (px, py), fontsize=7, xytext=(5, 3), textcoords="offset points")
    else:
        # numera so' os pares divergentes, com a lista num quadro: 30 nomes no grafico nao se leem
        div = pares_divergentes(rs)
        postos: List[Tuple[float, float, float]] = []
        dy_min = 0.03 * (1.05 - lo_y)
        for n, r in enumerate(div, 1):
            xi, yi = _num(r, "r2cv"), max(_num(r, "r2_holdout"), piso)
            # numero de um ponto vizinho de outro ja' numerado vai para o outro lado, sem sobrepor
            perto = [d for (px, py, d) in postos if abs(px - xi) < 0.08 and abs(py - yi) < dy_min]
            dx = -6.0 if (perto and perto[-1] > 0) else 6.0
            postos.append((xi, yi, dx))
            ax.annotate(str(n), (xi, yi), xytext=(dx, 0), textcoords="offset points", fontsize=8.5,
                        weight="bold", va="center", ha="left" if dx > 0 else "right")
            lista.append((n, r))
    ax.set_xlim(lo_x, 1.05)
    ax.set_ylim(lo_y - (0.08 if cortado.any() else 0.0), 1.05)
    ax.set_xlabel(t("R² da validação cruzada (agrupada por mistura)", "Cross-validation R² (grouped by mixture)"))
    ax.set_ylabel(t("R² do teste (misturas fora da calibração)", "Test R² (mixtures left out of calibration)"))
    leg = _legenda_ad(ax, nomes_adulterantes)
    if lista:
        # a lista dos pares numerados vai FORA do grafico, abaixo da legenda, cada nome com a cor e o marcador do
        # seu adulterante (o numero sozinho nao dizia de que serie era o ponto)
        from matplotlib.lines import Line2D
        ax.add_artist(leg)
        alcas = [Line2D([], [], ls="", marker=marc[str(r.get("adulterante", ""))], markersize=6.5,
                        color=cores[str(r.get("adulterante", ""))], markeredgecolor="white")
                 for _n, r in lista]
        ax.legend(alcas, [f"{n}  {_rotulo(r, nomes_adulterantes)}" for n, r in lista],
                  title=t("pares numerados", "numbered pairs"), fontsize=8, title_fontsize=8, frameon=False,
                  alignment="left", loc="upper left", bbox_to_anchor=(1.02, 0.62), borderaxespad=0.0)
    _limpar(ax)
    return _salvar(fig, "fig_pares_r2cv_r2teste", saida, cfg)


def fig_rmsecv(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None,
               nomes_adulterantes: Optional[Dict[str, str]] = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    rs = [r for r in _validos(linhas) if np.isfinite(_num(r, "rmsecv"))]
    if len(rs) < 2:
        return None
    rs.sort(key=lambda r: _num(r, "rmsecv"))
    ypos = np.arange(len(rs))
    v = np.array([_num(r, "rmsecv") for r in rs])
    lo = np.array([_num(r, "rmsecv_ic_baixo") for r in rs])
    hi = np.array([_num(r, "rmsecv_ic_alto") for r in rs])
    ho = np.array([_num(r, "rmsep_holdout") for r in rs])
    fig, ax = plt.subplots(figsize=(6.8, max(3.0, 0.28 * len(rs) + 1.2)))
    tem_ic = np.isfinite(lo) & np.isfinite(hi)
    # o intervalo e' desenhado como segmento proprio (lo..hi), nao como barra de erro em volta do ponto: o IC por
    # percentil do bootstrap nem sempre contem a estimativa pontual, e barra "negativa" derrubaria a figura.
    ax.hlines(ypos[tem_ic], lo[tem_ic], hi[tem_ic], color="#2c6e9b", lw=1)
    ax.plot(v[tem_ic], ypos[tem_ic], "o", color="#2c6e9b", ms=5,
            label=t("RMSECV (IC 95 %, bootstrap de misturas)", "RMSECV (95 % CI, mixture bootstrap)"))
    if (~tem_ic).any():
        ax.plot(v[~tem_ic], ypos[~tem_ic], "o", color="#2c6e9b", ms=5, mfc="none",
                label=t("RMSECV (sem IC: menos de 4 misturas)", "RMSECV (no CI: fewer than 4 mixtures)"))
    if np.isfinite(ho).any():
        hlo = np.array([_num(r, "rmsep_holdout_ic_baixo") for r in rs])
        hhi = np.array([_num(r, "rmsep_holdout_ic_alto") for r in rs])
        tem_ho = np.isfinite(hlo) & np.isfinite(hhi)
        if tem_ho.any():   # IC do teste um pouco abaixo da linha do par, para nao cobrir o do RMSECV
            ax.hlines(ypos[tem_ho] - 0.22, hlo[tem_ho], hhi[tem_ho], color="#c0392b", lw=1)
        ax.plot(ho, ypos - 0.22, "D", color="#c0392b", ms=4, mfc="none",
                label=t("RMSEP do teste (com IC 95 % se houver 4+ misturas)",
                        "Test RMSEP (with 95 % CI if 4+ mixtures)"))
    ax.set_yticks(ypos)
    ax.set_yticklabels([_rotulo(r, nomes_adulterantes) for r in rs], fontsize=7)
    _eixo_log(ax, "x")
    ax.set_xlabel(t("Erro (unidade do teor, escala log)", "Error (content unit, log scale)"))
    ax.set_title(t("Erro por par", "Error per pair"))
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.11 * 6.0 / fig.get_figheight()),
              ncol=2, frameon=False)
    _limpar(ax)
    return _salvar(fig, "fig_pares_rmsecv", saida, cfg)


def _spearman(x: Any, y: Any) -> Tuple[float, float, int]:
    from scipy.stats import spearmanr
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if ok.sum() < 4:
        return float("nan"), float("nan"), int(ok.sum())
    rho, p = spearmanr(xa[ok], ya[ok])
    return float(rho), float(p), int(ok.sum())


def fig_sinal_ruido(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None,
                    nomes_adulterantes: Optional[Dict[str, str]] = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    rs = [r for r in _validos(linhas) if _num(r, "razao_sinal_ruido") > 0 and _num(r, "rmsecv") > 0]
    if len(rs) < 4:
        return None
    x = np.array([_num(r, "razao_sinal_ruido") for r in rs])
    y = np.array([_num(r, "rmsecv") for r in rs])
    rho, p, n = _spearman(x, y)
    cores, marc = _estilo_ad(rs)
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for ad in sorted(cores):
        sel = np.array([str(r.get("adulterante", "")) == ad for r in rs])
        ax.scatter(x[sel], y[sel], s=40, color=cores[ad], marker=marc[ad], edgecolor="white", lw=0.6, zorder=3,
                   label=_nome_ad(ad, nomes_adulterantes))
    if len(rs) <= MAX_ROTULOS:
        for xi, yi, r in zip(x, y, rs):
            ax.annotate(_rotulo(r, nomes_adulterantes), (xi, yi), fontsize=7, xytext=(3, 3),
                        textcoords="offset points")
    _eixo_log(ax, "x")
    ax.set_xlabel(t("Razão sinal/ruído (sinal por 1 % ÷ ruído entre réplicas, escala log)",
                    "Signal-to-noise ratio (signal per 1 % ÷ replicate noise, log scale)"))
    ax.set_ylabel(t("RMSECV (unidade do teor)", "RMSECV (content unit)"))
    ax.set_title(t(f"Erro contra sinal/ruído (Spearman ρ = {rho:.2f}, {_texto_p(p)}, n = {n})",
                   f"Error against signal-to-noise (Spearman ρ = {rho:.2f}, {_texto_p(p)}, n = {n})"),
                 fontsize=10, loc="left")
    _legenda_ad(ax, nomes_adulterantes)
    _limpar(ax)
    return _salvar(fig, "fig_pares_sinal_ruido", saida, cfg)


def fig_iodo(linhas: Sequence[Dict[str, Any]], iodo_e: Dict[str, float], iodo_a: Dict[str, float], saida: str,
             cfg: Any = None, nomes_adulterantes: Optional[Dict[str, str]] = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    pts: List[Tuple[float, float, float, str]] = []
    cores, marc = _estilo_ad(_validos(linhas))
    for r in _validos(linhas):
        try:
            d = abs(float(iodo_e[str(r["especie"])]) - float(iodo_a[str(r["adulterante"])]))
        except (KeyError, TypeError, ValueError):
            continue
        pts.append((d, _num(r, "sinal_por_1pct"), _num(r, "ruido_replicas"), str(r.get("adulterante", ""))))
    if len(pts) < 4:
        return None
    dist: List[float] = [float(q[0]) for q in pts]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, k, nome_pt, nome_en in ((axs[0], 1, "Sinal por 1 % de adulterante", "Signal per 1 % of adulterant"),
                                    (axs[1], 2, "Ruído entre réplicas", "Replicate noise")):
        y: List[float] = [float(q[k]) for q in pts]
        rho, p, n = _spearman(dist, y)
        for ad in sorted(cores):
            sel = [i for i, q in enumerate(pts) if q[3] == ad]
            if sel:
                ax.scatter([dist[i] for i in sel], [y[i] for i in sel], s=34, color=cores[ad], marker=marc[ad],
                           edgecolor="white", lw=0.6, zorder=3, label=_nome_ad(ad, nomes_adulterantes))
        _limpar(ax)
        ax.set_xlabel(t("|ΔII| (g I₂/100 g)", "|ΔIV| (g I₂/100 g)"))
        ax.set_ylabel(t(nome_pt, nome_en))
        ax.set_title(f"ρ = {rho:.2f}, {_texto_p(p)}, n = {n}", fontsize=9, loc="left")
    _legenda_ad(axs[1], nomes_adulterantes)
    fig.suptitle(t("Contraste de iodo contra sinal e ruído", "Iodine contrast against signal and noise"))
    return _salvar(fig, "fig_pares_iodo", saida, cfg)


def vip_medio_pares(linhas: Sequence[Dict[str, Any]], saida: str) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """VIP medio dos pares por numero de onda, a partir do `regressao_vip_sr.csv` de cada par. So' entram pares com o
    MESMO eixo do primeiro (outro eixo nao se soma ponto a ponto). Devolve (eixo, vip_medio, n_pares) ou None."""
    from guaraci.config import NOME_TABELAS, pasta_execucao
    eixo: Optional[np.ndarray] = None
    vips: List[np.ndarray] = []
    for r in _validos(linhas):
        pasta = r.get("pasta") or ""
        if not pasta:
            continue
        tab = pasta_execucao(os.path.join(saida, pasta), NOME_TABELAS)
        cam = os.path.join(tab, "regressao_vip_sr.csv")
        if not os.path.isfile(cam):
            continue
        with open(cam, encoding="utf-8", newline="") as fh:
            rows = list(csv.reader(fh))
        try:
            x = np.array([float(a[0]) for a in rows[1:]])
            v = np.array([float(a[1]) for a in rows[1:]])
        except (ValueError, IndexError):
            continue
        if eixo is None:
            eixo = x
        if x.shape != eixo.shape or not np.allclose(x, eixo):
            continue
        vips.append(v)
    if eixo is None or not vips:
        return None
    media = np.mean(np.vstack(vips), axis=0)
    try:
        pasta_tab = pasta_execucao(saida, NOME_TABELAS)
        os.makedirs(pasta_tab, exist_ok=True)
        with open(os.path.join(pasta_tab, "vip_medio_pares.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["numero_de_onda_cm-1", "VIP_medio", "n_pares"])
            for xi, vi in zip(eixo, media):
                w.writerow([f"{xi:g}", f"{vi:.6g}", len(vips)])
    except OSError:
        pass
    return eixo, media, len(vips)


def fig_vip_medio(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    r = vip_medio_pares(linhas, saida)
    if r is None or r[2] < 2:
        return None
    eixo, media, n = r
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.plot(eixo, media, color="#2c6e9b", lw=1.2)
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    if eixo[0] < eixo[-1]:
        ax.invert_xaxis()                     # convencao de infravermelho: numero de onda decrescente
    ax.set_xlabel(t("Número de onda (cm⁻¹)", "Wavenumber (cm⁻¹)"))
    ax.set_ylabel(t("VIP médio", "Mean VIP"))
    ax.set_title(t(f"VIP médio de {n} pares (linha tracejada: VIP = 1)", f"Mean VIP of {n} pairs (dashed: VIP = 1)"))
    _limpar(ax)
    return _salvar(fig, "fig_pares_vip_medio", saida, cfg)


def _ler_csv(cam: str) -> List[Dict[str, str]]:
    if not os.path.isfile(cam):
        return []
    with open(cam, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def fig_pca_serie(linha: Dict[str, Any], saida: str, cfg: Any = None,
                  nomes_adulterantes: Optional[Dict[str, str]] = None) -> Optional[str]:
    """PC1 da PCA so' desta serie contra o teor rotulado, na pasta do par; misturas suspeitas em destaque."""
    _ativar_estilo(cfg)
    import matplotlib.pyplot as plt

    from guaraci.config import NOME_TABELAS, pasta_execucao
    from guaraci.idioma_relatorio import t
    if not linha.get("pasta"):
        return None
    pasta_par = os.path.join(saida, str(linha["pasta"]))
    tab = pasta_execucao(pasta_par, NOME_TABELAS)
    pts = _ler_csv(os.path.join(tab, "pca_serie.csv"))
    if len(pts) < 3:
        return None
    susp = {r["grupo"] for r in _ler_csv(os.path.join(tab, "misturas_suspeitas.csv"))
            if r.get("modelo") == "pooled" and str(r.get("suspeita", "")).strip().lower() == "true"}
    teor = np.array([float(r["teor"]) for r in pts])
    pc1 = np.array([float(r["pc1"]) for r in pts])
    g = np.array([r["grupo"] for r in pts])
    teste = np.array([r.get("conjunto", "") == "teste" for r in pts])
    var, rho = float(pts[0].get("var_pc1") or "nan"), float(pts[0].get("spearman_pc1_teor") or "nan")
    marca = np.isin(g, list(susp))
    cores, marc = _estilo_ad([linha])
    ad = str(linha.get("adulterante", ""))
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    m = ~marca & ~teste
    ax.scatter(teor[m], pc1[m], s=26, color=cores[ad], marker=marc[ad], edgecolor="white", lw=0.5,
               zorder=3, label=t("calibração", "calibration"))
    m = ~marca & teste
    if m.any():
        ax.scatter(teor[m], pc1[m], s=30, facecolor="none", edgecolor=cores[ad], marker=marc[ad], lw=1.1, zorder=3,
                   label=t("teste", "test"))
    if marca.any():
        ax.scatter(teor[marca], pc1[marca], s=46, color="black", marker="D", zorder=4,
                   label=t("mistura suspeita", "suspect mixture"))
        for gr in sorted(set(g[marca])):
            sel = g == gr
            ax.annotate(f"{float(teor[sel].mean()):.3g}", (float(teor[sel].mean()), float(pc1[sel].max())),
                        xytext=(4, 4), textcoords="offset points", fontsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    ax.set_xlabel(t("Teor rotulado", "Labelled content"))
    ax.set_ylabel(t(f"PC1 da série ({100 * var:.0f} % da variância)", f"Series PC1 ({100 * var:.0f} % of variance)"))
    ax.set_title(f"{_rotulo(linha, nomes_adulterantes)} (Spearman ρ = {rho:.2f})", fontsize=10, loc="left")
    _limpar(ax)
    return _salvar(fig, "fig_pca_serie", pasta_par, cfg)


def _ler_espectro(caminho: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    from guaraci.dados_io import parse_dx
    try:
        x, y = parse_dx(caminho)
    except Exception:  # noqa: BLE001 -- arquivo ilegivel so' fica fora da figura
        return None
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 10 or x.shape != y.shape:
        return None
    o = np.argsort(x)
    return x[o], y[o]


def fig_espectros_puros(pares: Dict[Tuple[str, str], Dict[str, List[str]]], linhas: Sequence[Dict[str, Any]],
                        saida: str, cfg: Any = None) -> Optional[str]:
    """Espectro medio BRUTO dos puros de cada especie, no eixo inteiro do arquivo, com o que ficou fora da analise
    (fora de wn_min..wn_max e as faixas excluidas) e as regioes saturadas sombreadas; embaixo, o VIP medio dos pares.

    Grava `Tabelas/espectros_medios_puros.csv` (numero de onda x especie)."""
    _ativar_estilo(cfg)
    import matplotlib.pyplot as plt

    from guaraci.config import NOME_TABELAS, pasta_execucao
    from guaraci.idioma_relatorio import t
    from guaraci.paleta_cores import estilo_linha, map_class_colors
    from guaraci.preprocessamento import interpretar_faixas
    from guaraci.saturacao import detectar_saturacao
    cfg = _cfg(cfg)
    puros: Dict[str, List[str]] = {}
    for (esp, _ad), g in pares.items():
        puros.setdefault(esp, list(g["puros"]))
    eixo: Optional[np.ndarray] = None
    medias: Dict[str, np.ndarray] = {}
    todos: List[np.ndarray] = []
    for esp in sorted(puros):
        ys = []
        for cam in puros[esp]:
            e = _ler_espectro(cam)
            if e is None:
                continue
            if eixo is None:
                eixo = e[0]
            ys.append(np.interp(eixo, e[0], e[1], left=np.nan, right=np.nan))
        if ys:
            medias[esp] = np.nanmean(np.vstack(ys), axis=0)
            todos.extend(ys)
    if eixo is None or not medias:
        return None
    wmin, wmax = float(getattr(cfg, "wn_min", eixo.min())), float(getattr(cfg, "wn_max", eixo.max()))
    # janela mostrada: a faixa usada mais a faixa padrao do programa (4000-10000 no NIR), cortada ao eixo do arquivo.
    # O arquivo bruto costuma ir muito alem (ate' 0 e 16000 cm-1, so' ruido de borda) e esmagaria a regiao de interesse.
    from guaraci.config import Config as _C
    xlo = max(float(eixo.min()), min(wmin, float(_C().wn_min)))
    xhi = min(float(eixo.max()), max(wmax, float(_C().wn_max)))
    janela = (eixo >= xlo) & (eixo <= xhi)
    if int(janela.sum()) < 10:
        janela = np.ones(eixo.size, dtype=bool)
        xlo, xhi = float(eixo.min()), float(eixo.max())
    eixo = eixo[janela]
    medias = {k: v[janela] for k, v in medias.items()}
    todos = [v[janela] for v in todos]
    pilha = np.vstack(todos)
    sat = detectar_saturacao(np.nan_to_num(pilha, nan=float(np.nanmin(pilha))), eixo)
    try:
        excl = list(interpretar_faixas(getattr(cfg, "exclude_ranges", ()) or ()))
    except ValueError:
        excl = []
    fora = [(xlo, wmin)] if wmin > xlo else []
    fora += [(wmax, xhi)] if wmax < xhi else []
    fora += [(max(a, wmin), min(b, wmax)) for a, b in excl if b > wmin and a < wmax]
    vip = vip_medio_pares(linhas, saida) if linhas else None
    n_ax = 2 if vip is not None and vip[2] >= 2 else 1
    fig, axs = plt.subplots(n_ax, 1, figsize=(8.6, 3.9 * n_ax + 1.2), squeeze=False)
    ax = axs[0][0]
    cores = map_class_colors(list(medias))
    for i, esp in enumerate(sorted(medias)):
        ax.plot(eixo, medias[esp], color=cores[esp], lw=1.0, ls=estilo_linha(i), label=esp)
    for k, (a, b) in enumerate(fora):
        ax.axvspan(a, b, color="0.85", lw=0, zorder=0, label=t("fora da análise", "outside the analysis") if k == 0 else None)
    for k, (a, b) in enumerate(sat.get("regioes", []) if sat.get("ativo") else []):
        ax.axvspan(a, b, facecolor="none", edgecolor="0.45", hatch="///", lw=0, zorder=0,
                   label=t("saturado (removido)", "saturated (removed)") if k == 0 else None)
    if sat.get("ativo") and sat.get("teto") is not None:
        ax.axhline(float(sat["teto"]), color="0.5", ls=":", lw=0.8)
    ax.set_xlim(xhi, xlo)                     # convencao de infravermelho: numero de onda decrescente
    ax.set_ylabel(t("Absorbância (bruta)", "Absorbance (raw)"))
    ax.set_xlabel(t("Número de onda (cm⁻¹)", "Wavenumber (cm⁻¹)"))
    ax.set_title(t(f"Espectros médios dos puros ({len(medias)} espécies); usado: {wmin:g}–{wmax:g} cm⁻¹",
                   f"Mean spectra of the pure samples ({len(medias)} species); used: {wmin:g}–{wmax:g} cm⁻¹"),
                 fontsize=10, loc="left")
    # legenda FORA do grafico, abaixo do eixo x: dentro, ela caia sobre as faixas sombreadas e ficava ilegivel
    ax.legend(fontsize=7.5, ncol=min(6, len(medias) + 2), frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), columnspacing=1.2, handlelength=2.2)
    _limpar(ax)
    if n_ax == 2 and vip is not None:
        ex, media, n = vip
        a2 = axs[1][0]
        a2.plot(ex, media, color="#2c6e9b", lw=1.1)
        a2.axhline(1.0, color="0.5", lw=0.8, ls="--")
        a2.set_xlim(max(ex.max(), ex.min()), min(ex.max(), ex.min()))
        a2.set_xlabel(t("Número de onda (cm⁻¹)", "Wavenumber (cm⁻¹)"))
        a2.set_ylabel(t(f"VIP médio ({n} pares)", f"Mean VIP ({n} pairs)"))
        _limpar(a2)
    fig.tight_layout(h_pad=2.5)
    try:
        pasta_tab = pasta_execucao(saida, NOME_TABELAS)
        os.makedirs(pasta_tab, exist_ok=True)
        with open(os.path.join(pasta_tab, "espectros_medios_puros.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            esps = sorted(medias)
            w.writerow(_ps.linha(["numero_de_onda_cm-1", *esps]))
            for i, xi in enumerate(eixo):
                w.writerow([f"{xi:g}", *[f"{medias[e][i]:.6g}" for e in esps]])
    except OSError:
        pass
    return _salvar(fig, "fig_pares_espectros_puros", saida, cfg)


def gerar_figuras_pares(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None,
                        iodo_e: Optional[Dict[str, float]] = None,
                        iodo_a: Optional[Dict[str, float]] = None,
                        nomes_adulterantes: Optional[Dict[str, str]] = None) -> List[str]:
    """Gera as figuras de resumo que os dados permitem; devolve os caminhos gravados. Falha numa figura nao derruba
    as outras nem a tabela (o motivo vai para o log)."""
    _ativar_estilo(cfg)
    import logging
    feitas: List[str] = []
    tarefas: List[Tuple[str, Any]] = [
        ("r2cv_r2teste", lambda: fig_r2cv_r2teste(linhas, saida, cfg, nomes_adulterantes)),
        ("rmsecv", lambda: fig_rmsecv(linhas, saida, cfg, nomes_adulterantes)),
        ("sinal_ruido", lambda: fig_sinal_ruido(linhas, saida, cfg, nomes_adulterantes)),
        ("vip_medio", lambda: fig_vip_medio(linhas, saida, cfg)),
    ]
    for r in _validos(linhas):
        tarefas.append((f"pca_serie {_rotulo(r)}", lambda r=r: fig_pca_serie(r, saida, cfg, nomes_adulterantes)))
    if iodo_e and iodo_a:
        tarefas.append(("iodo", lambda: fig_iodo(linhas, iodo_e, iodo_a, saida, cfg, nomes_adulterantes)))
    for nome, f in tarefas:
        try:
            c = f()
        except Exception as e:  # noqa: BLE001 -- figura de resumo nunca derruba a tabela
            logging.getLogger(__name__).warning("figura de resumo dos pares '%s' nao gerada: %s", nome, e)
            continue
        if c:
            feitas.append(c)
    return feitas


def figura_comparar(linhas_a: Sequence[Dict[str, Any]], linhas_b: Sequence[Dict[str, Any]], saida: str,
                    rotulos: Tuple[str, str] = ("A", "B"), cfg: Any = None,
                    nome: str = "fig_pares_comparar") -> Optional[str]:
    """RMSECV de cada par nas rodadas A e B, ligado por uma linha (o Wilcoxon de `comparar_rodadas` compara isto)."""
    _ativar_estilo(cfg)
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t

    def _tab(ls: Sequence[Dict[str, Any]]) -> Dict[str, float]:
        return {_rotulo(r): _num(r, "rmsecv") for r in _validos(ls)}

    ta, tb = _tab(linhas_a), _tab(linhas_b)
    comuns = [k for k in sorted(set(ta) & set(tb)) if np.isfinite(ta[k]) and np.isfinite(tb[k])]
    if len(comuns) < 2:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 5.0))
    for k in comuns:
        cor = "#c0392b" if tb[k] > ta[k] else "#2c6e9b"
        ax.plot([0, 1], [ta[k], tb[k]], "-o", color=cor, ms=4, lw=0.9, alpha=0.8)
    ax.boxplot([[ta[k] for k in comuns], [tb[k] for k in comuns]], positions=[-0.18, 1.18], widths=0.14,
               showfliers=False)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(list(rotulos), fontsize=8)
    ax.set_xlim(-0.4, 1.4)
    ax.set_yscale("log")
    ax.set_ylabel(t("RMSECV (unidade do teor, escala log)", "RMSECV (content unit, log scale)"))
    ax.set_title(t(f"RMSECV por par nas duas rodadas (n = {len(comuns)}; vermelho: B pior)",
                   f"RMSECV per pair in both runs (n = {len(comuns)}; red: B worse)"), fontsize=10)
    return _salvar(fig, nome, saida, cfg)
