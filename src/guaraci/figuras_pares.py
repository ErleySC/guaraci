"""figuras_pares.py -- figuras de resumo do `guaraci pares` (uma figura para todos os pares).

Antes, a pasta dos pares so' tinha a `tabela_pares.csv`, e as figuras de resumo de um estudo (R2cv contra R2 do teste,
erro por par, sinal/ruido, VIP medio) eram feitas fora do programa. Aqui elas saem em `<saida>/Graficos/` (ou
`Figures/`), no idioma da sessao, sem subpastas:

- `fig_pares_r2cv_r2teste`: R2 da validacao cruzada contra R2 do teste externo, com a diagonal. Ponto bem abaixo da
  diagonal = par que passa na validacao cruzada e falha no teste.
- `fig_pares_rmsecv`: RMSECV de cada par com o intervalo de 95 % (bootstrap de misturas) e o RMSEP do teste.
- `fig_pares_sinal_ruido`: RMSECV contra a razao sinal/ruido (Spearman no titulo).
- `fig_pares_iodo` (com `--iodo-*`): contraste de iodo contra o sinal por 1 % e contra o ruido entre replicas.
- `fig_pares_vip_medio` + `Tabelas/vip_medio_pares.csv`: VIP medio dos pares por numero de onda (so' pares com o
  mesmo eixo).
- `fig_comparar_rmsecv` (`--comparar`): RMSECV de cada par nas duas rodadas, ligado por uma linha.

Nenhuma figura recalcula modelo: todas leem a tabela de pares (e os VIP gravados por par).
"""
from __future__ import annotations

import csv
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

__all__ = ["gerar_figuras_pares", "figura_comparar", "vip_medio_pares"]


def _num(r: Dict[str, Any], k: str) -> float:
    try:
        v = float(r.get(k, ""))
    except (TypeError, ValueError):
        return float("nan")
    return v


def _rotulo(r: Dict[str, Any]) -> str:
    return f"{r.get('especie', '')} + {r.get('adulterante', '')}"


def _cfg(cfg: Any) -> Any:
    if cfg is not None:
        return cfg
    from guaraci.config import Config
    return Config()


def _salvar(fig: Any, nome: str, saida: str, cfg: Any) -> str:
    from guaraci.figuras import save
    return save(fig, nome, saida, _cfg(cfg))


def _validos(linhas: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in linhas if not r.get("erro")]


def fig_r2cv_r2teste(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    pts = [(_num(r, "r2cv"), _num(r, "r2_holdout"), _rotulo(r)) for r in _validos(linhas)]
    pts = [p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])]
    if len(pts) < 2:
        return None
    piso = -1.0
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    cortado = y < piso
    # eixo comeca logo abaixo do menor valor mostrado (nunca abaixo do piso):
    # com todos os R2 perto de 1, a escala -1..1 esmagaria os pontos num canto.
    lo = max(piso, min(float(x.min()), float(np.maximum(y, piso).min())) - 0.05)
    ax.plot([lo, 1], [lo, 1], color="0.55", lw=1, ls="--", label=t("R² teste = R² validação cruzada",
                                                                   "Test R² = cross-validation R²"))
    ax.scatter(x[~cortado], y[~cortado], s=36, color="#2c6e9b", zorder=3)
    if cortado.any():
        ax.scatter(x[cortado], np.full(cortado.sum(), piso), marker="v", s=46, color="#b23b3b", zorder=3,
                   label=t(f"R² teste abaixo de {piso:g} (no limite)", f"Test R² below {piso:g} (at the edge)"))
    # rotulos sem sobrepor: cada caixa (estimada em pontos tipograficos) desce
    # uma linha ate nao cruzar nenhuma ja posta; pontos vizinhos (nao so iguais)
    # ficam legiveis.
    pos = ax.get_position()
    larg_pt = pos.width * fig.get_figwidth() * 72.0
    alt_pt = pos.height * fig.get_figheight() * 72.0
    y_lo = lo - (0.05 if cortado.any() else 0.0)
    postas: List[Tuple[float, float, float, float]] = []
    ordem = sorted(range(len(pts)), key=lambda i: (-(piso if cortado[i] else pts[i][1]), pts[i][0]))
    for i in ordem:
        xi, yi, nome = pts[i]
        yy = piso if cortado[i] else yi
        px = (xi - lo) / (1.01 - lo) * larg_pt
        py = (yy - y_lo) / (1.01 - y_lo) * alt_pt
        w, h = 4.0 * len(str(nome)) + 2.0, 8.5
        dx = 4.0 if px + 4.0 + w <= larg_pt else -4.0 - w
        dy = 3.0
        for _ in range(40):
            caixa = (px + dx, py + dy, px + dx + w, py + dy + h)
            if not any(caixa[0] < b[2] and b[0] < caixa[2] and caixa[1] < b[3] and b[1] < caixa[3] for b in postas):
                break
            dy -= h
        postas.append(caixa)
        seta = dict(arrowstyle="-", color="0.6", lw=0.5) if dy < -6.0 else None
        ax.annotate(nome, (xi, yy), fontsize=7, xytext=(dx, dy), textcoords="offset points",
                    ha="left", va="bottom", arrowprops=seta,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(lo, 1.01)
    ax.set_ylim(lo - (0.05 if cortado.any() else 0.0), 1.01)
    ax.set_xlabel(t("R² da validação cruzada", "Cross-validation R²"))
    ax.set_ylabel(t("R² do teste externo", "External test R²"))
    ax.set_title(t("Validação cruzada contra teste, por par", "Cross-validation against test, per pair"))
    ax.legend(fontsize=8, loc="upper left")  # acima da diagonal (teste melhor que a CV) e' raro
    return _salvar(fig, "fig_pares_r2cv_r2teste", saida, cfg)


def fig_rmsecv(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None) -> Optional[str]:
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
                label=t("RMSEP do teste externo (com IC 95 % se houver 4+ misturas)",
                        "External test RMSEP (with 95 % CI if 4+ mixtures)"))
    ax.set_yticks(ypos)
    ax.set_yticklabels([_rotulo(r) for r in rs], fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel(t("Erro (unidade do teor, escala log)", "Error (content unit, log scale)"))
    ax.set_title(t("Erro por par", "Error per pair"))
    ax.legend(fontsize=7, loc="lower right")
    return _salvar(fig, "fig_pares_rmsecv", saida, cfg)


def _spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, int]:
    from scipy.stats import spearmanr
    xa, ya = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(xa) & np.isfinite(ya)
    if ok.sum() < 4:
        return float("nan"), float("nan"), int(ok.sum())
    rho, p = spearmanr(xa[ok], ya[ok])
    return float(rho), float(p), int(ok.sum())


def fig_sinal_ruido(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    rs = [r for r in _validos(linhas) if _num(r, "razao_sinal_ruido") > 0 and _num(r, "rmsecv") > 0]
    if len(rs) < 4:
        return None
    x = [_num(r, "razao_sinal_ruido") for r in rs]
    y = [_num(r, "rmsecv") for r in rs]
    rho, p, n = _spearman(x, y)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.scatter(x, y, s=34, color="#2c6e9b", zorder=3)
    for xi, yi, r in zip(x, y, rs):
        ax.annotate(_rotulo(r), (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(t("Razão sinal/ruído (sinal por 1 % ÷ ruído entre réplicas)",
                    "Signal-to-noise ratio (signal per 1 % ÷ replicate noise)"))
    ax.set_ylabel(t("RMSECV (unidade do teor)", "RMSECV (content unit)"))
    ax.set_title(t(f"Erro contra sinal/ruído (Spearman ρ = {rho:.2f}, p = {p:.3g}, n = {n})",
                   f"Error against signal-to-noise (Spearman ρ = {rho:.2f}, p = {p:.3g}, n = {n})"), fontsize=10)
    return _salvar(fig, "fig_pares_sinal_ruido", saida, cfg)


def fig_iodo(linhas: Sequence[Dict[str, Any]], iodo_e: Dict[str, float], iodo_a: Dict[str, float], saida: str,
             cfg: Any = None) -> Optional[str]:
    import matplotlib.pyplot as plt

    from guaraci.idioma_relatorio import t
    pts: List[Tuple[float, float, float, str]] = []
    for r in _validos(linhas):
        try:
            d = abs(float(iodo_e[str(r["especie"])]) - float(iodo_a[str(r["adulterante"])]))
        except (KeyError, TypeError, ValueError):
            continue
        pts.append((d, _num(r, "sinal_por_1pct"), _num(r, "ruido_replicas"), _rotulo(r)))
    if len(pts) < 4:
        return None
    dist: List[float] = [float(q[0]) for q in pts]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, k, nome_pt, nome_en in ((axs[0], 1, "Sinal por 1 % de adulterante", "Signal per 1 % of adulterant"),
                                    (axs[1], 2, "Ruído entre réplicas", "Replicate noise")):
        y: List[float] = [float(q[k]) for q in pts]
        rho, p, n = _spearman(dist, y)
        ax.scatter(dist, y, s=30, color="#2c6e9b", zorder=3)
        ax.set_xlabel(t("|ΔII| (g I₂/100 g)", "|ΔIV| (g I₂/100 g)"))
        ax.set_ylabel(t(nome_pt, nome_en))
        ax.set_title(f"ρ = {rho:.2f}, p = {p:.3g}, n = {n}", fontsize=9)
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
    return _salvar(fig, "fig_pares_vip_medio", saida, cfg)


def gerar_figuras_pares(linhas: Sequence[Dict[str, Any]], saida: str, cfg: Any = None,
                        iodo_e: Optional[Dict[str, float]] = None,
                        iodo_a: Optional[Dict[str, float]] = None) -> List[str]:
    """Gera as figuras de resumo que os dados permitem; devolve os caminhos gravados. Falha numa figura nao derruba
    as outras nem a tabela (o motivo vai para o log)."""
    import logging
    feitas: List[str] = []
    tarefas: List[Tuple[str, Any]] = [
        ("r2cv_r2teste", lambda: fig_r2cv_r2teste(linhas, saida, cfg)),
        ("rmsecv", lambda: fig_rmsecv(linhas, saida, cfg)),
        ("sinal_ruido", lambda: fig_sinal_ruido(linhas, saida, cfg)),
        ("vip_medio", lambda: fig_vip_medio(linhas, saida, cfg)),
    ]
    if iodo_e and iodo_a:
        tarefas.append(("iodo", lambda: fig_iodo(linhas, iodo_e, iodo_a, saida, cfg)))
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
                    rotulos: Tuple[str, str] = ("A", "B"), cfg: Any = None) -> Optional[str]:
    """RMSECV de cada par nas rodadas A e B, ligado por uma linha (o Wilcoxon de `comparar_rodadas` compara isto)."""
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
    return _salvar(fig, "fig_pares_comparar", saida, cfg)
