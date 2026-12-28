"""curva_univariada.py -- curva de calibracao univariada (padrao externo) e adicao de padrao.

So' a matematica: arranjos entram, dataclasses saem; a leitura do CSV, o texto e as figuras ficam em
`curva_cli.py`. Unidade da conta = UMA preparacao independente (quem chama faz a media das releituras).

Padrao externo: reta y = a + b x por minimos quadrados, com pesos opcionais (1, 1/x ou 1/x2). A
concentracao de uma amostra e' a regressao inversa x0 = (y0 - a)/b e o intervalo de confianca usa a
formula aproximada de Miller & Miller (Statistics and Chemometrics for Analytical Chemistry), com m
preparacoes da amostra e n pontos da curva:
    s(x0) = s/|b| * sqrt(1/(m w0) + 1/soma(w) + (y0 - ybar)^2 / (b^2 Sxx))
(sem pesos, w = 1). A aproximacao exige g = (t s)^2 / (b^2 Sxx) pequeno; acima de 0,05 sai um aviso e
com g >= 1 (inclinacao indistinguivel de zero) a curva e' recusada.

Adicao de padrao: reta do sinal contra a concentracao ADICIONADA; x_E = a/b e
    s(x_E) = s/b * sqrt(1/n + ybar^2 / (b^2 Sxx))
mais a parcela do branco, quando ele e' descontado.

LOD = 3,3 sigma/b e LOQ = 10 sigma/b (definicao do guia ICH Q2), com sigma = desvio residual da reta
ou desvio-padrao dos brancos; quando os dois existem vale o MAIOR (o menos favoravel).

Linearidade: teste de falta de ajuste (Draper & Smith, 1998), que so' e' possivel com preparacoes
repetidas no mesmo nivel. R2 alto NAO demonstra linearidade e nao decide nada aqui.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import t as t_dist

__all__ = ["PESOS", "ErroCurva", "Reta", "Estimativa", "ajustar_reta", "falta_de_ajuste", "limites",
           "estimar_amostra", "adicao_padrao"]

#: nome -> expoente do peso w = 1/x^expoente
PESOS = {"nenhum": 0, "1/x": 1, "1/x2": 2}
MIN_NIVEIS = 3
NIVEIS_RECOMENDADOS = 5
G_AVISO = 0.05


class ErroCurva(ValueError):
    """Dado que nao sustenta a conta. `codigo` escolhe a mensagem (PT/EN) em `curva_cli`."""

    def __init__(self, codigo: str, **dados: object) -> None:
        super().__init__(codigo)
        self.codigo = codigo
        self.dados = dados


@dataclass
class Reta:
    a: float                     # intercepto
    b: float                     # inclinacao
    s: float                     # desvio residual (ponderado, se houver peso)
    n: int                       # pontos (preparacoes)
    gl: int
    peso: str
    x: np.ndarray
    y: np.ndarray
    w: np.ndarray                # pesos normalizados (media 1)
    escala_w: float              # fator que normaliza 1/x^k
    xm: float                    # medias ponderadas
    ym: float
    sxx: float
    ep_a: float
    ep_b: float
    r2: float
    g: float                     # (t s)^2 / (b^2 Sxx), a 95 % ou 1-alpha
    alpha: float

    @property
    def t(self) -> float:
        return float(t_dist.ppf(1 - self.alpha / 2, self.gl))

    def ic_b(self) -> Tuple[float, float]:
        return self.b - self.t * self.ep_b, self.b + self.t * self.ep_b

    def ic_a(self) -> Tuple[float, float]:
        return self.a - self.t * self.ep_a, self.a + self.t * self.ep_a


@dataclass
class Estimativa:
    conc: float
    ep: float
    ic_inf: float
    ic_sup: float
    m: int
    gl: int


@dataclass
class FaltaDeAjuste:
    computavel: bool
    F: Optional[float] = None
    p: Optional[float] = None
    gl_falta: Optional[int] = None
    gl_puro: Optional[int] = None
    niveis: int = 0


@dataclass
class Limites:
    lod: Optional[float] = None
    loq: Optional[float] = None
    fonte: str = ""                       # "branco" | "residuo" | ""
    lod_branco: Optional[float] = None
    lod_residuo: Optional[float] = None
    n_brancos: int = 0
    avisos: List[str] = field(default_factory=list)


def _niveis(x: np.ndarray) -> np.ndarray:
    return np.unique(np.round(x, 10))


def ajustar_reta(x: Sequence[float], y: Sequence[float], peso: str = "nenhum", alpha: float = 0.05) -> Reta:
    vx: np.ndarray = np.asarray(x, dtype=float)
    vy: np.ndarray = np.asarray(y, dtype=float)
    return _ajustar(vx, vy, peso, alpha)


def _ajustar(x: np.ndarray, y: np.ndarray, peso: str, alpha: float) -> Reta:
    if peso not in PESOS:
        raise ErroCurva("peso_desconhecido", peso=peso)
    if not (0 < alpha < 1):
        raise ErroCurva("alpha")
    if x.shape != y.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ErroCurva("nao_finito")
    niveis = _niveis(x)
    if len(niveis) < MIN_NIVEIS:
        raise ErroCurva("poucos_niveis", n=len(niveis), minimo=MIN_NIVEIS)
    k = PESOS[peso]
    if k and np.any(x <= 0):
        raise ErroCurva("peso_com_zero", peso=peso)
    bruto = x ** (-k) if k else np.ones_like(x)
    escala = len(x) / bruto.sum()
    w = bruto * escala
    sw = w.sum()
    xm = float((w * x).sum() / sw)
    ym = float((w * y).sum() / sw)
    sxx = float((w * (x - xm) ** 2).sum())
    b = float((w * (x - xm) * (y - ym)).sum() / sxx)
    a = ym - b * xm
    res = y - (a + b * x)
    gl = len(x) - 2
    ss_res = float((w * res ** 2).sum())
    s = float(np.sqrt(ss_res / gl))
    syy = float((w * (y - ym) ** 2).sum())
    if syy <= 0 or b == 0:
        raise ErroCurva("sem_inclinacao")
    ep_b = s / np.sqrt(sxx)
    ep_a = s * np.sqrt(1 / sw + xm ** 2 / sxx)
    t = float(t_dist.ppf(1 - alpha / 2, gl))
    g = float((t * s) ** 2 / (b ** 2 * sxx))
    if g >= 1:
        raise ErroCurva("sem_inclinacao")
    return Reta(a=a, b=b, s=s, n=len(x), gl=gl, peso=peso, x=x, y=y, w=w, escala_w=float(escala), xm=xm, ym=ym,
                sxx=sxx, ep_a=float(ep_a), ep_b=float(ep_b), r2=1 - ss_res / syy, g=g, alpha=alpha)


def falta_de_ajuste(r: Reta) -> FaltaDeAjuste:
    """F de falta de ajuste, com os mesmos pesos da reta. So' computavel com replica em algum nivel."""
    chave = np.round(r.x, 10)
    niveis = np.unique(chave)
    ss_puro, gl_puro = 0.0, 0
    for v in niveis:
        m = chave == v
        if m.sum() >= 2:
            media = float((r.w[m] * r.y[m]).sum() / r.w[m].sum())
            ss_puro += float((r.w[m] * (r.y[m] - media) ** 2).sum())
            gl_puro += int(m.sum()) - 1
    gl_falta = len(niveis) - 2
    if gl_puro == 0 or gl_falta < 1:
        return FaltaDeAjuste(False, niveis=len(niveis))
    ss_res = r.s ** 2 * r.gl
    ss_falta = max(0.0, ss_res - ss_puro)
    if ss_puro <= 1e-24 * max(ss_res, 1.0):
        F = float("inf") if ss_falta > 1e-12 * max(ss_res, 1.0) else 0.0
        p = 0.0 if F else 1.0
    else:
        F = (ss_falta / gl_falta) / (ss_puro / gl_puro)
        p = float(f_dist.sf(F, gl_falta, gl_puro))
    return FaltaDeAjuste(True, float(F), p, gl_falta, gl_puro, len(niveis))


def limites(r: Reta, brancos: Sequence[float] = ()) -> Limites:
    vb = np.asarray(list(brancos), dtype=float)
    out = Limites(n_brancos=len(vb))
    b = abs(r.b)
    if r.peso == "nenhum":
        out.lod_residuo = 3.3 * r.s / b
    if len(vb) >= 2:
        sb = float(vb.std(ddof=1))
        if sb > 0:
            out.lod_branco = 3.3 * sb / b
            if len(vb) < 7:
                out.avisos.append("poucos_brancos")
        else:
            out.avisos.append("branco_sem_variacao")
    candidatos = [(v, nome) for v, nome in ((out.lod_branco, "branco"), (out.lod_residuo, "residuo")) if v is not None]
    if not candidatos:
        out.avisos.append("lod_nao_calculado")
        return out
    out.lod, out.fonte = max(candidatos)
    out.loq = out.lod * 10 / 3.3
    return out


def estimar_amostra(r: Reta, sinais: Sequence[float], diluicao: float = 1.0) -> Estimativa:
    """`sinais` = uma leitura por preparacao independente da amostra."""
    vs = np.asarray(list(sinais), dtype=float)
    m = len(vs)
    if m < 1 or not np.all(np.isfinite(vs)) or not np.isfinite(diluicao) or diluicao <= 0:
        raise ErroCurva("nao_finito")
    y0 = float(vs.mean())
    x0 = (y0 - r.a) / r.b
    k = PESOS[r.peso]
    if k:
        # peso da propria amostra, na concentracao estimada (limitado ao menor padrao: 1/x explode perto de zero)
        xw = max(x0, float(r.x.min()))
        w0 = xw ** (-k) * r.escala_w
    else:
        w0 = 1.0
    ep = r.s / abs(r.b) * float(np.sqrt(1 / (m * w0) + 1 / r.w.sum() + (y0 - r.ym) ** 2 / (r.b ** 2 * r.sxx)))
    h = r.t * ep
    return Estimativa(x0 * diluicao, ep * diluicao, (x0 - h) * diluicao, (x0 + h) * diluicao, m, r.gl)


def adicao_padrao(x: Sequence[float], y: Sequence[float], brancos: Sequence[float] = (), diluicao: float = 1.0,
                  alpha: float = 0.05) -> Tuple[Reta, Estimativa]:
    """x = concentracao ADICIONADA (na solucao medida), y = sinal. Com brancos, desconta a media deles."""
    vb = np.asarray(list(brancos), dtype=float)
    vy = np.asarray(y, dtype=float)
    if not np.isfinite(diluicao) or diluicao <= 0 or not np.all(np.isfinite(vb)):
        raise ErroCurva("nao_finito")
    if len(vb):
        vy = vy - vb.mean()
    r = _ajustar(np.asarray(x, dtype=float), vy, "nenhum", alpha)
    if np.any(r.x < 0):
        raise ErroCurva("adicao_negativa")
    if r.b < 0:
        raise ErroCurva("adicao_inclinacao_negativa")
    xe = r.a / r.b
    var = (r.s / r.b) ** 2 * (1 / r.n + r.ym ** 2 / (r.b ** 2 * r.sxx))
    if len(vb) >= 2:
        var += float(vb.var(ddof=1)) / len(vb) / r.b ** 2
    ep = float(np.sqrt(var))
    h = r.t * ep
    return r, Estimativa(xe * diluicao, ep * diluicao, (xe - h) * diluicao, (xe + h) * diluicao, r.n, r.gl)
