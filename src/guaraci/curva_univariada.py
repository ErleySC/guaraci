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
    def sem_ruido(self) -> bool:
        """Pontos exatamente sobre a reta (ate' o arredondamento): nao ha' ruido para estimar."""
        return self.s <= 1e-12 * float(np.max(np.abs(self.y)))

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
    gl: float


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


def _chave(x: np.ndarray) -> np.ndarray:
    """Arredonda a 12 algarismos SIGNIFICATIVOS: casas decimais fixas juntariam concentracoes em mol/L."""
    return np.array([float(f"{v:.12g}") for v in x])


def _niveis(x: np.ndarray) -> np.ndarray:
    return np.unique(_chave(x))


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
    if x.size and max(np.abs(x).max(), np.abs(y).max()) > 1e100:       # os quadrados estourariam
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
    niveis, grupo = np.unique(_chave(r.x), return_inverse=True)
    media = np.bincount(grupo, r.w * r.y) / np.bincount(grupo, r.w)
    ss_puro = float((r.w * (r.y - media[grupo]) ** 2).sum())
    gl_puro = int(len(r.x) - len(niveis))
    gl_falta = len(niveis) - 2
    if gl_puro == 0 or gl_falta < 1:
        return FaltaDeAjuste(False, niveis=len(niveis))
    ss_res = r.s ** 2 * r.gl
    ss_falta = max(0.0, ss_res - ss_puro)
    zero = (1e-12 * float(np.max(np.abs(r.y)))) ** 2 * r.n       # na escala do sinal (A, nA, contagens...)
    if ss_puro <= zero:
        F = float("inf") if ss_falta > zero else 0.0
        p = 0.0 if F else 1.0
    else:
        F = (ss_falta / gl_falta) / (ss_puro / gl_puro)
        p = float(f_dist.sf(F, gl_falta, gl_puro))
    return FaltaDeAjuste(True, float(F), p, gl_falta, gl_puro, len(niveis))


def teste_curvatura(r: Reta) -> Optional[float]:
    """p do teste de ajuste de Mandel: o termo em x^2 melhora a reta? Nao precisa de replica (n >= 4)."""
    if r.n < 4 or r.sem_ruido:
        return None
    u = (r.x - r.xm) / float(np.ptp(r.x))                              # centrado: bem condicionado em qualquer unidade
    raiz = np.sqrt(r.w)
    M = np.column_stack([np.ones_like(u), u, u ** 2]) * raiz[:, None]
    coef = np.linalg.lstsq(M, r.y * raiz, rcond=None)[0]
    ss_quad = float(((r.y * raiz - M @ coef) ** 2).sum())
    ganho = r.s ** 2 * r.gl - ss_quad
    if ss_quad <= (1e-12 * float(np.max(np.abs(r.y)))) ** 2 * r.n:
        return 0.0
    return float(f_dist.sf(max(ganho, 0.0) / (ss_quad / (r.n - 3)), 1, r.n - 3))


def ponto_suspeito(r: Reta) -> Optional[Tuple[int, float]]:
    """(indice, p) do maior residuo estudentizado externo, com p de Bonferroni (n >= 4)."""
    if r.n < 4 or r.sem_ruido:
        return None
    h = r.w * (1 / r.w.sum() + (r.x - r.xm) ** 2 / r.sxx)
    e = (r.y - (r.a + r.b * r.x)) * np.sqrt(r.w)
    interno = e / (r.s * np.sqrt(np.clip(1 - h, 1e-12, None)))
    resto = np.clip(r.n - 2 - interno ** 2, 1e-12, None)
    externo = interno * np.sqrt((r.n - 3) / resto)
    i = int(np.argmax(np.abs(externo)))
    return i, float(min(1.0, r.n * 2 * t_dist.sf(abs(externo[i]), r.n - 3)))


def _peso_amostra(r: Reta, x0: float) -> float:
    """Peso da propria amostra, na concentracao estimada (limitado ao menor padrao: 1/x explode perto de zero)."""
    k = PESOS[r.peso]
    return max(x0, float(r.x.min())) ** (-k) * r.escala_w if k else 1.0


def preparacoes_discordam(r: Reta, sinais: Sequence[float], alpha: float = 0.01) -> bool:
    """As preparacoes da amostra variam mais do que o ruido da curva explica? (teste F, unilateral)"""
    vs = np.asarray(list(sinais), dtype=float)
    if len(vs) < 2 or r.sem_ruido:
        return False
    w0 = _peso_amostra(r, (float(vs.mean()) - r.a) / r.b)
    return bool(float(vs.var(ddof=1)) * w0 > f_dist.ppf(1 - alpha, len(vs) - 1, r.gl) * r.s ** 2)


def limites(r: Reta, brancos: Sequence[float] = ()) -> Limites:
    vb = np.asarray(list(brancos), dtype=float)
    out = Limites(n_brancos=len(vb))
    b = abs(r.b)
    if r.sem_ruido:
        out.avisos.append("sem_ruido")
    elif r.peso == "nenhum":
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
        if not r.sem_ruido:                       # ja' explicado pelo aviso "sem_ruido"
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
    w0 = _peso_amostra(r, x0)
    ep = r.s / abs(r.b) * float(np.sqrt(1 / (m * w0) + 1 / r.w.sum() + (y0 - r.ym) ** 2 / (r.b ** 2 * r.sxx)))
    h = r.t * ep
    return Estimativa(x0 * diluicao, ep * diluicao, (x0 - h) * diluicao, (x0 + h) * diluicao, m, r.gl)


def adicao_padrao(x: Sequence[float], y: Sequence[float], brancos: Sequence[float] = (), diluicao: float = 1.0,
                  alpha: float = 0.05) -> Tuple[Reta, Estimativa]:
    """x = concentracao ADICIONADA (na solucao medida), y = sinal. Com brancos, desconta a media deles.

    Intervalo: inversao de Fieller (assimetrico), porque o resultado e' uma extrapolacao e o intervalo
    conc +- t.ep erra mais de um lado que do outro. Com 2 ou mais brancos entra a variancia da media deles,
    e os graus de liberdade sao os efetivos de Welch-Satterthwaite. `ep` e' o erro padrao linearizado.
    """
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
    var_branco = float(vb.var(ddof=1)) / len(vb) if len(vb) >= 2 else 0.0
    var_reta = r.s ** 2 * (1 / r.n + (r.xm + xe) ** 2 / r.sxx)         # de a - xe.b, so' a reta
    gl = float(r.gl)
    if var_branco > 0:
        gl = (var_reta + var_branco) ** 2 / (var_reta ** 2 / r.gl + var_branco ** 2 / (len(vb) - 1))
    ep = float(np.sqrt(var_reta + var_branco)) / r.b
    t2 = float(t_dist.ppf(1 - alpha / 2, gl)) ** 2
    # raizes de (a - x.b)^2 = t^2 var(a - x.b)
    qa = r.b ** 2 - t2 * r.s ** 2 / r.sxx
    if qa <= 0:
        raise ErroCurva("sem_inclinacao")
    qb = r.a * r.b + t2 * r.s ** 2 * r.xm / r.sxx
    qc = r.a ** 2 - t2 * (r.s ** 2 * (1 / r.n + r.xm ** 2 / r.sxx) + var_branco)
    raiz = float(np.sqrt(max(qb ** 2 - qa * qc, 0.0)))
    inf, sup = (qb - raiz) / qa, (qb + raiz) / qa
    return r, Estimativa(xe * diluicao, ep * diluicao, inf * diluicao, sup * diluicao, r.n, gl)
