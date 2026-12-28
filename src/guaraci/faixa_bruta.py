# -*- coding: utf-8 -*-
"""Sinal BRUTO: o que o pre-processamento apaga e precisa ser conferido antes dele.

MSC/SNV removem deslocamento e escala (MSC com inclinacao negativa ate' desfaz uma inversao de sinal).
Por isso o dominio de aplicabilidade, que so' ve o dado pre-processado, aceitava o espectro invertido,
1000x maior ou deslocado em +5. Aqui o espectro novo e' comparado ao treino ANTES do pre-processamento.

Heuristica do Guaraci (sem norma publicada): pega erro grosseiro (unidade, sinal, arquivo errado),
nao substitui o dominio de aplicabilidade e nao detecta desvio pequeno. Logica pura (numpy).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

__all__ = ["referencia_do_treino", "motivos_fora_da_faixa", "espectros_constantes", "picos_absurdos",
           "eixo_embaralhado"]

#: folga multiplicativa da inclinacao (contra o espectro medio do treino), para cima e para baixo.
FOLGA_ESCALA = 2.0
#: inclinacao so' e' conferida quando 95 % dos espectros de treino tem pelo menos esta correlacao com o medio.
CORRELACAO_MINIMA = 0.5
#: pico absurdo: desvio da mediana tantas vezes o desvio tipico entre amostras E tantas vezes a faixa dos dados.
_PICO_TIPICO = 50.0
_PICO_FAIXA = 10.0


def _ajuste(X: np.ndarray, ref: np.ndarray):
    """(nivel medio, inclinacao x ~ ref, correlacao) de cada espectro."""
    r = ref - ref.mean()
    nivel = X.mean(axis=1)
    Xc = X - nivel[:, None]
    prod = Xc @ r
    norma = np.sqrt((Xc ** 2).sum(axis=1) * (r @ r))
    b = prod / (r @ r) if r @ r > 0 else np.zeros(len(X))
    corr = np.divide(prod, norma, out=np.zeros(len(X)), where=norma > 0)
    return nivel, b, corr


def referencia_do_treino(X: Any) -> Optional[Dict[str, Any]]:
    """O que o pacote do modelo guarda sobre o sinal bruto do treino (None se nao houver o bastante)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        return None
    X = X[np.isfinite(X).all(axis=1)]
    X = X[np.ptp(X, axis=1) > 0]     # espectro morto no treino nao define a faixa
    if len(X) < 2:
        return None
    ref = X.mean(axis=0)
    nivel, b, corr = _ajuste(X, ref)
    margem = max(float(np.ptp(nivel)), float(ref.std()))
    inclinacao = None
    # percentis, nao min/max: um espectro estranho no treino nao pode desligar a conferencia de todos.
    if ref.std() > 0 and np.percentile(corr, 5) >= CORRELACAO_MINIMA:
        lo, hi = np.percentile(b, [1, 99])
        if lo > 0:
            inclinacao = [float(lo), float(hi)]
    return {"media": [float(v) for v in ref],
            "nivel": [float(nivel.min()), float(nivel.max())],
            "margem_nivel": margem, "inclinacao": inclinacao}


def motivos_fora_da_faixa(info: Optional[Dict[str, Any]], X_novo: Any) -> Optional[List[str]]:
    """Um motivo por espectro novo ("" = dentro). None quando o pacote nao guarda a referencia."""
    if not info:
        return None
    X = np.asarray(X_novo, dtype=float)
    ref = np.asarray(info["media"], dtype=float)
    if X.ndim != 2 or X.shape[1] != len(ref):
        return None
    nivel, b, _ = _ajuste(X, ref)
    lo, hi = info["nivel"]
    margem = float(info["margem_nivel"])
    faixa_b = info.get("inclinacao")
    motivos = []
    for i in range(len(X)):
        m = ""
        if np.ptp(X[i]) == 0:
            m = "espectro constante (sem sinal)"
        elif faixa_b and b[i] <= 0:
            m = "sinal invertido em relacao ao treino"
        elif faixa_b and not (faixa_b[0] / FOLGA_ESCALA <= b[i] <= faixa_b[1] * FOLGA_ESCALA):
            m = "intensidade fora da escala do treino"
        elif not (lo - margem <= nivel[i] <= hi + margem):
            m = "linha de base fora da faixa do treino"
        motivos.append(m)
    return motivos


def espectros_constantes(X: Any) -> np.ndarray:
    """Posicoes (0..n-1) dos espectros sem variacao nenhuma (todo zero ou constante)."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2:
        return np.array([], dtype=int)
    return np.where(np.isfinite(X).all(axis=1) & (np.ptp(X, axis=1) == 0))[0]


def eixo_embaralhado(eixo: Any) -> bool:
    """True quando o eixo muda de sentido a cada poucos pontos (colunas fora de ordem).

    Blocos concatenados (dois sensores) mudam de sentido uma ou poucas vezes e nao contam."""
    e = np.asarray(eixo, dtype=float).ravel()
    if e.size < 8 or not np.all(np.isfinite(e)):
        return False
    d = np.sign(np.diff(e))
    d = d[d != 0]
    trocas = int((d[1:] != d[:-1]).sum())
    return trocas >= 6 and e.size / (trocas + 1) < 5


def picos_absurdos(X: Any) -> np.ndarray:
    """Posicoes dos espectros com algum ponto muito longe de todos os outros na mesma variavel."""
    X = np.asarray(X, dtype=float)
    vazio = np.array([], dtype=int)
    if X.ndim != 2 or X.shape[0] < 5 or X.shape[1] < 2:
        return vazio
    ok = np.isfinite(X).all(axis=1)
    if ok.sum() < 5:
        return vazio
    mediana = np.median(X[ok], axis=0)
    desvio = np.zeros(len(X))
    desvio[ok] = np.abs(X[ok] - mediana).max(axis=1)
    tipico = float(np.median(desvio[ok]))
    p1, p99 = np.percentile(X[ok], [1, 99])
    limite = max(_PICO_TIPICO * tipico, _PICO_FAIXA * float(p99 - p1))
    return np.where(desvio > limite)[0] if limite > 0 else vazio
