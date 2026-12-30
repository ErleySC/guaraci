#!/usr/bin/env python3
"""Cenarios aleatorios da curva de calibracao e da adicao de padrao: quanto o programa erra sem avisar.

    python scripts/simular_cenarios_curva.py [casos_por_categoria]     # 1500 reproduz a tabela de metodo_curva.md

Semente fixa. Cada caso passa pelo mesmo caminho do usuario (CSV -> `curva_cli.analisar`).
"""
from __future__ import annotations

import collections
import os
import sys
import tempfile

import numpy as np

from guaraci import curva_cli as cc
from guaraci import curva_univariada as cu

#: aviso que um usuario nao tem como ignorar (os outros so' lembram do delineamento)
FORTES = {"nao_linear", "curvatura", "ponto_suspeito", "g_alto", "amostra_dispersa", "intercepto_negativo",
          "heterocedastico", "adicao_pequena", "sem_ruido", "brancos_dispersos", "sem_zero"}
CATS = ["limpo_pouco_ruido", "ruido_grande", "ruido_cresce", "curvatura", "ponto_discrepante", "ponto_alto_fora",
        "tudo_junto"]


def caso(cat,rng,metodo):
    b=10**rng.uniform(-2,0); a=rng.uniform(0,0.05)*b*10
    nl=int(rng.integers(4,9)); top=10.0
    niveis=np.sort(rng.uniform(0.2,top,nl)); niveis[-1]=top
    if metodo=="adicao": niveis[0]=0.0
    reps=rng.integers(1,4,nl)
    x=np.repeat(niveis,reps)
    c_true=rng.uniform(1,8) if metodo=="externa" else rng.uniform(1,6)
    esc=b*5                      # sinal tipico no meio da faixa
    rel=10**rng.uniform(np.log10(0.003),np.log10(0.02))
    if cat in ("ruido_grande","tudo_junto"): rel=rng.uniform(0.05,0.25)
    het=cat=="ruido_cresce" or (cat=="tudo_junto" and rng.random()<0.5)
    curv=cat=="curvatura" or (cat=="tudo_junto" and rng.random()<0.5)
    out=cat=="ponto_discrepante" or (cat=="tudo_junto" and rng.random()<0.5)
    alto=cat=="ponto_alto_fora"
    d=rng.uniform(0.03,0.25) if curv else 0.0       # perda relativa de sinal no topo
    xmax=top+(c_true if metodo=="adicao" else 0)
    def sig(v): return a+b*v*(1-d*v/xmax)
    def ruido(v,n=None):
        s=rel*esc*((0.15+np.abs(v)/5) if het else 1)
        return rng.normal(0,s,n)
    desl=c_true if metodo=="adicao" else 0.0
    y=np.array([sig(v+desl)+ruido(v+desl) for v in x])
    if out:
        i=int(rng.integers(len(x))); y[i]+=rng.choice([-1,1])*rng.uniform(5,25)*rel*esc
    if alto:
        m=x==top; y[m]-=rng.uniform(0.08,0.35)*b*(top+desl)
    br=[a+ruido(0.0) for _ in range(int(rng.integers(3,8)))]
    linhas=[f"branco,,{v:.8g}," for v in br]
    if metodo=="externa":
        m=int(rng.integers(1,4))
        ys=[sig(c_true)+ruido(c_true) for _ in range(m)]
        if cat=="tudo_junto" and m>1 and rng.random()<0.2: ys[0]+=8*rel*esc
        linhas+=[f"padrao,{v:.8g},{s:.8g}," for v,s in zip(x,y)]+[f"amostra,,{s:.8g},a" for s in ys]
    else:
        linhas+=[f"adicao,{v:.8g},{s:.8g},a" for v,s in zip(x,y)]
    return linhas,c_true
def avalia(linhas, c, arquivo):
    with open(arquivo, "w", encoding="utf-8") as fh:
        fh.write("tipo,concentracao,sinal,amostra\n" + "\n".join(linhas) + "\n")
    try:
        res = cc.analisar(arquivo)
    except cu.ErroCurva:
        return "recusado", None
    amostra = res["amostras"][0]
    e = amostra["est"]
    avisou = amostra["situacao"] != "ok" or bool({k for k, _ in res["avisos"]} & FORTES)
    certo = e.ic_inf <= c <= e.ic_sup
    info = (certo, abs(e.conc - c) / c)
    if avisou:
        return "avisou", info
    return ("acertou" if certo else "errou_calado"), info


def main(n: int) -> None:
    with tempfile.TemporaryDirectory() as pasta:
        arquivo = os.path.join(pasta, "caso.csv")
        for metodo in ("externa", "adicao"):
            print(f"\n{metodo}: categoria | acertou sem aviso | avisou | ERROU CALADO | recusou | "
                  "erro mediano dos calados | cobertura geral")
            for cat in CATS:
                rng = np.random.default_rng([2026, CATS.index(cat), metodo == "adicao"])
                cont: collections.Counter = collections.Counter()
                erros, cobertura = [], []
                for _ in range(n):
                    resultado, info = avalia(*caso(cat, rng, metodo), arquivo)
                    cont[resultado] += 1
                    if info:
                        cobertura.append(info[0])
                        if resultado == "errou_calado":
                            erros.append(info[1])
                linha = " ".join(f"{100 * cont[k] / n:5.1f}" for k in ("acertou", "avisou", "errou_calado", "recusado"))
                print(f"{cat:18s} {linha} {100 * np.median(erros) if erros else 0:5.1f}% "
                      f"{100 * np.mean(cobertura) if cobertura else 0:5.1f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
