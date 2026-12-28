#!/usr/bin/env python3
"""Modelo salvo contra espectros degradados (dados SINTETICOS: bandas gaussianas, 3 classes).

    python scripts/espectros_condicoes.py PASTA_DE_TRABALHO

Treina com cinco pre-processamentos e mede, em espectros novos degradados, acerto, fracao
aceita e fracao errada E aceita. Resultados em docs/qualidade/condicoes_ruins.md.
"""
from __future__ import annotations

import glob
import logging
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

wn=np.linspace(4000,10000,600)
def g(c,w): return np.exp(-0.5*((wn-c)/w)**2)
FIXO=0.8*g(5200,220)+0.6*g(7000,300)+0.4*g(8300,180)
def gera(n,rng,classe):
    a={"A":0.20,"B":0.28,"C":0.36}[classe]*(1+rng.normal(0,0.05,n))
    y=FIXO[None]*(1+rng.normal(0,0.02,(n,1)))+a[:,None]*g(5900,90)[None]+rng.normal(0,0.01,(n,1))+rng.normal(0,0.002,(n,len(wn)))
    return y
def shift(d): return lambda y,r: np.array([np.interp(wn-d,wn,v) for v in y])
def noise(k): return lambda y,r: y+r.normal(0,0.002*k,y.shape)
def spike(h):
    def f(y,r):
        o=y.copy(); o[:,int(np.argmin(abs(wn-6500)))]+=h; return o
    return f
def clip(t): return lambda y,r: np.minimum(y,t)
def resol(cm): return lambda y,r: gaussian_filter1d(y,cm/(wn[1]-wn[0]),axis=1)
def base(off=0,slope=0,curv=0): return lambda y,r: y+off+slope*(wn-4000)/6000+curv*((wn-7000)/3000)**2
def scale(k): return lambda y,r: y*k
def interf(h): return lambda y,r: y+h*g(6200,120)
CASOS=[("original",None),*[(f"ruido x{k}",noise(k)) for k in (2,5,10,30)],
 *[(f"deslocamento do eixo {d} cm-1",shift(d)) for d in (2,5,10,20,50)],
 *[(f"resolucao pior +{c} cm-1",resol(c)) for c in (10,30,80)],
 *[(f"linha de base +{o}",base(off=o)) for o in (0.02,0.1)],("inclinacao 0.1",base(slope=0.1)),("curvatura 0.1",base(curv=0.1)),
 *[(f"escala x{k}",scale(k)) for k in (0.9,1.2,1.8)],*[(f"pico espurio {h}",spike(h)) for h in (0.05,0.5)],
 ("saturado em 0.8",clip(0.8)),("saturado em 0.6",clip(0.6)),*[(f"banda interferente {h}",interf(h)) for h in (0.01,0.05,0.2)]]

PRE = {
    "msc_sg_mc": "pre_processamento: MSC+SG+MC\n",
    **{n: f"pre_processamento: Personalizado\netapas_pre_processamento: {e}\n"
       for n, e in (("snv_sg_mc", "[snv, sg, mc]"), ("airpls_snv_sg_mc", "[airpls, snv, sg, mc]"),
                    ("mc", "[mc]"), ("snv_mc", "[snv, mc]"))},
}


def main(raiz):
    os.makedirs(raiz, exist_ok=True)
    os.chdir(raiz)
    rng = np.random.default_rng(0)
    linhas = []
    for c in "ABC":
        for s, y in enumerate(gera(20, rng, c)):
            linhas += [[c, f"{c}{s}", *(y + rng.normal(0, 0.002, len(wn)))] for _ in range(2)]
    pd.DataFrame(linhas, columns=["classe", "amostra", *[f"{v:.2f}" for v in wn]]).to_csv("d.csv", index=False)
    from guaraci import predicao
    for nome_pre, linha in PRE.items():
        with open(f"{nome_pre}.yaml", "w", encoding="utf-8") as f:
            f.write("modo_entrada: csv\narquivo_csv: d.csv\ncoluna_classe: classe\ncoluna_grupo: amostra\n"
                    f"pasta_saida: saida_{nome_pre}\nfaixa_min_cm: 4000\nfaixa_max_cm: 10000\n" + linha)
        subprocess.run([sys.executable, "-m", "guaraci", "run", f"{nome_pre}.yaml"], check=False,
                       stdout=subprocess.DEVNULL)
        logging.disable(logging.CRITICAL)
        modelo = glob.glob(f"saida_{nome_pre}/**/modelo_plsda.joblib", recursive=True)[0]
        pkg = predicao.load_model(modelo, confiar=True)
        print(f"\n== {nome_pre}")
        for nome, f in CASOS:
            r = np.random.default_rng(7)
            X, y = [], []
            for c in "ABC":
                m = gera(30, r, c)
                X.append(f(m, r) if f else m)
                y += [c] * 30
            d = predicao.predict_samples(pkg, np.vstack(X), wn)
            ok = d["classe_pred"].values == np.array(y)
            ac = d["aceito"].values.astype(bool)
            print(f"{nome:34s} acerto {ok.mean():4.0%}  aceito {ac.mean():4.0%}  errado e aceito {(ac & ~ok).mean():4.0%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "espectros_condicoes")
