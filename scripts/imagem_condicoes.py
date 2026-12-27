#!/usr/bin/env python3
"""Colorimetria por foto em condicoes ruins (dados SINTETICOS: cubeta com corante sobre papel branco).

    python scripts/imagem_condicoes.py PASTA_DE_TRABALHO

Treina o modo imagem com fotos sinteticas (sem e com cartao cinza) e mede, em fotos novas
degradadas, acerto, fracao aceita e fracao errada E aceita. Resultados em
docs/qualidade/imagem_condicoes.md. Leva alguns minutos.
"""
from __future__ import annotations

import glob
import io
import logging
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

COM_CARTAO = True
EPS=np.array([0.15,0.9,1.6])   # absorve pouco no R, muito no B: solucao amarelo-alaranjada
def cena(conc, rng, H=900, W=1200, escala=1.0, dx=0, dy=0):
    fundo=0.82; lin=np.full((H,W,3),fundo,np.float32)
    if COM_CARTAO:
        lin[40:220,40:220]=0.45                   # cartao cinza
    h,w=int(420*escala),int(300*escala); y0=(H-h)//2+dy; x0=(W-w)//2+dx
    T=10**(-EPS*conc*(1+rng.normal(0,0.02)))
    lin[y0:y0+h, x0:x0+w]=(fundo*T).astype(np.float32)
    lin*=1+rng.normal(0,0.03)                     # variacao normal de exposicao entre fotos
    lin*=1+rng.normal(0,0.008,3).astype(np.float32)
    lin+=rng.normal(0,0.004,(H,W,1)).astype(np.float32)
    s=np.where(lin<=0.0031308,12.92*lin,1.055*np.clip(lin,0,None)**(1/2.4)-0.055)
    return np.clip(s*255+0.5,0,255).astype(np.uint8)
CLASSES={"c030":0.30,"c045":0.45,"c060":0.60}
def gravar(raiz, n_amostras=8, n_fotos=2, seed=0):
    rng=np.random.default_rng(seed)
    for c,v in CLASSES.items():
        for a in range(n_amostras):
            d=f"{raiz}/{c}/a{a:02d}"; os.makedirs(d,exist_ok=True)
            vv=v*(1+rng.normal(0,0.04))
            for f in range(n_fotos):
                Image.fromarray(cena(vv,rng,dx=int(rng.integers(-15,16)),dy=int(rng.integers(-15,16)))).save(f"{d}/{c}_{a}_{f}.jpg",quality=95)


def srgb_lin(a): x=a/255.; return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4)
def lin_srgb(l): l=np.clip(l,0,1); return np.clip(np.where(l<=0.0031308,12.92*l,1.055*l**(1/2.4)-0.055)*255+0.5,0,255).astype(np.uint8)
def expo(g): return lambda im: lin_srgb(srgb_lin(im.astype(np.float32))*g)
def wb(r,b): return lambda im: lin_srgb(srgb_lin(im.astype(np.float32))*np.array([r,1,b],np.float32))
def gamma(g): return lambda im: np.clip((im/255.)**g*255+0.5,0,255).astype(np.uint8)
def sat(s): return lambda im: np.asarray(ImageEnhance.Color(Image.fromarray(im)).enhance(s))
def shadow(f): return lambda im: lin_srgb(srgb_lin(im.astype(np.float32))*np.linspace(1,f,im.shape[1],dtype=np.float32)[None,:,None])
def blur(s): return lambda im: np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(s)))
def noise(s): return lambda im: np.clip(im+np.random.default_rng(1).normal(0,s,im.shape),0,255).astype(np.uint8)
def jpeg(q):
    def f(im):
        b=io.BytesIO(); Image.fromarray(im).save(b,"JPEG",quality=q); return np.asarray(Image.open(b).convert("RGB"))
    return f
def res(w): return lambda im: np.asarray(Image.fromarray(im).resize((w,w*3//4),Image.LANCZOS))
def rot(g): return lambda im: np.asarray(Image.fromarray(im).rotate(g,fillcolor=tuple(int(v) for v in im[5,5])))
def glare(fr):
    def f(im):
        o=im.copy(); H,W=im.shape[:2]; h,w=int(420*fr**.5),int(300*fr**.5); o[H//2-h//2:H//2+h//2, W//2-w//2:W//2+w//2]=252; return o
    return f
CASOS=[("original",None,{})]
CASOS+=[(f"exposicao x{g}",expo(g),{}) for g in (0.95,0.9,0.8,0.6,1.05,1.1,1.25)]
CASOS+=[(f"balanco branco R x{r} B x{b}",wb(r,b),{}) for r,b in ((1.03,0.97),(1.08,0.92),(1.2,0.8),(0.92,1.08),(0.8,1.25))]
CASOS+=[(f"gama {g}",gamma(g),{}) for g in (0.95,0.9,1.1)]
CASOS+=[(f"saturacao (modo vivo) x{s}",sat(s),{}) for s in (1.1,1.25)]
CASOS+=[(f"sombra lateral ate x{f}",shadow(f),{}) for f in (0.9,0.7,0.5)]
CASOS+=[(f"desfoque sigma {s}px",blur(s),{}) for s in (2,8,20)]
CASOS+=[(f"ruido sd {s}",noise(s),{}) for s in (3,10,25)]
CASOS+=[(f"JPEG q{q}",jpeg(q),{}) for q in (75,40,10)]
CASOS+=[(f"largura {w}px",res(w),{}) for w in (600,300,100,40)]
CASOS+=[(f"cubeta {int(s*100)}% do tamanho",None,{"escala":s}) for s in (0.6,0.35,0.15,1.6)]
CASOS+=[(f"deslocada {d}px",None,{"dx":d}) for d in (150,420)]
CASOS+=[(f"rotacao {g} graus",rot(g),{}) for g in (10,45)]
CASOS+=[(f"reflexo cobre {int(f*100)}% da cubeta",glare(f),{}) for f in (0.02,0.1,0.3)]
def avalia(pkg, n=10):
    from guaraci import predicao
    from guaraci.dados_imagem import _NOMES_FEATURES_COR as nomes
    from guaraci.dados_imagem import extrair_features_foto
    for nome, f, kw in CASOS:
        rng = np.random.default_rng(100)
        X, y = [], []
        for c, v in CLASSES.items():
            for _ in range(n):
                im = cena(v * (1 + rng.normal(0, 0.04)), rng, **kw)
                if f:
                    im = f(im)
                feats, _info = extrair_features_foto(jpeg(95)(im), **pkg["imagem"])
                X.append([feats[k] for k in nomes])
                y.append(c)
        d = predicao.predict_samples(pkg, np.array(X), np.arange(len(nomes), dtype=float))
        ok = d["classe_pred"].values == np.array(y)
        ac = d["aceito"].values.astype(bool)
        print(f"{nome:38s} acerto {ok.mean():4.0%}  aceito {ac.mean():4.0%}  errado e aceito {(ac & ~ok).mean():4.0%}")


def main(raiz):
    os.makedirs(raiz, exist_ok=True)
    os.chdir(raiz)
    global COM_CARTAO
    for com, pasta in ((False, "dados_sem"), (True, "dados_com")):
        COM_CARTAO = com
        gravar(pasta)
    base = ("modo_entrada: imagem\npre_processamento: Autoscaling\n"
            "imagem_segmentacao: otsu\n")
    cartao = "imagem_referencia: [0.05, 0.07, 0.16, 0.22]\n"
    for nome, extra in (("sem_cartao", ""), ("sem_cartao_4lv", "max_lvs: 4\n"), ("com_cartao", cartao),
                        ("com_cartao_4lv", cartao + "max_lvs: 4\n")):
        with open(f"{nome}.yaml", "w", encoding="utf-8") as f:
            COM_CARTAO = "imagem_referencia" in extra
            f.write(base + f"pasta_dados: dados_{'com' if COM_CARTAO else 'sem'}\npasta_saida: saida_{nome}\n" + extra)
        subprocess.run([sys.executable, "-m", "guaraci", "run", f"{nome}.yaml"], check=False,
                       stdout=subprocess.DEVNULL)
        from guaraci import predicao
        logging.disable(logging.CRITICAL)
        modelo = glob.glob(f"saida_{nome}/**/modelo_plsda.joblib", recursive=True)[0]
        pkg = predicao.load_model(modelo, confiar=True)
        print(f"\n== {nome} ({pkg['pls_final'].n_components} LVs)")
        avalia(pkg)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "imagem_condicoes")
