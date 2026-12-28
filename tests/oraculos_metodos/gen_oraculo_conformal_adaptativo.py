"""Gera tests/oraculos_metodos/oraculo_conformal_adaptativo.json (fixture de tests/test_conformal_adaptativo.py).

Referencias independentes (dados sinteticos SEM grupos: cada amostra e' o seu grupo):
  * crepes 0.9.1 -- ConformalRegressor (sigmas = sigma + beta; bins Mondrian) e ConformalClassifier Mondrian por
    classe (p-valores sem suavizacao, mesma construcao de WrapClassifier(class_cond=True)).
  * MAPIE 1.6.0 -- CrossConformalRegressor(method="plus") com as MESMAS dobras (PredefinedSplit).
Com grupos nao ha' referencia externa: as funcoes `sim_*` abaixo medem cobertura por simulacao (tambem usadas
pelo teste, com menos repeticoes) e o resultado de 300 repeticoes vai para o JSON (secao "simulacao").

Uso (na raiz do worktree):  PYTHONPATH=src python tests/oraculos_metodos/gen_oraculo_conformal_adaptativo.py
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict

import numpy as np

AQUI = Path(__file__).resolve().parent


# ── dados sinteticos com replicas correlacionadas ───────────────────────────
def dados_agrupados(rng: np.random.Generator, n_grupos: int, r: int = 3, efeito: float = 1.0,
                    ruido: float = 0.3):
    """Regressao heteroscedastica; replicas compartilham x (quase) e um efeito de grupo u_g."""
    xg = rng.uniform(-2, 2, size=(n_grupos, 2))
    ug = rng.normal(size=n_grupos) * efeito
    X = np.repeat(xg, r, axis=0) + rng.normal(size=(n_grupos * r, 2)) * 0.05
    escala = 0.3 + np.abs(np.repeat(xg[:, 0], r))
    f = np.sin(np.repeat(xg[:, 0], r)) * 2 + np.repeat(xg[:, 1], r)
    y = f + escala * (np.repeat(ug, r) + rng.normal(size=n_grupos * r) * ruido)
    g = np.repeat(np.arange(n_grupos), r)
    return X, y, g


def _cobertura(inf, sup, y, g):
    dentro = (y >= inf) & (y <= sup)
    por_grupo = np.array([dentro[g == k].all() for k in np.unique(g)])
    return float(dentro.mean()), float(por_grupo.mean())


def sim_normalizado(n_rep: int = 300, alpha: float = 0.1, semente: int = 7, G: int = 30) -> Dict[str, Any]:
    """Split normalizado: agrupado (max por grupo, n=G) contra por espectro (n=3G). Treino/calibracao/teste
    separados POR GRUPO nas duas versoes (sem vazamento); so' a regra de calibracao muda."""
    from sklearn.neighbors import KNeighborsRegressor
    from guaraci.conformal_adaptativo import ConformalRegressaoNormalizada, DificuldadeKnnResiduos
    rng = np.random.default_rng(semente)
    res = {"agrupado": [], "espectro": []}
    for _ in range(n_rep):
        Xt, yt, gt = dados_agrupados(rng, G)
        Xc, yc, gc = dados_agrupados(rng, G)
        Xn, yn, gn = dados_agrupados(rng, 200)
        mod = KNeighborsRegressor(5).fit(Xt, yt)
        dif = DificuldadeKnnResiduos(KNeighborsRegressor(5), n_vizinhos=10).fit(Xt, yt, gt)
        sc, sn = dif.predict(Xc), dif.predict(Xn)
        for nome, grp in (("agrupado", gc), ("espectro", None)):
            m = ConformalRegressaoNormalizada(alpha, beta=0.05).fit(yc, mod.predict(Xc), sc, grp)
            p = m.predict_int(mod.predict(Xn), sn)
            res[nome].append(_cobertura(p["inferior"], p["superior"], yn, gn))
    return _resumo(res, alpha, n_rep)


def sim_cv_plus(n_rep: int = 300, alpha: float = 0.1, semente: int = 11, G: int = 20) -> Dict[str, Any]:
    """CV+: dobras agrupadas (GroupKFold, R_g = max) contra dobras por espectro (KFold embaralhado, cada
    espectro um grupo -- o que um CV+ ingenuo, ex. MAPIE sem `groups`, faria). O modelo kNN acha a replica
    irma quando ela esta' no treino da dobra, entao o residuo por espectro sai otimista (vazamento)."""
    from sklearn.model_selection import KFold
    from sklearn.neighbors import KNeighborsRegressor
    from guaraci.conformal_adaptativo import cv_plus_agrupado
    rng = np.random.default_rng(semente)
    res = {"agrupado": [], "espectro": []}
    for i in range(n_rep):
        X, y, g = dados_agrupados(rng, G)
        Xn, yn, gn = dados_agrupados(rng, 100)
        est = KNeighborsRegressor(3)
        a = cv_plus_agrupado(est, X, y, g, alpha, Xn, n_dobras=5)
        res["agrupado"].append(_cobertura(a["inferior"], a["superior"], yn, gn))
        b = cv_plus_agrupado(est, X, y, np.arange(len(y)), alpha, Xn,
                             cv=KFold(5, shuffle=True, random_state=i))
        res["espectro"].append(_cobertura(b["inferior"], b["superior"], yn, gn))
    out = _resumo(res, alpha, n_rep)
    out["garantia_teorica_cv_plus"] = 1 - 2 * alpha
    return out


def sim_mondrian_classe(n_rep: int = 300, alpha: float = 0.1, semente: int = 13, G: int = 25) -> Dict[str, Any]:
    """Mondrian por classe: G grupos POR CLASSE na calibracao; probabilidades com efeito de grupo."""
    from guaraci.conformal_adaptativo import ConformalMondrianClasse
    rng = np.random.default_rng(semente)
    C, r = 3, 3
    cls = np.array(["c0", "c1", "c2"])

    def gerar(ng):
        yg = np.repeat(np.arange(C), ng)
        lg = rng.normal(size=(C * ng, C)) * 1.2
        lg[np.arange(C * ng), yg] += 1.0 + 0.6 * np.arange(C)[yg]   # classes com dificuldades diferentes
        L = np.repeat(lg, r, axis=0) + rng.normal(size=(C * ng * r, C)) * 0.3
        P = np.exp(L)
        P /= P.sum(1, keepdims=True)
        return P, np.repeat(yg, r), np.repeat(np.arange(C * ng), r)

    res = {"agrupado": [], "espectro": []}
    for _ in range(n_rep):
        Pc, yc, gc = gerar(G)
        Pn, yn, gn = gerar(70)
        for nome, grp in (("agrupado", gc), ("espectro", None)):
            m = ConformalMondrianClasse(alpha).fit(cls[yc], Pc, cls, grp)
            inc = m.predict_set(Pn)["incluidas"][np.arange(len(yn)), yn]
            por_classe_grupo = [float(np.mean([inc[gn == k].all() for k in np.unique(gn[yn == c])]))
                                for c in range(C)]
            res[nome].append([float(inc.mean()), float(np.mean(por_classe_grupo))] + por_classe_grupo)
    out = _resumo(res, alpha, n_rep)
    for nome, v in res.items():
        out[nome]["cobertura_grupo_por_classe"] = [float(x) for x in np.asarray(v)[:, 2:].mean(axis=0)]
    out["obs"] = "garantia e' por classe: ver cobertura_grupo_por_classe (media, em repeticoes, de cada classe)"
    return out


def _resumo(res, alpha, n_rep):
    out: Dict[str, Any] = {"alpha": alpha, "n_rep": n_rep}
    for nome, v in res.items():
        a = np.asarray(v)
        out[nome] = {"cobertura_espectro": float(a[:, 0].mean()), "cobertura_grupo": float(a[:, 1].mean()),
                     "ep_grupo": float(a[:, 1].std(ddof=1) / math.sqrt(len(a)))}
    return out


# ── oraculos contra crepes / MAPIE (sem grupos) ─────────────────────────────
def _lista(a):
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def casos_regressao():
    out = []
    for semente, n, alpha, beta, limites in ((1, 100, 0.1, 0.05, None), (2, 57, 0.2, 0.0, None),
                                             (3, 150, 0.1, 0.02, [-0.5, 0.5]), (4, 80, 0.05, 0.1, [0.0])):
        rng = np.random.default_rng(semente)
        y = rng.normal(size=n)
        yh = y + rng.normal(size=n) * np.exp(rng.normal(size=n) * 0.7)
        sig = np.abs(rng.normal(size=n)) + 0.1
        yt = rng.normal(size=25)
        st = np.abs(rng.normal(size=25)) + 0.1
        out.append(dict(id=f"R{semente}", alpha=alpha, beta=beta, limites=limites, y=_lista(y), yhat=_lista(yh),
                        sigma=_lista(sig), yhat_novo=_lista(yt), sigma_novo=_lista(st)))
    return out


def casos_classe():
    out = []
    for semente, n, alpha in ((5, 150, 0.1), (6, 90, 0.2)):
        rng = np.random.default_rng(semente)
        C = 3
        P = np.exp(rng.normal(size=(n, C)) * 2)
        P /= P.sum(1, keepdims=True)
        y = np.array([rng.choice(C, p=p) for p in P])
        Pt = np.exp(rng.normal(size=(40, C)) * 2)
        Pt /= Pt.sum(1, keepdims=True)
        out.append(dict(id=f"C{semente}", alpha=alpha, classes=["a", "b", "c"], y=[["a", "b", "c"][i] for i in y],
                        P=[_lista(p) for p in P], P_novo=[_lista(p) for p in Pt]))
    return out


def casos_cv_plus():
    out = []
    for semente, n, alpha, k in ((8, 60, 0.1, 5), (9, 33, 0.2, 33), (10, 45, 0.1, 4)):
        rng = np.random.default_rng(semente)
        X = rng.normal(size=(n, 4))
        y = X @ np.array([1.0, 2.0, 0.0, -1.0]) + rng.normal(size=n) * (0.5 + np.abs(X[:, 0]))
        Xn = rng.normal(size=(15, 4))
        dobra = rng.permutation(np.arange(n) % k)
        out.append(dict(id=f"CV{semente}", alpha=alpha, ridge_alpha=1.0, X=[_lista(v) for v in X], y=_lista(y),
                        X_novo=[_lista(v) for v in Xn], dobra=[int(d) for d in dobra]))
    return out


def referencia_crepes_regressao(c):
    from crepes import ConformalRegressor
    y, yh, sig = (np.array(c[k]) for k in ("y", "yhat", "sigma"))
    yt, st = np.array(c["yhat_novo"]), np.array(c["sigma_novo"])
    cr = ConformalRegressor()
    if c["limites"] is None:
        cr.fit(y - yh, sigmas=sig + c["beta"])
        iv = cr.predict_int(yt, sigmas=st + c["beta"], confidence=1 - c["alpha"])
    else:
        lim = np.array(c["limites"])
        cr.fit(y - yh, sigmas=sig + c["beta"], bins=np.digitize(yh, lim))
        iv = cr.predict_int(yt, sigmas=st + c["beta"], bins=np.digitize(yt, lim), confidence=1 - c["alpha"])
    return {"inferior": _lista(iv[:, 0]), "superior": _lista(iv[:, 1])}


def referencia_crepes_classe(c):
    from crepes import ConformalClassifier
    cls = np.array(c["classes"])
    P, Pt = np.array(c["P"]), np.array(c["P_novo"])
    y = np.array(c["y"])
    idx = np.array([list(cls).index(v) for v in y])
    cc = ConformalClassifier().fit(1 - P[np.arange(len(y)), idx], bins=y)
    sets = np.array([cc.predict_set(1 - Pt, bins=np.full(len(Pt), cls[j]), confidence=1 - c["alpha"],
                                    smoothing=False)[:, j] for j in range(len(cls))]).T
    return {"incluidas": sets.astype(int).tolist()}


def referencia_mapie_cv_plus(c):
    from mapie.regression import CrossConformalRegressor
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import PredefinedSplit
    cv = PredefinedSplit(np.array(c["dobra"]))
    m = CrossConformalRegressor(Ridge(c["ridge_alpha"]), confidence_level=1 - c["alpha"], method="plus", cv=cv)
    m.fit_conformalize(np.array(c["X"]), np.array(c["y"]))
    _, pis = m.predict_interval(np.array(c["X_novo"]))
    return {"inferior": _lista(pis[:, 0, 0]), "superior": _lista(pis[:, 1, 0])}


def indice_crepes(n: int, alpha: float) -> int:
    """k (1 = menor) que o crepes 0.9.1 usa: alphas em ordem DEcrescente, indice int((1-conf)*(n+1))-1."""
    conf = 1 - alpha
    j = int((1 - conf) * (n + 1)) - 1
    return n - j if j >= 0 else n + 1   # n+1 = "infinito"


def grade_fronteira():
    """Onde o k do Guaraci (ceil((n+1)(1-alpha)) em ponto flutuante), o do crepes e o exato (Fraction) diferem."""
    linhas = []
    for alpha in (0.01, 0.05, 0.1, 0.2, 0.25, 0.3):
        a = Fraction(str(alpha))
        for n in range(1, 401):
            exato = math.ceil((n + 1) * (1 - a))
            guar = int(math.ceil((n + 1) * (1.0 - alpha)))
            crep = indice_crepes(n, alpha)
            if not (exato == guar == crep or (exato > n and guar > n and crep > n)):
                linhas.append({"n": n, "alpha": alpha, "k_exato": exato, "k_guaraci": guar, "k_crepes": crep})
    return linhas


def main() -> None:
    import crepes
    import mapie
    import sklearn
    import logging
    sys.path.insert(0, str(AQUI.parents[1] / "src"))
    logging.getLogger("guaraci.conformal_adaptativo").setLevel(logging.ERROR)   # avisos de "sem grupos" e' o esperado
    reg, cla, cvp = casos_regressao(), casos_classe(), casos_cv_plus()
    for c in reg:
        c["crepes"] = referencia_crepes_regressao(c)
    for c in cla:
        c["crepes"] = referencia_crepes_classe(c)
    for c in cvp:
        c["mapie"] = referencia_mapie_cv_plus(c)
    dados = {
        "_doc": "Gerado por gen_oraculo_conformal_adaptativo.py; nao editar a mao.",
        "versoes": {"crepes": crepes.__version__, "mapie": mapie.__version__, "scikit-learn": sklearn.__version__,
                    "numpy": np.__version__},
        "regressao": reg, "classe": cla, "cv_plus": cvp, "fronteira_quantil": grade_fronteira(),
        "simulacao": {"normalizado": sim_normalizado(), "cv_plus": sim_cv_plus(),
                      "mondrian_classe": sim_mondrian_classe(),
                      # mesma simulacao, outras sementes, para separar flutuacao de Monte Carlo de vies
                      "normalizado_sementes_extra": [sim_normalizado(n_rep=600, semente=s) for s in (101, 102, 103)]},
    }
    (AQUI / "oraculo_conformal_adaptativo.json").write_text(json.dumps(dados, indent=0) + "\n", encoding="utf-8")
    print(json.dumps(dados["simulacao"], indent=1))
    print("fronteira:", dados["fronteira_quantil"])


if __name__ == "__main__":
    main()
