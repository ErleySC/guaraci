"""sorteio_otimismo.py -- quanto os numeros que o programa mostra sao mais otimistas que a verdade?

Cada sorteio (semente registrada) monta um problema sintetico aleatorio e sujo, com MUITO mais amostras do que o
usuario teria. Uma parte vai para `guaraci run` (CSV + config, como um usuario faria); o resto fica escondido. O
modelo exportado e' aplicado as amostras escondidas, da mesma populacao, e o erro real e' comparado com o numero
que o programa mostrou (holdout, validacao cruzada, RPD, LOD, sensibilidade do DD-SIMCA) e com os avisos dele.

    python scripts/sorteio_otimismo.py rodar --modo cls --sorteios 60 --pasta saida_sorteio
    python scripts/sorteio_otimismo.py resumo --pasta saida_sorteio

Dado sintetico mede o programa, nao um metodo analitico: as taxas valem para a populacao sorteada aqui.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cenarios_imperfeitos import TECNICAS  # noqa: E402

from guaraci.simulador_espectral import cenario, gerar_cenario  # noqa: E402

MODOS = ("cls", "quant", "simca")
_ESCONDIDAS = 40   # amostras fisicas escondidas por classe (ou no total, na quantificacao)


def _log_uniforme(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sortear(seed: int, modo: str) -> Dict[str, Any]:
    """Parametros do sorteio. Tudo sai da semente."""
    rng = np.random.default_rng([seed, MODOS.index(modo)])
    p: Dict[str, Any] = dict(
        seed=seed, modo=modo, tecnica=str(rng.choice(["nir", "ftir", "uvvis", "raman"])),
        separacao=_log_uniforme(rng, 0.06, 0.6), variacao=float(rng.uniform(0.05, 0.2)),
        assinatura=float(rng.uniform(0.01, 0.2)), intensidade=_log_uniforme(rng, 0.08, 1.0),
        ruido=_log_uniforme(rng, 1.0, 8.0), replicas=int(rng.integers(1, 4)),
        frac_anomalas=float(rng.choice([0.0, 0.0, 0.05, 0.12])))
    if modo == "cls":
        k = int(rng.integers(2, 5))
        base = int(rng.integers(4, 21))
        p["n_por_classe"] = [max(3, int(base * rng.uniform(0.4, 1.0))) if rng.random() < 0.3 else base
                             for _ in range(k)]
        p["frac_rotulo_errado"] = float(rng.choice([0.0, 0.0, 0.05, 0.1]))
    elif modo == "quant":
        p["n"] = int(rng.integers(8, 41))
        p["teor_max"] = float(rng.choice([5.0, 15.0, 40.0]))
        p["erro_referencia"] = float(rng.choice([0.0, 0.02, 0.05]))   # fracao da faixa
    else:
        p["classes"] = int(rng.integers(1, 3))
        p["n_puras"] = int(rng.integers(5, 26))
        p["n_adult"] = int(rng.integers(4, 9))
        p["teor_max"] = float(rng.choice([5.0, 15.0, 40.0]))
    return p


def _populacao(p: Dict[str, Any]):
    """(eixo, X, classe, amostra, teor, mascara_do_usuario). Teor de referencia ja' com o erro sorteado."""
    rng = np.random.default_rng([p["seed"], 7])
    t = TECNICAS[p["tecnica"]]
    base = cenario(t["base"])
    ajustes = dict(t["ajustes"], frac_anomalos=0.0, separacao_classes=p["separacao"], variacao_composicao=p["variacao"],
                   assinatura_amostra=p["assinatura"], intensidade_analito=p["intensidade"])
    ajustes["ruido_base"] = ajustes.get("ruido_base", base.ruido_base) * p["ruido"]
    modo, r = p["modo"], p["replicas"]
    adult, teores = (), None
    if modo == "cls":
        classes = tuple(f"Esp_{chr(65 + i)}" for i in range(len(p["n_por_classe"])))
        n_cls = max(p["n_por_classe"]) + _ESCONDIDAS
    elif modo == "quant":
        classes, n_cls = ("Esp_A",), p["n"] + _ESCONDIDAS
        teores = rng.uniform(0.0, p["teor_max"], n_cls)
    else:
        classes = tuple(f"Esp_{chr(65 + i)}" for i in range(p["classes"]))
        adult = ("S",)
        baixos = max(1.0, p["teor_max"] / 8.0)
        puras, adulteradas = p["n_puras"] + _ESCONDIDAS, p["n_adult"] + _ESCONDIDAS
        teores = np.r_[np.zeros(puras), rng.uniform(baixos, p["teor_max"], adulteradas)]
        n_cls = len(teores)
    eixo, X, rot, conc, _mae, _lote = gerar_cenario(
        cenario(t["base"], **ajustes), n_pontos=t.get("pontos", 200), n_por_classe=n_cls, n_replicas=r,
        seed=p["seed"], classes=classes, teores=teores, adulterantes=adult)
    bloco = np.arange(X.shape[0]) // r
    amostra = np.asarray([f"am{i:04d}" for i in bloco])
    lo, hi = t["eixo"]
    eixo = lo + (4000.0 - eixo) / 3600.0 * (hi - lo)

    # amostras fisicas estranhas (mesma frequencia nas do usuario e nas escondidas)
    for b in np.flatnonzero(rng.random(bloco.max() + 1) < p["frac_anomalas"]):
        m = bloco == b
        centro = rng.uniform(eixo.min(), eixo.max())
        X[m] = X[m] * rng.uniform(1.1, 1.5) + rng.uniform(0.1, 0.5) * np.exp(-((eixo - centro) / (0.03 * np.ptp(eixo))) ** 2)

    usuario = np.zeros(X.shape[0], dtype=bool)
    if modo == "cls":
        for c, n in zip(classes, p["n_por_classe"]):
            usuario |= np.isin(amostra, rng.permutation(np.unique(amostra[rot == c]))[:n])
        escondida = np.zeros_like(usuario)
        for c in classes:
            resto = np.unique(amostra[(rot == c) & ~usuario])
            escondida |= np.isin(amostra, rng.permutation(resto)[:_ESCONDIDAS])
    elif modo == "quant":
        ids = rng.permutation(np.unique(amostra[rot == "Esp_A"]))
        usuario = np.isin(amostra, ids[:p["n"]])
        escondida = np.isin(amostra, ids[p["n"]:p["n"] + _ESCONDIDAS])
        erro = rng.normal(0.0, p["erro_referencia"] * p["teor_max"], bloco.max() + 1)
        conc = np.clip(conc + erro[bloco], 0.0, None)
    else:
        for c in classes:
            puras = rng.permutation(np.unique(amostra[(rot == c) & (conc == 0)]))[:p["n_puras"]]
            ad = rng.permutation(np.unique(amostra[(rot == c) & (conc > 0)]))[:p["n_adult"]]
            usuario |= np.isin(amostra, np.r_[puras, ad])
        escondida = ~usuario
    return eixo, X, rot, amostra, conc, usuario, escondida


def _escrever(p: Dict[str, Any], pasta: str, eixo, X, rot, amostra, conc, usuario) -> str:
    os.makedirs(pasta, exist_ok=True)
    rot_u, am_u = rot[usuario].copy(), amostra[usuario]
    if p["modo"] == "cls" and p["frac_rotulo_errado"] > 0:
        rng = np.random.default_rng([p["seed"], 11])
        classes = np.unique(rot_u)
        for a in np.unique(am_u):
            if rng.random() < p["frac_rotulo_errado"]:
                m = am_u == a
                rot_u[m] = rng.choice(classes[classes != rot_u[m][0]])
    com_conc = p["modo"] != "cls"
    linhas = ["classe,amostra," + ("conc," if com_conc else "") + ",".join(f"{v:.4f}" for v in eixo)]
    for i, (x, c, a, q) in enumerate(zip(X[usuario], rot_u, am_u, conc[usuario])):
        linhas.append(",".join([str(c), str(a)] + ([f"{q:.4f}"] if com_conc else []) + [f"{v:.6g}" for v in x]))
    csv = os.path.join(pasta, "dados.csv")
    with open(csv, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(linhas) + "\n")
    t = TECNICAS[p["tecnica"]]
    cfg: Dict[str, Any] = dict(
        modo_entrada="csv", arquivo_csv=csv, coluna_classe="classe", coluna_grupo="amostra",
        nivel={"cls": "N1", "quant": "N3", "simca": "N2"}[p["modo"]],
        objetivo="quantificacao" if p["modo"] == "quant" else "classificacao",
        max_lvs=10, n_permutacoes=20, abrir_figuras_na_tela="false", pasta_saida=os.path.join(pasta, "resultados"),
        faixa_min_cm=t["eixo"][0], faixa_max_cm=t["eixo"][1], **t["config"])
    if com_conc:
        cfg["coluna_concentracao"] = "conc"
    caminho = os.path.join(pasta, "config.yaml")
    with open(caminho, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(f"{k}: {v}\n" for k, v in cfg.items())
    return caminho


def _num(texto: str, rotulo: str) -> Optional[float]:
    m = re.search(rf"^\s*(?:{rotulo})[^:\n]*:\s*(-?\d+(?:\.\d+)?)", texto, re.M)
    return float(m.group(1)) if m else None


def _mostrado(resumo: str, pre: str, modo: str) -> Dict[str, Any]:
    """O que o usuario ve: numeros do resumo e marcas da pre-interpretacao."""
    d: Dict[str, Any] = {}
    cabeca = re.search(r"^\*\*(.+?)\*\*", pre, re.M)
    d["veredito"] = cabeca.group(1) if cabeca else ""
    d["marcas"] = [f"{m} {t.strip()}" for m, t in re.findall(r"^### (\S+) (.+)$", pre, re.M)]
    if modo == "cls":
        d["holdout"] = _num(resumo, r"Holdout: acuracia balanceada")
        d["holdout_n"] = _num(resumo, r"Holdout: n\b")
        d["cv"] = _num(resumo, r"Acuracia balanceada")
        ic = re.search(r"^\s*Holdout: IC BCa da acuracia balanceada\s*:\s*[\d.]+ \[([\d.]+), ([\d.]+)\]", resumo, re.M)
        d["holdout_ic"] = [float(ic.group(1)), float(ic.group(2))] if ic else None
    elif modo == "quant":
        h = re.search(r"RMSEP \(holdout\) : ([\d.]+)\s+n=(\d+)\s+R2=(-?[\d.]+)(.*)", resumo)
        if h:
            d.update(holdout=float(h.group(1)), holdout_n=int(h.group(2)), holdout_r2=float(h.group(3)),
                     publicavel="nao publicavel" not in h.group(4) and "publicavel" in h.group(4))
        for chave, rot in (("rmsecv", r"RMSECV "), ("r2cv", r"R2cv "), ("rpd", r"RPD \.+"),
                           ("rpd_holdout", r"RPD \(HOLDOUT\)"), ("rpd_cv", r"RPD-CV "), ("lod", r"LOD \.+")):
            d[chave] = _num(resumo, rot)
        d["lod_alerta"] = "abaixo do erro de predicao" in resumo or "ABAIXO do RMSEP" in resumo
    else:
        d["classes"] = {}
        for c, s, e in re.findall(r"DD-SIMCA (Esp_\w): sens\. \(LOGO\) / esp\.\s*:\s*([\d.]+|n/a)%? / ([\d.]+|n/a)", resumo):
            d["classes"][c] = dict(sens=None if s == "n/a" else float(s) / 100, esp=None if e == "n/a" else float(e) / 100)
    return d


def _verdade(p: Dict[str, Any], modelo: str, eixo, X, rot, conc, escondida) -> Dict[str, Any]:
    from guaraci.chemometric_stats import applicability_domain_new_samples
    from guaraci.predicao import _interpolate_to_reference, load_model, predict_samples

    pkg = load_model(modelo, confiar=True)
    Xh, rh, qh = X[escondida], rot[escondida], conc[escondida]
    if p["modo"] == "cls":
        pred = np.asarray(predict_samples(pkg, Xh, eixo)["classe_pred"])
        return dict(bal_acc=float(np.mean([np.mean(pred[rh == c] == c) for c in np.unique(rh)])))
    Xi = _interpolate_to_reference(pkg, Xh, eixo)
    if p["modo"] == "quant":
        info = (pkg.get("regressao_por_especie") or {}).get("Esp_A")
        if info is None:
            return dict(sem_modelo=True)
        pred = np.asarray(info["pipeline"].predict(Xi), dtype=float).ravel()
        rmsep = float(np.sqrt(np.mean((pred - qh) ** 2)))
        return dict(rmsep=rmsep, rpd=float(np.std(qh, ddof=1) / max(np.std(pred - qh, ddof=1), 1e-12)))
    Xp = pkg["preprocessador"].transform(Xi)
    out: Dict[str, Any] = {}
    for c, m in (pkg.get("ddsimca_por_especie") or {}).items():
        aceita = np.asarray(applicability_domain_new_samples(
            m["pca"], Xp, m["var_t"], m["h0"], m["q0"], m["Nh"], m["Nq"], m["f_crit"])["dentro_dominio"])
        puras, falsas = (rh == c) & (qh == 0), (rh == c) & (qh > 0)
        out[c] = dict(sens=float(aceita[puras].mean()), esp=float(1 - aceita[falsas].mean()))
    return dict(classes=out)


def um(args) -> Dict[str, Any]:
    seed, modo, raiz, guardar = args
    p = sortear(seed, modo)
    pasta = os.path.join(os.path.abspath(raiz), f"{modo}_{seed:04d}")
    shutil.rmtree(pasta, ignore_errors=True)
    r: Dict[str, Any] = dict(params=p)
    try:
        eixo, X, rot, amostra, conc, usuario, escondida = _populacao(p)
        cfg = _escrever(p, pasta, eixo, X, rot, amostra, conc, usuario)
        env = dict(os.environ, GUARACI_IDIOMA="pt", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        proc = subprocess.run([sys.executable, "-m", "guaraci", "run", cfg], cwd=pasta, env=env, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=900, stdin=subprocess.DEVNULL)
        r["codigo"] = proc.returncode

        def _ler(nome: str) -> str:
            achados = glob.glob(os.path.join(pasta, "resultados", "**", nome), recursive=True)
            return open(achados[0], encoding="utf-8").read() if achados else ""

        r["mostrado"] = _mostrado(_ler("resumo_modelo.txt"), _ler("pre_interpretacao.md"), modo)
        modelos = glob.glob(os.path.join(pasta, "resultados", "**", "*.joblib"), recursive=True)
        if modelos:
            r["verdade"] = _verdade(p, modelos[0], eixo, X, rot, conc, escondida)
        else:
            r["erro"] = (proc.stdout + proc.stderr)[-800:]
        if proc.returncode != 0:
            r["erro"] = (proc.stdout + proc.stderr)[-800:]
    except Exception as exc:  # noqa: BLE001 -- o sorteio registra a falha e segue
        r["erro"] = f"{type(exc).__name__}: {exc}"
    if not guardar:
        shutil.rmtree(pasta, ignore_errors=True)
    return r


def _pct(parte: List[Any], todo: List[Any]) -> str:
    return f"{len(parte)}/{len(todo)} ({100 * len(parte) / len(todo):.0f} %)" if todo else "0/0"


def resumir(raiz: str) -> None:
    for modo in MODOS:
        arq = os.path.join(raiz, f"{modo}.jsonl")
        if not os.path.exists(arq):
            continue
        rs = [json.loads(linha) for linha in open(arq, encoding="utf-8")]
        ok = [r for r in rs if "verdade" in r]
        print(f"\n== {modo}: {len(rs)} sorteios, {len(ok)} com modelo, {len(rs) - len(ok)} recusados/sem modelo")
        if modo == "cls":
            com = [r for r in ok if r["mostrado"].get("holdout") is not None]
            for nome, chave in (("holdout", "holdout"), ("validacao cruzada", "cv")):
                base = [r for r in ok if r["mostrado"].get(chave) is not None]
                dif = [r["mostrado"][chave] - r["verdade"]["bal_acc"] for r in base]
                print(f"  {nome}: diferenca media {np.mean(dif):+.3f}; otimista em mais de 0,10: "
                      f"{_pct([d for d in dif if d > 0.10], dif)}; pessimista em mais de 0,10: {_pct([d for d in dif if d < -0.10], dif)}")
            perf = [r for r in com if r["mostrado"]["holdout"] == 1.0]
            print(f"  holdout = 100 %: {_pct(perf, com)}; destes, verdade < 90 %: "
                  f"{_pct([r for r in perf if r['verdade']['bal_acc'] < 0.9], perf)}")
            ic = [r for r in com if r["mostrado"].get("holdout_ic")]
            print(f"  IC do holdout nao contem a verdade: "
                  f"{_pct([r for r in ic if not r['mostrado']['holdout_ic'][0] <= r['verdade']['bal_acc'] <= r['mostrado']['holdout_ic'][1]], ic)}"
                  f"; sem IC estimavel: {_pct([r for r in com if not r['mostrado'].get('holdout_ic')], com)}")
        elif modo == "quant":
            com = [r for r in ok if r["mostrado"].get("holdout") and "rmsep" in r["verdade"]]
            v = [r["verdade"]["rmsep"] for r in com]
            for nome, chave in (("RMSEP do holdout", "holdout"), ("RMSECV", "rmsecv")):
                razao = [vv / max(r["mostrado"][chave], 1e-9) for r, vv in zip(com, v) if r["mostrado"].get(chave)]
                print(f"  {nome}: erro real / mostrado, mediana {np.median(razao):.2f}; real > 1,5x: "
                      f"{_pct([x for x in razao if x > 1.5], razao)}")
            pub = [r for r in com if r["mostrado"].get("publicavel")]
            print(f"  rotulado 'numero publicavel': {_pct(pub, com)}; destes, erro real > 1,5x: "
                  f"{_pct([r for r in pub if r['verdade']['rmsep'] > 1.5 * r['mostrado']['holdout']], pub)}")
            for nome, chave in (("RPD (validacao interna)", "rpd"), ("RPD (holdout)", "rpd_holdout"), ("RPD-CV", "rpd_cv")):
                alto = [r for r in com if (r["mostrado"].get(chave) or 0) >= 3]
                print(f"  {nome} >= 3: {_pct(alto, com)}; destes, RPD real < 2: {_pct([r for r in alto if r['verdade']['rpd'] < 2], alto)}")
            lod = [r for r in com if r["mostrado"].get("lod") is not None]
            baixo = [r for r in lod if r["mostrado"]["lod"] < r["verdade"]["rmsep"]]
            print(f"  LOD abaixo do erro real: {_pct(baixo, lod)}; destes, sem alerta: "
                  f"{_pct([r for r in baixo if not r['mostrado']['lod_alerta']], baixo)}")
        else:
            pares = [(r, c, m, r["verdade"]["classes"][c]) for r in ok for c, m in r["mostrado"]["classes"].items()
                     if c in r["verdade"]["classes"]]
            for chave, nome in (("sens", "sensibilidade"), ("esp", "especificidade")):
                d = [m[chave] - v[chave] for _r, _c, m, v in pares if m[chave] is not None]
                print(f"  {nome}: diferenca media {np.mean(d):+.3f}; otimista em mais de 0,10: "
                      f"{_pct([x for x in d if x > 0.10], d)}; pessimista em mais de 0,10: {_pct([x for x in d if x < -0.10], d)}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("acao", choices=["rodar", "resumo"])
    ap.add_argument("--modo", choices=MODOS, action="append", help="padrao: todos")
    ap.add_argument("--sorteios", type=int, default=20)
    ap.add_argument("--semente", type=int, default=0, help="primeira semente (cada sorteio usa uma)")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--pasta", default="saida_sorteio")
    ap.add_argument("--guardar", action="store_true", help="mantem dados e resultados de cada sorteio")
    a = ap.parse_args(argv)
    if a.acao == "rodar":
        os.makedirs(a.pasta, exist_ok=True)
        for modo in a.modo or MODOS:
            tarefas = [(s, modo, a.pasta, a.guardar) for s in range(a.semente, a.semente + a.sorteios)]
            with ProcessPoolExecutor(a.processos) as ex, open(os.path.join(a.pasta, f"{modo}.jsonl"), "w",
                                                              encoding="utf-8") as fh:
                for r in ex.map(um, tarefas):
                    fh.write(json.dumps(r) + "\n")
                    fh.flush()
    resumir(a.pasta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
