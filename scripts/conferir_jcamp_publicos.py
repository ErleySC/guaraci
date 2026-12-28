"""Confere o leitor JCAMP-DX contra o cabecalho de cada arquivo e contra o pacote independente `jcamp`.

Uso (so' na copia do repositorio): python scripts/conferir_jcamp_publicos.py PASTA [saida.json]

PASTA = arquivos publicos baixados a parte (nao vao para o repositorio). Usado em 2026-12-27:
https://github.com/nzhagen/jcamp, pasta `data/` (testes oficiais jcamp-dx.org e espectros de referencia).
Duas conferencias independentes: (1) ##FIRSTY=, ##MAXY=, ##MINY=, ##NPOINTS= que o proprio arquivo declara, com
tolerancia de 0,2 % da amplitude; (2) os valores Y lidos pelo pacote `jcamp` (pip install jcamp), tolerancia 0,01 %.
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

from guaraci.dados_io import parse_dx


def _cabecalho(texto: str) -> dict:
    achados = {}
    for chave in ("FIRSTY", "MAXY", "MINY", "NPOINTS"):
        m = re.search(r"##\s*%s\s*=\s*([-+0-9.eE]+)" % chave, texto)
        if m:
            with contextlib.suppress(ValueError):
                achados[chave] = float(m.group(1))
    return achados


def _conferir(arq: Path) -> dict:
    import jcamp
    r: dict = {}
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _x, y = parse_dx(str(arq))
    except ValueError as e:
        return {"leitura": "recusado", "motivo": str(e).split(": ", 1)[-1][:120]}
    if not len(y):
        return {"leitura": "sem_dados"}
    r["leitura"] = "lido"
    h = _cabecalho(arq.read_text(errors="ignore"))
    amplitude = max(float(np.ptp(y)), abs(float(np.max(y))), 1e-12)
    lido = {"FIRSTY": y[0], "MAXY": np.max(y), "MINY": np.min(y), "NPOINTS": len(y)}
    diverge = [k for k, v in h.items() if abs(v - float(lido[k])) > (0 if k == "NPOINTS" else 0.002 * amplitude)]
    r["cabecalho"] = ("sem_declaracao" if not set(h) - {"NPOINTS"} else "diverge: " + ",".join(diverge) if diverge else "bate")
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            yr = np.asarray(jcamp.readfile(str(arq))["y"], dtype=float)
    except Exception:  # noqa: BLE001 -- a referencia tambem falha em arquivos validos
        yr = np.array([])
    if not len(yr):
        r["pacote_jcamp"] = "nao_leu"
    elif len(yr) != len(y):
        r["pacote_jcamp"] = f"contagem {len(yr)} (GUARACI {len(y)})"
    else:
        r["pacote_jcamp"] = "igual" if np.nanmax(np.abs(y - yr)) <= 1e-4 * np.nanmax(np.abs(yr)) else "diverge"
    return r


def main() -> int:
    warnings.filterwarnings("ignore")
    raiz = Path(sys.argv[1]).resolve()
    saida = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/qualidade/leitores_publicos_jcamp.json")
    arquivos = sorted(p for p in raiz.rglob("*") if p.suffix.lower() in (".dx", ".jdx"))
    linhas = {p.relative_to(raiz).as_posix(): _conferir(p) for p in arquivos}
    commit = subprocess.run(["git", "-C", str(raiz), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def conta(campo: str) -> dict:
        c: dict = {}
        for r in linhas.values():
            if campo in r:
                k = r[campo].split(":")[0].split(" ")[0]
                c[k] = c.get(k, 0) + 1
        return dict(sorted(c.items()))

    resumo = {"arquivos": len(linhas), "leitura": conta("leitura"), "cabecalho": conta("cabecalho"),
              "pacote_jcamp": conta("pacote_jcamp")}
    saida.write_text(json.dumps({"origem": "https://github.com/nzhagen/jcamp", "commit": commit, "resumo": resumo,
                                 "arquivos": linhas}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(resumo, ensure_ascii=False))
    for nome, r in linhas.items():
        if r.get("cabecalho", "").startswith("diverge") or r.get("pacote_jcamp", "") not in ("", "igual", "nao_leu"):
            print(" ", nome, r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
