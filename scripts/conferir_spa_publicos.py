"""Confere o leitor Thermo OMNIC .spa (`parse_spa`) com arquivos REAIS publicos e com um leitor independente.

Nada aqui entra no pacote e nenhum arquivo de terceiros vai para o repositorio. O que se confere e' o FORMATO (eixo,
intensidades, recusa do que nao e' espectro), nao o desempenho de modelo.

Fontes (clones rasos, fora do repositorio):
  - orange-spectroscopy (GPL-3.0-or-later, de onde o leitor foi portado):
      git clone --depth 1 https://github.com/Quasars/orange-spectroscopy.git os
    (orangecontrib/spectroscopy/datasets/sample1.spa; a suite dele espera 1738 pontos)
  - SpectroChemPy (arquivos de teste, CeCILL-B; o leitor dele e' o oraculo, nunca copiado):
      git clone --depth 1 https://github.com/spectrochempy/spectrochempy_data.git scd
    (testdata/irdata/**/*.spa)

Oraculo: `spectrochempy.read_omnic`, se instalado (`pip install spectrochempy`, num ambiente separado). Sem ele o script
faz so' os controles estruturais e diz isso.

Uso:
    python conferir_spa_publicos.py --dados PASTA_COM_os_E_scd [--json saida.json]
Saida: uma linha por controle e codigo 1 se algum falhar. Com --json, grava contagens e o sha256 de cada arquivo
(o registro em docs/qualidade/leitores_publicos_spa.json foi gerado assim)."""
from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
import warnings
from typing import Dict, List

import numpy as np

warnings.filterwarnings("ignore")
FALHAS: List[str] = []
ARQUIVOS: Dict[str, str] = {}


def controle(ok: bool, texto: str) -> None:
    print(("  ok    " if ok else "  FALHA ") + texto)
    if not ok:
        FALHAS.append(texto)


def _sha(caminho: str) -> str:
    with open(caminho, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _oraculo():
    try:
        import spectrochempy as scp  # noqa: PLC0415 -- opcional, so' para esta conferencia
    except ImportError:
        return None
    return scp.read_omnic


def conferir(d: str) -> Dict[str, object]:
    from guaraci.importadores_proprietarios import parse_spa
    arqs = sorted(glob.glob(os.path.join(d, "os", "orangecontrib", "spectroscopy", "datasets", "*.spa")))
    arqs += sorted({p for p in glob.glob(os.path.join(d, "scd", "testdata", "**", "*.*"), recursive=True)
                    if p.lower().endswith(".spa")})
    ler_ref = _oraculo()
    cont: Dict[str, object] = {"arquivos": len(arqs), "lidos": 0, "recusados_com_mensagem": 0,
                               "iguais_ao_oraculo": 0, "oraculo": "spectrochempy.read_omnic" if ler_ref else "ausente"}
    maior_dx = 0.0
    pontos = set()
    for p in arqs:
        rot = os.path.relpath(p, d).replace(os.sep, "/")
        ARQUIVOS[rot] = _sha(p)
        try:
            x, y = parse_spa(p)
        except ValueError as e:
            cont["recusados_com_mensagem"] += 1
            controle("interferograma" in str(e), f"{rot}: recusado ({str(e).split(': ', 1)[-1][:60]}...)")
            continue
        except Exception as e:  # noqa: BLE001 -- e' exatamente o que se quer pegar
            controle(False, f"{rot}: excecao crua {type(e).__name__}: {e}")
            continue
        cont["lidos"] += 1
        pontos.add(int(x.size))
        controle(x.shape == y.shape and bool(np.all(np.isfinite(y))) and bool(np.all(np.diff(x) < 0)),
                 f"{rot}: {x.size} pontos, eixo decrescente {x[0]:.1f} -> {x[-1]:.1f}, Y finito")
        if rot.endswith("sample1.spa"):
            controle(x.size == 1738, "sample1.spa: 1738 pontos, como a suite do orange-spectroscopy espera")
        if ler_ref is not None:
            ds = ler_ref(p)
            xr = np.asarray(ds.x.data, float)
            yr = np.asarray(ds.data, float).ravel()
            igual = yr.shape == y.shape and bool(np.array_equal(yr, y))
            dx = float(np.max(np.abs(xr - x))) if xr.shape == x.shape else float("inf")
            maior_dx = max(maior_dx, dx)
            controle(igual and dx < 1e-3, f"{rot}: Y identico ao oraculo, |dX| max {dx:.5f}")
            cont["iguais_ao_oraculo"] += int(igual and dx < 1e-3)
    cont["pontos_distintos"] = sorted(pontos)
    cont["maior_diferenca_eixo_cm-1"] = round(maior_dx, 5)
    return cont


def _commit(pasta: str) -> str:
    try:
        return subprocess.run(["git", "-C", pasta, "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconhecido"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dados", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    resumo = {"spa_omnic": conferir(a.dados)}
    resumo["controles_falhos"] = len(FALHAS)
    print(json.dumps(resumo, indent=1))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            fontes = {"orange-spectroscopy": "github.com/Quasars/orange-spectroscopy @ " + _commit(os.path.join(a.dados, "os")),
                      "spectrochempy_data": "github.com/spectrochempy/spectrochempy_data @ " + _commit(os.path.join(a.dados, "scd"))}
            json.dump({"data": datetime.date.today().isoformat(), "fontes": fontes,
                       "gerado_por": "scripts/conferir_spa_publicos.py", "resumo": resumo, "sha256": ARQUIVOS}, f, indent=1, ensure_ascii=True, sort_keys=True)
            f.write("\n")
    return 1 if FALHAS else 0


if __name__ == "__main__":
    sys.exit(main())
