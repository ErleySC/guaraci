#!/usr/bin/env python3
"""conferir_release.py -- confere, antes de publicar, que tag, versao, CITATION.cff, CHANGELOG e pacote construido batem.

    python scripts/conferir_release.py --tag v1.0.1                       # antes de criar a tag (e na CI de publicacao)
    python scripts/conferir_release.py --dist dist --commit <hash40>     # depois de `python -m build`

Com --tag reprova se: a tag nao e' `v` + a versao do pyproject.toml; `config.__version__` ou as duas versoes do
CITATION.cff diferem; o CHANGELOG nao tem `## v<versao>`; a `date-released` do CITATION.cff e' anterior a data do
commit atual ou posterior a hoje (UTC).
Com --dist reprova se: o wheel ou o sdist tem conteudo proibido (mesmas regras de auditar_pacote_construido.py); o
commit gravado no wheel e no sdist nao e' o esperado ou diz "modificado"; o README do pacote ainda tem link relativo
(no PyPI vira 404). Usado pelo workflow .github/workflows/publicar-pypi.yml; roteiro em docs/projeto/PUBLICAR_RELEASE.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import List, Optional

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import auditar_pacote_construido as apc  # noqa: E402

#: link markdown que nao e' absoluto: `](arquivo.md)` ou `](#ancora)`
_LINK_NAO_ABSOLUTO = re.compile(r"\]\((?!https?:|mailto:)[^)\s]+\)")


def _ler(rel: str) -> str:
    return (RAIZ / rel).read_text(encoding="utf-8")


def _um(padrao: str, texto: str, onde: str, p: List[str]) -> Optional[str]:
    m = re.findall(padrao, texto, re.M)
    if len(m) != 1:
        p.append(f"{onde}: esperado 1 valor, achei {len(m)}")
        return None
    return m[0]


def problemas_da_tag(tag: str, hoje: dt.date, data_commit: Optional[dt.date]) -> List[str]:
    p: List[str] = []
    v = _um(r'^version = "([^"]+)"', _ler("pyproject.toml"), "pyproject.toml version", p)
    if v is None:
        return p
    if tag != f"v{v}":
        p.append(f"tag {tag} != v{v} (pyproject.toml)")
    vc = _um(r'^__version__ = "([^"]+)"', _ler("src/guaraci/config.py"), "config.__version__", p)
    if vc is not None and vc != v:
        p.append(f"config.__version__ {vc} != {v}")
    cff = _ler("CITATION.cff")
    versoes_cff = re.findall(r'^\s*version: "([^"]+)"', cff, re.M)
    if not versoes_cff or any(x != v for x in versoes_cff):
        p.append(f"CITATION.cff version {versoes_cff} != {v}")
    data = _um(r'^date-released: "?(\d{4}-\d{2}-\d{2})"?', cff, "CITATION.cff date-released", p)
    if data is not None:
        d = dt.date.fromisoformat(data)
        if d > hoje:
            p.append(f"CITATION.cff date-released {d} esta' no futuro (hoje {hoje})")
        if data_commit is not None and d < data_commit:
            p.append(f"CITATION.cff date-released {d} e' anterior ao commit ({data_commit})")
    if not re.search(rf"^## v{re.escape(v)}\b", _ler("CHANGELOG.md"), re.M):
        p.append(f"CHANGELOG.md sem a secao '## v{v}'")
    return p


def _linha_commit_ok(texto: Optional[str], commit: str, onde: str) -> List[str]:
    if texto is None:
        return [f"{onde}: arquivo ausente"]
    partes = texto.split()
    if not partes or partes[0] != commit:
        return [f"{onde}: commit {partes[0] if partes else '(vazio)'} != {commit}"]
    if "modificado" in partes:
        return [f"{onde}: construido com mudanca local nao commitada"]
    return []


def problemas_do_dist(dist: Path, commit: str) -> List[str]:
    p: List[str] = []
    whls, sdists = sorted(dist.glob("*.whl")), sorted(dist.glob("*.tar.gz"))
    if len(whls) != 1 or len(sdists) != 1:
        return [f"esperado 1 wheel e 1 sdist em {dist}, achei {len(whls)} e {len(sdists)}"]
    with zipfile.ZipFile(whls[0]) as z:
        nomes_w = z.namelist()
        p += apc.problemas_do_wheel(nomes_w)
        nome_build = "guaraci/_commit_build.txt"
        build = z.read(nome_build).decode("utf-8") if nome_build in nomes_w else None
        p += _linha_commit_ok(build, commit, "wheel _commit_build.txt")
        meta = next((n for n in nomes_w if n.endswith(".dist-info/METADATA")), None)
        readme = z.read(meta).decode("utf-8") if meta else None
    if readme is None:
        p.append("wheel sem METADATA")
    else:
        soltos = sorted(set(_LINK_NAO_ABSOLUTO.findall(readme)))
        if soltos:
            p.append(f"README do pacote com link relativo (404 no PyPI): {soltos[:5]}")
    with tarfile.open(sdists[0]) as t:
        nomes_s = t.getnames()
        p += apc.problemas_do_sdist(nomes_s)
        alvo = next((n for n in nomes_s if n.endswith("/src/guaraci/_commit_arquivo.txt")), None)
        f = t.extractfile(alvo) if alvo else None
        p += _linha_commit_ok(f.read().decode("utf-8") if f else None, commit, "sdist _commit_arquivo.txt")
    return p


def _data_do_commit() -> Optional[dt.date]:
    try:
        r = subprocess.run(["git", "show", "-s", "--format=%cs", "HEAD"], cwd=str(RAIZ), capture_output=True, text=True,
                           timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return dt.date.fromisoformat(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", help="tag a publicar, ex.: v1.0.1")
    ap.add_argument("--dist", type=Path, help="pasta com o wheel e o sdist construidos")
    ap.add_argument("--commit", help="hash completo (40) do commit da tag; exigido com --dist")
    a = ap.parse_args(argv)
    if not a.tag and not a.dist:
        ap.error("use --tag, --dist ou os dois")
    if a.dist and not a.commit:
        ap.error("--dist exige --commit")
    problemas: List[str] = []
    if a.tag:
        problemas += problemas_da_tag(a.tag, dt.datetime.now(dt.timezone.utc).date(), _data_do_commit())
    if a.dist:
        problemas += problemas_do_dist(a.dist, a.commit.strip().lower())
    for pr in problemas:
        print("PROBLEMA", pr)
    print("ok" if not problemas else f"{len(problemas)} problema(s)")
    return 1 if problemas else 0


if __name__ == "__main__":
    sys.exit(main())
