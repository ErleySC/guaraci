"""versao_build.py -- de qual commit veio o GUARACI que esta rodando (mostrado ao lado da versao).

A versao (`config.__version__`) diz so' "1.0.0"; varios commits diferentes podem ter esse numero. O commit
identifica o codigo exato. Ha' tres jeitos de o programa chegar a maquina, e cada um guarda o commit num lugar:

1. Rodando de um clone (`py -m guaraci` dentro da pasta, ou `pip install -e .`): pergunta ao proprio git, na
   hora. Se ha' mudanca nao commitada em arquivo rastreado, diz isso -- o codigo nao e' exatamente o do commit.
2. Instalado por `pip install .` a partir de um clone: o `setup.py` grava `_commit_build.txt` dentro do pacote
   instalado, no momento da instalacao (a pasta instalada nao tem `.git`).
3. Baixado como ZIP do GitHub (Code > Download ZIP): o GitHub monta o ZIP com `git archive`, que troca o marcador
   `$Format:...$` de `_commit_arquivo.txt` pelo commit real (`export-subst` no `.gitattributes`).

Se nenhum dos tres responde (copia feita a mao, git ausente na instalacao), a resposta e' "desconhecido": nunca um
hash inventado. Este modulo so' informa; nao entra em nenhum calculo.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, NamedTuple, Optional

PACOTE = Path(__file__).resolve().parent
ARQ_BUILD = "_commit_build.txt"
ARQ_ARQUIVO = "_commit_arquivo.txt"
CURTO = 7


class InfoCommit(NamedTuple):
    hash: Optional[str]      # hash completo (40 hex) ou None
    data: Optional[str]      # AAAA-MM-DD do commit, se conhecida
    modificado: bool         # True: ha' mudanca local nao commitada (so' detectavel com git)
    origem: str              # "git" | "instalacao" | "zip" | "desconhecido"

    @property
    def curto(self) -> Optional[str]:
        return self.hash[:CURTO] if self.hash else None


def _eh_hash(s: str) -> bool:
    return len(s) == 40 and all(c in "0123456789abcdef" for c in s.lower())


def _git(args, cwd: Path) -> Optional[str]:
    """Roda git sem abrir janela (Windows) e sem travar; None em qualquer falha."""
    kw: Dict[str, Any] = {}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, timeout=3,
                           env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"}, **kw)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _do_git(pacote: Path) -> Optional[InfoCommit]:
    """So' vale se o pacote e' o `src/guaraci` do proprio repositorio -- um site-packages que por acaso esteja
    dentro de outro repositorio git nao pode emprestar o commit desse outro repositorio."""
    topo = _git(["rev-parse", "--show-toplevel"], pacote)
    if not topo:
        return None
    try:
        if (Path(topo) / "src" / "guaraci").resolve() != pacote.resolve():
            return None
    except OSError:
        return None
    h = _git(["rev-parse", "HEAD"], pacote)
    if not h or not _eh_hash(h):
        return None
    data = _git(["show", "-s", "--format=%cs", "HEAD"], pacote)
    status = _git(["status", "--porcelain", "--untracked-files=no"], pacote)
    return InfoCommit(h.lower(), data or None, bool(status), "git")


def ler_linha(texto: str) -> Optional[InfoCommit]:
    """Formato dos dois arquivos: `<hash40> [AAAA-MM-DD] [modificado]`. Marcador nao substituido -> None."""
    partes = texto.strip().split()
    if not partes or "$Format" in texto or not _eh_hash(partes[0]):
        return None
    data = partes[1] if len(partes) > 1 and partes[1] != "modificado" else None
    return InfoCommit(partes[0].lower(), data, "modificado" in partes[1:], "")


def _do_arquivo(pacote: Path, nome: str, origem: str) -> Optional[InfoCommit]:
    try:
        info = ler_linha((pacote / nome).read_text(encoding="utf-8"))
    except OSError:
        return None
    return info._replace(origem=origem) if info else None


def info_commit(pacote: Path = PACOTE) -> InfoCommit:
    return (_do_git(pacote) or _do_arquivo(pacote, ARQ_BUILD, "instalacao")
            or _do_arquivo(pacote, ARQ_ARQUIVO, "zip") or InfoCommit(None, None, False, "desconhecido"))


_CACHE: Optional[InfoCommit] = None


def info_commit_cache() -> InfoCommit:
    """Mesma resposta a sessao inteira (o codigo carregado nao muda enquanto o programa roda)."""
    global _CACHE
    if _CACHE is None:
        _CACHE = info_commit()
    return _CACHE


def texto_commit(lang: str = "PT", info: Optional[InfoCommit] = None) -> str:
    """'commit 0d3ac33 (2026-11-21)', com aviso de mudanca local; 'commit desconhecido' quando nao ha' como saber."""
    info = info or info_commit_cache()
    en = str(lang).upper().startswith("EN")
    if not info.hash:
        return "commit unknown" if en else "commit desconhecido"
    s = f"commit {info.curto}"
    if info.data:
        s += f" ({info.data})"
    if info.modificado:
        s += " + local uncommitted changes" if en else " + alteracoes locais nao commitadas"
    return s
