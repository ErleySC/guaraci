"""Gancho de instalacao: grava em `guaraci/_commit_build.txt` o commit de onde o pacote foi instalado.

Toda a configuracao do pacote esta' em pyproject.toml; este arquivo so' acrescenta um passo ao build. A pasta
instalada por `pip install .` nao leva o `.git`, entao o commit precisa ser anotado agora (veja
src/guaraci/versao_build.py). Sem git e sem ZIP do GitHub, nada e' gravado e a tela Sobre diz "desconhecido".
"""
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src" / "guaraci"))
import versao_build as _vb  # noqa: E402  (modulo sem dependencias; importado pelo caminho, sem importar o pacote)

sys.path.pop(0)


def _linha_commit():
    """Primeiro o git deste clone; senao o arquivo ja' substituido pelo ZIP do GitHub; senao None."""
    info = _vb._do_git(RAIZ / "src" / "guaraci")
    if info is None:
        info = _vb._do_arquivo(RAIZ / "src" / "guaraci", _vb.ARQ_ARQUIVO, "zip")
    if info is None:
        return None
    return " ".join([info.hash] + ([info.data] if info.data else []) + (["modificado"] if info.modificado else []))


class BuildPyComCommit(build_py):
    def run(self):
        super().run()
        if getattr(self, "editable_mode", False):
            return   # modo editavel roda do clone: o git responde na hora
        linha = _linha_commit()
        if linha:
            destino = Path(self.build_lib) / "guaraci" / _vb.ARQ_BUILD
            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_text(linha + "\n", encoding="utf-8")


setup(cmdclass={"build_py": BuildPyComCommit})
