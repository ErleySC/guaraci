"""Gancho de instalacao: grava o commit de onde o pacote foi construido e monta o README do PyPI.

Toda a configuracao do pacote esta' em pyproject.toml; este arquivo so' acrescenta tres coisas ao build:
1. wheel: grava `guaraci/_commit_build.txt`. A pasta instalada por `pip install .` nao leva o `.git`, entao o
   commit precisa ser anotado agora (veja src/guaraci/versao_build.py). Sem git e sem ZIP do GitHub, nada e'
   gravado e a tela Sobre diz "desconhecido".
2. sdist: grava o commit no `_commit_arquivo.txt` da copia do sdist (o wheel do PyPI e' construido a partir dele).
3. README do PyPI: o README.md com os links relativos trocados por links do GitHub fixos no commit.
"""
import re
import sys
import tomllib
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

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


REPOSITORIO = tomllib.loads((RAIZ / "pyproject.toml").read_text(encoding="utf-8"))["project"]["urls"]["Repository"]
# `](caminho)` relativo; deixa de fora link absoluto, ancora (#secao) e e-mail.
_LINK_RELATIVO = re.compile(r"\]\((?!https?:|#|mailto:)(?:\./)?([^)\s]+)\)")
_ANCORA = re.compile(r"\]\((#[^)\s]+)\)")


def readme_para_o_pypi(texto, ref):
    """No PyPI um link relativo do README (`SECURITY.md`, `docs/...`) vira 404. Troca cada um pelo arquivo no GitHub,
    no commit `ref` (o mesmo codigo do pacote), ou em `master` quando o commit nao e' conhecido."""
    base = f"{REPOSITORIO}/blob/{ref or 'master'}/"
    texto = _LINK_RELATIVO.sub(lambda m: f"]({base}{m.group(1)})", texto)
    return _ANCORA.sub(lambda m: f"]({base}README.md{m.group(1)})", texto)   # o PyPI nao cria ancoras nos titulos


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


class SdistComCommit(sdist):
    """O sdist nao leva `.git`. Sem isto, o wheel que o `python -m build` monta A PARTIR do sdist (o caminho do PyPI)
    sairia sem commit e a tela Sobre diria "desconhecido". Grava o commit no `_commit_arquivo.txt` da copia do
    sdist, como o `git archive` do ZIP do GitHub faz; o arquivo do clone continua com o marcador."""

    def make_release_tree(self, base_dir, files):
        super().make_release_tree(base_dir, files)
        linha = _linha_commit()
        if linha:
            alvo = Path(base_dir) / "src" / "guaraci" / _vb.ARQ_ARQUIVO
            if alvo.exists():
                alvo.unlink()   # a arvore do sdist usa hard link: escrever por cima mudaria o arquivo do clone
            alvo.write_text(linha + "\n", encoding="utf-8")


def _readme():
    linha = _linha_commit()
    ref = linha.split()[0] if linha else None
    return readme_para_o_pypi((RAIZ / "README.md").read_text(encoding="utf-8"), ref)


if __name__ == "__main__":   # o backend do setuptools executa este arquivo como __main__; os testes so' o importam
    setup(cmdclass={"build_py": BuildPyComCommit, "sdist": SdistComCommit},
          long_description=_readme(), long_description_content_type="text/markdown")
