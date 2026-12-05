"""Commit ao lado da versao (tela Sobre, --version): de onde vem e quando a resposta e' 'desconhecido'."""
import subprocess
import shutil
from pathlib import Path

import pytest

from guaraci import versao_build as vb

H = "0d3ac33" + "a" * 33


def test_ler_linha_formatos():
    assert vb.ler_linha(f"{H} 2026-11-21\n") == vb.InfoCommit(H, "2026-11-21", False, "")
    assert vb.ler_linha(f"{H} 2026-11-21 modificado").modificado
    assert vb.ler_linha(f"{H}").data is None
    # marcador que o git archive nao substituiu (clone, copia a mao): nunca vira hash
    assert vb.ler_linha("$Format:%H %cs$") is None
    assert vb.ler_linha("") is None
    assert vb.ler_linha("xyz 2026-01-01") is None


def test_arquivo_do_repositorio_e_marcador_cru():
    """No repositorio o arquivo guarda o marcador; quem o substitui e' o git archive (ZIP do GitHub)."""
    texto = (Path(vb.__file__).parent / vb.ARQ_ARQUIVO).read_text(encoding="utf-8")
    assert texto.startswith("$Format:%H")
    raiz = Path(vb.__file__).resolve().parents[2]
    assert "src/guaraci/_commit_arquivo.txt export-subst" in (raiz / ".gitattributes").read_text(encoding="utf-8")


def test_desconhecido_sem_nenhuma_fonte(tmp_path):
    info = vb.info_commit(tmp_path)
    assert info.hash is None and info.origem == "desconhecido"
    assert vb.texto_commit("PT", info) == "commit desconhecido"
    assert vb.texto_commit("EN", info) == "commit unknown"


def test_prioridade_build_antes_do_zip(tmp_path):
    (tmp_path / vb.ARQ_ARQUIVO).write_text("b" * 40 + " 2026-01-02\n", encoding="utf-8")
    assert vb.info_commit(tmp_path).origem == "zip"
    (tmp_path / vb.ARQ_BUILD).write_text(H + " 2026-11-21 modificado\n", encoding="utf-8")
    info = vb.info_commit(tmp_path)
    assert info.origem == "instalacao" and info.hash == H
    assert vb.texto_commit("PT", info) == "commit 0d3ac33 (2026-11-21) + alteracoes locais nao commitadas"


def test_git_de_outro_repositorio_nao_empresta_o_commit(tmp_path):
    """site-packages dentro de um repositorio qualquer: o commit desse repositorio NAO e' o do GUARACI."""
    if not shutil.which("git"):
        pytest.skip("git ausente")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    pacote = tmp_path / "venv" / "guaraci"
    pacote.mkdir(parents=True)
    assert vb._do_git(pacote) is None
    assert vb.info_commit(pacote).origem == "desconhecido"


def test_texto_com_data_e_sem_modificacao():
    info = vb.InfoCommit(H, "2026-11-21", False, "git")
    assert vb.texto_commit("PT", info) == "commit 0d3ac33 (2026-11-21)"
