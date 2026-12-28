"""Caminho de quem acabou de instalar: nenhum GUARACI_IDIOMA e nenhuma escolha gravada.

O conftest fixa GUARACI_IDIOMA=pt para a suite inteira (os testes de tela foram escritos sobre os textos em
portugues). Isso escondia defeitos que so' aparecem no padrao real do produto, que e' ingles: o notebook do Colab
procurava a pasta "Relatorios" quando a sessao grava "Reports" (achado de 2026-12-26). Estes testes rodam o
programa num subprocesso SEM a variavel e com HOME vazio, como na primeira vez em uma maquina nova.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

_RAIZ = Path(__file__).resolve().parents[1]


def _env_padrao(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(_RAIZ / "src"), MPLBACKEND="Agg",
               HOME=str(tmp_path), USERPROFILE=str(tmp_path), PYTHONIOENCODING="utf-8")
    env.pop("GUARACI_IDIOMA", None)
    return env


def _guaraci(tmp_path, *args, timeout=600):
    return subprocess.run([sys.executable, "-m", "guaraci", *args], cwd=str(tmp_path), env=_env_padrao(tmp_path),
                          capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)


def test_comando_desconhecido_fala_o_idioma_da_sessao(tmp_path):
    r = _guaraci(tmp_path, "comando-que-nao-existe", timeout=120)
    assert r.returncode == 2
    assert "unknown command" in r.stderr
    assert "comando desconhecido" not in r.stderr


@pytest.mark.slow
def test_demo_roda_no_idioma_padrao(tmp_path):
    r = _guaraci(tmp_path, "demo")
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    assert "Traceback" not in r.stderr


def test_perfil_desconhecido_em_ingles_e_aponta_tecnica_analitica(tmp_path):
    """`--perfil=raman` (raman e' tecnica do catalogo, nao perfil de matriz): erro no idioma da sessao e a chave certa."""
    r = _guaraci(tmp_path, "--perfil=raman", "--version", timeout=120)
    assert r.returncode == 2
    assert "no technique profile named 'raman'" in r.stderr and "Nenhum perfil" not in r.stderr
    assert "tecnica_analitica: raman" in r.stderr


def test_assistente_reconhece_pergunta_de_como_usar_o_csv(tmp_path):
    """Antes, "how do I use my CSV file?" recebia a resposta de arquivo que nao abre (auditoria de uso de 2026-12-26)."""
    r = _guaraci(tmp_path, "assistente", "how do I use my CSV file?", timeout=120)
    assert r.returncode == 0
    assert r.stdout.splitlines()[0].strip() == "How to use my CSV file"
