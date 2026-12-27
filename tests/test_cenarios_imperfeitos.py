"""scripts/cenarios_imperfeitos.py gera o que diz gerar (sem rodar o pipeline, que fica para o comando)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cenarios_imperfeitos as ci  # noqa: E402

from guaraci.simulador_espectral import cenario, gerar_cenario  # noqa: E402


@pytest.mark.parametrize("nome", list(ci.CENARIOS_TESTE))
def test_cada_cenario_gera_dados_e_config(nome, tmp_path):
    caminho = Path(ci.gerar(nome, str(tmp_path)))
    assert caminho.name == "config.yaml" and "modo_entrada:" in caminho.read_text(encoding="utf-8")


def _linhas(nome, tmp_path):
    ci.gerar(nome, str(tmp_path))
    return (tmp_path / "dados.csv").read_text(encoding="utf-8").splitlines()


def test_o_defeito_esta_nos_dados(tmp_path):
    assert any(",," in ln for ln in _linhas("nan_celulas", tmp_path / "a"))
    assert any(",inf," in ln for ln in _linhas("infinito", tmp_path / "b"))
    cab = _linhas("eixo_repetido", tmp_path / "c")[0].split(",")[3:]
    assert len(set(cab)) < len(cab)
    controle = _linhas("controle", tmp_path / "d")[0].split(",")[3:]
    assert len(set(controle)) == len(controle)


def test_teores_fixos_e_padrao_inalterado():
    args = dict(n_pontos=50, n_por_classe=4, n_replicas=2, classes=("A",))
    _e, X, _r, conc, mae, _l = gerar_cenario(cenario("nir"), teores=(1.0, 1.0, 7.0), **args)
    assert conc.tolist() == [1.0, 1.0, 1.0, 1.0, 7.0, 7.0] and len(mae) == len(X) == 6
    _e, _X, _r, padrao, _m, _l = gerar_cenario(cenario("nir"), **args)
    assert np.allclose(np.unique(padrao), np.linspace(0, 40, 4))
