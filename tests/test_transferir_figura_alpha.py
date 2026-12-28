"""A figura de `guaraci transferir` usa o mesmo alpha e mostra o mesmo erro do resumo, com e sem --alpha."""
import re

import numpy as np
import pandas as pd
import pytest

from guaraci import figuras_extras as fx
from guaraci import transferir_cli


def _csvs(tmp_path):
    r = np.random.default_rng(0)
    x = np.linspace(4000, 10000, 60)
    M = np.array([0.3 + 0.2 * np.exp(-((x - c) / 400) ** 2) + r.normal(0, .001, 60) for c in r.uniform(5000, 9000, 8)])
    S = M * 1.03 + 0.01 + r.normal(0, .001, M.shape)
    args = []
    for nome, dados in (("mestre", M), ("escravo", S), ("novos", S[:3])):
        cam = tmp_path / f"{nome}.csv"
        pd.DataFrame(dados, columns=[f"{v:.1f}" for v in x]).to_csv(cam, index=False)
        args += [f"--{nome}", str(cam)]
    return args + ["--saida", str(tmp_path / "out")]


@pytest.mark.parametrize("extra", [[], ["--metodo", "ds"], ["--alpha", "0.5"]])
def test_figura_e_resumo_usam_o_mesmo_alpha(tmp_path, monkeypatch, capsys, extra):
    args = _csvs(tmp_path) + extra
    assert transferir_cli.executar(args) == 0
    resumo = capsys.readouterr().out
    visto = {}

    def salvar(fig, nome, pasta, cfg):
        visto["titulo"] = fig._suptitle.get_text()
        visto["depois"] = fig.axes[1].get_title(loc="left")
        return nome

    monkeypatch.setattr(fx, "_save", salvar)
    fx.figuras_transferencia_de_argv(args)
    alpha = re.search(r"alpha ([0-9.e+-]+)", resumo).group(1)
    erro = re.search(r"([0-9.e+-]+) (?:com correcao|with correction)", resumo).group(1)
    assert f"alpha {alpha}," in visto["titulo"] or f"alpha {alpha} " in visto["titulo"]
    assert visto["depois"].endswith(f"RMS = {erro}")
