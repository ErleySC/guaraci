"""resumo_modelo_legivel.md: mesma informacao do resumo_modelo.txt, em tabelas, sem tocar no original."""
from __future__ import annotations

import pytest

from guaraci import resumo_legivel as rl

_PT = """============================================================
  Resumo do modelo PLS-DA
============================================================

  LEIA PRIMEIRO
  Nenhum problema critico.

  Total de amostras (espectros)   : 48
  Acuracia (VC)                   : 0.9500
  Holdout: n                      : 12
  Outliers Q                      : 4
  Campo que ninguem conhece       : 7

  Auditoria de delineamento (ler ANTES de citar as metricas):
    [AVISO] `agrupamento`: Garantia de agrupamento: media.
    [OK] `classe_unica`: 2 classes presentes.

  Parametros efetivos (chaves de configuracao):
    seed: 42
"""


@pytest.mark.parametrize("lang,titulo,aviso", [("PT", "# Resumo do modelo", "## Avisos sobre o delineamento"),
                                               ("EN", "# Model summary", "## Design warnings")])
def test_nenhum_campo_some_e_o_original_nao_muda(tmp_path, lang, titulo, aviso):
    origem = tmp_path / "resumo_modelo.txt"
    origem.write_text(_PT, encoding="utf-8")
    destino = rl.gravar_resumo_legivel(str(tmp_path), lang)
    md = open(destino, encoding="utf-8").read()
    assert md.startswith(titulo) and aviso in md
    for valor in ("| 48 |", "| 0.9500 |", "| 12 |", "| 4 |", "| 7 |"):
        assert valor in md
    assert "Holdout: n | 12" in md          # o nome com ':' nao e' partido ao meio
    assert "seed" not in md                 # parametros ficam no original
    assert origem.read_text(encoding="utf-8") == _PT


def test_sem_resumo_nao_grava_nada(tmp_path):
    assert rl.gravar_resumo_legivel(str(tmp_path)) is None
