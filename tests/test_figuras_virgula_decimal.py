"""Figuras em portugues com virgula decimal (antes saiam com ponto mesmo em portugues)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from guaraci.idioma_figuras import traduzir_figura, virgula_decimal  # noqa: E402


@pytest.mark.parametrize("entrada,saida", [
    ("R² = 0.95", "R² = 0,95"),
    ("RMSECV 1.09 (n=27)", "RMSECV 1,09 (n=27)"),
    ("-0.5 a 12.25%", "-0,5 a 12,25%"),
    ("$R^2 = 0.95$", "$R^2 = 0{,}95$"),
    ("amostra T1.2, versao 1.0.0, 1.5e-3, 0.5mm", "amostra T1.2, versao 1.0.0, 1.5e-3, 0.5mm"),
    ("4000-10000 cm-1", "4000-10000 cm-1"),
])
def test_virgula_so_em_numero_solto(entrada, saida):
    assert virgula_decimal(entrada) == saida


def _figura():
    fig, ax = plt.subplots()
    ax.plot([0.0, 0.5, 1.0], [0.1, 0.2, 0.35])
    ax.set_title("R2 = 0.95")
    ax2 = fig.add_axes((0.7, 0.7, 0.2, 0.2))
    ax2.bar([0, 1], [1, 2])
    ax2.set_xticks([0, 1], ["T1.2", "T2.5"])                       # rotulos fixos: identificadores
    return fig, ax, ax2


def _rotulos(fig, ax):
    fig.canvas.draw()
    return [t.get_text() for t in ax.get_yticklabels() if t.get_text()]


def test_em_portugues_ticks_e_textos_saem_com_virgula(monkeypatch):
    monkeypatch.delenv("GUARACI_DECIMAL", raising=False)
    fig, ax, ax2 = _figura()
    traduzir_figura(fig, "pt")
    ticks = _rotulos(fig, ax)
    assert any("," in r for r in ticks) and not any("." in r for r in ticks)
    assert ax.get_title() == "R2 = 0,95"
    assert [t.get_text() for t in ax2.get_xticklabels()] == ["T1.2", "T2.5"]
    traduzir_figura(fig, "pt")                                     # idempotente: nao embrulha duas vezes
    assert _rotulos(fig, ax) == ticks
    plt.close(fig)


def test_em_ingles_ou_com_guaraci_decimal_ponto_fica_o_ponto(monkeypatch):
    fig, ax, _ = _figura()
    traduzir_figura(fig, "en")
    assert any("." in r for r in _rotulos(fig, ax)) and ax.get_title() == "R2 = 0.95"
    plt.close(fig)
    monkeypatch.setenv("GUARACI_DECIMAL", "ponto")
    fig, ax, _ = _figura()
    traduzir_figura(fig, "pt")
    assert any("." in r for r in _rotulos(fig, ax)) and ax.get_title() == "R2 = 0.95"
    plt.close(fig)


@pytest.mark.parametrize("n,esperado", [(1, "Ótimo: 1 VL"), (3, "Ótimo: 3 VLs")])
def test_legenda_do_numero_otimo_de_vls_concorda_no_plural(n, esperado):
    from guaraci.idioma_figuras import traduzir_texto
    assert traduzir_texto(f"Optimal: {n} LV{'' if n == 1 else 's'}", "pt") == esperado
