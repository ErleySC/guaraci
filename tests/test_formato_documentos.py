"""Formato dos documentos gerados: proporcao das figuras, Excel legivel, acentos e README dos graficos."""
from __future__ import annotations

import pytest

from guaraci import grupos_figuras as gf
from guaraci import reports as rep


def test_caber_preserva_proporcao(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    p = tmp_path / "larga.png"
    Image.new("RGB", (900, 300)).save(p)
    w, h = rep._caber(str(p), 175.0, 100.0)
    assert w == 175.0 and h == pytest.approx(175.0 / 3)
    assert rep._caber(str(tmp_path / "nao_existe.png"), 150.0, 100.0) == (150.0, 100.0)


def test_excel_fica_legivel_sem_mudar_valor():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Amostra", "Valor", "Resíduo"])
    ws.append(["a1", 0.123456789012, 3.4e-7])
    ws.append(["a2", 2.0, 1.0])
    rep._polir_xlsx(wb)
    assert ws["B2"].value == 0.123456789012
    assert ws["B2"].number_format == "0.0000" and ws["C2"].number_format == "0.00E+00"
    assert ws.freeze_panes == "A2" and ws.page_setup.fitToWidth == 1


def test_readme_dos_graficos_lista_so_os_grupos_existentes(tmp_path):
    base = tmp_path / "Graficos"
    presente, ausente = list(gf.DESCRICAO_GRUPOS)[:2]
    (base / presente).mkdir(parents=True)
    for n in ("a.png", "b.png"):
        (base / presente / n).write_bytes(b"x")
    gf.gravar_leiame(str(base))
    gf.compactar_graficos(str(base))
    texto = (base / "README.txt").read_text(encoding="utf-8")
    assert presente in texto and ausente not in texto
