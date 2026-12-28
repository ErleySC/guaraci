"""Cabecalho de eixo repetido no CSV: recusa dizendo as colunas (antes o pandas renomeava em silencio)."""
import numpy as np
import pytest

from guaraci.csv_robusto import CsvCabecalhoRepetidoError, ler_csv
from guaraci.dados_io import load_csv


def _csv(tmp_path, cabecalho, sep=","):
    linhas = [sep.join(cabecalho)]
    for i in range(3):
        linhas.append(sep.join(["A"] + [f"{i}{j}" for j in range(1, len(cabecalho))]))
    p = tmp_path / "d.csv"
    p.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("cabecalho, sep, repetido", [
    (["classe", "40", "40", "41"], ",", "'40' (colunas 2, 3)"),
    (["classe", "0.5", "0.5", "0.5", "0.6"], ",", "'0.5' (colunas 2, 3, 4)"),
    (["classe", "0,5", "0,5", "0,6"], ";", "'0,5' (colunas 2, 3)"),
    (["classe", "1000.0", "1001.0", "1000.0"], "\t", "'1000.0' (colunas 2, 4)"),
])
def test_recusa_dizendo_as_colunas(tmp_path, monkeypatch, cabecalho, sep, repetido):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    with pytest.raises(CsvCabecalhoRepetidoError) as e:
        load_csv(_csv(tmp_path, cabecalho, sep), "classe", None)
    assert repetido in str(e.value)


def test_mensagem_em_ingles(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    with pytest.raises(CsvCabecalhoRepetidoError, match=r"'40' \(columns 2, 3\)"):
        ler_csv(_csv(tmp_path, ["classe", "40", "40"]))


@pytest.mark.parametrize("cabecalho", [
    ["classe", "40", "40.1", "41"],          # eixo que o proprio arquivo escreve assim
    ["classe", "40", "40.0", "41"],          # escritas diferentes: o pandas nao renomeia
    ["classe", "obs", "obs", "40", "41"],    # nome de coluna repetido nao e' eixo
])
def test_continua_lendo(tmp_path, cabecalho):
    eixo, X, rot, _conc = load_csv(_csv(tmp_path, cabecalho), "classe", None)
    assert X.shape == (3, len(eixo)) and np.isfinite(X).all()


def test_excel_tambem_recusa(tmp_path, monkeypatch):
    openpyxl = pytest.importorskip("openpyxl")
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    wb = openpyxl.Workbook()
    for linha in (["classe", 40, 40, 41], ["A", 1, 2, 3], ["B", 4, 5, 6]):
        wb.active.append(linha)
    p = tmp_path / "d.xlsx"
    wb.save(p)
    with pytest.raises(CsvCabecalhoRepetidoError, match=r"colunas 2, 3"):
        load_csv(str(p), "classe", None)
