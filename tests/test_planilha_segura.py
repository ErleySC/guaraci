"""Texto do usuario nao pode virar formula na planilha (teste de estresse de 2026-12-27)."""
import re
from pathlib import Path

import pandas as pd
import pytest

from guaraci import planilha_segura as ps


@pytest.mark.parametrize("nome", ["=1+1_c0", "@SUM(A1)", "+cmd|' /C calc'!A0", "-2+3+HYPERLINK(1)", "\t=1"])
def test_nome_perigoso_recebe_apostrofo_e_volta(nome):
    assert ps.celula(nome) == "'" + nome
    assert ps.desfazer(ps.celula(nome)) == nome


@pytest.mark.parametrize("nome", ["c0", "-20C", "+controle", "-", "-0,5", "'aspas", 3.5, -1, None])
def test_nome_comum_e_numero_nao_mudam(nome):
    assert ps.celula(nome) == nome
    assert ps.desfazer(nome) == nome


def test_tabela_protege_celulas_colunas_e_indice():
    df = pd.DataFrame({"=c": ["=1+1", "ok"], "v": [-1.5, 2.0]}, index=["@x", "y"])
    out = ps.tabela(df)
    assert list(out.columns) == ["'=c", "v"] and list(out.index) == ["'@x", "y"]
    assert list(out["'=c"]) == ["'=1+1", "ok"] and list(out["v"]) == [-1.5, 2.0]
    assert df.iloc[0, 0] == "=1+1"   # nao altera o original


def test_xlsx_grava_como_texto():
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    wb.active.append(["=1+1", "'=2+2", 3])
    c = ps.blindar_xlsx(wb).active[1]
    assert [x.data_type for x in c] == ["s", "s", "n"] and c[1].value == "=2+2"


def test_tabela_por_amostra_da_rodada_sai_protegida(tmp_path):
    import numpy as np

    from guaraci.resultados_io import save_identifiers_pca

    rot = np.array(["=1+1_c0", "c1"])
    save_identifiers_pca(rot, np.zeros((2, 2)), np.zeros(2), np.zeros(2), 1.0, 1.0, str(tmp_path))
    lido = pd.read_csv(tmp_path / "amostras_identificadores.csv", sep=";", decimal=",", dtype=str)
    assert list(lido["classe_real"]) == ["'=1+1_c0", "c1"]


def test_toda_gravacao_de_xlsx_passa_pela_protecao():
    raiz = Path(ps.__file__).parent
    for arq in raiz.rglob("*.py"):
        for ln in arq.read_text(encoding="utf-8").splitlines():
            if re.search(r"\bwb\.save\(", ln):
                assert "blindar_xlsx" in ln, f"{arq.name}: {ln.strip()}"
