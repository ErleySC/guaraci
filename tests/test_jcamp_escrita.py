# -*- coding: utf-8 -*-
"""Escrita em JCAMP-DX (jcamp_escrita.py): ida e volta com o leitor do GUARACI e com um leitor independente (nmrglue)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from guaraci import jcamp_escrita as jw
from guaraci.dados_io import parse_dx
from tests._formatos_binarios import escrever_sp, escrever_spa


def _espectro(n=300, crescente=False):
    x = np.linspace(400.0, 4000.0, n) if crescente else np.linspace(3999.703125, 649.903564453125, n)
    y = np.sin(np.linspace(0, 7, n)) * 1.3 + 1e-7 * np.arange(n) - 0.25
    return x, y


@pytest.mark.parametrize("crescente", [False, True])
def test_ida_e_volta_pelo_leitor_do_guaraci_e_bit_a_bit(tmp_path, crescente):
    x, y = _espectro(crescente=crescente)
    arq = jw.escrever_jcamp(str(tmp_path / "a.jdx"), x, y, titulo="amostra 1")
    X, Y = parse_dx(arq)
    np.testing.assert_array_equal(Y, y)
    np.testing.assert_allclose(X, x, rtol=0, atol=1e-9)


def test_eixo_nao_uniforme_vira_xypoints_e_volta_igual(tmp_path):
    x = np.array([400.0, 401.0, 403.5, 410.0, 425.25])
    y = np.array([0.1, 0.2, 0.15, 0.3, 0.05])
    texto = jw.texto_jcamp(x, y, titulo="t")
    assert "##XYPOINTS=(XY..XY)" in texto and "##XYDATA" not in texto
    arq = tmp_path / "n.jdx"
    arq.write_text(texto, encoding="ascii")
    X, Y = parse_dx(str(arq))
    np.testing.assert_array_equal(X, x)
    np.testing.assert_array_equal(Y, y)


def test_rotulos_obrigatorios_da_4_24_ascii_e_linhas_de_ate_80(tmp_path):
    x, y = _espectro()
    texto = jw.texto_jcamp(x, y, titulo="Calibração\nnúmero", origem="Laboratório", dono="PUBLIC DOMAIN",
                           unidade_y="ABSORBANCE", extras={"fonte": "x.spa"})
    texto.encode("ascii")                                            # 4.24 e' ASCII
    for rot in ("TITLE", "JCAMP-DX", "DATA TYPE", "ORIGIN", "OWNER", "XUNITS", "YUNITS", "XFACTOR", "YFACTOR",
                "FIRSTX", "LASTX", "NPOINTS", "FIRSTY", "XYDATA", "END"):
        assert f"##{rot}=" in texto, rot
    assert "##TITLE=Calibracao numero" in texto and "##$FONTE=x.spa" in texto
    assert max(len(linha) for linha in texto.splitlines()) <= 80


@pytest.mark.parametrize("x, y, trecho", [
    ([1.0, 2.0, 3.0], [0.1, np.nan, 0.3], "NaN"),
    ([1.0, 2.0], [0.1], "mesmo tamanho"),
    ([], [], "mesmo tamanho"),
    ([1.0, 1.0, 2.0], [0.1, 0.2, 0.3], "mesmo valor"),
])
def test_recusa_espectro_invalido(x, y, trecho):
    with pytest.raises(ValueError, match=trecho):
        jw.texto_jcamp(x, y, titulo="t")


def test_leitor_independente_nmrglue_le_o_mesmo_espectro(tmp_path):
    """Oraculo: `nmrglue.jcampdx` (BSD-3, extra [rmn]) nao compartilha codigo com o GUARACI."""
    jcampdx = pytest.importorskip("nmrglue.fileio.jcampdx")
    x, y = _espectro()
    arq = jw.escrever_jcamp(str(tmp_path / "a.jdx"), x, y, titulo="t", unidade_y="ABSORBANCE")
    # `read` do nmrglue so' devolve dados de RMN; o bloco de IR fica no dicionario cru e `getdataarray` o decodifica
    bloco = jcampdx._readrawdic(arq)["_datatype_INFRAREDSPECTRUM"][0]
    assert bloco["NPOINTS"] == ["300"] and bloco["YUNITS"] == ["ABSORBANCE"] and bloco["ORIGIN"] == ["UNKNOWN"]
    np.testing.assert_array_equal(np.asarray(jcampdx.getdataarray(bloco), float), y)


def test_converter_pasta_preserva_subpastas_e_nao_sobrescreve(tmp_path):
    ent = tmp_path / "entrada"
    (ent / "classeA").mkdir(parents=True)
    (ent / "classeB").mkdir()
    y = np.linspace(0.05, 0.9, 33)
    escrever_sp(ent / "classeA" / "a1.sp", 4000.0, 700.0, y)
    escrever_sp(ent / "classeB" / "b1.sp", 4000.0, 700.0, y[::-1])
    (ent / "classeB" / "ruim.sp").write_bytes(b"nao e' sp")
    (ent / "classeB" / "nota.txt").write_text("ignorado", encoding="utf-8")
    sai = tmp_path / "saida"
    ok, falhas = jw.converter_pasta(str(ent), str(sai), "sp", unidade_y="ABSORBANCE")
    assert sorted(Path(d).relative_to(sai).as_posix() for _, d in ok) == ["classeA/a1.jdx", "classeB/b1.jdx"]
    assert [Path(o).name for o, _ in falhas] == ["ruim.sp"]
    X, Y = parse_dx(str(sai / "classeA" / "a1.jdx"))
    np.testing.assert_array_equal(Y, y)
    assert X[0] == 4000.0 and X[-1] == 700.0
    texto = (sai / "classeA" / "a1.jdx").read_text(encoding="ascii")
    assert "##$GUARACI ARQUIVO ORIGINAL=a1.sp" in texto and "##$GUARACI VERSAO=" in texto
    ok2, falhas2 = jw.converter_pasta(str(ent), str(sai), "sp")
    assert ok2 == [] and all("ja existe" in m for _, m in falhas2 if not m.startswith(str(ent)))


def test_comando_codigos_de_saida(tmp_path, capsys):
    ent = tmp_path / "e"
    ent.mkdir()
    escrever_sp(ent / "a.sp", 4000.0, 700.0, np.linspace(0, 1, 20))
    assert jw.executar([str(ent), str(tmp_path / "s"), "--modo", "sp", "--unidade-y", "ABSORBANCE"]) == 0
    assert (tmp_path / "s" / "a.jdx").is_file()
    assert jw.executar([str(ent), str(tmp_path / "s"), "--modo", "sp"]) == 1      # ja existe, sem --sobrescrever
    assert jw.executar([str(ent), str(tmp_path / "s"), "--modo", "sp", "--sobrescrever"]) == 0
    assert "ARBITRARY UNITS" in capsys.readouterr().out                            # avisa quando a unidade nao foi dada
    assert jw.executar([str(ent), str(tmp_path / "s"), "--modo", "xyz"]) == 2
    assert jw.executar([str(tmp_path / "nao_existe"), str(tmp_path / "s"), "--modo", "sp"]) == 1


def test_spa_vira_jcamp_com_os_mesmos_numeros(tmp_path):
    ent = tmp_path / "e"
    ent.mkdir()
    y = np.linspace(0.1, 1.1, 64).astype(np.float32)
    escrever_spa(ent / "A.SPA", 3999.703125, 649.903564453125, y)
    ok, falhas = jw.converter_pasta(str(ent), str(tmp_path / "s"), "spa", unidade_y="ABSORBANCE")
    assert falhas == [] and len(ok) == 1
    X, Y = parse_dx(ok[0][1])
    np.testing.assert_array_equal(Y, y.astype(float))
    assert X[0] == pytest.approx(3999.703125) and X[-1] == pytest.approx(649.903564453125)


def test_medidas_com_o_mesmo_nome_nao_se_sobrescrevem(tmp_path, monkeypatch):
    from guaraci import jcamp_escrita

    def ler(caminho):
        v = 1.0 if caminho.endswith("0") else 2.0
        return [1.0, 2.0, 3.0], [v, v, v]

    monkeypatch.setattr(jcamp_escrita, "_leitores",
                        lambda: {"opus": (ler, None), "spa": (ler, (".spa",))})
    ent = tmp_path / "ent"
    ent.mkdir()
    (ent / "amostra.0").write_bytes(b"a")
    (ent / "amostra.1").write_bytes(b"b")
    ok, falhas = jcamp_escrita.converter_pasta(str(ent), str(tmp_path / "opus"), "opus", sobrescrever=True)
    assert not falhas
    assert sorted(p.name for p in (tmp_path / "opus").iterdir()) == ["amostra.0.jdx", "amostra.1.jdx"]

    dois = tmp_path / "dois"
    dois.mkdir()
    (dois / "m.SPA").write_bytes(b"a")
    (dois / "m.spa").write_bytes(b"b")
    if len(list(dois.iterdir())) < 2:  # sistema de arquivos sem distincao de caixa
        return
    ok, falhas = jcamp_escrita.converter_pasta(str(dois), str(tmp_path / "spa"), "spa", sobrescrever=True)
    assert len(ok) == 1 and len(falhas) == 1
