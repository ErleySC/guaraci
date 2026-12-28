"""Leituras que devolviam numero errado sem aviso (achadas em 2026-12-27)."""
from __future__ import annotations

import numpy as np
import pytest

from guaraci.assistente_regras import resumir_dados
from guaraci.assistente_vazamento import DECLARAR, itens
from guaraci.dados_io import load_dx, parse_dx, parse_spectrum


def _texto(tmp_path, conteudo, nome="a.txt"):
    p = tmp_path / nome
    p.write_text(conteudo, encoding="utf-8")
    return str(p)


@pytest.mark.parametrize("conteudo,y", [
    ("4000,0.512\n4001,0.523\n", [0.512, 0.523]),
    ("4000.0 .512\n4001.0 -.523\n", [0.512, -0.523]),
    ("4000,0\t0,512\n4001,0\t0,523\n", [0.512, 0.523]),
    ("4000;0,512\n4001;0,523\n", [0.512, 0.523]),
    ("Date: 27/12/2026 14:00\nResolution 4 cm-1 16 scans\n4000.0 0.5\n3999.0 0.6\n", [0.5, 0.6]),
])
def test_texto_de_duas_colunas(tmp_path, conteudo, y):
    assert parse_spectrum(_texto(tmp_path, conteudo))[1].tolist() == y


@pytest.mark.parametrize("conteudo", ["4000,0,512,99\n", "4,000.00\t0.512\n"])
def test_texto_ambiguo_e_recusado(tmp_path, conteudo):
    with pytest.raises(ValueError):
        parse_spectrum(_texto(tmp_path, conteudo))


def _dx(tmp_path, dados, nome="a.dx", yf=1, n=6, x="1/CM", y="ABSORBANCE", primeiro=1000, ultimo=1005):
    return _texto(tmp_path, f"##TITLE=a\n##JCAMP-DX=4.24\n##XUNITS={x}\n##YUNITS={y}\n##FIRSTX={primeiro}\n"
                  f"##LASTX={ultimo}\n##NPOINTS={n}\n##XFACTOR=1\n##YFACTOR={yf}\n##XYDATA=(X++(Y..Y))\n{dados}\n##END=\n", nome)


def test_dx_virgula_decimal(tmp_path):
    y = parse_dx(_dx(tmp_path, "1000 0,1 0,2 0,3\n1003 0,4 0,5 0,6"))[1]
    np.testing.assert_allclose(y, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


def test_dx_virgula_como_separador_continua(tmp_path):
    assert parse_dx(_dx(tmp_path, "1000,1,2,3\n1003,4,5,6"))[1].tolist() == [1, 2, 3, 4, 5, 6]


def test_dx_dado_invalido_ocupa_o_lugar(tmp_path):
    assert parse_dx(_dx(tmp_path, "1000 1 ? 3\n1003 4 5 6"))[1].tolist() == [1, 2, 3, 4, 5, 6]


def test_dx_dif_com_rotulo_arredondado_nao_desloca(tmp_path):
    # Valores 10, 11, ..., 15; a 2a linha repete o 12 (checagem de Y) e traz o rotulo arredondado (1003, nao 1002).
    y = parse_dx(_dx(tmp_path, "1000A0JJ\n1003A2JJJ"))[1]
    assert y.tolist() == [10, 11, 12, 13, 14, 15]


@pytest.mark.parametrize("campo,outro", [("y", "TRANSMITTANCE"), ("x", "NANOMETERS")])
def test_pasta_com_unidades_misturadas_e_recusada(tmp_path, campo, outro):
    _dx(tmp_path, "1000 1 2 3\n1003 4 5 6", "a.dx")
    _dx(tmp_path, "1000 1 2 3\n1003 4 5 6", "b.dx", **{campo: outro})
    with pytest.raises(ValueError, match="misturam unidades"):
        load_dx(str(tmp_path))


def test_ficha_sem_chave_de_amostra_nao_afirma_uma_leitura():
    X = np.random.default_rng(0).normal(size=(6, 4))
    sem = [i for i in itens(dados=resumir_dados(X)) if i.id == "replicas"][0]
    assert sem.estado == DECLARAR
    com = [i for i in itens(dados=resumir_dados(X, mae_id=np.arange(6))) if i.id == "replicas"][0]
    assert com.estado != DECLARAR


def test_foto_com_orientacao_no_exif_e_lida_de_pe(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    from guaraci.dados_imagem import load_image_file
    exif = Image.Exif()
    exif[274] = 6                                    # girar 90 graus para exibir
    Image.new("RGB", (40, 20)).save(tmp_path / "f.jpg", exif=exif.tobytes())
    assert load_image_file(str(tmp_path / "f.jpg")).shape == (40, 20, 3)
