# -*- coding: utf-8 -*-
"""Pastas de figuras sem sobra (compactar_graficos), arvore dos pares sem copia de entrada e figuras-resumo dos pares."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

from guaraci import figuras_pares as fp
from guaraci.grupos_figuras import MIN_ARQUIVOS_SERIE, compactar_graficos


def _png(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\x89PNG\r\n\x1a\n")


def test_compactar_sobe_serie_curta_e_grupo_de_uma_figura(tmp_path):
    base = tmp_path / "Graficos"
    _png(base / "Espectros" / "fig1.png")                      # grupo com uma figura -> sobe para Graficos/
    _png(base / "Modelo" / "Serie_curta" / "a.png")             # serie com 2 -> sobe para Modelo/
    _png(base / "Modelo" / "Serie_curta" / "b.png")
    for i in range(MIN_ARQUIVOS_SERIE):                         # serie longa fica onde esta'
        _png(base / "Modelo" / "Serie_longa" / f"s{i}.png")
    assert compactar_graficos(str(base)) == 3
    assert (base / "fig1.png").is_file() and not (base / "Espectros").exists()
    assert (base / "Modelo" / "a.png").is_file() and not (base / "Modelo" / "Serie_curta").exists()
    assert len(list((base / "Modelo" / "Serie_longa").iterdir())) == MIN_ARQUIVOS_SERIE


def test_compactar_nunca_sobrescreve(tmp_path):
    base = tmp_path / "Graficos"
    _png(base / "fig1.png")
    _png(base / "Espectros" / "fig1.png")                      # mesmo nome ja' existe no destino
    compactar_graficos(str(base))
    assert (base / "Espectros" / "fig1.png").is_file()        # ficou onde estava
    assert compactar_graficos(str(tmp_path / "nao_existe")) == 0


def _linhas():
    base = dict(erro="", n_lv="3", lod="1.0", rmsecv="0.5", rmsep_holdout="0.6", rmsecv_ic_baixo="0.4",
                rmsecv_ic_alto="0.7", sinal_por_1pct="0.01", ruido_replicas="0.001")
    out = []
    for i, (ad, r2, r2t) in enumerate([("S", 0.99, 0.98), ("M", 0.97, -3.0), ("A", 0.99, 0.98), ("B", 0.9, 0.85)]):
        out.append(dict(base, especie="CLA", adulterante=ad, r2cv=str(r2), r2_holdout=str(r2t),
                        rmsecv=str(0.5 + i), razao_sinal_ruido=str(10.0 * (i + 1)), pasta=f"CLA_{ad}"))
    return out


def test_figuras_resumo_vao_para_a_raiz_dos_graficos(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    saida = str(tmp_path)
    feitas = fp.gerar_figuras_pares(_linhas(), saida)
    nomes = {os.path.splitext(os.path.basename(f))[0] for f in feitas}
    assert {"fig_pares_r2cv_r2teste", "fig_pares_rmsecv", "fig_pares_sinal_ruido"} <= nomes
    for f in feitas:
        assert os.path.isfile(f) and os.path.dirname(f) == os.path.join(saida, "Graficos")


def test_figuras_resumo_com_menos_de_dois_pares_nao_geram_nada(tmp_path):
    assert fp.fig_r2cv_r2teste(_linhas()[:1], str(tmp_path)) is None
    assert fp.fig_sinal_ruido(_linhas()[:3], str(tmp_path)) is None        # Spearman com 3 pontos nao diz nada


def test_vip_medio_usa_so_pares_com_o_mesmo_eixo(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    linhas = [dict(r, pasta=r["pasta"] + "/run") for r in _linhas()[:3]]
    for k, r in enumerate(linhas):
        tab = tmp_path / r["pasta"] / "Tabelas"
        tab.mkdir(parents=True)
        eixo = [4000.0, 4002.0, 4004.0] if k < 2 else [5000.0, 5002.0]
        with open(tab / "regressao_vip_sr.csv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["numero_de_onda_cm-1", "VIP", "SR"])
            for j, x in enumerate(eixo):
                w.writerow([x, 1.0 + k + j, 0.1])
    res = fp.vip_medio_pares(linhas, str(tmp_path))
    assert res is not None
    eixo, vip, n = res
    assert n == 2 and len(eixo) == 3 and vip[0] == pytest.approx(1.5)
    assert (tmp_path / "Tabelas" / "vip_medio_pares.csv").is_file()


def test_figura_comparar_gera_um_png(tmp_path):
    a = _linhas()
    b = [dict(r, rmsecv=str(float(r["rmsecv"]) * 1.2)) for r in a]
    f = fp.figura_comparar(a, b, str(tmp_path), ("A", "B"))
    assert f and os.path.isfile(f)


def test_figura_do_iodo_sai_com_as_duas_tabelas(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    iodo_e = {"CLA": 80.0}
    iodo_a = {"S": 130.0, "M": 120.0, "A": 90.0, "B": 100.0}
    feitas = fp.gerar_figuras_pares(_linhas(), str(tmp_path), None, iodo_e, iodo_a)
    assert any(os.path.basename(f).startswith("fig_pares_iodo") for f in feitas)
    assert fp.fig_iodo(_linhas()[:3], iodo_e, iodo_a, str(tmp_path)) is None     # menos de 4 pares: nada
