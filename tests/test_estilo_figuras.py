# -*- coding: utf-8 -*-
"""Secao `estilo:` do config.yaml (estilo_figuras).

O teste que importa mais e' o primeiro grupo: SEM a secao, as figuras do programa saem byte a byte iguais as
geradas com o estilo desligado por completo (o codigo de antes). Figuras ja' usadas em texto publicado dependem disso.
"""
from __future__ import annotations

import hashlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pytest   # noqa: E402

from guaraci import estilo_figuras as ef   # noqa: E402
from guaraci import figuras_pares as fp   # noqa: E402
from guaraci import paleta_cores as pc   # noqa: E402
from guaraci.config import Config   # noqa: E402
from guaraci.config_io import load_config, save_config   # noqa: E402


@pytest.fixture(autouse=True)
def _sem_estilo():
    ef.ativar(None)
    yield
    ef.ativar(None)


def _linhas():
    base = dict(erro="", n_lv="3", lod="1.0", rmsecv="0.5", rmsep_holdout="0.6", rmsecv_ic_baixo="0.4",
                rmsecv_ic_alto="0.7", sinal_por_1pct="0.01", ruido_replicas="0.001")
    return [dict(base, especie="CLA", adulterante=ad, r2cv=str(r2), r2_holdout=str(r2t), rmsecv=str(0.5 + i),
                 razao_sinal_ruido=str(10.0 * (i + 1)), pasta=f"CLA_{ad}")
            for i, (ad, r2, r2t) in enumerate([("S", 0.99, 0.98), ("M", 0.97, -3.0), ("A", 0.99, 0.98),
                                               ("B", 0.9, 0.85)])]


def _hashes(pasta):
    out = {}
    for raiz, _, arqs in os.walk(pasta):
        for a in arqs:
            if a.endswith(".png"):
                p = os.path.join(raiz, a)
                out[os.path.relpath(p, pasta)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return out


def _figura_de_tudo():
    """Linha, scatter, barras, preenchimento, legenda e barra de cores: tudo que `aplicar` mexe."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6, 3))
    a.plot([0, 1, 2], [0, 1, 0], color="#2c6e9b", lw=1.2, marker="o", label="linha")
    a.scatter([0, 1, 2], [1, 0, 1], s=30, color=pc.color(0), marker=pc.MARCADORES[1], label="pontos")
    a.bar([0, 1], [0.5, 0.2], color="#c0392b")
    a.legend()
    im = b.imshow([[0, 1], [1, 0]])
    fig.colorbar(im, ax=b)
    b.set_title("t")
    return fig


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=50)
    return buf.getvalue()


# ── sem `estilo:` nada muda ─────────────────────────────────────────────────────────────────────────────────────

def test_sem_estilo_aplicar_nao_toca_na_figura():
    fig = _figura_de_tudo()
    antes = _png(fig)
    ef.aplicar(fig, None)
    ef.aplicar(fig, {})
    assert _png(fig) == antes
    plt.close(fig)


def test_sem_estilo_paleta_e_marcadores_sao_os_de_sempre():
    assert [pc.color(i) for i in range(len(pc.PALETA))] == pc.PALETA
    classes = [f"c{i}" for i in range(8)]
    assert pc.map_class_colors(classes) == {c: pc.PALETA[i] for i, c in enumerate(sorted(classes))}
    assert pc.map_class_markers(classes) == {c: pc.MARCADORES[i] for i, c in enumerate(sorted(classes))}
    assert pc.get_point_alpha() is None


def test_sem_estilo_figuras_reais_identicas_ao_codigo_sem_estilo(tmp_path, monkeypatch):
    """Figuras dos pares com Config() sem `estilo` == as mesmas com o estilo DESLIGADO no codigo (no-op)."""
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    com = tmp_path / "com"
    fp.gerar_figuras_pares(_linhas(), str(com), Config())
    monkeypatch.setattr(ef, "aplicar", lambda fig, estilo=None: None)
    monkeypatch.setattr(pc, "_do_estilo", lambda chave: None)
    sem = tmp_path / "sem"
    fp.gerar_figuras_pares(_linhas(), str(sem), Config())
    h_com, h_sem = _hashes(com), _hashes(sem)
    assert h_com and h_com == h_sem


def test_config_sem_estilo_grava_o_mesmo_yaml_de_antes(tmp_path):
    cfg = Config()
    save_config(cfg, str(tmp_path / "a.yaml"))
    texto = (tmp_path / "a.yaml").read_text(encoding="utf-8")
    assert "estilo" not in texto
    assert load_config(str(tmp_path / "a.yaml")).estilo is None


# ── com `estilo:` ───────────────────────────────────────────────────────────────────────────────────────────────

_ESTILO = {"paleta": ["#000000", "#E69F00", "#56B4E9", "#009E73"], "marcadores": ["o", "s", "^", "D"],
           "trocar_cores": {"#2c6e9b": "black"}, "escala_fonte": 1.5, "escala_linhas": 2.0,
           "escala_marcadores": 2.0, "opacidade_pontos": 0.5, "grade": True, "grade_estilo": "pontilhada",
           "grade_opacidade": 0.3}


def test_config_com_estilo_ida_e_volta(tmp_path):
    caminho = tmp_path / "c.yaml"
    cfg = Config()
    save_config(cfg, str(caminho))
    with open(caminho, "a", encoding="utf-8") as f:
        f.write("estilo:\n  paleta: ['#000000', '#E69F00']\n  escala_fonte: 1.2\n  grade: sim\n")
    lido = load_config(str(caminho))
    assert lido.estilo == {"paleta": ["#000000", "#E69F00"], "escala_fonte": 1.2, "grade": True}
    save_config(lido, str(caminho))
    assert load_config(str(caminho)).estilo == lido.estilo


@pytest.mark.parametrize("valor, trecho", [
    ({"escala_fonts": 1.2}, "voce quis dizer 'escala_fonte'"),
    ({"escala_fonte": 9}, "fora da faixa"),
    ({"paleta": ["red", "red"]}, "cor repetida"),
    ({"paleta": ["vermelhoo"]}, "nao e' uma cor"),
    ({"marcadores": ["@@"]}, "nao e' um simbolo"),
    ({"grade": "talvez"}, "true ou false"),
    ({"fonte": "Fonte Que Nao Existe 123"}, "nao encontrada"),
    ("1.2", "precisa ser uma secao"),
])
def test_estilo_invalido_e_erro_claro(valor, trecho):
    with pytest.raises(ValueError, match=trecho):
        ef.validar_estilo(valor)


def test_estilo_invalido_no_config_entra_no_relatorio_de_erros(tmp_path):
    caminho = tmp_path / "c.yaml"
    caminho.write_text("estilo:\n  escala_fonts: 1.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Problemas no config.yaml"):
        load_config(str(caminho))


def test_paleta_e_marcadores_do_estilo_vencem_a_escolha_da_cli():
    pc.set_active_palette(["#111111", "#222222", "#333333"])
    try:
        ef.ativar(ef.validar_estilo(_ESTILO))
        assert pc.color(1) == "#E69F00"
        assert pc.map_class_colors(["b", "a"]) == {"a": "#000000", "b": "#E69F00"}
        assert pc.map_class_markers(["b", "a", "c"]) == {"a": "o", "b": "s", "c": "^"}
        assert pc.get_point_alpha() == 0.5
        ef.ativar(None)
        assert pc.color(1) == "#222222"          # sem estilo, volta a valer a escolha da CLI
    finally:
        pc.set_active_palette(None)


def test_aplicar_muda_cor_fixa_espessura_tamanho_fonte_e_grade():
    from matplotlib.colors import to_hex
    fig = _figura_de_tudo()
    a = fig.axes[0]
    linha, pontos = a.lines[0], a.collections[0]
    lw0, ms0, s0 = linha.get_linewidth(), linha.get_markersize(), pontos.get_sizes()[0]
    fs0 = a.title.get_fontsize()
    ef.aplicar(fig, ef.validar_estilo(_ESTILO))
    assert to_hex(linha.get_color()) == "#000000"
    assert linha.get_linewidth() == pytest.approx(2 * lw0)
    assert linha.get_markersize() == pytest.approx(2 * ms0)
    assert pontos.get_sizes()[0] == pytest.approx(4 * s0)         # area
    assert pontos.get_alpha() == 0.5
    assert a.title.get_fontsize() == pytest.approx(1.5 * fs0)
    assert a.xaxis.get_gridlines()[0].get_visible()
    cbar = fig.axes[-1]
    assert ef._e_colorbar(cbar)
    assert not any(g.get_visible() for g in cbar.yaxis.get_gridlines())   # barra de cores sem grade
    # uma vez so': gravar de novo nao dobra de novo
    ef.aplicar(fig, ef.validar_estilo(_ESTILO))
    assert linha.get_linewidth() == pytest.approx(2 * lw0)
    plt.close(fig)


def test_figuras_reais_mudam_com_estilo(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    cfg = Config()
    padrao = tmp_path / "padrao"
    fp.gerar_figuras_pares(_linhas(), str(padrao), cfg)
    cfg.estilo = ef.validar_estilo(_ESTILO)
    estilizada = tmp_path / "estilo"
    fp.gerar_figuras_pares(_linhas(), str(estilizada), cfg)
    h_p, h_e = _hashes(padrao), _hashes(estilizada)
    assert h_p.keys() == h_e.keys() and all(h_p[k] != h_e[k] for k in h_p)


def test_savefig_direto_tambem_recebe_o_estilo_ativo(tmp_path):
    """vip_estabilidade/anova/icp gravam sem `figuras.save`: o estilo entra por `traduzir_figura`."""
    import numpy as np
    from guaraci.vip_estabilidade import figura_vip_estabilidade
    res = {"n_variaveis": 6, "media": np.linspace(0.3, 1.8, 6), "ic95_inf": np.linspace(0.2, 1.6, 6),
           "ic95_sup": np.linspace(0.4, 2.0, 6), "classe": np.array(["estavel_acima"] * 3 + ["instavel"] * 3),
           "limiar": 1.0, "n_ajustes": 10}
    figura_vip_estabilidade(res, str(tmp_path / "a.png"))
    ef.ativar(ef.validar_estilo({"trocar_cores": {"#4C72B0": "black"}}))
    figura_vip_estabilidade(res, str(tmp_path / "b.png"))
    ef.ativar(None)
    figura_vip_estabilidade(res, str(tmp_path / "c.png"))
    a, b, c = ((tmp_path / n).read_bytes() for n in ("a.png", "b.png", "c.png"))
    assert a != b and a == c
