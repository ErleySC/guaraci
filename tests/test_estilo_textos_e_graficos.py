# -*- coding: utf-8 -*-
"""Chaves de TEXTO e de classe do `estilo:` (nomes_classes, titulos, sem_titulos, cores_classes, estilos_linha)
e a lista de graficos por objetivo que a tela web oferece.

O que mais importa: sem essas chaves nada muda (o teste de bytes de tests/test_estilo_figuras.py continua valendo);
com elas, o nome por extenso entra na legenda e nos rotulos de categoria, mas nunca no rotulo dos eixos, e um
codigo de uma letra so' troca quando e' o texto inteiro.
"""
from __future__ import annotations

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pytest   # noqa: E402

from guaraci import estilo_figuras as ef   # noqa: E402
from guaraci import figuras_pares as fp   # noqa: E402
from guaraci import modos_analise as ma   # noqa: E402
from guaraci import paleta_cores as pc   # noqa: E402
from guaraci.config import Config   # noqa: E402
from guaraci.config_io import load_config, save_config   # noqa: E402


@pytest.fixture(autouse=True)
def _sem_estilo():
    ef.ativar(None)
    yield
    ef.ativar(None)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=40)
    return buf.getvalue()


def _figura():
    fig, ax = plt.subplots()
    ax.scatter([0, 1], [0, 1], label="ESA (n=8)")
    ax.scatter([1, 2], [1, 0], label="ESB (n=8)")
    ax.plot([0, 2], [0, 0], label="S")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["ESA", "ESB", "S"])
    ax.set_xlabel("ESA")            # rotulo de eixo: nunca troca
    ax.set_ylabel("S-plot")
    ax.set_title("ESA vs ESB")
    ax.legend()
    return fig, ax


def _textos(fig):
    from guaraci.idioma_figuras import textos_da_figura
    return textos_da_figura(fig)


# ── validacao ──────────────────────────────────────────────────────────────────────────────────────────────────

def test_chaves_novas_validas_normalizam():
    est = ef.validar_estilo({"estilos_linha": "-, tracejada, :", "cores_classes": {"ESA": "black"},
                             "nomes_classes": {"ESA": "Especie A", "S": "Adulterante S"},
                             "titulos": {"Figuras/fig1_pca_scores.png": "PCA", "fig0_espectros_medios_classe": None},
                             "sem_titulos": "sim"})
    assert est["estilos_linha"] == ["-", "--", ":"]
    assert est["titulos"] == {"fig1_pca_scores": "PCA", "fig0_espectros_medios_classe": ""}
    assert est["sem_titulos"] is True


@pytest.mark.parametrize("valor, trecho", [
    ({"estilos_linha": ["-", "~~"]}, "estilos_linha"),
    ({"cores_classes": {"A": "red", "B": "red"}}, "cor repetida"),
    ({"cores_classes": {"A": "vermelhoo"}}, "nao e' uma cor"),
    ({"nomes_classes": {"A": "Nome", "B": "Nome"}}, "nome repetido"),
    ({"nomes_classes": {"A": ""}}, "nome vazio"),
    ({"nomes_classes": "A=Nome"}, "pares"),
    ({"sem_titulos": "talvez"}, "true ou false"),
])
def test_chaves_novas_invalidas_sao_erro_claro(valor, trecho):
    with pytest.raises(ValueError, match=trecho):
        ef.validar_estilo(valor)


def test_config_ida_e_volta_com_nomes_e_titulos(tmp_path):
    caminho = tmp_path / "c.yaml"
    save_config(Config(), str(caminho))
    with open(caminho, "a", encoding="utf-8") as f:
        f.write("estilo:\n  nomes_classes: {ESA: \"Espécie A\", ESB: Espécie B}\n"
                "  titulos: {fig1_pca_scores: \"PCA, amostras\"}\n  sem_titulos: false\n")
    lido = load_config(str(caminho))
    assert lido.estilo["nomes_classes"] == {"ESA": "Espécie A", "ESB": "Espécie B"}
    save_config(lido, str(caminho))
    assert load_config(str(caminho)).estilo == lido.estilo


# ── textos ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_sem_chaves_de_texto_a_figura_nao_muda():
    fig, _ = _figura()
    antes = _png(fig)
    ef.aplicar_textos(fig, "fig1_pca_scores", {"escala_fonte": 1.2})
    ef.aplicar_textos(fig, "fig1_pca_scores", None)
    assert _png(fig) == antes
    plt.close(fig)


def test_nomes_por_extenso_na_legenda_titulo_e_ticks_mas_nao_no_eixo():
    fig, ax = _figura()
    ef.aplicar_textos(fig, None, {"nomes_classes": {"ESA": "Espécie A", "ESB": "Espécie B", "S": "Adulterante S"}})
    fig.canvas.draw()
    leg = [t.get_text() for t in ax.get_legend().get_texts()]
    assert leg == ["Espécie A (n=8)", "Espécie B (n=8)", "Adulterante S"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Espécie A", "Espécie B", "Adulterante S"]
    assert ax.get_title() == "Espécie A vs Espécie B"
    assert ax.get_xlabel() == "ESA" and ax.get_ylabel() == "S-plot"
    plt.close(fig)


def test_codigo_de_uma_letra_so_troca_texto_inteiro():
    fig, ax = plt.subplots()
    ax.set_title("PC1 (S) e S-plot")
    t = ax.text(0, 0, "S")
    ef.aplicar_textos(fig, None, {"nomes_classes": {"S": "Adulterante S"}})
    assert ax.get_title() == "PC1 (S) e S-plot" and t.get_text() == "Adulterante S"
    plt.close(fig)


def test_codigo_dentro_de_outra_palavra_nao_troca():
    fig, ax = plt.subplots()
    ax.set_title("ESAB ESA_2 ESA")
    ef.aplicar_textos(fig, None, {"nomes_classes": {"ESA": "Especie A"}})
    assert ax.get_title() == "ESAB ESA_2 Especie A"
    plt.close(fig)


def test_titulo_por_nome_da_figura_e_sem_titulos():
    fig, ax = _figura()
    ef.aplicar_textos(fig, "fig1_pca_scores", {"titulos": {"fig1_pca_scores": "PCA das amostras"}})
    assert ax.get_title() == "PCA das amostras"
    plt.close(fig)
    fig, ax = _figura()
    ef.aplicar_textos(fig, "outra_figura", {"titulos": {"fig1_pca_scores": "PCA"}})
    assert ax.get_title() == "ESA vs ESB"            # titulo de outra figura nao mexe nesta
    plt.close(fig)
    fig, ax = _figura()
    fig.suptitle("Geral")
    ef.aplicar_textos(fig, "x", {"sem_titulos": True})
    assert ax.get_title() == "" and fig._suptitle.get_text() == ""
    plt.close(fig)
    fig, ax = _figura()
    ef.aplicar_textos(fig, "fig1_pca_scores", {"titulos": {"fig1_pca_scores": ""}})
    assert ax.get_title() == ""
    plt.close(fig)


def test_titulo_em_figura_de_varios_paineis_vira_suptitle():
    fig, (a, b) = plt.subplots(1, 2)
    a.set_title("esq"); b.set_title("dir")
    ef.aplicar_textos(fig, "fig_x", {"titulos": {"fig_x": "Comparacao"}})
    assert a.get_title() == "" and b.get_title() == "" and fig._suptitle.get_text() == "Comparacao"
    plt.close(fig)


def test_traduzir_figura_aplica_textos_do_estilo_ativo_por_ultimo(monkeypatch):
    """O nome sai como o usuario escreveu: depois da traducao e da virgula decimal."""
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    from guaraci.idioma_figuras import traduzir_figura
    ef.ativar(ef.validar_estilo({"nomes_classes": {"ESA": "Especie 1.5"}}))
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="ESA")
    ax.legend()
    traduzir_figura(fig, nome="qualquer")
    assert ax.get_legend().get_texts()[0].get_text() == "Especie 1.5"
    plt.close(fig)


def test_figuras_reais_dos_pares_recebem_nomes(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    import matplotlib.figure as mfig
    vistos = []
    original = mfig.Figure.savefig

    def _espiar(self, *a, **k):
        vistos.extend(_textos(self))
        return original(self, *a, **k)
    monkeypatch.setattr(mfig.Figure, "savefig", _espiar)
    base = dict(erro="", n_lv="3", lod="1.0", rmsecv="0.5", rmsep_holdout="0.6", rmsecv_ic_baixo="0.4",
                rmsecv_ic_alto="0.7", sinal_por_1pct="0.01", ruido_replicas="0.001", razao_sinal_ruido="10")
    linhas = [dict(base, especie="CLA", adulterante=ad, r2cv="0.99", r2_holdout="0.98", pasta=f"CLA_{ad}")
              for ad in ("ADA", "ADB")]
    cfg = Config()
    cfg.estilo = ef.validar_estilo({"nomes_classes": {"CLA": "Classe C", "ADA": "Adulterante S", "ADB": "Adulterante M"}})
    fp.gerar_figuras_pares(linhas, str(tmp_path), cfg)
    junto = " ".join(vistos)
    assert "Classe C" in junto and "Adulterante S" in junto
    assert "CLA" not in junto.replace("CLASS", "")


# ── cores e tracos por classe ──────────────────────────────────────────────────────────────────────────────────

def test_cores_classes_fixa_a_cor_e_nao_repete():
    padrao = pc.map_class_colors(["A", "B", "C"])
    ef.ativar(ef.validar_estilo({"cores_classes": {"B": padrao["A"]}}))
    mapa = pc.map_class_colors(["A", "B", "C"])
    assert mapa["B"] == padrao["A"]
    assert len({c.lower() for c in mapa.values()}) == 3


def test_cores_classes_com_paleta_do_estilo():
    ef.ativar(ef.validar_estilo({"paleta": ["red", "green", "blue"], "cores_classes": {"C": "black"}}))
    assert pc.map_class_colors(["A", "B", "C"]) == {"A": "red", "B": "green", "C": "black"}


def test_estilos_linha_do_estilo_vencem_o_padrao():
    assert pc.estilo_linha(1) == pc.ESTILOS_LINHA[1]
    ef.ativar(ef.validar_estilo({"estilos_linha": [":", "-"]}))
    assert [pc.estilo_linha(i) for i in range(3)] == [":", "-", ":"]


# ── escolha de graficos ────────────────────────────────────────────────────────────────────────────────────────

def test_graficos_do_objetivo():
    exp = ma.graficos_do_objetivo("exploratorio")
    assert "pca_scores" in exp and "loadings" in exp and "plsda_scores" not in exp
    assert "regressao" in ma.graficos_do_objetivo("quantificacao")
    assert "carta_t2_q" not in ma.graficos_do_objetivo("classificacao")      # de outro comando
    assert ma.graficos_do_objetivo("lixo") == ma.graficos_do_objetivo("classificacao")


def test_so_pca_no_exploratorio():
    cfg = Config(objective="exploratorio", figure_selection="pca_scores")
    plano = ma.figure_plan(cfg)
    assert "pca_scores" in plano and "loadings" not in plano and "biplot" not in plano


def test_nome_longo_quebra_linha_no_eixo_e_nao_na_legenda():
    nome = "Amostra de referencia prensada a frio"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label="ESA")
    ax.set_yticks([0])
    ax.set_yticklabels(["ESA"])
    ax.legend()
    ef.aplicar_textos(fig, None, {"nomes_classes": {"ESA": nome}})
    fig.canvas.draw()
    tick = ax.get_yticklabels()[0].get_text()
    assert "\n" in tick and tick.replace("\n", " ") == nome
    assert ax.get_legend().get_texts()[0].get_text() == nome
    plt.close(fig)


def test_pares_com_o_mesmo_r2_dividem_um_rotulo(tmp_path, monkeypatch):
    monkeypatch.setenv("GUARACI_IDIOMA", "pt")
    import matplotlib.figure as mfig
    vistos = []
    original = mfig.Figure.savefig

    def _espiar(self, *a, **k):
        vistos.extend(_textos(self))
        return original(self, *a, **k)
    monkeypatch.setattr(mfig.Figure, "savefig", _espiar)
    linhas = [dict(erro="", especie=e, adulterante="S", r2cv="0.999", r2_holdout="0.999", pasta=f"{e}_S")
              for e in ("CLA", "CLB")]
    fp.fig_r2cv_r2teste(linhas, str(tmp_path), Config())
    assert any("CLA" in t and "CLB" in t and "\n" in t for t in vistos)
