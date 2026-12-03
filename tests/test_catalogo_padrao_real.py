# -*- coding: utf-8 -*-
"""O "Padrao" que a ajuda mostra e' o padrao que o programa usa (Config()).

Antes deste teste, a ajuda dizia OPLS-DA, DD-SIMCA, selecao de variaveis e CV-ANOVA ligados por padrao, nivel N2 e
AirPLS com lambda 1e5, enquanto o programa rodava com tudo desligado, N1 e lambda 100."""
from __future__ import annotations

import dataclasses

import pytest

from guaraci.catalogo_opcoes import OPCOES
from guaraci.config import Config
from guaraci.config_io import _CONFIG_SPEC

#: Padroes do catalogo que sao rotulo de tela (texto) para o mesmo valor interno da Config.
ROTULO_DE_TELA = {
    "pre_processamento": ("MSC+SG+MC", "msc_sg_mc"),
    "modo_ddsimca": ("somente puras (autenticacao)", "puros"),
    "arquivo_csv": ("", "seus_espectros.csv"),        # a Config traz um nome de exemplo; a tela mostra vazio
    "etapas_pre_processamento": ("snv, sg, mc", ("snv", "sg", "mc")),
    "imagem_recorte": ("0, 0, 1, 1", (0.0, 0.0, 1.0, 1.0)),
}


def _norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("true", "false"):
            return t == "true"
        try:
            return float(t)
        except ValueError:
            return t
    return v


def _vazio(v):
    return v in ("", None, ()) or v == []


def _padrao(attr):
    """Padrao declarado no dataclass (a fabrica e' chamada agora, com o ambiente limpo); propriedade: Config()."""
    for f in dataclasses.fields(Config):
        if f.name == attr:
            return f.default if f.default is not dataclasses.MISSING else f.default_factory()
    return getattr(Config(), attr)


_SPEC = {s["key"]: s for s in _CONFIG_SPEC}
_CASOS = [k for k, o in OPCOES.items() if k in _SPEC and "default" in o]


@pytest.mark.parametrize("chave", _CASOS)
def test_padrao_da_ajuda_e_o_padrao_do_programa(chave, monkeypatch):
    monkeypatch.delenv("GUARACI_SINTETICO_CENARIO", raising=False)     # a suite fixa "classico" pelo ambiente
    cat = OPCOES[chave]["default"]
    attr = _SPEC[chave]["attr"]
    real = _padrao(attr)
    if chave in ROTULO_DE_TELA:
        assert (cat, real) == ROTULO_DE_TELA[chave]
        return
    if _vazio(cat) and _vazio(real):
        return
    assert _norm(cat) == _norm(real), f"{chave}: a ajuda diz {cat!r}, o programa usa {real!r}"
