"""Leitura e escrita de faixas "a-b" (`faixas_excluir`, janela do RIP).

Fica fora de `preprocessamento` para o menu validar o config.yaml sem carregar scipy/sklearn.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Tuple

__all__ = ["NORMALIZACOES", "interpretar_faixas", "formatar_faixas", "interpretar_janela"]

_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_RE_FAIXA = re.compile(rf"^\s*({_NUM})\s*-\s*({_NUM})\s*$")

#: valores aceitos em `normalizacao` (opt-in; "nenhuma" = comportamento anterior).
NORMALIZACOES = ("nenhuma", "rip", "area")


def _faixa_de_texto(item) -> Tuple[float, float]:
    texto = str(item).strip().replace(",", ".")
    m = _RE_FAIXA.match(texto)
    if m is None:
        raise ValueError(
            f"faixa {str(item)!r} invalida: use \"a-b\" na unidade do eixo, com ponto decimal "
            f"(ex.: 4.5-5.0 ou -0.5-0.5)")
    a, b = float(m.group(1)), float(m.group(2))
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"faixa {str(item)!r} invalida: valores nao finitos")
    if not a < b:
        raise ValueError(
            f"faixa {str(item)!r} invalida: o inicio ({a:g}) deve ser MENOR que o fim ({b:g}); "
            f"escreva {b:g}-{a:g} se queria o contrario")
    return a, b


def _fundir(pares) -> List[Tuple[float, float]]:
    fundidas: List[Tuple[float, float]] = []
    for a, b in sorted(pares):
        if fundidas and a <= fundidas[-1][1]:
            fundidas[-1] = (fundidas[-1][0], max(fundidas[-1][1], b))
        else:
            fundidas.append((a, b))
    return fundidas


def interpretar_faixas(itens) -> List[Tuple[float, float]]:
    """Lista de textos "a-b" (ou texto unico separado por `;` ou `,`) -> [(a, b)], ordenada e SEM
    sobreposicao (faixas que se tocam sao fundidas). Levanta ValueError com a faixa culpada."""
    if itens is None:
        return []
    if isinstance(itens, str):
        itens = [x for x in (itens.split(";") if ";" in itens else itens.split(",")) if x.strip()]
    return _fundir(_faixa_de_texto(x) for x in itens if str(x).strip())


def formatar_faixas(faixas) -> Tuple[str, ...]:
    """[(a, b)] -> ("a-b", ...) na forma canonica (a que o config.yaml grava)."""
    return tuple(f"{a:g}-{b:g}" for a, b in faixas)


def _como_faixas(faixas) -> List[Tuple[float, float]]:
    """Aceita textos "a-b" ou pares (a, b) ja' numericos."""
    if faixas is None:
        return []
    if not isinstance(faixas, str) and len(faixas) and all(
            isinstance(f, (tuple, list)) and len(f) == 2 for f in faixas):
        return _fundir((float(a), float(b)) for a, b in faixas)
    return interpretar_faixas(faixas)


def interpretar_janela(valor) -> Optional[Tuple[float, float]]:
    """Texto "a-b" (uma unica janela) -> (a, b), ou None se vazio."""
    if valor is None or not str(valor).strip():
        return None
    return _faixa_de_texto(valor)
