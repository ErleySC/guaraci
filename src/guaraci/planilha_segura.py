# -*- coding: utf-8 -*-
"""Texto do usuario que vai para CSV/XLSX nao pode ser executado como formula pela planilha.

Nome de classe, de amostra ou de arquivo como `=1+1` e' gravado com um apostrofo na frente (CSV) ou como
texto (XLSX). `+` e `-` so' recebem o apostrofo quando o resto parece chamada ou DDE (`(`, `|`, `!`):
nomes como `-20C` ou `+controle` continuam iguais. Numeros nunca mudam. Modulo sem dependencia pesada.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

__all__ = ["celula", "linha", "registro", "tabela", "desfazer", "blindar_xlsx"]


def _perigoso(v: str) -> bool:
    if v.startswith(("=", "@", "\t", "\r")):
        return True
    return v.startswith(("+", "-")) and any(c in v for c in "(|!")


def celula(v: Any) -> Any:
    return "'" + v if isinstance(v, str) and _perigoso(v) else v


def desfazer(v: Any) -> Any:
    """Inverso de `celula`, para o programa reler o que ele mesmo gravou."""
    return v[1:] if isinstance(v, str) and v.startswith("'") and _perigoso(v[1:]) else v


def linha(valores: Iterable[Any]) -> List[Any]:
    return [celula(v) for v in valores]


def registro(d: Dict[Any, Any]) -> Dict[Any, Any]:
    return {k: celula(v) for k, v in d.items()}


def tabela(df: Any) -> Any:
    """Copia do DataFrame com celulas, nomes de coluna e indice seguros."""
    out = df.copy()
    for i in range(out.shape[1]):
        col = out.iloc[:, i]
        if col.dtype.kind not in "biufcmM":
            out.isetitem(i, col.astype(object).map(celula))
    out.columns = [celula(c) for c in out.columns]
    if out.index.dtype.kind not in "biufcmM":
        out.index = out.index.map(celula)
    return out


def blindar_xlsx(wb: Any) -> Any:
    """Toda celula de texto que o openpyxl leria como formula volta a ser texto. O programa nao grava formulas."""
    for ws in wb.worksheets:
        for fila in ws.iter_rows():
            for c in fila:
                if isinstance(c.value, str):
                    c.value = desfazer(c.value)
                    if c.data_type == "f":
                        c.data_type = "s"
    return wb
