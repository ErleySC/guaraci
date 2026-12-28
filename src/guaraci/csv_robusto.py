"""Leitura de CSV tolerante ao que o Excel e a locale pt-BR realmente geram.

Achados R2-03/R2-04 da revisao cega de 2026-09-26: (i) o "CSV UTF-8" do Excel
traz BOM, que virava um caractere invisivel no nome da primeira coluna; (ii) com
separador `;` ou TAB e virgula decimal, o detector do pandas (`sep=None`) via
virgulas em toda parte e escolhia `,`, partindo os numeros ao meio.

Aqui o separador e' decidido pela CONSISTENCIA de contagem por linha (TAB, depois
`;`, depois `,`): um separador de verdade aparece o mesmo numero de vezes em toda
linha; a virgula decimal, nao. Sem candidato consistente, cai no sniffer do pandas.
"""
from __future__ import annotations

import io
import os
from typing import Any, Optional

import pandas as pd

_CANDIDATOS = ("\t", ";", ",")


class CsvCabecalhoRepetidoError(ValueError):
    """Duas colunas do eixo com o mesmo numero no cabecalho (exportacao com poucas casas decimais)."""


def _e_numero(celula: str) -> bool:
    try:
        float(celula.replace(",", "."))
        return True
    except ValueError:
        return False


def _recusar_cabecalho_repetido(texto: str, sep: Optional[str]) -> None:
    """O pandas renomeia a 2a coluna "40" para "40.1", em silencio: o leitor passava a ler 40.1 como ponto do eixo
    (eixo inventado) ou, com "0.5" repetido ("0.5.1" nao e' numero), trocava o eixo pela posicao da coluna e a faixa
    cortava quase tudo. So' cabecalhos NUMERICOS escritos de forma identica sao recusados; nomes de coluna nao."""
    cab = pd.read_csv(io.StringIO(texto), sep=sep if sep else None, engine="python",
                      header=None, nrows=1, dtype=str, keep_default_na=False)
    recusar_repetidos(cab.iloc[0].tolist())


def recusar_repetidos(celulas: list) -> None:
    """Levanta `CsvCabecalhoRepetidoError` se o cabecalho cru (antes do pandas renomear) repete um numero."""
    colunas: dict = {}
    for i, celula in enumerate(celulas, 1):
        nome = str(celula).strip()
        if _e_numero(nome):
            colunas.setdefault(nome, []).append(i)
    repetidos = {n: c for n, c in colunas.items() if len(c) > 1}
    if repetidos:
        raise CsvCabecalhoRepetidoError(mensagem_cabecalho_repetido(repetidos))


def mensagem_cabecalho_repetido(repetidos: dict) -> str:
    """Mensagem (no idioma em uso) para `{cabecalho: [colunas, contadas a partir de 1]}`."""
    from guaraci.erros_entrada import idioma
    en = idioma() == "en"
    itens = list(repetidos.items())
    lista = "; ".join(f"'{n}' ({'columns' if en else 'colunas'} {', '.join(map(str, c[:6]))}"
                      f"{' ...' if len(c) > 6 else ''})" for n, c in itens[:5])
    if len(itens) > 5:
        lista += f" (+{len(itens) - 5})"
    if en:
        return (f"The CSV header repeats axis values: {lista}. Each column needs its own number; this usually happens "
                f"when the axis is exported with too few decimals. Export it again with more decimals, or remove "
                f"the repeated columns.")
    return (f"O cabecalho do CSV repete valores do eixo: {lista}. Cada coluna precisa de um numero proprio; isso "
            f"costuma acontecer quando o eixo e' exportado com poucas casas decimais. Exporte de novo com mais casas, "
            f"ou remova as colunas repetidas.")


class CsvDecimalAmbiguoError(ValueError):
    """Linhas com mais campos que o cabecalho: virgula decimal igual ao separador."""


def _texto(fonte: Any) -> str:
    """Conteudo da fonte (caminho, bytes ou buffer/UploadedFile) como texto;
    remove o BOM; UTF-16 com BOM (o "Texto Unicode" do Excel), UTF-8 e, se
    falhar, latin-1."""
    if isinstance(fonte, bytes):
        dados: Any = fonte
    elif isinstance(fonte, (str, os.PathLike)):
        with open(fonte, "rb") as f:
            dados = f.read()
    else:
        if hasattr(fonte, "seek"):
            fonte.seek(0)
        dados = fonte.read()
        if hasattr(fonte, "seek"):
            fonte.seek(0)
    if isinstance(dados, str):
        return dados.lstrip("﻿")
    if dados[:2] in (b"\xff\xfe", b"\xfe\xff"):
        # Sem isto o arquivo era lido como latin-1: cada caractere vinha
        # intercalado com \x00 e o erro dizia que a coluna de classe nao existia.
        return dados.decode("utf-16").lstrip("﻿")
    try:
        return dados.decode("utf-8-sig")
    except UnicodeDecodeError:
        return dados.decode("latin-1")


def detectar_separador(texto: str) -> Optional[str]:
    linhas = [ln for ln in texto.splitlines() if ln.strip()][:25]
    if len(linhas) < 2:
        return None
    for sep in _CANDIDATOS:
        cont = [ln.count(sep) for ln in linhas]
        if cont[0] >= 1 and len(set(cont)) == 1:
            return sep
    return None


def ler_csv(fonte: Any, **kw: Any) -> pd.DataFrame:
    """`pd.read_csv` com BOM removido e separador decidido por consistencia.
    Levanta os mesmos erros do pandas (`EmptyDataError`, `ParserError`,
    `csv.Error` do sniffer) para os chamadores tratarem como antes."""
    texto = _texto(fonte)
    sep = detectar_separador(texto)
    if kw.get("header", "infer") == "infer" and "names" not in kw and texto.strip():
        _recusar_cabecalho_repetido(texto, sep)
    df = pd.read_csv(io.StringIO(texto), sep=sep if sep else None,
                     engine="python", **kw)
    _recusar_indice_inesperado(df, kw)
    return df


def _recusar_indice_inesperado(df: pd.DataFrame, kw: dict) -> None:
    """Linhas com MAIS campos que o cabecalho: o pandas joga o excedente para o
    indice, em silencio. O caso real e' o "CSV separado por virgulas" do Excel
    em pt-BR, em que a virgula e' ao mesmo tempo separador de colunas e decimal
    ("0,00123" vira dois campos). Sem esta checagem o arquivo era lido como
    lixo e a execucao morria depois, com uma explicacao errada sobre classes."""
    ic = kw.get("index_col")
    if ic is not None and ic is not False:      # `0 in (None, False)` seria True
        return                      # o chamador pediu um indice: nada a recusar
    if isinstance(df.index, pd.RangeIndex):
        return
    n_cab = len(df.columns)
    n_linha = n_cab + df.index.nlevels
    raise CsvDecimalAmbiguoError(
        f"As linhas de dados tem {n_linha} campos e o cabecalho tem {n_cab}. "
        f"Isso acontece quando a virgula e' ao mesmo tempo o separador de "
        f"colunas e o separador decimal (\"0,00123\" vira dois campos). "
        f"Salve o CSV com ponto e virgula (;) como separador de colunas "
        f"(no Excel: \"CSV (separado por ponto e virgula)\"), ou com ponto "
        f"como separador decimal.")
