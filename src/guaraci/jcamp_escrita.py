# -*- coding: utf-8 -*-
"""jcamp_escrita.py -- escreve espectros em JCAMP-DX 4.24 e converte pastas de arquivos de instrumento para ele.

POR QUE: JCAMP-DX e' o formato aberto que repositorios de dados de quimica aceitam para espectros de IR, Raman e UV-Vis
(o Chemotion e o NFDI4Chem leem `.jdx`). O GUARACI ja le varios formatos fechados de fabricante; este modulo fecha o
caminho de volta: o arquivo do instrumento vira um `.jdx` que qualquer outro programa abre.

O QUE ESCREVE (um espectro por arquivo, JCAMP-DX 4.24, ASCII, linhas de no maximo 80 caracteres):
  - rotulos obrigatorios da 4.24: TITLE, JCAMP-DX, DATA TYPE, ORIGIN, OWNER, XUNITS, YUNITS, XFACTOR, YFACTOR, FIRSTX,
    LASTX, NPOINTS, FIRSTY, XYDATA/XYPOINTS e END; mais DELTAX, MINY e MAXY quando o eixo e' uniforme;
  - eixo uniforme: `##XYDATA=(X++(Y..Y))` em AFFN (numero em texto, sem compressao ASDF), cada linha comecando pelo X
    do seu 1o ponto;
  - eixo nao uniforme: `##XYPOINTS=(XY..XY)`, um par por linha;
  - valores em `repr` do Python (o menor texto que volta ao MESMO float64): ler o arquivo de volta da' os mesmos numeros,
    bit a bit, sem fator de escala. O preco e' tamanho: ~2-3x o de um ASDF comprimido.

O QUE NAO FAZ, de proposito:
  - nao inventa unidade: o contrato dos leitores do GUARACI devolve so' `(X, Y)`, sem unidade; XUNITS/YUNITS vem de
    quem chama (na linha de comando, `--unidade-x`/`--unidade-y`; o padrao de Y e' ARBITRARY UNITS);
  - recusa NaN/Inf em vez de gravar "?" (ponto faltante): um arquivo para deposito nao deve carregar valor inventado nem
    buraco silencioso;
  - nao escreve blocos (LINK/BLOCKS), NTUPLES (RMN 2D, EM) nem PEAK TABLE.

CONFERIDO: ida e volta com o leitor do proprio GUARACI (`dados_io.parse_dx`) e com o leitor JCAMP do `nmrglue`
(`nmrglue.jcampdx`, BSD-3, o mesmo pacote do extra `[rmn]`), que e' independente deste codigo -- ver
`tests/test_jcamp_escrita.py`.
"""
from __future__ import annotations

import os
import unicodedata
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

__all__ = ["texto_jcamp", "escrever_jcamp", "LEITORES_CONVERSAO", "converter_pasta", "executar"]

_LARGURA = 80
_TOL_UNIFORME = 1e-6      # passo relativo: |dx_i - dx_medio| <= tol * |dx_medio| para usar (X++(Y..Y))


def _ascii(texto: str) -> str:
    """JCAMP-DX 4.24 e' ASCII: tira acento (NFKD) e troca quebra de linha por espaco."""
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode("ascii")
    return " ".join(t.split())


def _num(v: float) -> str:
    return repr(float(v))


def _eixo_uniforme(x: np.ndarray) -> bool:
    if x.size < 3:
        return True
    d = np.diff(x)
    passo = (x[-1] - x[0]) / (x.size - 1)
    return passo != 0 and bool(np.all(np.abs(d - passo) <= _TOL_UNIFORME * abs(passo)))


def texto_jcamp(x: Union[Sequence[float], np.ndarray], y: Union[Sequence[float], np.ndarray], *, titulo: str, tipo_dado: str = "INFRARED SPECTRUM",
                unidade_x: str = "1/CM", unidade_y: str = "ARBITRARY UNITS", origem: str = "", dono: str = "",
                extras: Optional[Dict[str, str]] = None) -> str:
    """Devolve o texto JCAMP-DX 4.24 de UM espectro. `extras` vira rotulos `##$CHAVE=valor` (rotulo do usuario na 4.24).

    Levanta `ValueError` para eixo vazio, tamanhos diferentes, NaN/Inf ou eixo com dois pontos iguais."""
    xa = np.asarray(x, dtype=float).ravel()
    ya = np.asarray(y, dtype=float).ravel()
    if xa.size == 0 or xa.size != ya.size:
        raise ValueError(f"eixo e intensidade precisam ter o mesmo tamanho, maior que zero (x={xa.size}, y={ya.size})")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("o espectro tem NaN ou Inf; o JCAMP-DX gravado nao inventa nem esconde ponto faltante")
    if xa.size > 1 and np.any(np.diff(xa) == 0):
        raise ValueError("o eixo tem dois pontos com o mesmo valor")
    cab = [
        f"##TITLE={_ascii(titulo) or 'sem titulo'}",
        "##JCAMP-DX=4.24",
        f"##DATA TYPE={_ascii(tipo_dado)}",
        f"##ORIGIN={_ascii(origem) or 'UNKNOWN'}",      # obrigatorio na 4.24; vazio quebra leitores (nmrglue avisa)
        f"##OWNER={_ascii(dono) or 'UNKNOWN'}",
    ]
    for chave, valor in (extras or {}).items():
        cab.append(f"##${_ascii(chave).upper()}={_ascii(valor)}")
    cab += [f"##XUNITS={_ascii(unidade_x)}", f"##YUNITS={_ascii(unidade_y)}", "##XFACTOR=1.0", "##YFACTOR=1.0",
            f"##FIRSTX={_num(xa[0])}", f"##LASTX={_num(xa[-1])}", f"##NPOINTS={xa.size}", f"##FIRSTY={_num(ya[0])}"]
    corpo: List[str] = []
    if _eixo_uniforme(xa):
        if xa.size > 1:
            cab.append(f"##DELTAX={_num((xa[-1] - xa[0]) / (xa.size - 1))}")
        cab += [f"##MAXY={_num(ya.max())}", f"##MINY={_num(ya.min())}", "##XYDATA=(X++(Y..Y))"]
        i = 0
        while i < ya.size:
            linha = _num(xa[i])
            j = i
            while j < ya.size and len(linha) + 1 + len(_num(ya[j])) <= _LARGURA:
                linha += " " + _num(ya[j])
                j += 1
            corpo.append(linha)
            i = j
    else:
        cab.append("##XYPOINTS=(XY..XY)")
        corpo = [f"{_num(a)}, {_num(b)}" for a, b in zip(xa, ya)]
    return "\n".join(cab + corpo + ["##END="]) + "\n"


def escrever_jcamp(caminho: str, x: Union[Sequence[float], np.ndarray], y: Union[Sequence[float], np.ndarray], **kw) -> str:
    """Grava `texto_jcamp(x, y, **kw)` em `caminho` (ASCII, fim de linha LF) e devolve o caminho."""
    texto = texto_jcamp(x, y, **kw)
    with open(caminho, "w", encoding="ascii", newline="\n") as f:
        f.write(texto)
    return str(caminho)


# ------------------------------------------------------------------ conversao de pasta

def _leitores() -> Dict[str, Tuple[Callable[[str], Tuple[np.ndarray, np.ndarray]], Optional[Tuple[str, ...]]]]:
    from guaraci import importadores_proprietarios as ip
    return {
        "sp": (ip.parse_sp, (".sp",)),
        "spa": (ip.parse_spa, (".spa",)),
        "spc": (ip.parse_spc, (".spc",)),
        "opus": (ip.parse_opus, None),          # OPUS nao tem extensao fixa (.0, .1, ...): tenta cada arquivo
    }


#: Modos de entrada aceitos pela conversao (um arquivo = um espectro).
LEITORES_CONVERSAO = ("sp", "spa", "spc", "opus")


def converter_pasta(entrada: str, saida: str, modo: str, *, sobrescrever: bool = False,
                    **kw) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Converte cada arquivo de `entrada` (e subpastas) lido pelo leitor do `modo` para um `.jdx` em `saida`, na mesma
    estrutura de subpastas. Devolve `(convertidos, falhas)`: listas de `(origem, destino)` e de `(origem, motivo)`.

    O nome do `.jdx` e' o do arquivo sem a extensao; no modo `opus`, em que a extensao numera a medida (`amostra.0`,
    `amostra.1`), o nome inteiro (`amostra.0.jdx`). Dois arquivos que dariam o mesmo `.jdx` viram um convertido e uma
    falha, mesmo com `sobrescrever`: uma medida nunca grava por cima de outra.

    Um arquivo que o leitor recusa vira falha com o motivo; os outros seguem (mesma disciplina dos leitores de pasta).
    Sem `sobrescrever`, um `.jdx` que ja existe vira falha, nunca e' apagado. `kw` vai para `texto_jcamp`."""
    leitores = _leitores()
    if modo not in leitores:
        raise ValueError(f"modo '{modo}' nao converte para JCAMP-DX; use um de: {', '.join(LEITORES_CONVERSAO)}")
    if not os.path.isdir(entrada):
        raise FileNotFoundError(f"pasta nao encontrada: {entrada}")
    ler, extensoes = leitores[modo]
    ent = os.path.abspath(entrada)
    sai = os.path.abspath(saida)
    convertidos: List[Tuple[str, str]] = []
    falhas: List[Tuple[str, str]] = []
    from guaraci.config import __version__
    from guaraci.versao_build import texto_commit
    versao = f"{__version__} {texto_commit('EN')}"
    gravados: Set[str] = set()
    for raiz, pastas, arquivos in os.walk(ent):
        pastas[:] = sorted(p for p in pastas if os.path.abspath(os.path.join(raiz, p)) != sai)
        for nome in sorted(arquivos):
            if extensoes is not None and os.path.splitext(nome)[1].lower() not in extensoes:
                continue
            origem = os.path.join(raiz, nome)
            base = nome if extensoes is None else os.path.splitext(nome)[0]
            destino = os.path.join(sai, os.path.relpath(raiz, ent), base + ".jdx")
            destino = os.path.normpath(destino)
            if os.path.normcase(destino) in gravados:
                falhas.append((origem, f"{destino} ja foi gravado a partir de outro arquivo de mesmo nome"))
                continue
            if os.path.exists(destino) and not sobrescrever:
                falhas.append((origem, f"{destino} ja existe (use --sobrescrever)"))
                continue
            try:
                x, y = ler(origem)
                os.makedirs(os.path.dirname(destino), exist_ok=True)
                extras = {"GUARACI ARQUIVO ORIGINAL": nome, "GUARACI VERSAO": versao}
                escrever_jcamp(destino, x, y, titulo=os.path.splitext(nome)[0], extras=extras, **kw)
            except ImportError:
                raise
            except (ValueError, OSError) as e:
                falhas.append((origem, str(e)))
                continue
            gravados.add(os.path.normcase(destino))
            convertidos.append((origem, destino))
    return convertidos, falhas


_USO = ("Uso: guaraci jcamp PASTA_ENTRADA PASTA_SAIDA --modo {sp,spa,spc,opus} [--unidade-x 1/CM] "
        "[--unidade-y ABSORBANCE] [--tipo 'INFRARED SPECTRUM'] [--origem TEXTO] [--dono TEXTO] [--sobrescrever]")


def executar(args: Sequence[str]) -> int:
    """`guaraci jcamp ...`: 0 tudo convertido, 1 algum arquivo falhou (ou nenhum encontrado), 2 uso incorreto."""
    import argparse
    p = argparse.ArgumentParser(prog="guaraci jcamp", description="Converte arquivos de instrumento para JCAMP-DX 4.24.")
    p.add_argument("entrada")
    p.add_argument("saida")
    p.add_argument("--modo", required=True, choices=LEITORES_CONVERSAO)
    p.add_argument("--unidade-x", default="1/CM")
    p.add_argument("--unidade-y", default="ARBITRARY UNITS")
    p.add_argument("--tipo", default="INFRARED SPECTRUM")
    p.add_argument("--origem", default="")
    p.add_argument("--dono", default="")
    p.add_argument("--sobrescrever", action="store_true")
    try:
        a = p.parse_args(list(args))
    except SystemExit as e:
        return 0 if e.code == 0 else 2
    try:
        convertidos, falhas = converter_pasta(a.entrada, a.saida, a.modo, sobrescrever=a.sobrescrever,
                                              tipo_dado=a.tipo, unidade_x=a.unidade_x, unidade_y=a.unidade_y,
                                              origem=a.origem, dono=a.dono)
    except (ValueError, FileNotFoundError, ImportError) as e:
        print(f"[ERRO] {e}")
        return 1
    for origem, motivo in falhas:
        print(f"[ERRO] {motivo if motivo.startswith(origem) else f'{origem}: {motivo}'}")
    print(f"[INFO] {len(convertidos)} arquivo(s) convertido(s) para JCAMP-DX em {os.path.abspath(a.saida)}; "
          f"{len(falhas)} com erro.")
    if not convertidos and not falhas:
        print(f"[ERRO] nenhum arquivo do modo '{a.modo}' em {a.entrada}")
        return 1
    if a.unidade_y == "ARBITRARY UNITS":
        print("[AVISO] YUNITS=ARBITRARY UNITS: o leitor nao informa a unidade; passe --unidade-y (ex.: ABSORBANCE) "
              "antes de depositar o arquivo.")
    return 1 if falhas else 0
