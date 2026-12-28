# -*- coding: utf-8 -*-
"""importadores_proprietarios.py -- Leitores de formato binario proprietario
de instrumento (Bloco 18).

ESCOPO DESTE MODULO: converte um UNICO arquivo binario proprietario para o
MESMO contrato de `dados_io.parse_dx`/`dados_io.parse_spectrum` -- uma
tupla `(X, Y)` de arrays 1D (`eixo espectral`, `intensidade`). Isso o torna
plugavel em qualquer lugar que hoje chame `parse_dx`/`parse_spectrum` por
arquivo. NAO reimplementa a deteccao de estrutura de pasta/extracao de
metadados de `dados_io.load_dx` (subpastas por classe, ##TITLE=, mae_id):
arquivos OPUS nao tem uma extensao fixa e filtravel (`.0`, `.1`, `.2`... um
numero por repeticao de medida, nao um marcador de formato) -- generalizar
`_listar_arquivos_espectro`/`load_dx` para esse padrao e' trabalho de
escopo proprio, fora do que o Bloco 18 pediu ("converter para a estrutura
ja usada", nao "generalizar a varredura de pasta"), e arriscaria codigo ja
congelado (Bloco B) por uma extensao que nao e' pura adicao.

OPUS (Bruker FT-NIR/FT-MIR -- prioridade do bloco, formato historico deste
projeto): via `brukeropus` (Josh Duran, MIT -- compativel com
GPL-3.0-or-later deste projeto; verificado no classifier do pacote
publicado no PyPI em 2026-09-04, ver `pyproject.toml` extra `[opus]`).
Avaliado ANTES de escrever parser do zero (Bloco 18 pede explicitamente
para nao reinventar): `brukeropusreader` (mais antigo, GPLv3, mantido pela
ultima vez em 2019) tambem seria compativel de licenca, mas `brukeropus`
e' o mais recentemente mantido (release 2025-11-14) e MIT permite reuso
mais amplo (ex.: por um consumidor comercial da API deste projeto, ver
`roadmap_mercado`) -- import LAZY (so' ao chamar `parse_opus`), pacote
opcional (`pip install -e .[opus]`), nao trava o pacote
base para quem nunca abre arquivo OPUS.

LIMITACAO HONESTA: sem um arquivo `.0`/OPUS real de teste disponivel neste
ambiente (a biblioteca `brukeropus` nao empacota exemplo, e nenhum arquivo
publico foi obtido para este checkout -- ver `tests/test_importadores_
proprietarios.py`), a extracao X/Y e' testada contra o CONTRATO DOCUMENTADO
e verificado no codigo-fonte da biblioteca (`brukeropus.file.data.Data.x`/
`.y`, `OPUSFile.data_keys`/`.is_opus`), via double de teste que reproduz
essa forma exatamente -- nao contra um binario OPUS de verdade. Cobertura
fim-a-fim com instrumento real fica pendente ate' haver um arquivo de
exemplo genuino.

SPC (Galactic/Thermo -- Grupo 1 do mapa de completude): via `spcfile`
(Nikolaj Langemark, LGPL-3.0 -- compativel com GPL-3.0-or-later deste
projeto: LGPL e' uma licenca permissiva de biblioteca desenhada
especificamente para uso por programas sob licenca mais restritiva,
incluindo GPL; verificado no LICENSE do repositorio, nao so' no README).
Release 0.1.0 no PyPI desde 2026-01-25 (`pip install spcfile`, ou o extra
opcional `[spc]` em `pyproject.toml`). Ate' 2026-10-04 o projeto a declarava
por URL git direta (commit 1224e45 = tag v0.1.0); conferido nessa data que o
codigo do wheel do PyPI e' identico ao instalado do git.
Avaliado ANTES: `specio` (BSD-3, tambem le SPC) e `spc_spectra`/
`rohanisaac/spc` (GPL-3.0, tambem compativel) foram descartados como
DEPENDENCIA porque ambos pararam de ser lancados em 2018 (specio 0.1.0,
2018-02-09; spc_spectra 0.4.0, 2018-05-03) -- exatamente o padrao que o
Bloco 18/Grupo 1 pede para tratar como sinal de alternativa, nao para
depender as cegas.
TESTADO COM ARQUIVO REAL (nao sintetico): `spectra.spc` (Raman, do
dataset de exemplo do pacote `specio`, BSD-3, baixado publicamente) e
`nir.spc` (NIR multi-subfile com 20 espectros, do `test_data/` de
`rohanisaac/spc`, GPL-3.0, baixado publicamente) -- ver
`validacao/fixtures_locais/spc/`. Multi-subfile: so' o primeiro subarquivo e'
retornado (mesma logica de "um espectro por arquivo" do resto deste
modulo -- ficheiros com repeticoes fisicas ja tem seu proprio mecanismo
de pasta/mae_id em `dados_io.load_dx`).

PerkinElmer `.sp` (Grupo 1): NENHUMA biblioteca Python madura e ATIVA foi
encontrada. `spectrochempy` (que tem um plugin `spectrochempy-perkinelmer`
e le' `.sp`) usa licenca CeCILL-B -- CONFIRMADO INCOMPATIVEL com GPL na
lista oficial da FSF (CeCILL-B e' permissiva mas NAO tem a clausula de
compatibilidade GPL que a CeCILL "pura" tem; diferente de CeCILL-B, a
CeCILL simples e' compativel -- mas o pacote usado e' especificamente
CeCILL-B). `specio` (BSD-3, compativel de licenca) le' `.sp` nativamente,
mas parou em 2018 (0.1.0), depende de `six` (biblioteca de compatibilidade
Python 2/3 morta ha' anos) e teve um issue publico de instalacao quebrada
-- mesmo criterio de descarte do SPC acima.
DECISAO: como nenhuma biblioteca madura E ativa existe, e o formato `.sp`
NAO tem especificacao publica oficial da PerkinElmer (a estrutura de
blocos TLV aninhados abaixo foi reverso-projetada pelo autor do `specio`,
nao documentada pelo fabricante), a rota escolhida foi ADAPTAR (nao
depender em tempo de execucao) a logica de leitura ja publicada do
plugin `specio.plugins.sp` (Copyright 2017 Guillaume Lemaitre, BSD-3
Clause -- compativel com GPL-3.0-or-later, permite adaptacao desde que
o aviso de copyright, as tres condicoes e a isencao de garantia acompanhem
as copias: texto integral em `LICENSES/BSD-3-Clause-specio.txt` e entrada em
`THIRD_PARTY_NOTICES.md`, ambos incluidos no wheel e no sdist) para este modulo, removendo o uso de `six` e adequando ao
contrato `(X, Y)` daqui. Isso evita puxar um pacote inteiro abandonado
(com sua dependencia morta) so' por um unico leitor de formato, mas
tambem significa que a logica de caminhada pela arvore de blocos
aninhados (`_sp_percorrer_diretorio_de_blocos`) e' um PORTE, nao uma
implementacao derivada de especificacao propria -- um ramo dela (recuo
para nivel de aninhamento anterior) nunca foi exercitado pelo unico
arquivo real disponivel para teste e fica sem cobertura de execucao real
(ver docstring da funcao).
TESTADO COM ARQUIVO REAL (nao sintetico): `spectra.sp` (FT-IR, do dataset
de exemplo do pacote `specio`, BSD-3, baixado publicamente) -- ver
`validacao/fixtures_locais/sp/`. Saida conferida byte-a-byte contra o docstring
publicado do `specio` (`spectra.wavelength`/`spectra.amplitudes`, mesmos
5 primeiros valores).

Thermo OMNIC `.spa` (2026-12, v1.1): leitor proprio por `struct`, PORTADO de
`orangecontrib.spectroscopy.io.omnic.SPAReader` (orange-spectroscopy,
GPL-3.0-or-later -- a mesma licenca deste projeto; o original credita o codigo
a Zack Gainsforth). Aviso em `THIRD_PARTY_NOTICES.md`. Nao virou dependencia
porque o pacote puxa o Orange inteiro (interface Qt) por um leitor de 40 linhas.
`spectrochempy` tambem le `.spa`, mas e' CeCILL-B (incompativel com GPL, ver
acima): nao foi copiado nem e' dependencia; serviu so' de oraculo externo,
rodado fora do repositorio.
TESTADO COM ARQUIVO REAL: 85 arquivos `.spa` de FT-IR das suites de teste do
orange-spectroscopy e do SpectroChemPy (copias fora do repositorio; 1.738 a
11.098 pontos; absorbancia e feixe simples). Nos 84 espectros, Y identico valor
a valor ao do leitor do SpectroChemPy e eixo dentro de 0,001 cm-1 (o oraculo
arredonda o eixo a 3 casas). O 85o e' um interferograma e e' recusado com
mensagem. NAO testado: `.spa` em nm/um, Raman, reflectancia ou %T (nenhum
arquivo real com essas unidades foi achado), `.spg` e `.srs` (recusados).

RMN bruto Bruker (Grupo 1, fechamento final): via `nmrglue` (Jonathan J.
Helmus, BSD-3-Clause -- confirmado no LICENSE.txt do repositorio, nao so'
no classifier do PyPI -- compativel com GPL-3.0-or-later). `Requires:
numpy, scipy` -- AMBOS ja' dependencia base deste projeto, entao o extra
opcional `[rmn]` acrescenta ZERO dependencia transitiva nova.
ESCOPO DELIBERADO -- so' o ESPECTRO JA PROCESSADO, nao o FID bruto: um
experimento Bruker TopSpin grava tanto o FID (dominio do tempo, sinal
complexo) quanto o espectro ja' processado pelo proprio instrumento em
`pdata/<N>/1r` (FFT + correcao de fase JA aplicadas pelo TopSpin -- isso
e' o fluxo real de qualquer laboratorio, o software do espectrometro
sempre processa e grava o `pdata` automaticamente). Ler o FID cru
(`ng.bruker.read`, tambem suportado pelo `nmrglue` e viavel) exigiria
este modulo implementar sua PROPRIA FFT + correcao de fase -- isso e'
processamento de sinal, nao leitura de formato, e fica fora do escopo
deste modulo (mesmo raciocinio de escopo do cabecalho do arquivo).
Registrado como extensao futura possivel, nao como lacuna de biblioteca.
TESTADO COM ARQUIVO REAL (nao sintetico, nao
pre-processado por terceiro): diretorio `pdata/1/` de um experimento
Bruker BioSpin real (PRESS, 300MHz, TopSpin) do repositorio publico
`CIC-methods/FID-A` (dados via Git LFS, baixados pelo endpoint de midia
do GitHub) -- ver `validacao/fixtures_locais/rmn_bruker/PROVENANCIA.md`. Eixo ppm
construido via `ng.bruker.guess_udic`/`ng.fileiobase.uc_from_udic` (API
propria do `nmrglue` para essa conversao, nao uma formula derivada por
este modulo) -- decrescente, convencao padrao de RMN (mesmo principio de
nao forcar ordem crescente ja' aplicado a OPUS/SPC/`.sp` acima).

HPLC cromatograma bruto / UV-Vis comercial (Grupo 1, fechamento final):
via `rainbow-api` (Evan Shi e Eugene Kwan, LGPL-3.0-or-later -- verificado
no `COPYING.LESSER` do wheel instalado, nao so' no classifier -- mesmo
padrao ja' aplicado a `spcfile`; compativel com GPL-3.0-or-later).
Dependencia transitiva NOVA: `lxml` (BSD-3-Clause, compativel) -- unico
extra deste modulo que acrescenta peso nao-trivial (~14MB; ainda assim bem abaixo do maior
extra ja' medido, xgboost 58MB).
ESCOPO: `rainbow-api` le' diretorios NATIVOS de fabricante -- Agilent
(`.D`/`.dx`: canais `.uv`/`.ch`, UV/DAD e tambem FID de GC quando o
detector e' `FID`) e Waters (`.raw`) -- NAO o formato aberto ANDI/AIA
netCDF (ASTM E1947, especifico de cromatografia, primo do ANDI-MS/E1948
ja' lido por `gcms_io.py` via `scipy.io.netcdf_file`). Avaliado
explicitamente ANTES de escrever qualquer coisa: nenhum arquivo `.CDF`
ANDI-E1947 (cromatografia pura, canal unico) real e publicamente
disponivel foi encontrado nesta busca -- os datasets ANDI publicos
achados (ex.: `faahKO`/Bioconductor) sao todos ANDI-**MS** (E1948, mesmo
formato ja' coberto), nao ANDI-Chrom. Como `rainbow-api` cobre o caso
real de uso (dado de fabricante, o que um laboratorio de fato tem) com
biblioteca madura, licenca compativel e arquivo real disponivel, a rota
ANDI-Chrom por `scipy.io.netcdf_file` fica registrada como extensao
futura possivel (nao descartada por incompatibilidade, so' sem arquivo
real disponivel agora).
TESTADO COM ARQUIVO REAL (nao sintetico): diretorio `pink.D` (2 canais UV
de comprimento de onda unico, 210nm e 230nm, 9000 pontos cada) da propria
suite de testes do `rainbow-api` -- ver
`validacao/fixtures_locais/hplc_agilent/PROVENANCIA.md`."""
from __future__ import annotations

import struct
import os
from typing import Tuple

import numpy as np

__all__ = [
    "parse_opus",
    "parse_spc",
    "parse_sp",
    "parse_spa",
    "parse_rmn_bruker",
    "parse_cromatograma_hplc",
    "parse_cromatograma_hplc_canais",
]

# Ordem de preferencia: absorbancia (o que a maioria dos fluxos deste
# projeto consome) > transmitancia > reflectancia > espectro de amostra
# bruto (single-channel) -- so' cai pro proximo se o anterior nao existir
# no arquivo (nem todo arquivo OPUS grava todos os blocos).
_CHAVES_PREFERIDAS = ("a", "t", "r", "atr", "km", "logr", "ra", "e", "p", "pas", "sm")
#: Blocos OPUS que NAO sao o espectro da amostra: referencia (`rf`: o background), interferogramas, fases, traco ao
#: longo do tempo, series e diretorio. Ler um deles no lugar do espectro passava calado (um `background.0` virava uma
#: "amostra"); o fallback agora os recusa.
_CHAVES_QUE_NAO_SAO_AMOSTRA = ("rf", "igrf", "igsm", "phsm", "phrf", "tr", "gcig", "gcsc", "dir")


def parse_opus(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Le um arquivo binario OPUS (Bruker) e retorna `(X, Y)` -- mesmo
    contrato de `dados_io.parse_dx`/`dados_io.parse_spectrum`: dois arrays
    1D, eixo espectral (numero de onda, cm^-1) e intensidade.

    Escolhe o primeiro bloco de dados disponivel em ordem de preferencia
    (`_CHAVES_PREFERIDAS`: absorbancia > transmitancia > reflectancia >
    single-channel bruto); levanta `ValueError` se o arquivo nao for OPUS
    valido ou nao tiver nenhum bloco de dados espectrais reconhecivel.

    Requer o pacote opcional `brukeropus` (`pip install ".[opus]"`) -- import LAZY, so' ao chamar esta funcao."""
    try:
        from brukeropus import read_opus
    except ImportError as e:
        raise ImportError(
            "Pacote opcional 'brukeropus' nao instalado -- leitura de "
            "arquivos OPUS indisponivel (pip install "
            "\".[opus]\" na pasta do clone)."
        ) from e

    opus_file = read_opus(filepath)
    if not getattr(opus_file, "is_opus", False):
        raise ValueError(f"{filepath}: nao reconhecido como arquivo OPUS valido")

    chaves_disponiveis = list(getattr(opus_file, "data_keys", []) or [])
    chave = next((k for k in _CHAVES_PREFERIDAS if k in chaves_disponiveis), None)
    if chave is None:
        chave = next((k for k in chaves_disponiveis if k not in _CHAVES_QUE_NAO_SAO_AMOSTRA), None)
    if chave is None:
        todas = list(getattr(opus_file, "all_data_keys", []) or [])
        if not chaves_disponiveis:
            raise ValueError(
                f"{filepath}: nenhum bloco de dados espectrais encontrado no "
                f"arquivo OPUS (data_keys vazio)")
        if any(k in todas for k in ("sm", "a", "t", "r", "gcsc")) and not any(
                k in chaves_disponiveis for k in ("sm", "a", "t", "r")):
            raise ValueError(
                f"{filepath}: arquivo OPUS com serie de espectros (blocos {todas}), que o leitor 'brukeropus' nao "
                f"consegue abrir (so' le {chaves_disponiveis}). Exporte cada espectro como um arquivo OPUS "
                f"individual ou para CSV.")
        raise ValueError(
            f"{filepath}: arquivo OPUS sem espectro de amostra (so' {chaves_disponiveis}: referencia/background, "
            f"interferograma ou fase). Tire-o da pasta de dados ou meca a amostra.")

    bloco = getattr(opus_file, chave)
    X = np.asarray(bloco.x, dtype=float)
    Y = np.asarray(bloco.y, dtype=float)
    if X.shape != Y.shape or X.size == 0:
        raise ValueError(
            f"{filepath}: bloco '{chave}' com eixo/intensidade "
            f"inconsistentes (x={X.shape}, y={Y.shape})")
    return X, Y


def parse_spc(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Le um arquivo binario SPC (Galactic/Thermo GRAMS) e retorna `(X, Y)`
    -- mesmo contrato de `dados_io.parse_dx`/`dados_io.parse_spectrum`.

    Arquivos SPC multi-subarquivo (medidas repetidas num unico arquivo,
    flag `TMULTI`) retornam so' o PRIMEIRO subarquivo -- repeticoes fisicas
    ja tem seu proprio mecanismo de pasta/mae_id no restante do pipeline
    (ver nota do modulo); ler as demais exigiria um contrato de retorno
    diferente (lista de `(X, Y)` por arquivo), fora do escopo aqui.

    Levanta `ValueError` se o arquivo nao for SPC valido (versao de
    cabecalho desconhecida, ou eixo/intensidade do primeiro subarquivo
    inconsistentes).

    Requer o pacote opcional `spcfile` (`pip install spcfile`, ou
    `pip install ".[spc]"`) -- import LAZY, so' ao chamar esta funcao."""
    try:
        from spcfile import SPCFile
    except ImportError as e:
        raise ImportError(
            "Pacote opcional 'spcfile' nao instalado -- leitura de "
            "arquivos SPC indisponivel (pip install spcfile, ou "
            "pip install \".[spc]\" na pasta do clone)."
        ) from e

    try:
        spc_file = SPCFile(filepath)
    except ValueError as e:
        raise ValueError(f"{filepath}: nao reconhecido como arquivo SPC valido ({e})") from e

    try:
        subarquivo = spc_file[0]
    except (IndexError, KeyError) as e:
        raise ValueError(f"{filepath}: arquivo SPC sem nenhum subarquivo de dados") from e

    if getattr(spc_file, "is_multifile", False) and len(spc_file) > 1:
        print(f"[CAUTION] {os.path.basename(filepath)}: {len(spc_file)} espectros no mesmo arquivo; so' o 1o e' lido. "
              f"Exporte um espectro por arquivo se os outros forem amostras.")

    X = np.asarray(subarquivo.x, dtype=float)
    Y = np.asarray(subarquivo.y, dtype=float)
    if X.shape != Y.shape or X.size == 0:
        raise ValueError(
            f"{filepath}: subarquivo 0 com eixo/intensidade "
            f"inconsistentes (x={X.shape}, y={Y.shape})")
    return X, Y


# --- PerkinElmer .sp -------------------------------------------------------
# Porte adaptado de `specio.plugins.sp` (Copyright 2017 Guillaume Lemaitre,
# BSD-3-Clause; texto em LICENSES/BSD-3-Clause-specio.txt e nota na docstring
# do modulo). Removido o
# uso de `six` (compatibilidade Python 2, morta) e adequado ao contrato
# `(X, Y)` deste modulo; a logica de travessia de blocos e' preservada tal
# qual validada contra `validacao/fixtures_locais/sp/spectra.sp` (arquivo real).

_SP_ASSINATURA = b"PEPE"
_SP_TAMANHO_DESCRICAO = 40
_SP_TAMANHO_CABECALHO_BLOCO = 6  # '<Hi': id do bloco (u16) + tamanho (i32), little-endian
_SP_ID_BLOCO_FAIXA_ONDA = 35698
_SP_ID_BLOCO_N_PONTOS = 35701
_SP_ID_BLOCO_ESPECTRO = 35708


def _sp_info_bloco(dado: bytes) -> Tuple[int, int]:
    if len(dado) != _SP_TAMANHO_CABECALHO_BLOCO:
        raise ValueError(
            f"cabecalho de bloco truncado (esperado "
            f"{_SP_TAMANHO_CABECALHO_BLOCO} bytes, recebido {len(dado)})")
    return struct.unpack("<Hi", dado)


def _sp_decodificar_faixa_onda(dado: bytes) -> dict:
    var_id = struct.unpack("<H", dado[0:2])[0]
    if var_id != 29981:
        return {}
    minimo, maximo = struct.unpack("<dd", dado[2:18])
    return {"min_wavelength": minimo, "max_wavelength": maximo}


def _sp_decodificar_n_pontos(dado: bytes) -> dict:
    var_id = struct.unpack("<H", dado[0:2])[0]
    if var_id != 29995:
        return {}
    (n_pontos,) = struct.unpack("<I", dado[2:6])
    return {"n_points": n_pontos}


def _sp_decodificar_espectro(dado: bytes):
    var_id = struct.unpack("<H", dado[0:2])[0]
    if var_id != 29974:
        return None
    (tamanho,) = struct.unpack("<I", dado[2:6])
    return np.frombuffer(dado[6:6 + tamanho], dtype=np.float64)


_SP_DECODIFICADORES = {
    _SP_ID_BLOCO_FAIXA_ONDA: _sp_decodificar_faixa_onda,
    _SP_ID_BLOCO_N_PONTOS: _sp_decodificar_n_pontos,
    _SP_ID_BLOCO_ESPECTRO: _sp_decodificar_espectro,
}


def _sp_percorrer_diretorio_de_blocos(conteudo: bytes, inicio: int) -> int:
    """Percorre o diretorio de blocos TLV aninhados do `.sp` ate' o bloco
    terminal (id 122), devolvendo o offset onde o bloco de METADADOS
    (5104, descartado por este modulo -- so' precisamos dos blocos de
    eixo/espectro que vem depois) termina.

    LIMITACAO HONESTA: o ramo que recua um nivel de aninhamento quando o
    proximo id de bloco tem o 2o byte == 117 (`chr(117) == 'u'`, marcador
    do formato original em `specio`) NUNCA foi exercitado pelo unico
    arquivo real disponivel (`spectra.sp`, aninhamento de 1 nivel so') --
    portado tal qual do `specio.plugins.sp` sem validacao propria contra
    um arquivo `.sp` de aninhamento mais profundo."""
    pilha_offsets_finais: list[int] = []
    id_bloco, tamanho_bloco = _sp_info_bloco(
        conteudo[inicio:inicio + _SP_TAMANHO_CABECALHO_BLOCO])
    pos = inicio + _SP_TAMANHO_CABECALHO_BLOCO
    pilha_offsets_finais.append(pos + tamanho_bloco)

    while id_bloco != 122 and pos < len(conteudo) - 2:
        proximo_id = conteudo[pos:pos + 2]
        if proximo_id[1] == 117:
            # Ramo nunca exercitado (ver LIMITACAO HONESTA acima) -- porte
            # tal qual do original (`specio.plugins.sp._read_sp`), que tem
            # a MESMA reatribuicao de lista->escalar aqui. Preservado sem
            # "correcao" para nao mudar comportamento sem prova real.
            pos = pilha_offsets_finais[-1]
            pilha_offsets_finais = pilha_offsets_finais[:-1]
            while pos >= pilha_offsets_finais[-1]:
                pilha_offsets_finais = pilha_offsets_finais[-1]  # type: ignore[assignment]
        else:
            id_bloco, tamanho_bloco = _sp_info_bloco(
                conteudo[pos:pos + _SP_TAMANHO_CABECALHO_BLOCO])
            pos += _SP_TAMANHO_CABECALHO_BLOCO
            pilha_offsets_finais.append(pos + tamanho_bloco)

    return pilha_offsets_finais[1]


def parse_sp(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Le um arquivo binario PerkinElmer `.sp` e retorna `(X, Y)` -- mesmo
    contrato de `dados_io.parse_dx`/`dados_io.parse_spectrum`: eixo
    espectral (comprimento de onda) e intensidade.

    Nao precisa de pacote opcional -- struct parsing puro (`numpy` ja e'
    dependencia base do projeto). Ver nota de adaptacao/atribuicao BSD-3
    na docstring do modulo (portado de `specio.plugins.sp`).

    Levanta `ValueError` se o arquivo nao tiver a assinatura `PEPE` (nao e'
    um `.sp` da PerkinElmer) ou nao tiver os blocos minimos de eixo/n de
    pontos/espectro."""
    with open(filepath, "rb") as fh:
        conteudo = fh.read()

    if conteudo[:4] != _SP_ASSINATURA:
        raise ValueError(
            f"{filepath}: nao reconhecido como arquivo PerkinElmer .sp "
            f"valido (assinatura 'PEPE' ausente)")

    try:
        inicio_pos_metadados = _sp_percorrer_diretorio_de_blocos(
            conteudo, _SP_TAMANHO_DESCRICAO + 4)

        meta: dict = {}
        espectro = None
        pos = inicio_pos_metadados
        while pos < len(conteudo):
            id_bloco, tamanho_bloco = _sp_info_bloco(
                conteudo[pos:pos + _SP_TAMANHO_CABECALHO_BLOCO])
            pos += _SP_TAMANHO_CABECALHO_BLOCO
            decodificador = _SP_DECODIFICADORES.get(id_bloco)
            if decodificador is not None:
                resultado = decodificador(conteudo[pos:pos + tamanho_bloco])
                if isinstance(resultado, dict):
                    meta.update(resultado)
                elif resultado is not None:
                    espectro = resultado
            pos += tamanho_bloco
    except (struct.error, IndexError, ValueError, TypeError) as e:
        # TypeError: o ramo de recuo de aninhamento portado de `specio`
        # (ver LIMITACAO HONESTA em _sp_percorrer_diretorio_de_blocos)
        # reatribui lista->escalar e estoura TypeError num arquivo
        # malformado -- sem isto o contrato "levanta ValueError" vazava.
        raise ValueError(f"{filepath}: arquivo .sp truncado ou corrompido ({e})") from e

    if espectro is None or "min_wavelength" not in meta or "n_points" not in meta:
        raise ValueError(
            f"{filepath}: blocos obrigatorios de eixo/espectro nao "
            f"encontrados no arquivo .sp")

    # Checa ANTES de alocar o eixo: `n_points` vem do arquivo (u32, ate'
    # ~4,3 bilhoes) -- um `.sp` malicioso de poucas centenas de bytes pedia
    # um `np.linspace` de ~34 GB (negacao de servico por alocacao; achado da
    # auditoria de seguranca de 2026-09-19).
    if meta["n_points"] != espectro.size:
        raise ValueError(
            f"{filepath}: n_points declarado ({meta['n_points']}) difere do "
            f"tamanho real do espectro ({espectro.size}) -- arquivo .sp "
            f"corrompido ou malformado")
    X = np.linspace(meta["min_wavelength"], meta["max_wavelength"], meta["n_points"])
    Y = np.asarray(espectro, dtype=float)
    if X.shape != Y.shape or X.size == 0:
        raise ValueError(
            f"{filepath}: eixo/intensidade inconsistentes "
            f"(x={X.shape}, y={Y.shape})")
    return X, Y


# --- Thermo OMNIC .spa ------------------------------------------------------
# Porte adaptado de `orangecontrib.spectroscopy.io.omnic.SPAReader` (projeto
# orange-spectroscopy, GPL-3.0-or-later; o proprio codigo de la' credita a
# Zack Gainsforth). Mesma licenca deste projeto, entao o porte e' permitido;
# aviso e origem em THIRD_PARTY_NOTICES.md. Mantidos o layout lido (tabela de
# secoes a partir do byte 304, cabecalho na secao 2, intensidades float32 na
# secao 3); acrescentados os portoes abaixo, que o original nao tem: assinatura,
# limites de cada secao dentro do arquivo, interferograma recusado e numero de
# pontos conferido (o original caia num eixo 0..n-1 quando nao batia).

_SPA_ASSINATURA = b"Spectral Data File"
_SPA_ASSINATURA_SERIE = b"Spectral Exte File"      # .srs (serie temporal): fora do escopo
_SPA_POS_N_SECOES = 294                            # '<h' dentro do bloco '<hhhh' do byte 288
_SPA_POS_TABELA = 304
_SPA_TAMANHO_ENTRADA = 16                          # '<hii' (chave, offset, tamanho) + 6 bytes de folga
_SPA_MAX_SECOES = 4096
_SPA_CHAVE_CABECALHO = 2
_SPA_CHAVE_INTENSIDADES = 3
#: Codigos de unidade do cabecalho (byte +8 = eixo, byte +12 = intensidade), conferidos em arquivos reais.
SPA_UNIDADES_X = {1: "cm-1", 2: "pontos (interferograma)", 3: "nm", 4: "um", 32: "cm-1 (deslocamento Raman)"}
SPA_UNIDADES_Y = {11: "reflectancia %", 12: "log(1/R)", 15: "feixe simples", 16: "transmitancia %",
                  17: "absorbancia", 20: "Kubelka-Munk", 21: "reflectancia", 22: "volts (interferograma)",
                  26: "fotoacustico", 31: "intensidade Raman"}


def _spa_secoes(conteudo: bytes, filepath: str) -> dict:
    """{chave: (offset, tamanho)} da tabela de secoes; a 1a ocorrencia de cada chave vale."""
    if len(conteudo) < _SPA_POS_TABELA:
        raise ValueError(f"{filepath}: arquivo .spa truncado ({len(conteudo)} bytes)")
    (n_secoes,) = struct.unpack("<h", conteudo[_SPA_POS_N_SECOES:_SPA_POS_N_SECOES + 2])
    if not 0 < n_secoes <= _SPA_MAX_SECOES:
        raise ValueError(f"{filepath}: numero de secoes invalido no .spa ({n_secoes})")
    fim_tabela = _SPA_POS_TABELA + _SPA_TAMANHO_ENTRADA * n_secoes
    if fim_tabela > len(conteudo):
        raise ValueError(f"{filepath}: tabela de secoes do .spa passa do fim do arquivo")
    secoes: dict = {}
    for i in range(n_secoes):
        pos = _SPA_POS_TABELA + _SPA_TAMANHO_ENTRADA * i
        chave, offset, tamanho = struct.unpack("<hii", conteudo[pos:pos + 10])
        if chave not in secoes:
            secoes[chave] = (offset, tamanho)
    return secoes


def _spa_fatia(conteudo: bytes, secoes: dict, chave: int, filepath: str) -> bytes:
    if chave not in secoes:
        raise ValueError(f"{filepath}: secao {chave} ausente no .spa (arquivo incompleto ou nao e' espectro)")
    offset, tamanho = secoes[chave]
    if offset < 0 or tamanho <= 0 or offset + tamanho > len(conteudo):
        raise ValueError(f"{filepath}: secao {chave} do .spa fora dos limites do arquivo "
                         f"(offset {offset}, tamanho {tamanho}, arquivo {len(conteudo)} bytes)")
    return conteudo[offset:offset + tamanho]


def parse_spa(filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Le um espectro Thermo OMNIC `.spa` e retorna `(X, Y)` -- mesmo contrato de `parse_sp`/`parse_spc`.

    Sem pacote opcional (struct puro). Le o espectro FINAL gravado pelo OMNIC (secao 3: absorbancia, %T,
    reflectancia, Kubelka-Munk, feixe simples, Raman...); a unidade fica no cabecalho e nao e' convertida
    aqui -- use `sinal_entrada` no config se o arquivo nao estiver em absorbancia. Eixo na ordem gravada
    no arquivo (em numero de onda, decrescente), igual aos outros leitores de instrumento.

    Recusa com `ValueError`: arquivo sem a assinatura OMNIC, serie `.srs`, interferograma (eixo em pontos,
    nao e' espectro), secao fora do arquivo, e numero de pontos do cabecalho diferente do tamanho dos dados.
    Nao le `.spg` (grupo de varios espectros) nem `.srs` (serie temporal): converta para `.spa` no OMNIC."""
    with open(filepath, "rb") as fh:
        conteudo = fh.read()
    if conteudo[:18] == _SPA_ASSINATURA_SERIE:
        raise ValueError(f"{filepath}: serie OMNIC (.srs) nao suportada; exporte cada espectro como .spa")
    if conteudo[:18] != _SPA_ASSINATURA:
        raise ValueError(f"{filepath}: nao reconhecido como espectro Thermo OMNIC .spa "
                         f"(assinatura 'Spectral Data File' ausente)")
    try:
        secoes = _spa_secoes(conteudo, filepath)
        cab = _spa_fatia(conteudo, secoes, _SPA_CHAVE_CABECALHO, filepath)
        if len(cab) < 28:
            raise ValueError(f"{filepath}: cabecalho do .spa curto demais ({len(cab)} bytes)")
        _tipo, n_pontos, unid_x, unid_y, x_ini, x_fim, _ruido = struct.unpack("<iiiifff", cab[:28])
        dados = _spa_fatia(conteudo, secoes, _SPA_CHAVE_INTENSIDADES, filepath)
    except struct.error as e:
        raise ValueError(f"{filepath}: arquivo .spa truncado ou corrompido ({e})") from e
    if unid_x == 2 or unid_y == 22:
        raise ValueError(f"{filepath}: o .spa guarda um interferograma (eixo em pontos), nao um espectro; "
                         f"no OMNIC, salve o espectro processado")
    if len(dados) % 4 or n_pontos <= 0 or n_pontos != len(dados) // 4:
        raise ValueError(f"{filepath}: numero de pontos do cabecalho ({n_pontos}) difere do tamanho dos "
                         f"dados ({len(dados) // 4} valores float32) -- .spa corrompido ou de layout desconhecido")
    if not (np.isfinite(x_ini) and np.isfinite(x_fim)) or x_ini == x_fim:
        raise ValueError(f"{filepath}: limites do eixo invalidos no .spa ({x_ini}, {x_fim})")
    Y = np.frombuffer(dados, dtype="<f4").astype(float)
    X = np.linspace(float(x_ini), float(x_fim), n_pontos)
    return X, Y


def parse_rmn_bruker(pasta: str) -> Tuple[np.ndarray, np.ndarray]:
    """Le o ESPECTRO RMN Bruker JA PROCESSADO (`pdata/<N>/1r`, gravado
    pelo proprio TopSpin apos FFT + correcao de fase) e retorna `(X, Y)`
    -- mesmo contrato de `dados_io.parse_dx`/`dados_io.parse_spectrum`:
    eixo em ppm (decrescente, convencao padrao de RMN -- nao reordenado)
    e intensidade (parte real).

    `pasta` deve apontar DIRETO para o diretorio `pdata/<N>/` (mesmo
    contrato de `nmrglue.bruker.read_pdata`) -- nao para a raiz do
    experimento nem para o diretorio que contem o `fid` bruto.

    ESCOPO DELIBERADO: le so' o espectro JA PROCESSADO pelo instrumento,
    nao o FID bruto (dominio do tempo) -- ver docstring do modulo para o
    raciocinio completo (processar o FID do zero exigiria este modulo
    implementar FFT + fase propria, fora do escopo de um leitor de
    formato).

    Levanta `ValueError` se o diretorio nao existir, nao tiver o binario
    `pdata` esperado, ou faltar algum dos parametros de eixo (`SW_p`,
    `SF`, `OFFSET` em `procs`) necessarios para construir o eixo ppm.

    Requer o pacote opcional `nmrglue` (`pip install ".[rmn]"`) -- import LAZY, so' ao chamar esta
    funcao."""
    try:
        import nmrglue as ng
    except ImportError as e:
        raise ImportError(
            "Pacote opcional 'nmrglue' nao instalado -- leitura de "
            "espectro RMN Bruker indisponivel (pip install "
            "\".[rmn]\" na pasta do clone)."
        ) from e

    try:
        dic, dados = ng.bruker.read_pdata(pasta)
    except OSError as e:
        raise ValueError(f"{pasta}: nao reconhecido como pdata Bruker valido ({e})") from e

    try:
        udic = ng.bruker.guess_udic(dic, dados)
        uc = ng.fileiobase.uc_from_udic(udic)
        X = np.asarray(uc.ppm_scale(), dtype=float)
    except (KeyError, ZeroDivisionError) as e:
        raise ValueError(
            f"{pasta}: parametros de eixo ppm ausentes/invalidos em "
            f"'procs' ({e})") from e

    Y = np.asarray(dados, dtype=float)
    if X.shape != Y.shape or X.size == 0:
        raise ValueError(
            f"{pasta}: eixo/intensidade inconsistentes "
            f"(x={X.shape}, y={Y.shape})")
    return X, Y


def _importar_rainbow():
    """Importa o `rainbow` (extra `hplc`). Sem ele, a mensagem diz o caminho certo para ESTE Python: no 3.14+
    o pacote nao tem versao publicada, entao `pip install ".[hplc]"` nao instalaria nada."""
    try:
        import rainbow as rb
    except ImportError as e:
        from guaraci import extras_opcionais as _ex
        extra = next(x for x in _ex.EXTRAS if x.modulo == "rainbow")
        raise ImportError(
            "Pacote opcional 'rainbow-api' nao instalado -- leitura de cromatograma HPLC/GC de fabricante "
            f"(pasta Agilent .D, Waters .raw) indisponivel. {_ex.texto_instalar(extra, 'PT')}."
        ) from e
    return rb


def _sem_detector(pasta: str, detector: str, diretorio) -> str:
    """Mensagem de `detector` ausente. Pasta sem NENHUM detector e' tipicamente MassHunter de alta resolucao (Q-TOF) ou
    ICP-MS da Agilent (`AcqData/MSProfile.bin`), que o `rainbow` le' por outra API e o GUARACI nao usa: dizer isso em
    vez de "disponiveis: []"."""
    disponiveis = sorted(diretorio.detectors)
    if not disponiveis:
        return (f"{pasta}: nenhum detector cromatografico (UV, MS, FID...) encontrado. Pasta de MS de alta resolucao "
                f"(MassHunter Q-TOF) ou de ICP-MS da Agilent nao e' lida pelo GUARACI; exporte o cromatograma/espectros "
                f"para CSV.")
    return f"{pasta}: detector '{detector}' nao encontrado -- disponiveis: {disponiveis}"


def parse_cromatograma_hplc(pasta: str, detector: str = "UV") -> Tuple[np.ndarray, np.ndarray]:
    """Le um diretorio de cromatograma bruto de fabricante -- Agilent
    (`.D`) ou Waters (`.raw`), formato detectado automaticamente
    pelo sufixo do diretorio (o `.dx` zipado do OpenLab nao e' aceito pelo modo `hplc`: extraia a pasta `.D`) -- e retorna `(X, Y)`: tempo de retencao
    (minutos) e intensidade de UM canal do `detector` pedido.

    `detector` seleciona o TIPO de detector (`"UV"` para UV/DAD -- o
    default e o caso de uso mais comum de HPLC --, `"FID"` para GC-FID,
    outros conforme `rainbow.DataDirectory.detectors`); se o diretorio
    tiver MAIS DE UM canal desse tipo (ex.: varios comprimentos de onda
    de UV), retorna so' o PRIMEIRO -- mesma logica de "um espectro por
    arquivo" ja' aplicada a SPC multi-subarquivo acima (ler os demais
    exigiria um contrato de retorno diferente, fora do escopo aqui).

    Levanta `ValueError` se o diretorio nao for reconhecido pelo
    `rainbow-api` (formato invalido/nao suportado) ou se o `detector`
    pedido nao existir no diretorio.

    Requer o pacote opcional `rainbow-api` (`pip install ".[hplc]"`) -- import LAZY, so' ao chamar esta
    funcao."""
    rb = _importar_rainbow()

    try:
        diretorio = rb.read(pasta)
    except Exception as e:
        raise ValueError(
            f"{pasta}: nao reconhecido como diretorio Agilent/Waters "
            f"valido ({e})") from e

    arquivos = diretorio.by_detector.get(detector)
    if not arquivos:
        raise ValueError(_sem_detector(pasta, detector, diretorio))

    arquivo = arquivos[0]
    X = np.asarray(arquivo.xlabels, dtype=float)
    Y = np.asarray(arquivo.data[:, 0], dtype=float)
    ylabels = getattr(arquivo, "ylabels", None)
    rotulos = [] if ylabels is None else list(ylabels)
    if len(arquivos) > 1 or len(rotulos) > 1:
        print(f"[INFO] {os.path.basename(os.path.normpath(pasta))}: lido {getattr(arquivo, 'name', detector)}, canal "
              f"{rotulos[0] if rotulos else 1} (de {len(rotulos) or 1} canais em {len(arquivos)} arquivo(s) {detector}). "
              f"Para outro, use cromatografia_canal.")
    if X.shape != Y.shape or X.size == 0:
        raise ValueError(
            f"{pasta}: eixo/intensidade inconsistentes "
            f"(x={X.shape}, y={Y.shape})")
    return X, Y


def _numeros_da_lista(canal: str):
    import re
    out = []
    for t in re.split(r"[,;\s]+", canal.strip()):
        if not t:
            continue
        try:
            out.append(float(t.replace(",", ".")))
        except ValueError as e:
            raise ValueError(
                f"cromatografia_canal='{canal}': use 'todos' ou uma lista de comprimentos de onda "
                f"separados por virgula (ex.: 254,280).") from e
    return out


def parse_cromatograma_hplc_canais(pasta: str, detector: str = "UV", canal: str = "todos"):
    """Le VARIOS canais de um diretorio Agilent/Waters (`rainbow-api`): devolve
    `(tempo_min, matriz, rotulos)` com `matriz` de forma (n_tempos, n_canais).

    `canal`: `"todos"` (toda coluna de todo arquivo do `detector`: um `.uv`/DAD traz um espectro por tempo, ou
    varios `.ch` de um comprimento de onda cada) ou comprimentos de onda (`"254,280"`; tolerancia 0,5 nm). Um
    comprimento que nao existe e' erro (lista os disponiveis), nunca um canal vizinho em silencio.

    Todos os canais escolhidos precisam ter o MESMO eixo de tempo (um `.uv` e varios `.ch` do mesmo detector
    tem); se diferirem e' `ValueError` -- nao se reamostra o tempo em silencio. `rotulos` = `arquivo:comprimento`."""
    rb = _importar_rainbow()
    try:
        diretorio = rb.read(pasta)
    except Exception as e:
        raise ValueError(
            f"{pasta}: nao reconhecido como diretorio Agilent/Waters "
            f"valido ({e})") from e
    arquivos = diretorio.by_detector.get(detector)
    if not arquivos:
        raise ValueError(_sem_detector(pasta, detector, diretorio))

    todos = []   # (rotulo, comprimento, tempo, sinal)
    for arq in arquivos:
        y_lab = np.atleast_1d(getattr(arq, "ylabels", np.array([0.0])))
        dados = np.asarray(arq.data, dtype=float)
        for j in range(dados.shape[1]):
            try:
                comp = float(y_lab[j])
            except (TypeError, ValueError):
                comp = float("nan")
            nome = getattr(arq, "name", "canal")
            rot = f"{nome}:{comp:g}" if np.isfinite(comp) else str(nome)
            todos.append((rot, comp, np.asarray(arq.xlabels, dtype=float), dados[:, j]))
    if str(canal).strip().lower() in ("todos", "all"):
        escolhidos = todos
    else:
        escolhidos = []
        for alvo in _numeros_da_lista(str(canal)):
            achados = [c for c in todos if np.isfinite(c[1]) and abs(c[1] - alvo) <= 0.5]
            if not achados:
                disp = ", ".join(f"{c[1]:g}" for c in todos if np.isfinite(c[1]))
                raise ValueError(f"{pasta}: comprimento de onda {alvo:g} nm ausente do detector "
                                 f"'{detector}' -- disponiveis: {disp[:300]}")
            escolhidos.append(achados[0])
    if not escolhidos:
        raise ValueError(f"{pasta}: nenhum canal lido do detector '{detector}'")
    t0 = escolhidos[0][2]
    for rot, _c, t, _y in escolhidos[1:]:
        if t.shape != t0.shape or not np.allclose(t, t0, rtol=0, atol=1e-6):
            raise ValueError(
                f"{pasta}: o canal '{rot}' tem outro eixo de tempo ({t.size} pontos) que '{escolhidos[0][0]}' "
                f"({t0.size} pontos); escolha em cromatografia_canal canais do mesmo arquivo/amostragem.")
    matriz = np.column_stack([c[3] for c in escolhidos])
    if t0.size == 0 or matriz.size == 0:
        raise ValueError(f"{pasta}: canais sem dado")
    return t0, matriz, [c[0] for c in escolhidos]
