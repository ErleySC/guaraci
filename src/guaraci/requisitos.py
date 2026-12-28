"""O que a leitura e o objetivo escolhidos exigem ANTES de rodar, e o modelo do arquivo de grupos.

Usado pela tela Dados e pelo checklist do terminal: o usuario ve o requisito antes, nao so' na recusa do pre-voo."""
from __future__ import annotations

from guaraci import planilha_segura as _ps

import csv
import glob
import os
from typing import Any, List, Optional, Tuple

from guaraci.assistente_regras import _MODOS_UM_ARQUIVO_POR_MEDIDA
from guaraci.modos_analise import EXPLORATORIO, QUANTIFICACAO, resolve_objective

__all__ = ["requisitos", "listar_medidas", "gravar_modelo_de_grupos", "precisa_de_grupos"]

_EXTENSOES = {"spc": (".spc",), "sp": (".sp",), "spa": (".spa",), "gcms": (".cdf",), "eem": (".dat",), "dx": (".dx",)}
_MODOS_DE_PASTA = ("rmn", "hplc")


def precisa_de_grupos(cfg: Any) -> bool:
    """A leitura atual aceita (ou exige) o arquivo de grupos?"""
    return str(getattr(cfg, "mode", "")) in _MODOS_UM_ARQUIVO_POR_MEDIDA + ("dx",)


def listar_medidas(cfg: Any) -> List[str]:
    """Nomes que o arquivo de grupos tem de citar (arquivo sem extensao; pasta em RMN e HPLC), sem ler os dados."""
    modo, raiz = str(getattr(cfg, "mode", "")), str(getattr(cfg, "input_folder", "") or "")
    if not precisa_de_grupos(cfg) or not os.path.isdir(raiz):
        return []
    achados = glob.glob(os.path.join(raiz, "**", "*"), recursive=True)
    if modo in _MODOS_DE_PASTA:
        from guaraci.leitores_avancados import _eh_pasta_hplc, _eh_pasta_rmn
        eh = _eh_pasta_rmn if modo == "rmn" else _eh_pasta_hplc
        nomes = [os.path.basename(p) for p in achados if os.path.isdir(p) and eh(p)]
    else:
        ext = _EXTENSOES.get(modo)      # opus: sem extensao fixa, todo arquivo e' candidato
        nomes = [os.path.splitext(os.path.basename(p))[0] for p in achados
                 if os.path.isfile(p) and (ext is None or p.lower().endswith(ext))]
    return sorted(set(nomes))


def _nomes_repetidos(cfg: Any) -> List[str]:
    """Mesmo nome em pastas diferentes: o arquivo de grupos so' tem o nome, e juntaria medidas que nao sao a mesma."""
    raiz = str(getattr(cfg, "input_folder", "") or "")
    vistos: dict = {}
    for p in glob.glob(os.path.join(raiz, "**", "*"), recursive=True):
        nome = os.path.basename(p) if os.path.isdir(p) else os.path.splitext(os.path.basename(p))[0]
        vistos[nome] = vistos.get(nome, 0) + 1
    return [n for n in listar_medidas(cfg) if vistos.get(n, 0) > 1]


def gravar_modelo_de_grupos(cfg: Any, destino: str, sem_replicas: bool = False) -> int:
    """CSV `arquivo,amostra` com uma linha por medida. `sem_replicas` repete o nome (cada medida e' uma amostra);
    senao a coluna `amostra` sai VAZIA, e o programa recusa o arquivo ate' ser preenchida (nunca adivinha)."""
    nomes = listar_medidas(cfg)
    if not nomes:
        raise ValueError("nenhuma medida encontrada na pasta de dados / no measurement found in the data folder")
    repetidos = _nomes_repetidos(cfg)
    if repetidos:
        ex = ", ".join(repetidos[:5])
        raise ValueError(f"nomes repetidos em pastas diferentes ({ex}): renomeie os arquivos antes / "
                         f"names repeated across folders ({ex}): rename the files first")
    with open(destino, "x", encoding="utf-8", newline="") as f:     # "x": nunca apaga um arquivo ja preenchido
        w = csv.writer(f)
        w.writerow(["arquivo", "amostra"])
        w.writerows(_ps.linha([n, n if sem_replicas else ""]) for n in nomes)
    return len(nomes)


def requisitos(cfg: Any, lang: str = "PT") -> List[Tuple[Optional[bool], str]]:
    """[(estado, texto)]: True atendido, False falta, None recomendacao ou limite a saber."""
    def t(pt: str, en: str) -> str:
        return en if str(lang).upper() == "EN" else pt
    modo = str(getattr(cfg, "mode", ""))
    objetivo = resolve_objective(cfg)
    if objetivo == EXPLORATORIO:
        return [(None, t("Exploratorio: so' PCA, sem validacao. Arquivo de grupos nao e' exigido.",
                         "Exploratory: PCA only, no validation. No groups file needed."))]
    itens: List[Tuple[Optional[bool], str]] = []
    tem_arquivo = bool(getattr(cfg, "group_file", None))
    if modo in _MODOS_UM_ARQUIVO_POR_MEDIDA:
        itens.append((True, t("Arquivo de grupos informado.", "Groups file given.")) if tem_arquivo else
                     (False, t(f"EXIGIDO: arquivo de grupos (a leitura '{modo}' nao diz quais arquivos sao replicas). "
                               "Tela Dados > 'Grupos de replicas'.",
                               f"REQUIRED: groups file ('{modo}' files do not say which are replicates). "
                               "Data screen > 'Replicate groups'.")))
    elif modo == "dx" and not tem_arquivo:
        itens.append((None, t("Grupos: vem do ##TITLE= no padrao do projeto. Sem esse padrao o arquivo de grupos e' "
                              "EXIGIDO (tela Dados > 'Grupos de replicas').",
                              "Groups: read from ##TITLE= in the project pattern. Without it the groups file is "
                              "REQUIRED (Data screen > 'Replicate groups').")))
    elif modo in ("csv", "multielementar") and not (tem_arquivo or getattr(cfg, "group_column", None)):
        itens.append((False, t("EXIGIDO: coluna da amostra fisica (coluna_grupo), na tela Dados.",
                               "REQUIRED: physical sample column (coluna_grupo), on the Data screen.")))
    if objetivo == QUANTIFICACAO:
        itens.append((None, t("O erro de teste so' e' publicavel com 10 ou mais espectros de teste e R²cv de 0,5 ou mais. "
                              "O programa conta espectros: com 3 replicas, 10 espectros podem ser so' 4 amostras.",
                              "The test error is publishable only with 10+ test spectra and R²cv of 0.5 or more. "
                              "The program counts spectra: with 3 replicates, 10 spectra may be only 4 samples.")))
        if not getattr(cfg, "erro_referencia", 0.0):
            itens.append((None, t("Para o LOD/LOQ completo informe o erro do metodo de referencia (campo "
                                  "erro_referencia); sem ele entra o erro de calibracao.",
                                  "For the full LOD/LOQ give the reference method error (field erro_referencia); "
                                  "without it the calibration error is used.")))
    else:
        itens.append((None, t("Cada classe precisa de 2 ou mais amostras fisicas; com so' 2, ela nao entra no teste.",
                              "Each class needs 2+ physical samples; with only 2 it is not tested.")))
    if modo in ("rmn", "hplc", "gcms", "eem"):
        itens.append((None, t("A faixa padrao e' de NIR: confira faixa minima e maxima para o seu eixo.",
                              "The default range is for NIR: check the minimum and maximum for your axis.")))
    return itens
