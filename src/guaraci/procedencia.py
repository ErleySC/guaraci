# -*- coding: utf-8 -*-
"""procedencia.py -- impressao SHA-256 dos arquivos de dados que entraram numa execucao.

Tira a impressao ANTES de a execucao comecar e grava `procedencia_entrada.json` na pasta de resultados,
com uma secao no model card. Serve para responder depois "este resultado saiu deste arquivo?".

Limites (tambem gravados no proprio registro):
- Em modo de pasta entram TODOS os arquivos da pasta, inclusive os que o leitor pulou (ver
  ARQUIVOS_IGNORADOS.txt). O registro diz o que estava la, nao o que foi usado no calculo.
- A impressao prova que o conteudo e' o mesmo, nao quem o mediu nem quando, e nao impede que alguem edite o
  proprio registro.
- So' e' gravada pelas interfaces (terminal e web). Quem chama `pipeline.executar` pela API Python pode usar
  `tirar_impressao` e `gravar_procedencia` diretamente.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

NOME_REGISTRO = "procedencia_entrada.json"
_BLOCO = 1 << 20
_MODOS_DE_ARQUIVO = ("csv", "multielementar")


def sha256_de_arquivo(caminho: Path) -> str:
    """SHA-256 lido em blocos (cubos de imagem nao cabem folgados na memoria)."""
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(_BLOCO), b""):
            h.update(bloco)
    return h.hexdigest()


def _da_pasta(pasta: str, ignorar: Tuple[str, ...]) -> List[Tuple[str, Path]]:
    base = Path(pasta)
    fora = [Path(p).resolve() for p in ignorar if p]
    achados = []
    for raiz, dirs, arquivos in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".")
                         and (Path(raiz) / d).resolve() not in fora)
        for nome in sorted(arquivos):
            if not nome.startswith("."):
                caminho = Path(raiz) / nome
                achados.append((caminho.relative_to(base).as_posix(), caminho))
    return achados


def _entradas(cfg: Any) -> List[Tuple[str, str, Path]]:
    """(papel, nome relativo, caminho) de cada arquivo de entrada declarado na configuracao."""
    modo = str(getattr(cfg, "mode", "") or "")
    if modo == "sintetico":
        return []
    saida = str(getattr(cfg, "output_root_folder", "") or "")
    itens: List[Tuple[str, str, Path]] = []
    if modo in _MODOS_DE_ARQUIVO:
        csv = str(getattr(cfg, "csv_file", "") or "")
        if csv and os.path.isfile(csv):
            itens.append(("dados", os.path.basename(csv), Path(csv)))
    else:
        attr = "hsi_dataset_folder" if modo == "hsi" else "input_folder"
        pasta = str(getattr(cfg, attr, "") or "")
        if pasta and os.path.isdir(pasta):
            itens += [("dados", n, p) for n, p in _da_pasta(pasta, (saida,))]
    grupos = str(getattr(cfg, "group_file", "") or "")
    if grupos and os.path.isfile(grupos):
        itens.append(("grupos", os.path.basename(grupos), Path(grupos)))
    return itens


def tirar_impressao(cfg: Any) -> Dict[str, Any]:
    """Impressao de cada arquivo de entrada e uma impressao do conjunto (independe da ordem de leitura)."""
    arquivos = []
    for papel, nome, caminho in _entradas(cfg):
        try:
            arquivos.append({"papel": papel, "nome": nome, "bytes": caminho.stat().st_size,
                             "sha256": sha256_de_arquivo(caminho)})
        except OSError as e:
            arquivos.append({"papel": papel, "nome": nome, "bytes": None, "sha256": None,
                             "erro": type(e).__name__})
    arquivos.sort(key=lambda a: (a["papel"], a["nome"]))
    conjunto = "".join(f"{a['sha256']}  {a['papel']}/{a['nome']}\n" for a in arquivos)
    return {
        "modo": str(getattr(cfg, "mode", "") or ""),
        "arquivos": arquivos,
        "conjunto_sha256": hashlib.sha256(conjunto.encode("utf-8")).hexdigest() if arquivos else None,
    }


def _secao_do_card(registro: Dict[str, Any]) -> str:
    n = len(registro["arquivos"])
    linhas = ["", "## PROCEDENCIA DA ENTRADA / INPUT PROVENANCE", ""]
    if not n:
        linhas.append("Nenhum arquivo de entrada (dados sinteticos ou nao localizados). / "
                      "No input file (synthetic data or not found).")
    else:
        linhas += [f"- Arquivos / Files: {n}",
                   f"- SHA-256 do conjunto / of the set: `{registro['conjunto_sha256']}`",
                   f"- Um por um / One by one: `{NOME_REGISTRO}`"]
        if registro.get("mudou_durante_a_execucao"):
            linhas += ["", "**Os dados MUDARAM durante a execucao; nao ha' como saber qual versao gerou os "
                           "numeros. Rode de novo. / The data CHANGED during the run; there is no way to tell "
                           "which version produced the numbers. Run again.**"]
    return "\n".join(linhas) + "\n"


def gravar_procedencia(cfg: Any, registro: Dict[str, Any]) -> str:
    """Grava o registro na pasta de resultados e acrescenta a secao ao model card. Devolve o caminho
    gravado, ou "" se a execucao nao deixou pasta de resultados."""
    pasta = str(getattr(cfg, "output_folder", "") or "")
    if not pasta or not os.path.isdir(pasta):
        return ""
    registro = dict(registro)
    registro["mudou_durante_a_execucao"] = (
        tirar_impressao(cfg)["conjunto_sha256"] != registro["conjunto_sha256"])
    destino = os.path.join(pasta, NOME_REGISTRO)
    with open(destino, "w", encoding="utf-8") as f:
        json.dump(registro, f, ensure_ascii=False, indent=2)
    for raiz, _dirs, nomes in os.walk(pasta):
        if "model_card.md" in nomes:
            with open(os.path.join(raiz, "model_card.md"), "a", encoding="utf-8") as f:
                f.write(_secao_do_card(registro))
    return destino


def executar_registrando(executar: Any, cfg: Any) -> Any:
    """Roda `executar(cfg)` entre a impressao da entrada e a gravacao dela. Falha no registro avisa e nao
    derruba nem altera a execucao; execucao que falha nao ganha registro."""
    try:
        antes = tirar_impressao(cfg)
    except Exception as e:  # noqa: BLE001 -- registro e' complemento
        print(f"  [AVISO] impressao dos dados de entrada nao gerada / input fingerprint not created: {e}")
        return executar(cfg)
    res = executar(cfg)
    try:
        gravar_procedencia(cfg, antes)
    except Exception as e:  # noqa: BLE001 -- idem
        print(f"  [AVISO] procedencia da entrada nao gravada / input provenance not saved: {e}")
    return res
