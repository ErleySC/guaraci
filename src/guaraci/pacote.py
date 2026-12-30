# -*- coding: utf-8 -*-
"""pacote.py -- `guaraci pacote`: junta uma execucao num arquivo `.eln` e confere um `.eln` recebido.

O `.eln` e' um ZIP com uma pasta raiz e um `ro-crate-metadata.json` (RO-Crate 1.2), o formato de troca do
ELN Consortium (https://github.com/TheELNConsortium/TheELNFileFormat), lido por cadernos eletronicos.
Cada arquivo leva o SHA-256; `--conferir` recalcula todos.

Limites:
- A conferencia mostra que o conteudo bate com a lista dentro do proprio pacote. Nao prova autoria nem impede
  que alguem troque o arquivo E a lista (o pacote nao e' assinado).
- Os resultados podem conter nomes de amostra. Confira antes de compartilhar.
- Os dados brutos so' entram se o usuario apontar onde estao (`--dados`), e so' se a impressao bater com a
  gravada na execucao.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import mimetypes
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, unquote

from guaraci import procedencia

__all__ = ["criar_pacote", "conferir_pacote", "executar", "ErroPacote"]

NOME_METADADOS = "ro-crate-metadata.json"
_ESPEC_ELN = "https://purl.org/elnconsortium/eln-spec/1.2+20260923"
_PROGRAMA = "#guaraci"                # sem URL: o endereco do repositorio so' aparece nos lugares de contato
_TIPOS = {".md": "text/markdown", ".yaml": "application/yaml", ".yml": "application/yaml",
          ".joblib": "application/octet-stream", ".json": "application/json", ".csv": "text/csv"}


class ErroPacote(ValueError):
    """Entrada que nao permite montar ou conferir o pacote."""


def _tipo(nome: str) -> str:
    return _TIPOS.get(Path(nome).suffix.lower()) or mimetypes.guess_type(nome)[0] or "application/octet-stream"


def _iri(nome: str) -> str:
    """Caminho relativo como identificador JSON-LD (espaco e acento escapados)."""
    return "./" + quote(nome, safe="/")


def _arquivos_da_execucao(pasta: Path, destino: Path) -> List[Tuple[str, Path]]:
    achados = []
    for raiz, dirs, nomes in os.walk(pasta):
        dirs.sort()
        for nome in sorted(nomes):
            caminho = Path(raiz) / nome
            if caminho.resolve() != destino and caminho.suffix.lower() != ".eln" and not caminho.is_symlink():
                achados.append((caminho.relative_to(pasta).as_posix(), caminho))
    return achados


def _dados_conferidos(registro: Optional[Dict[str, Any]], dados: str) -> List[Tuple[str, Path]]:
    """Os arquivos de `dados` que batem com a impressao gravada; qualquer divergencia recusa o pacote."""
    if not registro or not registro.get("arquivos"):
        raise ErroPacote("esta execucao nao tem procedencia_entrada.json com arquivos; nao da' para provar que "
                         "os dados apontados sao os que foram usados. Rode de novo ou empacote sem --dados.")
    base = Path(dados)
    esperados = [a for a in registro["arquivos"] if a["papel"] == "dados"]
    if base.is_file():
        candidatos = {esperados[0]["nome"]: base} if len(esperados) == 1 else {}
    else:
        candidatos = {a["nome"]: base / a["nome"] for a in esperados}
    ruins = [a["nome"] for a in esperados
             if not candidatos.get(a["nome"], Path("/inexistente")).is_file()
             or procedencia.sha256_de_arquivo(candidatos[a["nome"]]) != a["sha256"]]
    if ruins or not esperados:
        raise ErroPacote(f"--dados nao bate com o que a execucao usou ({len(ruins)} de {len(esperados)} arquivo(s) "
                         f"ausente(s) ou diferente(s): {', '.join(ruins[:5])}). Aponte os dados originais.")
    return [(f"dados_de_entrada/{n}", p) for n, p in sorted(candidatos.items())]


def criar_pacote(pasta: str, destino: str = "", dados: str = "") -> str:
    """Monta o `.eln` de uma pasta de execucao e devolve o caminho. Nao sobrescreve."""
    origem = Path(pasta)
    if not origem.is_dir():
        raise ErroPacote(f"pasta de execucao nao encontrada: {pasta}")
    saida = Path(destino) if destino else origem.resolve().parent / f"{origem.resolve().name}.eln"
    if saida.suffix.lower() != ".eln":
        saida = saida.with_name(saida.name + ".eln")
    if saida.exists():
        raise ErroPacote(f"ja' existe: {saida}. Escolha outro nome com --saida.")
    arquivos = _arquivos_da_execucao(origem, saida.resolve())
    if not arquivos:
        raise ErroPacote(f"pasta vazia: {pasta}")
    registro = None
    reg_arq = origem / procedencia.NOME_REGISTRO
    if reg_arq.is_file():
        registro = json.loads(reg_arq.read_text(encoding="utf-8"))
    if dados:
        arquivos += _dados_conferidos(registro, dados)

    from guaraci import __version__
    from guaraci.versao_build import texto_commit
    agora = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
    nos: List[Dict[str, Any]] = []
    for nome, caminho in arquivos:
        nos.append({"@id": _iri(nome), "@type": "File", "name": Path(nome).name,
                    "encodingFormat": _tipo(nome), "contentSize": str(caminho.stat().st_size),
                    "sha256": procedencia.sha256_de_arquivo(caminho)})
    propriedades = [("versao", "Versao do GUARACI", f"{__version__} {texto_commit('PT')}".strip())]
    if registro and registro.get("conjunto_sha256"):
        propriedades.append(("entrada_sha256", "SHA-256 do conjunto de entrada", registro["conjunto_sha256"]))
    raiz = {"@id": "./", "@type": "Dataset", "conformsTo": {"@id": _ESPEC_ELN},
            "name": origem.resolve().name, "datePublished": agora,
            "description": "Execucao do GUARACI (quimiometria). Cada arquivo leva o SHA-256.",
            "license": {"@id": "#sem-licenca"}, "hasPart": [{"@id": n["@id"]} for n in nos],
            "variableMeasured": [{"@id": f"#{p[0]}"} for p in propriedades]}
    grafo = [
        {"@id": NOME_METADADOS, "@type": "CreativeWork", "about": {"@id": "./"},
         "conformsTo": {"@id": "https://w3id.org/ro/crate/1.2"}, "dateCreated": agora,
         "sdPublisher": {"@id": _PROGRAMA}},
        raiz,
        {"@id": _PROGRAMA, "@type": "Organization", "name": "GUARACI"},
        {"@id": "#sem-licenca", "@type": "CreativeWork", "name": "Sem licenca declarada",
         "description": "O dono dos dados nao declarou licenca de reuso."},
        *[{"@id": f"#{i}", "@type": "PropertyValue", "propertyID": i, "name": n, "value": v}
          for i, n, v in propriedades],
        *nos,
    ]
    metadados = json.dumps({"@context": "https://w3id.org/ro/crate/1.2/context", "@graph": grafo},
                           ensure_ascii=False, indent=2)
    pasta_raiz = saida.stem
    parcial = saida.with_name(saida.name + ".parcial")
    try:
        with zipfile.ZipFile(parcial, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(f"{pasta_raiz}/{NOME_METADADOS}", metadados)
            for nome, caminho in arquivos:
                z.write(caminho, f"{pasta_raiz}/{nome}")
        os.replace(parcial, saida)
    finally:
        if parcial.exists():
            parcial.unlink()
    return str(saida)


def conferir_pacote(arquivo: str) -> Dict[str, List[str]]:
    """Recalcula o SHA-256 de cada arquivo sem extrair nada. Devolve os nomes em `iguais`, `diferentes`,
    `ausentes` (listado e nao esta) e `sobrando` (esta e nao listado)."""
    try:
        z = zipfile.ZipFile(arquivo)
    except (OSError, zipfile.BadZipFile) as e:
        raise ErroPacote(f"nao consegui abrir como .eln (ZIP): {e}") from e
    with z:
        nomes = [n for n in z.namelist() if not n.endswith("/")]
        meta = [n for n in nomes if n.count("/") == 1 and n.endswith("/" + NOME_METADADOS)]
        raizes = {n.split("/", 1)[0] for n in nomes}
        if len(meta) != 1 or len(raizes) != 1:
            raise ErroPacote("nao e' um .eln: precisa de uma unica pasta raiz com ro-crate-metadata.json.")
        prefixo = meta[0].rsplit("/", 1)[0] + "/"
        try:
            grafo = json.loads(z.read(meta[0]).decode("utf-8"))["@graph"]
        except (ValueError, KeyError, TypeError) as e:
            raise ErroPacote(f"ro-crate-metadata.json ilegivel: {e}") from e
        res: Dict[str, List[str]] = {"iguais": [], "diferentes": [], "ausentes": [], "sem_impressao": [],
                                     "sobrando": []}
        listados = set()
        for no in grafo:
            tipos = no.get("@type")
            if "File" not in (tipos if isinstance(tipos, list) else [tipos]):
                continue
            ident = str(no.get("@id", ""))
            nome = unquote(ident[2:] if ident.startswith("./") else ident)
            listados.add(prefixo + nome)
            if prefixo + nome not in nomes:
                res["ausentes"].append(nome)
                continue
            if not no.get("sha256"):
                res["sem_impressao"].append(nome)
                continue
            h = hashlib.sha256()
            with z.open(prefixo + nome) as f:
                for bloco in iter(lambda: f.read(1 << 20), b""):
                    h.update(bloco)
            res["iguais" if h.hexdigest() == str(no["sha256"]).lower() else "diferentes"].append(nome)
        fora = {meta[0], meta[0] + ".minisig"}
        res["sobrando"] = [n[len(prefixo):] for n in nomes if n not in listados and n not in fora]
    return res


def _pt(pt: str, en: str) -> str:
    from guaraci.idioma_relatorio import idioma
    return en if idioma() == "en" else pt


def executar(args: Sequence[str]) -> int:
    """`guaraci pacote`: 0 certo, 1 conferencia reprovada, 2 erro de uso ou de entrada."""
    p = argparse.ArgumentParser(prog="guaraci pacote", exit_on_error=False,
                                description=_pt("Junta uma execucao num arquivo .eln, ou confere um .eln.",
                                                "Bundles a run into an .eln file, or checks an .eln."))
    p.add_argument("pasta", nargs="?", help=_pt("pasta da execucao", "run folder"))
    p.add_argument("--saida", default="", help=_pt("nome do .eln", ".eln file name"))
    p.add_argument("--dados", default="", help=_pt("dados originais (arquivo ou pasta) para incluir",
                                                   "original data (file or folder) to include"))
    p.add_argument("--conferir", default="", metavar="ARQUIVO.eln", help=_pt("confere um pacote", "checks a bundle"))
    try:
        a = p.parse_args(list(args))
    except (argparse.ArgumentError, SystemExit) as e:
        if isinstance(e, SystemExit):
            return int(e.code or 0)
        print(f"guaraci pacote: {e}", file=sys.stderr)
        return 2
    try:
        if a.conferir:
            return _relatar(conferir_pacote(a.conferir))
        if not a.pasta:
            p.print_help()
            return 2
        caminho = criar_pacote(a.pasta, a.saida, a.dados)
    except (ErroPacote, OSError) as e:
        print(_pt(f"Erro: {e}", f"Error: {e}"), file=sys.stderr)
        return 2
    print(_pt(f"Pacote gravado: {caminho}", f"Bundle written: {caminho}"))
    print(_pt("Antes de compartilhar: ele leva tudo o que a pasta da execucao tem, inclusive nomes de amostra"
              " e o modelo treinado." + ("" if a.dados else " Os dados brutos NAO entraram (use --dados)."),
              "Before sharing: it holds everything in the run folder, including sample names and the trained"
              " model." + ("" if a.dados else " The raw data is NOT in it (use --dados).")))
    return 0


def _relatar(res: Dict[str, List[str]]) -> int:
    print(_pt(f"{len(res['iguais'])} arquivo(s) conferem.", f"{len(res['iguais'])} file(s) match."))
    rotulos = (("diferentes", "DIFERENTE", "DIFFERENT"), ("ausentes", "AUSENTE", "MISSING"),
               ("sem_impressao", "SEM IMPRESSAO", "NO CHECKSUM"), ("sobrando", "NAO LISTADO", "NOT LISTED"))
    ruim = False
    for chave, pt, en in rotulos:
        for nome in res[chave]:
            print(f"  {_pt(pt, en)}: {nome}")
            ruim = True
    if not res["iguais"]:
        ruim = True
    print(_pt("REPROVADO: o pacote nao bate com a propria lista.", "FAILED: the bundle does not match its own list.")
          if ruim else
          _pt("OK. Isto mostra que o conteudo bate com a lista do pacote, nao quem o produziu (nao ha assinatura).",
              "OK. This shows the content matches the bundle's list, not who produced it (there is no signature)."))
    return 1 if ruim else 0
