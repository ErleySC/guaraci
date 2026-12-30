"""coleta_avisos.py -- guarda os avisos que uma rodada emite, para nao se perderem quando a tela fecha.

`coletar()` escuta, so' durante a rodada, o log do GUARACI (avisos, alertas e auditoria) e os `warnings` do Python;
`gravar()` poe a lista em <rodada>/Relatorios/avisos_execucao.json, que a pre-interpretacao le e explica. Nao muda
nenhum calculo nem o que aparece na tela. Fora do nucleo congelado.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import warnings
from typing import Any, Dict, Iterator, List

__all__ = ["NOME_ARQUIVO", "coletar", "gravar", "ler"]

NOME_ARQUIVO = "avisos_execucao.json"
_MARCAS = re.compile(r"\[(AVISO|ALERTA|AUDITORIA|CRITICO|WARNING|PROTOTIPO|AUTO-AJUSTE[^\]]*|!)\]")


class _Coletor(logging.Handler):
    def __init__(self, destino: List[str]) -> None:
        super().__init__(level=logging.DEBUG)
        self.destino = destino

    def emit(self, record: logging.LogRecord) -> None:
        try:
            texto = record.getMessage().strip()
            if texto and (record.levelno >= logging.WARNING or _MARCAS.search(texto)):
                self.destino.append(texto)
        except Exception:  # noqa: BLE001 -- coleta e' complemento: nunca derruba a rodada
            self.handleError(record)


@contextlib.contextmanager
def coletar() -> Iterator[List[str]]:
    """Lista que vai sendo preenchida com os avisos emitidos dentro do bloco."""
    avisos: List[str] = []
    logger, coletor = logging.getLogger("guaraci"), _Coletor(avisos)
    original = warnings.showwarning

    def _mostrar(message: Any, category: Any, filename: str, lineno: int, file: Any = None, line: Any = None) -> None:
        if not issubclass(category, (DeprecationWarning, PendingDeprecationWarning, FutureWarning)):
            avisos.append(str(message).strip())
        original(message, category, filename, lineno, file, line)

    logger.addHandler(coletor)
    warnings.showwarning = _mostrar
    try:
        yield avisos
    finally:
        warnings.showwarning = original
        logger.removeHandler(coletor)


def gravar(pasta: str, avisos: List[str]) -> None:
    """Grava os avisos (sem repeticao, na ordem em que sairam) na pasta da rodada. Falha nunca derruba nada."""
    try:
        if not pasta or not os.path.isdir(pasta):
            return
        from guaraci.config import NOME_RELATORIOS, pasta_execucao
        rel = pasta_execucao(pasta, NOME_RELATORIOS)
        os.makedirs(rel, exist_ok=True)
        unicos = list(dict.fromkeys(a for a in avisos if a))
        with open(os.path.join(rel, NOME_ARQUIVO), "w", encoding="utf-8") as fh:
            json.dump({"avisos": unicos}, fh, ensure_ascii=False, indent=1)
    except Exception:  # noqa: BLE001 -- complemento da rodada
        logging.getLogger(__name__).debug("avisos da rodada nao gravados", exc_info=True)


def ler(pasta_relatorios: str) -> List[str]:
    try:
        with open(os.path.join(pasta_relatorios, NOME_ARQUIVO), encoding="utf-8") as fh:
            dados: Dict[str, Any] = json.load(fh)
        return [str(a) for a in dados.get("avisos") or []]
    except (OSError, json.JSONDecodeError, AttributeError):
        return []
