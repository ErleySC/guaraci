# -*- coding: utf-8 -*-
"""tela_formulario.py -- campos das telas-formulario do terminal (a logica, sem desenho).

Antes, as telas que pedem caminhos e valores (planejamento de coleta, comparar grupos, relatorios, pares...) mostravam
so' uma pergunta solta: o usuario nao via o que mais a tela aceita nem podia voltar a um campo ja' respondido. Agora
elas listam os campos numerados, com o valor atual e o exemplo, como as telas de configuracao; o numero edita o
campo e a acao (numerada, depois dos campos) roda.

Este modulo guarda so' o que independe do terminal: o que e' um campo, como um texto digitado vira valor (e a
mensagem quando nao serve), quais campos obrigatorios faltam e como o valor aparece na tabela. O desenho e o laco de
teclas ficam em `guaraci.py` (`_formulario`).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["Campo", "Escolha", "converter", "faltando", "visiveis", "texto_valor", "valores_iniciais"]

#: (valor, rotulo PT, rotulo EN) de uma opcao de campo do tipo `escolha`.
Escolha = Tuple[str, str, str]

#: tipos: texto livre, pasta, arquivo, arquivo ou pasta, numero real, inteiro, escolha entre opcoes, sim/nao, lista separada por virgula.
TIPOS = ("texto", "pasta", "arquivo", "arquivo_ou_pasta", "numero", "inteiro", "escolha", "simnao", "lista")


@dataclass(frozen=True)
class Campo:
    chave: str
    rotulo: Tuple[str, str]                        # (PT, EN)
    tipo: str = "texto"
    padrao: Any = ""
    exemplo: str = ""
    escolhas: Tuple[Escolha, ...] = ()
    obrigatorio: bool = False
    ajuda: Tuple[str, str] = ("", "")              # o que o campo faz (painel do ?N)
    existe: bool = True                            # pasta/arquivo: precisa existir (False = pode ser nome novo)
    minimo: Optional[float] = None
    maximo: Optional[float] = None
    visivel: Optional[Callable[[Mapping[str, Any]], bool]] = None   # depende de outros campos
    aceita_pasta: bool = False                     # arquivo: uma pasta existente tambem vale

    def __post_init__(self) -> None:
        if self.tipo not in TIPOS:
            raise ValueError(f"tipo de campo desconhecido: {self.tipo}")
        if self.tipo == "escolha" and not self.escolhas:
            raise ValueError(f"campo {self.chave}: tipo escolha precisa de escolhas")


def visiveis(campos: Sequence[Campo], valores: Mapping[str, Any]) -> List[Campo]:
    """Os campos que se aplicam ao que ja' foi preenchido (ex.: o valor do alvo depende do alvo escolhido)."""
    return [c for c in campos if c.visivel is None or c.visivel(valores)]


def valores_iniciais(campos: Sequence[Campo], anteriores: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Valores de partida: o que ja' foi respondido nesta sessao, senao o padrao do campo."""
    out: Dict[str, Any] = {}
    for c in campos:
        if anteriores is not None and c.chave in anteriores:
            out[c.chave] = anteriores[c.chave]
        else:
            out[c.chave] = c.padrao
    return out


def _vazio(valor: Any) -> bool:
    return valor is None or (isinstance(valor, str) and not valor.strip()) or (isinstance(valor, (list, tuple)) and not valor)


def faltando(campos: Sequence[Campo], valores: Mapping[str, Any]) -> List[Campo]:
    """Campos obrigatorios (e visiveis) ainda sem valor, na ordem da tela."""
    return [c for c in visiveis(campos, valores) if c.obrigatorio and _vazio(valores.get(c.chave))]


def converter(campo: Campo, bruto: str, en: bool = False) -> Tuple[bool, Any, str]:
    """Texto digitado -> (ok, valor, mensagem de erro). Texto vazio e' tratado por quem chama (manter o valor atual)."""
    s = (bruto or "").strip().strip('"').strip("'")
    t = campo.tipo
    if t == "texto":
        return True, s, ""
    if t == "pasta":
        if campo.existe and not os.path.isdir(s):
            return False, None, ("Folder not found: " if en else "Pasta nao encontrada: ") + s
        return True, s, ""
    if t == "arquivo":
        if campo.existe and not (os.path.isfile(s) or (campo.aceita_pasta and os.path.isdir(s))):
            return False, None, ("File not found: " if en else "Arquivo nao encontrado: ") + s
        return True, s, ""
    if t == "arquivo_ou_pasta":
        if campo.existe and not os.path.exists(s):
            return False, None, ("File not found (file or folder): " if en else "Arquivo nao encontrado (arquivo ou pasta): ") + s
        return True, s, ""
    if t in ("numero", "inteiro"):
        try:
            v: Any = float(s.replace(",", "."))
            if t == "inteiro":
                if v != int(v):
                    raise ValueError
                v = int(v)
        except ValueError:
            return False, None, ("Invalid number: " if en else "Numero invalido: ") + s
        if campo.minimo is not None and v < campo.minimo:
            return False, None, (f"Must be at least {campo.minimo:g}" if en else f"Precisa ser pelo menos {campo.minimo:g}")
        if campo.maximo is not None and v > campo.maximo:
            return False, None, (f"Must be at most {campo.maximo:g}" if en else f"Precisa ser no maximo {campo.maximo:g}")
        return True, v, ""
    if t == "simnao":
        baixo = s.lower()
        if baixo in ("s", "sim", "y", "yes", "1", "true", "t"):
            return True, True, ""
        if baixo in ("n", "nao", "no", "0", "false", "f"):
            return True, False, ""
        return False, None, ("Answer y or n" if en else "Responda s ou n")
    if t == "lista":
        itens = [x.strip() for x in s.split(",") if x.strip()]
        return True, itens, ""
    if t == "escolha":
        validos = {v for v, _p, _e in campo.escolhas}
        if s in validos:
            return True, s, ""
        if s.isdigit() and 1 <= int(s) <= len(campo.escolhas):       # numero da opcao na lista
            return True, campo.escolhas[int(s) - 1][0], ""
        for v, p, e in campo.escolhas:                                # ou o inicio do rotulo
            if s and s.lower() in (v.lower(), p.lower(), e.lower()):
                return True, v, ""
        return False, None, ("Pick one of the options" if en else "Escolha uma das opcoes")
    return False, None, "tipo desconhecido"


def texto_valor(campo: Campo, valor: Any, en: bool = False) -> str:
    """Como o valor aparece na coluna da tabela ('—' quando vazio)."""
    if _vazio(valor) and valor is not False:
        return "—"
    if campo.tipo == "simnao":
        return ("Yes" if en else "Sim") if valor else ("No" if en else "Nao")
    if campo.tipo == "escolha":
        for v, p, e in campo.escolhas:
            if v == valor:
                return e if en else p
    if campo.tipo == "lista" and isinstance(valor, (list, tuple)):
        return ", ".join(str(x) for x in valor)
    return str(valor)
