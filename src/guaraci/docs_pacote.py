"""Documentos que o programa cita em texto mostrado ao usuario, entregues DENTRO do pacote.

O programa instalado (wheel) nao tem `docs/` nem `MANUAL.md` ao lado: tudo que a CLI, o assistente e a
ajuda apontam precisa existir aqui. Os arquivos de `dados_docs/` sao COPIAS geradas por
`scripts/gerar_docs_pacote.py` (nunca editar a mao; `--verificar` falha se estiverem defasados).

Uso pela CLI: sem argumento lista os topicos; com topico ou numero de secao mostra o texto.
"""
from __future__ import annotations

import re
from importlib import resources
from typing import Dict, Optional

__all__ = ["TOPICOS", "ler", "secao_do_manual", "lista", "resumo", "caminho"]

#: topico -> (arquivo no pacote, descricao curta)
TOPICOS: Dict[str, tuple] = {
    "manual": ("manual.md", "Manual completo do programa"),
    "seguranca": ("seguranca.md", "Politica de seguranca e carregamento de modelos"),
    "limitacoes": ("limitacoes.md", "Limitacoes conhecidas, com a evidencia de cada uma"),
    "suporte": ("suporte.md", "Onde perguntar e como reportar erro"),
    "privacidade": ("privacidade.md", "Aviso de privacidade do demonstrativo hospedado (rascunho)"),
    "termos": ("termos_de_uso.md", "Termos de uso do demonstrativo hospedado (rascunho)"),
}

_TITULO = re.compile(r"^(#{2,4})\s+(\S+)\s")


def _arquivo(topico: str, idioma: str = "PT"):
    """O arquivo do topico no idioma pedido; sem versao em ingles, o original em portugues."""
    nome = TOPICOS[topico][0]
    pasta = resources.files("guaraci") / "dados_docs"
    if str(idioma).upper() == "EN":
        traduzido = pasta / (nome[:-3] + ".en" + nome[-3:])
        if traduzido.is_file():
            return traduzido
    return pasta / nome


def ler(topico: str, idioma: str = "PT") -> str:
    """Texto integral do documento `topico`. KeyError se o topico nao existe; FileNotFoundError se o pacote esta sem o arquivo."""
    return _arquivo(topico, idioma).read_text(encoding="utf-8")


def caminho(topico: str, idioma: str = "PT") -> str:
    """Onde o arquivo esta neste computador (abre sem internet)."""
    return str(_arquivo(topico, idioma))


#: resumo curto mostrado antes do texto inteiro: (PT, EN)
_RESUMOS: Dict[str, tuple] = {
    "manual": (
        "O manual e' longo; abra so' a secao que precisa, digitando o numero dela:\n"
        "  0 primeiros passos | 2 modos de analise | 4 dados de entrada | 5 funcoes cientificas\n"
        "  9 limitacoes | 10 perguntas frequentes | 11 glossario | 13 como reportar erro",
        "The manual is long; open only the section you need by typing its number:\n"
        "  0 first steps | 2 analysis modes | 4 input data | 5 scientific features\n"
        "  9 limitations | 10 frequent questions | 11 glossary | 13 how to report a bug\n"
        "The manual itself is still written in Portuguese; the project page on GitHub is in English."),
    "limitacoes": (
        "O essencial antes de confiar num numero:\n"
        "- Replicas nao sao amostras novas: declare a coluna ou o arquivo de grupos.\n"
        "- Escolher o melhor metodo pela mesma validacao que o mede deixa o resultado otimista.\n"
        "- Modelo quantitativo com poucas misturas tem erro incerto; veja o intervalo, nao so' o valor.\n"
        "- A classe errada na predicao nao e' detectada amostra por amostra.\n"
        "- Ainda nao ha' uso externo independente; leitores de formato: confira uma amostra conhecida.",
        "What to know before trusting a number:\n"
        "- Replicates are not new samples: declare the group column or the groups file.\n"
        "- Picking the best method with the same validation that measures it makes the result optimistic.\n"
        "- A quantitative model with few mixtures has an uncertain error; read the interval, not only the value.\n"
        "- A wrong class at prediction is not detected sample by sample.\n"
        "- No independent external use yet; for file readers, check one known sample first."),
    "seguranca": (
        "- Abrir um modelo .joblib executa codigo: carregue so' o que voce mesmo treinou.\n"
        "- O app web, por padrao, nao carrega .joblib nem le caminhos do servidor.\n"
        "- Falha de seguranca: relate pela aba Security do GitHub, nunca em issue publica.",
        "- Opening a .joblib model runs code: load only what you trained yourself.\n"
        "- By default the web app loads no .joblib and reads no server paths.\n"
        "- Security flaw: report it through the GitHub Security tab, never in a public issue."),
    "suporte": (
        "- Duvidas: GitHub Discussions. Erros e sugestoes: GitHub Issues.\n"
        "- Informe a versao (guaraci --version), o sistema, a tela e a mensagem completa.\n"
        "- Uma pessoa mantem o projeto: meta de resposta em 7 dias uteis, sem garantia.",
        "- Questions: GitHub Discussions. Bugs and ideas: GitHub Issues.\n"
        "- Include the version (guaraci --version), the system, the screen and the full message.\n"
        "- One person maintains the project: the goal is a reply in 7 business days, no guarantee."),
    "privacidade": (
        "- Vale para o demonstrativo na internet. No seu computador, nada e' enviado ao projeto.\n"
        "- No demonstrativo, os envios ficam numa pasta da sessao e sao apagados depois.\n"
        "- Nao envie dados pessoais nem sigilosos. Documento ainda em rascunho.",
        "- Applies to the online demo. On your computer nothing is sent to the project.\n"
        "- In the demo, uploads stay in a session folder and are deleted afterwards.\n"
        "- Do not upload personal or confidential data. Still a draft document."),
    "termos": (
        "- Vale para o demonstrativo na internet; o programa e' livre (GPL-3.0-or-later).\n"
        "- Resultado do demonstrativo nao e' laudo nem certificado. Sem garantia.\n"
        "- Envie so' dados que voce tem direito de usar. Documento ainda em rascunho.",
        "- Applies to the online demo; the program is free software (GPL-3.0-or-later).\n"
        "- A demo result is not a report or certificate. No warranty.\n"
        "- Upload only data you have the right to use. Still a draft document."),
}


def resumo(topico: str, idioma: str = "PT") -> str:
    return _RESUMOS[topico][1 if str(idioma).upper() == "EN" else 0]


def secao_do_manual(numero: str) -> Optional[str]:
    """Texto da secao `numero` (ex.: "5.8", "9") do manual, do titulo ate o proximo titulo de nivel igual ou maior. None se nao existe."""
    linhas = ler("manual").splitlines()
    for i, ln in enumerate(linhas):
        m = _TITULO.match(ln)
        if m and m.group(2) == numero:
            nivel = len(m.group(1))
            fim = len(linhas)
            for j in range(i + 1, len(linhas)):
                k = _TITULO.match(linhas[j]) or re.match(r"^(#{1,4})\s", linhas[j])
                if k and len(k.group(1)) <= nivel:
                    fim = j
                    break
            return "\n".join(linhas[i:fim]).rstrip() + "\n"
    return None


#: descricao curta em ingles (so' o manual nao tem versao em ingles)
_DESC_EN: Dict[str, str] = {
    "manual": "Full program manual",
    "seguranca": "Security policy and model loading",
    "limitacoes": "Known limitations, with the evidence for each",
    "suporte": "Where to ask and how to report a bug",
    "privacidade": "Privacy notice of the hosted demo (draft)",
    "termos": "Terms of use of the hosted demo (draft)",
}


def lista(idioma: str = "PT") -> str:
    """Texto de `guaraci manual` sem argumento (`idioma` "EN" para a interface em ingles)."""
    if str(idioma).upper() == "EN":
        L = ["Documents shipped with the program (use: guaraci manual <topic>). The manual is in Portuguese only.", ""]
        for nome in TOPICOS:
            L.append(f"  {nome:<11} {_DESC_EN.get(nome, TOPICOS[nome][1])}")
        L += ["", "One section of the manual: guaraci manual 5.8   (section number, as in 'section 5.8')"]
        return "\n".join(L)
    L = ["Documentos que acompanham o programa (use: guaraci manual <topico>):", ""]
    for nome, (_arq, desc) in TOPICOS.items():
        L.append(f"  {nome:<11} {desc}")
    L += ["", "Uma secao do manual: guaraci manual 5.8   (numero da secao, como em 'secao 5.8')"]
    return "\n".join(L)
