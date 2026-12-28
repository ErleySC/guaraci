"""Toda mensagem de erro ou aviso escrita so' em portugues tem traducao (guaraci.idioma_mensagens)."""
from __future__ import annotations

import ast
import re
from pathlib import Path

from guaraci import idioma_mensagens as im
from guaraci.idioma_console import traduzir_linha, traduzir_texto

PACOTE = Path(__file__).resolve().parents[1] / "src" / "guaraci"
#: telas web (textos proprios), checagens internas do catalogo (so' quem desenvolve ve) e erros_entrada (ja' em PT e EN)
FORA = ("app_tabs", "app.py", "app_web.py", "idioma_mensagens.py", "catalogo.py", "erros_entrada.py")
_PT = re.compile(r"(?i)\b(nao|não|para|com|sem|uma|que|arquivo|amostras?|coluna|erro|pasta|esta|sao|são|foi|cada|pelo|pela|"
                 r"precisa|deve|falta|valor|dados|modelo|linhas?|nenhuma?|apenas|teor|grupos?|aviso|invalid[oa]|ausente|"
                 r"desconhecid[oa]|suportad[oa]|informe|rode|salv[oa]|gravad[oa]|chave|opcao|etapa|faixa|eixo|janela|pontos|espectros?|"
                 r"saida|entrada|gravacao|resultado|padrao|nivel|figura|tabela|confira|obrigatori[oa]|numero|corrija|escreva)\b")
#: texto de `print` que e' tela ou relatorio nos dois idiomas, nao mensagem em uma lingua so'
_BILINGUE = re.compile(r" / no measurement | / names repeated ")
#: chaves de configuracao, nomes de arquivo e de coluna continuam como sao nos dois idiomas
_NOMES = re.compile(r"[\w.]*_[\w.]+|--[\w-]+|`[^`]*`|'[^'\s]*'|[\w<>/\\-]+\.(?:py|csv|json|yaml|md)\b|"
                    r"\bjanela=|\bespectros needs|\b(?:grupo|teor|amostra|todos|nenhuma|previsto|verdadeiro|cego|controle|conc|puros|classico|"
                    r"substituir|excluir|padrao|iguais|desiguais|classificacao|regressao|amostras\.csv|Tipo=\w+)\b")


def _modelo(no: ast.AST):
    if isinstance(no, ast.Constant) and isinstance(no.value, str):
        return no.value
    if isinstance(no, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in no.values)
    if isinstance(no, ast.BinOp) and isinstance(no.op, ast.Add):
        a, b = _modelo(no.left), _modelo(no.right)
        if a is None and b is None:
            return None
        return (a if a is not None else "{}") + (b if b is not None else "{}")
    return None


def _mensagens():
    for arq in sorted(PACOTE.rglob("*.py")):
        rel = arq.relative_to(PACOTE).as_posix()
        if rel.startswith(FORA):
            continue
        for no in ast.walk(ast.parse(arq.read_text(encoding="utf-8"))):
            arg = None
            if isinstance(no, ast.Raise) and isinstance(no.exc, ast.Call) and no.exc.args:
                arg = no.exc.args[0]
            elif isinstance(no, ast.Call) and no.args:
                nome = getattr(no.func, "attr", getattr(no.func, "id", ""))
                if nome == "print" or (nome in ("warn", "warning", "error", "critical", "info") and isinstance(no.func, ast.Attribute)):
                    arg = no.args[0]
                elif nome == "append" and len(no.args) == 1:
                    arg = no.args[0]
            elif isinstance(no, ast.Return) and no.value is not None:
                arg = no.value
            texto = _modelo(arg) if arg is not None else None
            if texto and " " in texto.strip():
                yield f"{rel}:{no.lineno}", texto


def test_nenhuma_mensagem_sai_so_em_portugues():
    faltam = []
    for onde, texto in _mensagens():
        limpo = re.sub(r"%(\.\d+)?[sdfg]|\{\}", " ", texto)      # a lacuna nao pode colar numa palavra
        if not _PT.search(_NOMES.sub(" ", limpo)) or _BILINGUE.search(texto):
            continue
        if len(re.findall(r"(?i)\b(the|is|are|not|with|for|of|and|file|column|sample|run|must)\b", limpo)) >= len(_PT.findall(limpo)):
            continue
        saida = traduzir_texto(re.sub(r"%(\.\d+)?[sdfg]", "§", texto).replace("{}", "§"), "en").replace("§", " ")
        if _PT.search(_NOMES.sub(" ", saida)):
            faltam.append(f"{onde}: {texto[:90]!r} -> {saida[:90]!r}")
    assert not faltam, f"{len(faltam)} mensagem(ns) sem traducao em idioma_mensagens:\n" + "\n".join(faltam)


def test_os_pares_tem_as_mesmas_lacunas():
    assert all(pt.count("{}") == en.count("{}") for pt, en in im.MENSAGENS)


def test_traduz_com_valores_prefixo_e_varias_linhas():
    assert im.traduzir("Arquivo nao encontrado: /x/y.csv") == "File not found: /x/y.csv"
    assert im.traduzir("ValueError: n precisa ser > 0") == "ValueError: n must be > 0"
    assert im.traduzir("Pasta nao existe: /a\n  -> confira cfg.hsi_dataset_folder.") == \
        "Folder does not exist: /a\n  -> check cfg.hsi_dataset_folder."
    assert im.traduzir("texto sem par nenhum") == "texto sem par nenhum"


def test_painel_mantem_a_etiqueta_que_ele_le():
    linha = "  [AVISO] pca_serie.csv nao gravado: disco cheio"
    assert traduzir_linha(linha, "en") == "  [WARNING] pca_serie.csv not written: disco cheio"
    assert traduzir_linha(linha, "en", painel=True) == "  [AVISO] pca_serie.csv not written: disco cheio"
    assert traduzir_linha(linha, "pt") == linha


def test_erro_do_painel_sai_em_ingles():
    from guaraci.assistente_erros import diagnosticar_excecao
    assert diagnosticar_excecao(ValueError("n precisa ser > 0"), "EN").startswith("ValueError: n must be > 0")
    assert diagnosticar_excecao(ValueError("n precisa ser > 0"), "PT").startswith("ValueError: n precisa ser > 0")


def test_menu_traduz_print_e_log_dos_leitores_so_em_ingles(monkeypatch, capsys):
    import logging

    from guaraci import idioma_console as ic

    frase = "  [AVISO] 2 arquivo(s) ignorado(s)"
    registro = logging.getLogger("guaraci.dados_io")
    antes = print
    monkeypatch.setenv("GUARACI_IDIOMA", "en")
    with ic.menu_no_idioma():
        print(frase)
        r = registro.makeRecord(registro.name, logging.WARNING, "x", 1, "Arquivo nao encontrado: %s", ("y",), None)
        monkeypatch.setenv("GUARACI_IDIOMA", "pt")
        print(frase)
    saida = capsys.readouterr().out.splitlines()
    assert saida[0] == ic.traduzir_linha(frase, "en") != frase
    assert saida[1] == frase
    assert r.getMessage() == ic.traduzir_linha("Arquivo nao encontrado: y", "en")
    assert __builtins__["print"] is antes
