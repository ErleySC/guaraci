# -*- coding: utf-8 -*-
"""servidor_mcp.py -- servidor MCP (Model Context Protocol) do GUARACI, so' por stdio.

PARA QUE: deixa um assistente de IA que fala MCP (Claude Desktop, Claude Code, outros clientes) usar o GUARACI na
maquina do pesquisador: conferir um `config.yaml`, rodar a analise que ele descreve, ler os relatorios e predizer
amostras novas com um modelo ja treinado. O assistente nao ganha nenhum poder que o terminal nao da'; ganha so' um
jeito de pedir as mesmas coisas.

LIMITES DE PROPOSITO (o que torna seguro deixa-lo ligado):
  - SO' STDIO: o cliente inicia `guaraci mcp` como processo filho. Nao abre porta, nao escuta rede, nao tem HTTP.
  - SO' DENTRO DA RAIZ: todo caminho recebido e' resolvido (links seguidos) e recusado se cair fora de `--raiz`
    (padrao: a pasta onde o servidor foi iniciado).
  - A ANALISE SAI DO YAML: `rodar_analise` recebe so' o caminho de um `config.yaml` e roda `guaraci run` num processo
    separado. Nenhum parametro da analise vem do assistente fora do arquivo que o pesquisador pode ler e versionar.
  - PREDICAO SO' COM O MODELO PORTATIL JSON (`*.portatil.json`, `model_export.py`), NUNCA `.joblib`/pickle: carregar
    pickle executa codigo, e um arquivo escolhido por um modelo de linguagem nao e' confiavel por definicao.
  - LEITURA LIMITADA: `ler_arquivo` le' so' texto (`.md`, `.txt`, `.csv`, `.json`, `.yaml`, `.yml`, `.log`, `.tex`) de
    ate' 256 KB.
  - NADA NO STDOUT: o protocolo usa o stdout; tudo o que o GUARACI imprime vai para o stderr (ferramentas rodadas no
    proprio processo) ou e' capturado (subprocessos).

O pacote `mcp` (SDK oficial, MIT) e' opcional: `pip install ".[mcp]"`. Sem ele, `guaraci mcp` explica como instalar.
A logica das ferramentas (funcoes `ferramenta_*`) nao depende do SDK e e' testada sem ele.
"""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

__all__ = ["Raiz", "ferramenta_checar_config", "ferramenta_rodar_analise", "ferramenta_descrever_modelo",
           "ferramenta_prever", "ferramenta_ler_arquivo", "ferramenta_listar", "criar_servidor", "executar"]

EXTENSOES_TEXTO = (".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".log", ".tex")
LIMITE_LEITURA = 256 * 1024
LIMITE_SAIDA = 12_000          # caracteres do fim do log devolvidos ao assistente
TEMPO_MAXIMO_PADRAO = 3600     # segundos para `rodar_analise`


class ForaDaRaiz(ValueError):
    """Caminho recusado: fora da raiz do servidor."""


class Raiz:
    """A pasta a que o servidor se limita. `resolver` devolve o caminho absoluto real ou levanta `ForaDaRaiz`."""

    def __init__(self, pasta: str):
        self.pasta = Path(pasta).resolve()
        if not self.pasta.is_dir():
            raise FileNotFoundError(f"raiz nao e' uma pasta: {pasta}")

    def resolver(self, caminho: str, *, existir: bool = True) -> Path:
        if not str(caminho).strip():
            raise ValueError("caminho vazio")
        p = Path(caminho)
        p = (p if p.is_absolute() else self.pasta / p).resolve()
        if p != self.pasta and self.pasta not in p.parents:
            raise ForaDaRaiz(f"{caminho}: fora da raiz do servidor ({self.pasta})")
        if existir and not p.exists():
            raise FileNotFoundError(f"{caminho}: nao existe")
        return p


@contextlib.contextmanager
def _stdout_para_stderr():
    """Tudo que o GUARACI imprimir durante uma ferramenta vai para o stderr: o stdout e' do protocolo."""
    with contextlib.redirect_stdout(sys.stderr):
        yield


def _subprocesso(args: List[str], cwd: Path, tempo: int) -> Dict[str, Any]:
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["MPLBACKEND"] = "Agg"
    inicio = time.time()
    try:
        r = subprocess.run([sys.executable, "-m", "guaraci", *args], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=tempo)
        codigo, texto = r.returncode, (r.stdout or "") + (("\n" + r.stderr) if r.stderr else "")
    except subprocess.TimeoutExpired as e:
        saida = e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        codigo, texto = None, saida + f"\n[MCP] interrompido: passou de {tempo} s"
    return {"codigo_saida": codigo, "segundos": round(time.time() - inicio, 1),
            "saida": texto[-LIMITE_SAIDA:], "saida_cortada": len(texto) > LIMITE_SAIDA}


def _exigir_yaml(raiz: Raiz, config: str) -> Path:
    p = raiz.resolver(config)
    if p.suffix.lower() not in (".yaml", ".yml") or not p.is_file():
        raise ValueError(f"{config}: esperado um arquivo config.yaml")
    return p


def ferramenta_checar_config(raiz: Raiz, config: str, carregar_dados: bool = False) -> Dict[str, Any]:
    """`guaraci checar CONFIG [--dados]`: pre-voo do assistente. Codigo 0 sem achado critico, 1 com, 2 se nao carrega."""
    p = _exigir_yaml(raiz, config)
    args = ["checar", str(p)] + (["--dados"] if carregar_dados else [])
    return _subprocesso(args, raiz.pasta, 600)


_RE_PASTA = re.compile(r"^\[GUARACI\] (?:Concluido\. Saida em|Done\. Output in): (.+)$", re.M)


def ferramenta_rodar_analise(raiz: Raiz, config: str, tempo_maximo_s: int = TEMPO_MAXIMO_PADRAO) -> Dict[str, Any]:
    """`guaraci run CONFIG` num processo separado. Devolve o codigo de saida, o fim do log, a pasta da execucao e os
    relatorios e modelos portateis que ela gravou (caminhos relativos a raiz quando estao dentro dela)."""
    p = _exigir_yaml(raiz, config)
    tempo = max(10, min(int(tempo_maximo_s), 6 * 3600))
    res = _subprocesso(["run", str(p)], raiz.pasta, tempo)
    m = _RE_PASTA.findall(res["saida"])
    pasta = Path(m[-1].strip()) if m else None
    res["pasta_execucao"] = None
    res["arquivos_principais"] = []
    if pasta is not None and pasta.is_dir():
        res["pasta_execucao"] = _rel(raiz, pasta)
        principais = sorted(q for q in pasta.rglob("*") if q.is_file() and (
            q.name.endswith(".portatil.json") or q.suffix.lower() == ".md" or q.name.startswith(("resumo", "summary"))))
        res["arquivos_principais"] = [_rel(raiz, q) for q in principais][:60]
    return res


def _rel(raiz: Raiz, p: Path) -> str:
    try:
        return str(p.resolve().relative_to(raiz.pasta))
    except ValueError:
        return str(p)


def _carregar_portatil(raiz: Raiz, modelo: str) -> Dict[str, Any]:
    p = raiz.resolver(modelo)
    nome = p.name.lower()
    if nome.endswith((".joblib", ".pkl", ".pickle")) or not nome.endswith(".json"):
        raise ValueError(f"{modelo}: so' o modelo portatil JSON (*.portatil.json) e' aceito; .joblib/pickle executa "
                         f"codigo ao carregar e nunca e' aberto por este servidor")
    if p.stat().st_size > 200 * 1024 * 1024:
        raise ValueError(f"{modelo}: arquivo grande demais para um modelo portatil")
    from guaraci.model_export import load_portable_json
    return load_portable_json(str(p))


def ferramenta_descrever_modelo(raiz: Raiz, modelo: str) -> Dict[str, Any]:
    """Resumo de um modelo portatil JSON: classes, faixa espectral, pre-processamento e procedencia."""
    with _stdout_para_stderr():
        d = _carregar_portatil(raiz, modelo)
    passos = [str(s.get("tipo", s.get("nome", "?"))) for s in d.get("passos_preprocessamento", [])]
    wn = d.get("wavenumbers") or []
    return {
        "formato": d.get("formato"), "versao_formato": d.get("versao_formato"),
        "classes": d.get("classes"), "n_variaveis_treino": len(wn), "preset": d.get("preset"),
        "faixa_usada": [d.get("wn_min"), d.get("wn_max")], "preprocessamento": passos,
        "classificador": "PLS-LDA" if "plslda" in d else "PLS-DA",
        "dominio_aplicabilidade": bool(d.get("dominio_aplicabilidade")),
        "sha256_conteudo": d.get("conteudo_sha256"),
        "chaves": sorted(d.keys()),
    }


def ferramenta_prever(raiz: Raiz, modelo: str, espectros: str, max_linhas: int = 500) -> Dict[str, Any]:
    """Prediz as amostras de `espectros` (CSV/Excel/.mat de espectros novos, uma linha por amostra) com o modelo
    portatil JSON. Mesma conta de `model_export.predict_portable` (a do app web): classe, confianca e, quando o
    modelo tem, dominio de aplicabilidade e saturacao. O eixo novo tem de cobrir o do modelo (senao, recusa)."""
    import numpy as np
    with _stdout_para_stderr():
        d = _carregar_portatil(raiz, modelo)
        from guaraci.model_export import predict_portable
        from guaraci.predicao import load_prediction_csv
        X, wn, meta = load_prediction_csv(str(raiz.resolver(espectros)))
        r = predict_portable(d, X, wn)
    n = len(r["classe_pred"])
    linhas: List[Dict[str, Any]] = []
    for i in range(min(n, max(1, int(max_linhas)))):
        linha: Dict[str, Any] = {"linha": i + 1}
        for col in meta.columns:
            v = meta.iloc[i][col]
            linha[str(col)] = v.item() if isinstance(v, np.generic) else v
        for k, v in r.items():
            if isinstance(v, list) and len(v) == n:
                val = v[i]
                linha[k] = round(float(val), 3) if isinstance(val, (float, np.floating)) else (
                    bool(val) if isinstance(val, (bool, np.bool_)) else val)
        linhas.append(linha)
    extra = {k: v for k, v in r.items() if not (isinstance(v, list) and len(v) == n)}
    return {"n_amostras": n, "linhas_devolvidas": len(linhas), "amostras": linhas, **extra,
            "aviso": ("Classe predita e confianca vem do modelo; fora do dominio de aplicabilidade a predicao nao vale. "
                      "O desempenho esperado e' o do relatorio da execucao que gerou o modelo.")}


def ferramenta_ler_arquivo(raiz: Raiz, caminho: str) -> Dict[str, Any]:
    """Le um arquivo de texto da raiz (relatorio, resumo, CSV, config), ate' 256 KB."""
    p = raiz.resolver(caminho)
    if not p.is_file() or p.suffix.lower() not in EXTENSOES_TEXTO:
        raise ValueError(f"{caminho}: so' arquivo de texto ({', '.join(EXTENSOES_TEXTO)})")
    tamanho = p.stat().st_size
    with open(p, "rb") as f:
        bruto = f.read(LIMITE_LEITURA)
    return {"caminho": _rel(raiz, p), "bytes": tamanho, "cortado": tamanho > LIMITE_LEITURA,
            "texto": bruto.decode("utf-8", "replace")}


def ferramenta_listar(raiz: Raiz, pasta: str = ".", padrao: str = "*", max_itens: int = 300) -> Dict[str, Any]:
    """Lista arquivos e pastas de `pasta` (recursivo com `padrao` tipo `**/*.md`), relativos a raiz."""
    p = raiz.resolver(pasta)
    if not p.is_dir():
        raise ValueError(f"{pasta}: nao e' uma pasta")
    itens = []
    for q in sorted(p.glob(padrao or "*")):
        try:
            raiz.resolver(str(q))
        except (ForaDaRaiz, FileNotFoundError):
            continue
        itens.append({"caminho": _rel(raiz, q), "tipo": "pasta" if q.is_dir() else "arquivo",
                      "bytes": q.stat().st_size if q.is_file() else None})
        if len(itens) >= max(1, int(max_itens)):
            break
    return {"pasta": _rel(raiz, p), "itens": itens, "cortado": len(itens) >= max(1, int(max_itens))}


_INSTRUCOES = (
    "GUARACI: quimiometria com validacao agrupada por padrao. Fluxo: (1) checar_config no config.yaml do pesquisador; "
    "(2) rodar_analise; (3) ler_arquivo nos relatorios listados (comece pelo resumo e pela ficha anti-vazamento); "
    "(4) prever com o *.portatil.json. Relate as ressalvas que os relatorios fazem (agrupamento, poucas unidades "
    "independentes, 100 % de acerto) em vez de resumir so' a metrica. Este servidor nao muda o config.yaml nem abre "
    ".joblib.")


def criar_servidor(raiz: Raiz):
    """Monta o servidor do SDK oficial (`mcp` >= 2). Importa o SDK aqui: sem o extra, o resto do modulo funciona."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import ToolAnnotations

    from guaraci.config import __version__
    srv = MCPServer(name="guaraci", version=__version__, instructions=_INSTRUCOES)
    def _erro_legivel(f):
        """Recusa esperada (fora da raiz, pickle, arquivo invalido) chega ao assistente com o motivo, nao so' 'erro'."""
        import functools

        @functools.wraps(f)
        def g(*a, **k):
            try:
                return f(*a, **k)
            except (ValueError, OSError, KeyError) as e:
                raise ToolError(str(e)) from e
        return g

    so_leitura = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    grava = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)

    @srv.tool(annotations=so_leitura)
    @_erro_legivel
    def checar_config(config: str, carregar_dados: bool = False) -> Dict[str, Any]:
        """Pre-voo de um config.yaml (caminho relativo a raiz): achados do assistente, sem rodar a analise."""
        return ferramenta_checar_config(raiz, config, carregar_dados)

    @srv.tool(annotations=grava)
    @_erro_legivel
    def rodar_analise(config: str, tempo_maximo_s: int = TEMPO_MAXIMO_PADRAO) -> Dict[str, Any]:
        """Roda `guaraci run` com o config.yaml dado e devolve o fim do log, a pasta da execucao e os relatorios."""
        return ferramenta_rodar_analise(raiz, config, tempo_maximo_s)

    @srv.tool(annotations=so_leitura)
    @_erro_legivel
    def descrever_modelo(modelo: str) -> Dict[str, Any]:
        """Resumo de um modelo portatil (*.portatil.json): classes, faixa, pre-processamento."""
        return ferramenta_descrever_modelo(raiz, modelo)

    @srv.tool(annotations=so_leitura)
    @_erro_legivel
    def prever(modelo: str, espectros: str, max_linhas: int = 500) -> Dict[str, Any]:
        """Prediz amostras novas (CSV/Excel/.mat de espectros) com um modelo portatil JSON; nunca abre .joblib."""
        return ferramenta_prever(raiz, modelo, espectros, max_linhas)

    @srv.tool(annotations=so_leitura)
    @_erro_legivel
    def ler_arquivo(caminho: str) -> Dict[str, Any]:
        """Le um relatorio, resumo, CSV ou config de texto dentro da raiz (ate 256 KB)."""
        return ferramenta_ler_arquivo(raiz, caminho)

    @srv.tool(annotations=so_leitura)
    @_erro_legivel
    def listar(pasta: str = ".", padrao: str = "*", max_itens: int = 300) -> Dict[str, Any]:
        """Lista arquivos de uma pasta da raiz; `padrao` aceita glob (ex.: **/*.portatil.json)."""
        return ferramenta_listar(raiz, pasta, padrao, max_itens)

    return srv


_USO = "Uso: guaraci mcp [--raiz PASTA]   (servidor MCP por stdio; o cliente MCP e' quem inicia este comando)"


def executar(args: Sequence[str]) -> int:
    """`guaraci mcp [--raiz PASTA]`: 0 ao terminar, 1 sem o extra `mcp` ou raiz invalida, 2 uso incorreto."""
    args = list(args)
    if any(a in ("-h", "--help") for a in args):
        print(_USO, file=sys.stderr)
        return 0
    pasta = os.getcwd()
    if args:
        if len(args) == 2 and args[0] == "--raiz":
            pasta = args[1]
        elif len(args) == 1 and args[0].startswith("--raiz="):
            pasta = args[0].split("=", 1)[1]
        else:
            print(_USO, file=sys.stderr)
            return 2
    try:
        raiz = Raiz(pasta)
    except FileNotFoundError as e:
        print(f"[ERRO] {e}", file=sys.stderr)
        return 1
    try:
        srv = criar_servidor(raiz)
    except ImportError:
        print('[ERRO] o servidor MCP precisa do extra opcional: pip install ".[mcp]" (SDK oficial `mcp`, MIT).',
              file=sys.stderr)
        return 1
    print(f"[GUARACI] servidor MCP por stdio; raiz: {raiz.pasta}", file=sys.stderr)
    srv.run("stdio")
    return 0

