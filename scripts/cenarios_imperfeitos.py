"""cenarios_imperfeitos.py -- dados sinteticos IMPERFEITOS, cada um com o comportamento esperado do programa.

O modo sintetico gera dado "bem comportado". Aqui cada cenario parte do mesmo simulador realista
(`simulador_espectral`, cenario "nir") e introduz UM problema conhecido (amostra anomala, rotulo trocado, celula
vazia, classe unica etc.). Sai um CSV + config.yaml que passam pelo leitor CSV e pelo pipeline de verdade, sem atalho.

    python scripts/cenarios_imperfeitos.py --listar
    python scripts/cenarios_imperfeitos.py --pasta saida                  # roda todos
    python scripts/cenarios_imperfeitos.py --pasta saida nan_celulas      # roda um

O comando termina com codigo 1 quando algum cenario nao se comporta como esperado. Cenarios marcados como "aberto"
sao limitacoes conhecidas: aparecem no relatorio, mas nao derrubam o codigo de saida (e avisam quando passarem a
funcionar). O que os cenarios cobrem e o que so' dado real comprova: docs/qualidade/cenarios_imperfeitos.md.
Nada aqui e' dado real; serve para testar o programa, nao para validar um metodo analitico.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from guaraci.simulador_espectral import cenario, gerar_cenario

__all__ = ["CENARIOS_TESTE", "CenarioTeste", "Dados", "Resultado", "gerar", "rodar", "main"]


@dataclass
class Dados:
    """Tabela antes de virar CSV. `X` e' (espectros, variaveis); `conc` so' vai ao CSV na quantificacao."""
    eixo: np.ndarray
    X: np.ndarray
    classe: np.ndarray
    amostra: np.ndarray
    lote: np.ndarray
    conc: np.ndarray

    def manter(self, mascara: np.ndarray) -> "Dados":
        return Dados(self.eixo, self.X[mascara], self.classe[mascara], self.amostra[mascara], self.lote[mascara],
                     self.conc[mascara])


@dataclass
class Resultado:
    codigo: int
    saida: str      # stdout + stderr
    resumo: str     # Relatorios/resumo_modelo.txt (ou Reports/model_summary.txt), se existir

    def numero(self, rotulo: str) -> Optional[float]:
        """Primeiro numero depois de `rotulo` numa linha do resumo."""
        m = re.search(rf"^\s*(?:{rotulo})[^:\n]*:\s*(-?\d+(?:\.\d+)?|nan|inf)", self.resumo, re.M | re.I)
        return float(m.group(1)) if m else None

    def diz(self, *padroes: str) -> bool:
        texto = self.saida + "\n" + self.resumo
        return any(re.search(p, texto, re.I) for p in padroes)


@dataclass(frozen=True)
class CenarioTeste:
    nome: str
    objetivo: str                               # "classificacao" | "quantificacao" | "exploratorio"
    descricao: str
    esperado: str
    conferir: Callable[[Resultado], List[str]]  # devolve os problemas encontrados (vazio = ok)
    estragar: Callable[[Dados, np.random.Generator], Dados] = lambda d, rng: d
    config: Dict[str, Any] = field(default_factory=dict)
    classes: Sequence[str] = ("Esp_A", "Esp_B", "Esp_C")
    amostras_por_classe: int = 10
    replicas: int = 3
    escrever: Optional[Callable[[str], str]] = None   # pos-processa o texto do CSV
    aberto: str = ""                                  # limitacao conhecida (nao derruba o codigo de saida)
    tecnica: str = "nir"
    teores: Optional[Sequence[float]] = None          # niveis conhecidos (%), um por amostra fisica
    adulterante: bool = False                         # True: mistura real (1-f)*matriz + f*adulterante
    exemplo: str = ""                                 # parte de `guaraci exemplo <id>` (formatos de arquivo)
    sabotar: Optional[Callable[[str], None]] = None   # estraga os arquivos do exemplo
    com_conc: bool = False                            # grava a coluna `conc` mesmo fora da quantificacao
    nivel: str = ""                                   # dificuldade fixa do cenario (vence a da linha de comando)


#: Dificuldade: quanto as classes se separam e quanto atrapalha o resto. "facil" e' o controle (um modelo correto
#: tem de acertar quase tudo); "medio" e "dificil" sobrepoem as classes e fracamente sinalizam o teor.
NIVEIS: Dict[str, Dict[str, float]] = {
    "facil": dict(separacao_classes=0.5, variacao_composicao=0.06, assinatura_amostra=0.02, intensidade_analito=0.8),
    "medio": dict(separacao_classes=0.2, variacao_composicao=0.12, assinatura_amostra=0.08, intensidade_analito=0.3),
    "dificil": dict(separacao_classes=0.08, variacao_composicao=0.2, assinatura_amostra=0.15, intensidade_analito=0.1),
}

#: Formas simplificadas de cada tecnica: (simulador, ajustes, eixo de-ate, config). Reproduzem a FORMA do sinal
#: (largura de banda, espalhamento, unidade do eixo), nao a fisica do instrumento.
TECNICAS: Dict[str, Dict[str, Any]] = {
    "nir": dict(base="nir", ajustes={}, eixo=(4000.0, 10000.0), config={}),
    "ftir": dict(base="nir", ajustes=dict(forma_banda="lorentz", largura_banda=(12.0, 45.0), n_componentes=8,
                                          espalhamento_amostra=0.04, ruido_base=0.004),
                 eixo=(400.0, 4000.0), config=dict(pre_processamento="snv_mc")),
    "uvvis": dict(base="nir", ajustes=dict(largura_banda=(120.0, 320.0), n_componentes=3, espalhamento_amostra=0.02,
                                           espalhamento_replica=0.008, offset_amostra=0.02),
                  eixo=(200.0, 800.0), config=dict(pre_processamento="mc")),
    "raman": dict(base="raman", ajustes={}, eixo=(200.0, 3200.0), pontos=1000,
                  config=dict(remover_raios_cosmicos="true")),
    "rmn": dict(base="rmn", ajustes={}, eixo=(0.5, 10.0), pontos=1000, config=dict(pre_processamento="mc")),
    # cromatograma exportado como vetor (tempo em min): picos estreitos e pequeno deslocamento de retencao
    "cromatograma": dict(base="rmn", ajustes=dict(n_componentes=10, desloc_ph_pontos=0.3, largura_banda=(8.0, 16.0)), pontos=600,
                         eixo=(2.0, 30.0), config=dict(pre_processamento="mc")),
}


def _base(c: CenarioTeste, seed: int, nivel: str) -> Dados:
    t = TECNICAS[c.tecnica]
    ajustes = dict(t["ajustes"], frac_anomalos=0.0, **NIVEIS[c.nivel or nivel])
    adulterantes = ("S",) if c.adulterante else ()
    eixo, X, rot, conc, _mae, lote = gerar_cenario(
        cenario(t["base"], **ajustes), n_pontos=t.get("pontos", 200), n_por_classe=c.amostras_por_classe, n_replicas=c.replicas,
        seed=seed, classes=tuple(c.classes), teores=c.teores, adulterantes=adulterantes)
    # uma amostra fisica por bloco de replicas (niveis repetidos geram o mesmo mae_id no simulador)
    amostra = np.asarray([f"am{i // c.replicas:03d}" for i in range(X.shape[0])])
    lo, hi = t["eixo"]
    eixo = lo + (4000.0 - eixo) / 3600.0 * (hi - lo)     # eixo-modelo 4000->400 vira lo->hi
    return Dados(eixo, X, rot, amostra, np.asarray([f"lote{v}" for v in lote]), conc)


def _cfg_tecnica(c: CenarioTeste) -> Dict[str, Any]:
    t = TECNICAS[c.tecnica]
    lo, hi = t["eixo"]
    return dict(t["config"], faixa_min_cm=lo, faixa_max_cm=hi)


# ---- defeitos ---------------------------------------------------------------

def _amostras(d: Dados, classe: str) -> np.ndarray:
    return np.unique(d.amostra[d.classe == classe])


def _anomalas(d: Dados, rng) -> Dados:
    for a in (_amostras(d, "Esp_A")[0], _amostras(d, "Esp_B")[0]):
        m = d.amostra == a
        d.X[m] = d.X[m] * 1.6 + 0.8 * np.exp(-((d.eixo - 8800.0) / 150.0) ** 2) + 0.3
    return d


def _rotulo_trocado(d: Dados, rng) -> Dados:
    for a in _amostras(d, "Esp_A")[:2]:
        d.classe[d.amostra == a] = "Esp_B"
    return d


def _replicas_identicas(d: Dados, rng) -> Dados:
    for a in np.unique(d.amostra):
        i = np.flatnonzero(d.amostra == a)
        d.X[i] = d.X[i[0]]
    return d


def _desbalanceado(d: Dados, rng) -> Dados:
    fora = np.r_[_amostras(d, "Esp_B")[3:], _amostras(d, "Esp_C")[3:]]
    return d.manter(~np.isin(d.amostra, fora))


def _classe_rara(d: Dados, rng) -> Dados:
    return d.manter(~np.isin(d.amostra, _amostras(d, "Esp_C")[1:]))


def _deriva(d: Dados, rng) -> Dados:
    m = d.lote == "lote2"
    d.X[m] += 0.35 + 0.25 * (d.eixo - d.eixo.min()) / np.ptp(d.eixo)
    return d


def _ruido(d: Dados, rng) -> Dados:
    d.X += rng.normal(0.0, 0.8, d.X.shape)
    return d


def _saturado(d: Dados, rng) -> Dados:
    d.X = np.minimum(d.X, np.percentile(d.X, 80))
    return d


def _nan_celulas(d: Dados, rng) -> Dados:
    d.X[rng.integers(0, d.X.shape[0], 25), rng.integers(0, d.X.shape[1], 25)] = np.nan
    return d


def _linha_vazia(d: Dados, rng) -> Dados:
    d.X[4] = np.nan
    return d


def _infinito(d: Dados, rng) -> Dados:
    d.X[7, 11] = np.inf
    return d


def _canal_morto(d: Dados, rng) -> Dados:
    d.X[:, 50:56] = 0.0
    return d


def _espectro_zerado(d: Dados, rng) -> Dados:
    d.X[d.amostra == _amostras(d, "Esp_A")[0]] = 0.0
    return d


def _negativos(d: Dados, rng) -> Dados:
    d.X -= np.percentile(d.X, 60)
    return d


def _decrescente(d: Dados, rng) -> Dados:
    return Dados(d.eixo[::-1], d.X[:, ::-1], d.classe, d.amostra, d.lote, d.conc)


def _amostra_em_duas_classes(d: Dados, rng) -> Dados:
    i = np.flatnonzero(d.amostra == _amostras(d, "Esp_A")[0])
    d.classe[i[0]] = "Esp_B"
    return d


def _rotulo_vazio(d: Dados, rng) -> Dados:
    d.classe = d.classe.astype(object)
    d.classe[d.amostra == _amostras(d, "Esp_A")[0]] = ""
    return d


def _conc_faltando(d: Dados, rng) -> Dados:
    d.conc[d.amostra == np.unique(d.amostra)[3]] = np.nan
    return d


def _conc_constante(d: Dados, rng) -> Dados:
    d.conc[:] = 10.0
    return d


def _sem_puro(d: Dados, rng) -> Dados:
    d.conc = d.conc + 5.0
    return d


def _virgula(texto: str) -> str:
    return "\n".join(l.replace(",", ";").replace(".", ",") for l in texto.split("\n"))


def _eixo_repetido(texto: str) -> str:
    """Cabecalho do eixo arredondado: varias colunas vizinhas com o mesmo numero (exportacao com poucas casas)."""
    cab, resto = texto.split("\n", 1)
    nomes = cab.split(",")
    return ",".join(nomes[:3] + [f"{float(v) / 100:.0f}" for v in nomes[3:]]) + "\n" + resto


def _conc_texto(texto: str) -> str:
    linhas = texto.split("\n")
    pos = linhas[0].split(",").index("conc")
    for i in (1, 2, 3):
        cel = linhas[i].split(",")
        cel[pos] = "<0.5"
        linhas[i] = ",".join(cel)
    return "\n".join(linhas)


# ---- expectativas -----------------------------------------------------------

_AVISO = r"aviso|atencao|atenção|warning|cr[ií]tic|alerta"


def _roda(r: Resultado) -> List[str]:
    p = []
    if r.codigo != 0:
        p.append(f"terminou com codigo {r.codigo}")
    if "Traceback (most recent call last)" in r.saida:
        p.append("mostrou erro interno (Traceback)")
    return p


def _recusa(*motivos: str) -> Callable[[Resultado], List[str]]:
    """Deve parar, sem Traceback, dizendo o motivo."""
    def f(r: Resultado) -> List[str]:
        p = []
        if r.codigo == 0:
            p.append("aceitou e terminou normalmente")
        if "Traceback (most recent call last)" in r.saida:
            p.append("parou com erro interno (Traceback) em vez de mensagem")
        if not r.diz(*motivos):
            p.append("a mensagem nao cita o motivo")
        return p
    return f


def _avisa(*padroes: str) -> Callable[[Resultado], List[str]]:
    def f(r: Resultado) -> List[str]:
        p = _roda(r)
        if not r.diz(*padroes):
            p.append("nao avisou o usuario")
        return p
    return f


def _desempenho(rotulo: str, minimo: float = -np.inf, maximo: float = np.inf) -> Callable[[Resultado], List[str]]:
    def f(r: Resultado) -> List[str]:
        p = _roda(r)
        v = r.numero(rotulo)
        if v is None:
            p.append(f"resumo sem '{rotulo}'")
        elif not minimo <= v <= maximo:
            p.append(f"{rotulo} = {v} fora de [{minimo}, {maximo}]")
        return p
    return f


_BA = r"Acur[aá]cia balanceada|Balanced accuracy"
_R2 = r"R2\s?cv|R²\s?cv"
_QUANT: Dict[str, Any] = dict(objetivo="quantificacao", classes=("Esp_A",), amostras_por_classe=20)


def _eixo_ok(r: Resultado) -> List[str]:
    if "Traceback" in r.saida:
        return ["mostrou erro interno (Traceback)"]
    if r.codigo != 0 or r.diz(r"(cabecalho|coluna|header|column).{0,40}(repetid|duplicad|duplicate|repeated)"):
        return []
    return ["terminou normalmente sem avisar que ha' cabecalhos repetidos (o eixo vira outro, ex.: 40, 40.1, 40.2)"]


def _primeiro(pasta: str, sufixo: str) -> str:
    return sorted(os.path.join(b, n) for b, _d, nomes in os.walk(pasta) for n in nomes if n.endswith(sufixo))[0]


def _truncar(sufixo: str) -> Callable[[str], None]:
    """Corta um arquivo ao meio (copia interrompida, pendrive retirado)."""
    def f(pasta: str) -> None:
        caminho = _primeiro(pasta, sufixo)
        os.truncate(caminho, os.path.getsize(caminho) // 2)
    return f


def _elemento_abaixo_do_ld(pasta: str) -> None:
    caminho = os.path.join(pasta, "dados.csv")
    with open(caminho, encoding="utf-8") as fh:
        linhas = [l.split(";") for l in fh.read().split("\n") if l]
    j = linhas[0].index("Mg 24")
    for cel in linhas[1:]:
        if cel[1] == "amostra":
            cel[j] = "<0,005"
    with open(caminho, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(";".join(c) for c in linhas) + "\n")


def _cita_o_arquivo(sufixo: str) -> Callable[[Resultado], List[str]]:
    """Recusa ou aviso que diga QUAL arquivo esta' estragado."""
    def f(r: Resultado) -> List[str]:
        if "Traceback (most recent call last)" in r.saida:
            return ["mostrou erro interno (Traceback)"]
        nome = {".cdf": "amostra_01", ".dat": "amostra_01", ".bin": "vista0", ".png": "foto0"}[sufixo]
        linhas = [l for l in r.saida.split("\n") if nome in l and re.search(_AVISO + r"|erro|error|falh|inv[aá]lid|corromp|trunc", l, re.I)]
        return [] if linhas else ["nao disse qual arquivo esta' estragado"]
    return f


def _n2(sem_puros: bool) -> Callable[[Resultado], List[str]]:
    def f(r: Resultado) -> List[str]:
        p = _roda(r)
        diz = r.diz(r"n[aã]o calibrad|not calibrated")
        if sem_puros and not diz:
            p.append("nao disse que o DD-SIMCA ficou sem calibracao")
        if not sem_puros and diz:
            p.append("disse que nao calibrou mesmo havendo amostras puras")
        if not sem_puros and not r.diz(r"DD-?SIMCA"):
            p.append("nao rodou o DD-SIMCA")
        return p
    return f


def _lod_coerente(r: Resultado) -> List[str]:
    p = _roda(r)
    lod, erro = r.numero(r"LOD"), r.numero(r"RMSECV")
    if lod is None or erro is None:
        p.append("resumo sem LOD ou RMSECV")
    elif lod * 3.3 < erro and not r.diz(r"LOD.*(otimista|nao vale|nao use|ressalva)"):
        p.append(f"LOD = {lod} com RMSECV = {erro}: o LOD (do ruido das replicas) promete muito mais que o modelo entrega")
    return p


_MIST: Dict[str, Any] = dict(objetivo="quantificacao", classes=("Esp_A",), adulterante=True)


def _lista() -> List[CenarioTeste]:
    C = CenarioTeste
    cl = "classificacao"
    return [
        C("controle", cl, "Dado sem defeito (referencia).", "roda e separa as classes acima do acaso",
          _desempenho(_BA, 0.85)),
        C("amostras_anomalas", cl, "Duas amostras fisicas muito diferentes das demais.", "aponta amostras fora do padrao",
          _avisa(r"outlier|an[oô]mal|fora do padr|at[ií]pic|T2|Q residual"), _anomalas),
        C("rotulo_trocado", cl, "Duas amostras da classe A marcadas como B.", "o desempenho cai; nao pode sair 100 %",
          _desempenho(_BA, 0.3, 0.97), _rotulo_trocado),
        C("replicas_identicas", cl, "Replicas copiadas (mesma leitura tres vezes).", "avisa que as replicas sao identicas",
          _avisa(r"id[eê]ntic|duplicad|identical|duplicate"), _replicas_identicas),
        C("sem_grupo", cl, "Ha' replicas, mas a coluna da amostra fisica nao foi declarada.",
          "para antes de rodar (achado critico) pedindo a coluna da amostra", _recusa(r"coluna_grupo|group_column"),
          config={"coluna_grupo": ""}),
        C("desbalanceado", cl, "10 amostras de uma classe e 3 das outras.", "avisa sobre classes pequenas ou desbalanceadas",
          _avisa(r"desbalanc|imbalanc|poucas amostras|few samples|classe.*pequen"), _desbalanceado),
        C("classe_rara", cl, "Uma classe com uma unica amostra fisica.", "avisa ou recusa com o motivo",
          lambda r: ([] if r.diz(r"Esp_C.*(1|uma|one)|uma [uú]nica|uma so' unidade|poucas amostras|few samples")
                     and "Traceback" not in r.saida else ["nao explicou o problema da classe com 1 amostra"]),
          _classe_rara),
        C("classe_unica", cl, "So' uma classe no arquivo.", "recusa a classificacao explicando o motivo",
          _recusa(r"uma (s[oó] )?classe|duas classes|2 classes|single class|one class|two classes"),
          classes=("Esp_A",)),
        C("deriva_de_lote", cl, "Um dia de medida com linha de base deslocada.", "roda; o pre-processamento absorve",
          _desempenho(_BA, 0.5), _deriva),
        C("ruido_alto", cl, "Ruido muito maior que o sinal entre classes.", "desempenho honesto, longe de 100 %",
          _desempenho(_BA, 0.0, 0.9), _ruido, nivel="dificil"),
        C("saturacao", cl, "Detector saturado (20 % dos pontos no teto).", "avisa que ha' saturacao",
          _avisa(r"satura"), _saturado),
        C("nan_celulas", cl, "25 celulas vazias espalhadas.", "trata ou recusa, dizendo quantas/onde",
          lambda r: ([] if "Traceback" not in r.saida and r.diz(r"\bNaN\b|ausente|faltante|vazi|missing")
                     else ["nao informou as celulas vazias"]), _nan_celulas),
        C("linha_vazia", cl, "Um espectro inteiro vazio.", "remove ou recusa, dizendo qual",
          lambda r: ([] if "Traceback" not in r.saida and r.diz(r"\bNaN\b|ausente|faltante|vazi|missing|empty")
                     else ["nao informou o espectro vazio"]), _linha_vazia),
        C("infinito", cl, "Uma celula com valor infinito.", "trata ou recusa com o motivo",
          lambda r: ([] if "Traceback" not in r.saida and r.diz(r"\binf\b|infinit|n[aã]o finit|non-finite")
                     else ["nao informou o valor infinito"]), _infinito),
        C("canal_morto", cl, "Seis variaveis sempre em zero.", "roda sem gerar nan nas metricas",
          _desempenho(_BA, 0.5), _canal_morto),
        C("espectro_zerado", cl, "Uma amostra com leitura toda zero.", "avisa sobre o espectro sem sinal",
          _avisa(r"zerad|sem sinal|constant|flat|all.zero|an[oô]mal|outlier"), _espectro_zerado),
        C("valores_negativos", cl, "Sinal deslocado para valores negativos.", "roda normalmente",
          _desempenho(_BA, 0.6), _negativos),
        C("eixo_decrescente", cl, "Colunas do eixo em ordem decrescente.", "roda normalmente",
          _desempenho(_BA, 0.6), _decrescente),
        C("separador_ponto_e_virgula", cl, "CSV com ';' e virgula decimal.", "le corretamente",
          _desempenho(_BA, 0.6), escrever=_virgula),
        C("eixo_repetido", cl, "Cabecalhos do eixo arredondados: colunas vizinhas com o mesmo numero.",
          "le o eixo certo ou recusa; nunca troca o eixo pela posicao e corta quase tudo", _eixo_ok, escrever=_eixo_repetido),
        C("autenticar_com_puros", cl, "Autenticacao (N2) com amostras puras (teor 0) e adulteradas.",
          "calibra o DD-SIMCA nas puras", _n2(False), teores=(0, 0, 0, 0, 0, 0, 0, 0, 5, 10, 20, 30), adulterante=True,
          config=dict(nivel="N2", coluna_concentracao="conc"), com_conc=True),
        C("autenticar_sem_puros", cl, "Autenticacao (N2) sem nenhuma amostra pura.",
          "diz que o DD-SIMCA nao foi calibrado, em vez de chamar tudo de desconhecido", _n2(True),
          teores=(2, 5, 10, 15, 20, 30), adulterante=True, estragar=lambda d, rng: d.manter(d.conc > 0),
          config=dict(nivel="N2", coluna_concentracao="conc"), com_conc=True),
        C("amostra_em_duas_classes", cl, "A mesma amostra fisica com duas classes.", "avisa a contradicao",
          _avisa(r"(amostra|grupo|sample|group).*(duas|mais de uma|two|more than one|diferentes)|contradit|inconsist"),
          _amostra_em_duas_classes),
        C("rotulo_vazio", cl, "Uma amostra sem rotulo de classe.", "avisa ou recusa; nao vira uma classe sem nome",
          lambda r: ([] if "Traceback" not in r.saida and r.diz(r"sem valor na coluna de classe|sem r[oó]tulo|r[oó]tulo vazio|empty (class|label)|missing (class|label)")
                     else ["nao informou o rotulo vazio"]), _rotulo_vazio),
        C("muito_poucas_amostras", cl, "Duas amostras fisicas por classe.", "avisa ou recusa com o motivo",
          lambda r: ([] if "Traceback" not in r.saida and r.diz(r"poucas amostras|few samples|insuficient|not enough|pelo menos|at least")
                     else ["nao explicou que ha' amostras de menos"]), amostras_por_classe=2),
        C("explorar_classe_unica", "exploratorio", "PCA de uma so' classe.", "roda so' a PCA, sem modelo de classes",
          lambda r: _roda(r) + (["calculou acuracia numa analise exploratoria"] if r.numero(_BA) is not None else []),
          classes=("Esp_A",)),
        C("quant_controle", descricao="Teor de 0 a 40 em uma especie.", esperado="R2 de validacao cruzada alto",
          conferir=_desempenho(_R2, 0.5), **_QUANT),
        C("quant_sem_puro", descricao="Nenhuma amostra com teor zero.", esperado="quantifica normalmente",
          conferir=_desempenho(_R2, 0.5), estragar=_sem_puro, **_QUANT),
        C("quant_teor_faltando", descricao="Uma amostra sem teor informado.", esperado="avisa que ignorou ou recusa",
          conferir=lambda r: ([] if "Traceback" not in r.saida and r.diz(r"sem teor|sem concentra|teor.*(vazi|ausente|faltan)|\bNaN\b|missing")
                              else ["nao informou o teor ausente"]), estragar=_conc_faltando, **_QUANT),
        C("quant_teor_constante", descricao="Todas as amostras com o mesmo teor.", esperado="recusa: nao ha' o que calibrar",
          conferir=_recusa(r"constant|mesmo (valor|teor)|sem varia|no variation|same value"),
          estragar=_conc_constante, **_QUANT),
        C("quant_teor_texto", descricao="Teor escrito como '<0.5' em tres linhas.", esperado="avisa ou recusa citando a coluna",
          conferir=lambda r: ([] if "Traceback" not in r.saida and r.diz(r"<0\.5|n[aã]o num[eé]ric|non.numeric|conc.*inv[aá]lid")
                              else ["nao informou o teor nao numerico"]), escrever=_conc_texto, **_QUANT),
        # ---- teor conhecido (mistura real com um adulterante/contaminante "S") ----
        C("teor_amplo", descricao="Contaminante de 1 a 40 %, 2 amostras por nivel.", esperado="quantifica (R2cv alto)",
          conferir=_desempenho(_R2, 0.8), teores=(1, 2, 5, 10, 15, 20, 30, 40) * 2, **_MIST),
        C("teor_traco", descricao="Contaminante de 0,01 a 0,5 %, abaixo do ruido.",
          esperado="nao pode declarar sucesso: R2cv baixo e aviso",
          conferir=lambda r: _desempenho(_R2, maximo=0.5)(r), teores=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5) * 2,
          nivel="dificil", **_MIST),
        C("teor_faixa_estreita", descricao="Teor de 9 a 11 % (controle de qualidade de um produto).",
          esperado="avisa que o modelo nao separa niveis tao proximos",
          conferir=_avisa(r"nao generalizou|nao utiliz|RPD.*nao|fraco|n[aã]o se distingue"),
          teores=(9.0, 9.3, 9.6, 9.9, 10.1, 10.4, 10.7, 11.0) * 2, nivel="medio", **_MIST),
        C("lod_coerente", descricao="Teor de 1 a 40 % com classes dificeis.",
          esperado="o LOD informado nao pode ser muito menor que o erro real de previsao sem ressalva",
          conferir=_lod_coerente, aberto="LOD vem do ruido das replicas, sem o erro do modelo", teores=(1, 2, 5, 10, 15, 20, 30, 40) * 2, nivel="medio", **_MIST),
        # ---- formas de sinal por tecnica ----
        *[C(f"tec_{t}", cl, f"Controle com a forma de sinal {t}.", "roda e separa as classes",
            _desempenho(_BA, 0.8), tecnica=t) for t in TECNICAS if t != "nir"],
        *[C(f"tec_{t}_teor", descricao=f"Contaminante de 1 a 40 % com a forma de sinal {t}.", esperado="quantifica",
            conferir=_desempenho(_R2, 0.7), tecnica=t, teores=(1, 2, 5, 10, 15, 20, 30, 40) * 2,
            aberto=("o pre-processamento padrao (de NIR) vai mal em Raman com fluorescencia; com `mc` o R2cv passa de 0,9"
                    if t == "raman" else ""), **_MIST)
          for t in TECNICAS],
        # ---- formatos de arquivo (GC-MS, fluorescencia EEM, HSI, fotos, ICP) ----
        *[C(n, cl, d, "recusa ou avisa dizendo qual arquivo", _cita_o_arquivo(suf), exemplo=ex, sabotar=_truncar(suf))
          for n, ex, suf, d in (
              ("gcms_arquivo_cortado", "cromatograma_gcms", ".cdf", "Um cromatograma GC-MS cortado ao meio."),
              ("eem_arquivo_cortado", "fluorescencia_eem", ".dat", "Uma matriz excitacao-emissao cortada ao meio."),
              ("hsi_arquivo_cortado", "hsi", ".bin", "Um cubo hiperespectral cortado ao meio."),
              ("foto_cortada", "imagem", ".png", "Uma foto cortada ao meio."))],
        C("icp_elemento_abaixo_ld", cl, "Um elemento do ICP inteiro abaixo do limite de deteccao.",
          "roda e informa o elemento censurado", _avisa(r"Mg ?24.*(<|censur|abaixo|LD|exclu|remov)|censur.*Mg"),
          exemplo="multielementar", sabotar=_elemento_abaixo_do_ld),
        C("tec_sem_faixa", cl, "UV-Vis (200-800) com a faixa padrao de NIR no config.",
          "usa o eixo dos dados e avisa que ajustou", _avisa(r"Ajustado: faixa_min_cm|faixa padrao de NIR"),
          tecnica="uvvis", config={"faixa_min_cm": 4000, "faixa_max_cm": 10000}),
    ]


CENARIOS_TESTE: Dict[str, CenarioTeste] = {c.nome: c for c in _lista()}


def _csv(d: Dados, com_conc: bool) -> str:
    cab = ["classe", "amostra", "lote"] + (["conc"] if com_conc else []) + [f"{v:.4f}" for v in d.eixo]
    linhas = [",".join(cab)]
    for i in range(d.X.shape[0]):
        cel = [str(d.classe[i]), str(d.amostra[i]), str(d.lote[i])]
        if com_conc:
            cel.append("" if np.isnan(d.conc[i]) else f"{d.conc[i]:.3f}")
        cel += ["" if np.isnan(x) else f"{x:.5f}" for x in d.X[i]]
        linhas.append(",".join(cel))
    return "\n".join(linhas) + "\n"


def gerar(nome: str, pasta: str, seed: int = 42, nivel: str = "facil") -> str:
    """Escreve `dados.csv` e `config.yaml` do cenario em `pasta`; devolve o caminho do config."""
    c = CENARIOS_TESTE[nome]
    pasta = os.path.abspath(pasta)
    os.makedirs(pasta, exist_ok=True)
    if c.exemplo:
        from guaraci.exemplos import gerar as gerar_exemplo
        gerar_exemplo(c.exemplo, pasta)
        if c.sabotar:
            c.sabotar(pasta)
        return os.path.join(pasta, "config.yaml")
    d = c.estragar(_base(c, seed, nivel), np.random.default_rng(seed))
    quant = c.objetivo == "quantificacao"
    texto = _csv(d, quant or c.com_conc)
    if c.escrever:
        texto = c.escrever(texto)
    csv = os.path.join(pasta, "dados.csv")
    with open(csv, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(texto)
    cfg: Dict[str, Any] = dict(modo_entrada="csv", arquivo_csv=csv, coluna_classe="classe", coluna_grupo="amostra",
                               nivel="N3" if quant else "N1", objetivo=c.objetivo, max_lvs=10, n_permutacoes=20,
                               abrir_figuras_na_tela="false", pasta_saida=os.path.join(pasta, "resultados"))
    if quant:
        cfg["coluna_concentracao"] = "conc"
    cfg.update(_cfg_tecnica(c))
    cfg.update(c.config)
    caminho = os.path.join(pasta, "config.yaml")
    with open(caminho, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# Cenario de teste '{nome}' (dados sinteticos).\n")
        fh.writelines(f"{k}: {v if v != '' else chr(34) * 2}\n" for k, v in cfg.items())
    return caminho


def _ler_resumo(raiz: str) -> str:
    for base, _dirs, arquivos in os.walk(raiz):
        for n in arquivos:
            if n in ("resumo_modelo.txt", "model_summary.txt"):
                with open(os.path.join(base, n), encoding="utf-8", errors="replace") as fh:
                    return fh.read()
    return ""


def rodar(nome: str, pasta: str, seed: int = 42, tempo_max: int = 900, nivel: str = "facil") -> Resultado:
    cfg = gerar(nome, pasta, seed, nivel)
    env = dict(os.environ, GUARACI_IDIOMA="pt", MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    p = subprocess.run([sys.executable, "-m", "guaraci", "run", cfg], cwd=os.path.dirname(cfg), env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=tempo_max,
                       stdin=subprocess.DEVNULL)
    return Resultado(p.returncode, p.stdout + p.stderr, _ler_resumo(os.path.join(os.path.dirname(cfg), "resultados")))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python scripts/cenarios_imperfeitos.py", description=__doc__.splitlines()[0])
    ap.add_argument("nomes", nargs="*", help="cenarios a rodar (padrao: todos)")
    ap.add_argument("--pasta", default="saida_cenarios", help="onde escrever dados e resultados")
    ap.add_argument("--listar", action="store_true", help="so' lista os cenarios")
    ap.add_argument("--nivel", choices=list(NIVEIS), default="facil",
                    help="dificuldade dos dados (as expectativas foram calibradas no nivel facil)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    desconhecidos = [n for n in a.nomes if n not in CENARIOS_TESTE]
    if desconhecidos:
        ap.error(f"cenario desconhecido: {', '.join(desconhecidos)}")
    if a.listar:
        for c in CENARIOS_TESTE.values():
            print(f"{c.nome:28s} {c.descricao} Esperado: {c.esperado}.")
        return 0
    falhas = 0
    for n in a.nomes or CENARIOS_TESTE:
        r = rodar(n, os.path.join(a.pasta, n), seed=a.seed, nivel=a.nivel)
        c = CENARIOS_TESTE[n]
        problemas = c.conferir(r)
        estado = "ok" if not problemas else ("aberto" if c.aberto else "FALHA")
        falhas += estado == "FALHA"
        nota = "; ".join(problemas) + (f" [{c.aberto}]" if problemas and c.aberto else "")
        if c.aberto and not problemas:
            nota = "a limitacao marcada como aberta passou: tire a marca"
        print(f"{estado:8s}{n:28s}{nota}", flush=True)
        with open(os.path.join(a.pasta, n, "saida.txt"), "w", encoding="utf-8") as fh:
            fh.write(r.saida)
    print(f"{falhas} cenario(s) com comportamento diferente do esperado.")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
