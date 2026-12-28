"""Explicacao mostrada ao EDITAR um campo, para quem nao conhece os termos.

Cada edicao responde: o que e', qual o valor atual, o que da' para escolher, como mudar, o que muda
no resultado e o que significam as palavras usadas. As colunas possiveis de um campo "coluna de ..."
saem da propria tabela do usuario: nomes como lote ou fazenda so' valem se a tabela os tiver.
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

PT_EN = Tuple[str, str]

# palavra -> (regex PT+EN, definicao PT/EN). Aparece quando o texto do campo usa a palavra.
PALAVRAS: Dict[str, Tuple[str, PT_EN, PT_EN]] = {
    "amostra": (r"amostra|sample", ("Amostra", "Sample"), (
        "o material fisico que voce coletou (um frasco, um po'). Medir o mesmo frasco 3 vezes continua sendo 1 amostra.",
        "the physical material you collected (one vial, one powder). Measuring one vial 3 times is still 1 sample.")),
    "replica": (r"r[eé]plica|replicate", ("Replica", "Replicate"), (
        "medida repetida da mesma amostra. Tres leituras de um frasco sao 3 replicas.",
        "a repeated measurement of the same sample. Three readings of one vial are 3 replicates.")),
    "lote": (r"\blotes?\b|batch", ("Lote", "Batch"), (
        "material produzido ou preparado de uma vez. Amostras do mesmo lote se parecem.",
        "material produced or prepared in one go. Samples from one batch look alike.")),
    "fazenda": (r"fazenda|\bfarm", ("Fazenda", "Farm"), (
        "so' um exemplo de origem. Vale apenas se a SUA tabela tiver uma coluna com a fazenda de cada linha.",
        "only an example of origin. It applies only if YOUR table has a column with each row's farm.")),
    "sessao": (r"sess[aã]o|sess[oõ]es|session", ("Sessao", "Session"), (
        "uma rodada de medicao (mesmo dia, mesmo ajuste do aparelho).",
        "one round of measuring (same day, same instrument setup).")),
    "grupo": (r"\bgrupos?\b|\bgroups?\b|grouping", ("Grupo", "Group"), (
        "as linhas que precisam ficar juntas no teste, por serem do mesmo material (ex.: replicas de um frasco).",
        "the rows that must stay together in testing because they are the same material (e.g. replicates of a vial).")),
    "classe": (r"\bclasses?\b", ("Classe", "Class"), (
        "a categoria que voce quer reconhecer (ex.: especie, origem, puro ou adulterado).",
        "the category you want to recognise (e.g. species, origin, pure or adulterated).")),
    "teor": (r"\bteor\b|concentra|content|concentration", ("Teor", "Content"), (
        "um numero que voce mediu por outro metodo e quer estimar (ex.: % de mistura, umidade).",
        "a number you measured by another method and want to estimate (e.g. % of blend, moisture).")),
    "validacao": (r"valida[cç]|validation|\bdobras?\b|\bfolds?\b", ("Validacao e dobra", "Validation and fold"), (
        "o teste do modelo: separa uma parte dos dados (a dobra), ajusta com o resto e confere na parte separada.",
        "testing the model: hold one part of the data aside (the fold), fit on the rest, check on the held part.")),
    "holdout": (r"holdout", ("Holdout", "Holdout"), (
        "parte dos dados guardada desde o inicio, usada so' no teste final.",
        "data set aside from the start and used only for the final test.")),
    "modelo": (r"\bmodel", ("Modelo", "Model"), (
        "a regra que o programa aprende dos dados para classificar ou estimar.",
        "the rule the program learns from the data to classify or estimate.")),
    "espectro": (r"espectr|spectr", ("Espectro", "Spectrum"), (
        "a curva medida pelo aparelho para uma amostra (sinal em cada ponto do eixo).",
        "the curve the instrument measured for one sample (signal at each axis point).")),
    "preprocessamento": (r"pr[eé]-?processamento|preprocessing", ("Pre-processamento", "Preprocessing"), (
        "correcoes no sinal antes do modelo (tirar linha de base, ruido, diferencas de espalhamento).",
        "corrections to the signal before modelling (baseline, noise, scatter differences).")),
    "valorp": (r"valor-p|p-valor|p-value|signific", ("Valor-p e significancia", "P-value and significance"), (
        "o valor-p diz o quanto o resultado poderia ser acaso; abaixo do nivel escolhido (ex.: 0,05) e chamado significativo.",
        "the p-value says how far the result could be chance; below the chosen level (e.g. 0.05) it is called significant.")),
    "calibracao": (r"calibra|calibrat", ("Calibracao", "Calibration"), (
        "as amostras usadas para ajustar o modelo; as outras servem para conferir.",
        "the samples used to fit the model; the others are for checking it.")),
    "lv": (r"vari[aá]ve(l|is) latentes?|latent variable|\bLVs?\b|componente|component", ("Componente", "Component"), (
        "cada direcao de variacao que o modelo usa para resumir os dados. Muitas demais decoram o ruido.",
        "each direction of variation the model uses to summarise the data. Too many fit the noise.")),
}

# Campos de configuracao cujo valor e' o NOME de uma coluna da tabela do usuario.
CAMPOS_COLUNA = ("coluna_classe", "coluna_concentracao", "coluna_grupo", "icp_coluna_amostra",
                 "icp_coluna_tipo", "icp_coluna_sessao", "icp_padrao_interno")
# Chaves dos formularios que pedem nome de coluna.
CHAVES_COLUNA_FORMULARIO = ("alvo", "grupo", "unidade", "lote", "id", "bloco", "resposta", "variaveis",
                            "classe", "teor")

# O que acontece quando um campo de coluna fica vazio.
VAZIO: Dict[str, PT_EN] = {
    "coluna_concentracao": ("vazio: o programa so' classifica, nao estima teor.",
                            "empty: the program only classifies, it estimates no content."),
    "coluna_grupo": ("vazio: o programa nao sabe quais linhas sao a mesma amostra; a rodada com modelo e' recusada.",
                     "empty: the program cannot tell which rows are the same sample; a run with a model is refused."),
}


def palavras(textos: str, lang: str = "PT", sempre: Tuple[str, ...] = (), maximo: int = 5) -> List[PT_EN]:
    """(palavra, definicao) das palavras de `PALAVRAS` presentes em `textos`; `sempre` entram primeiro."""
    i = 1 if lang == "EN" else 0
    nomes = list(sempre)
    for nome, (regex, _r, _d) in PALAVRAS.items():
        if nome not in nomes and re.search(regex, textos, re.IGNORECASE):
            nomes.append(nome)
    return [(PALAVRAS[n][1][i], PALAVRAS[n][2][i]) for n in nomes[:maximo]]


def efeito(impacto: str) -> str:
    """O texto de impacto sem a etiqueta interna (ANALITICO, VISUAL...)."""
    limpo = re.sub(r"^(ANALITICO|ANALYTICAL|INFORMATIVO|INFORMATIVE|VISUAL|AVANCADO|ADVANCED)[^—]*—\s*", "", impacto)
    return limpo[:1].upper() + limpo[1:]


def como_mudar(tipo: str, lang: str = "PT", opcional: bool = False) -> str:
    """Instrucao de digitacao conforme o tipo do campo."""
    i = 1 if lang == "EN" else 0
    base = {
        "bool": ("digite 1 (sim) ou 2 (nao).", "type 1 (yes) or 2 (no)."),
        "choice": ("digite o numero de uma das opcoes abaixo.", "type the number of one option below."),
        "preproc": ("digite o numero de uma das opcoes abaixo.", "type the number of one option below."),
        "int": ("digite um numero inteiro (ex.: 10).", "type a whole number (e.g. 10)."),
        "float": ("digite um numero (ex.: 0.25).", "type a number (e.g. 0.25)."),
        "list": ("digite os itens separados por virgula.", "type the items separated by commas."),
        "recorte": ("digite 4 numeros de 0 a 1: x0, y0, x1, y1.", "type 4 numbers from 0 to 1: x0, y0, x1, y1."),
        "coluna": ("digite o numero da coluna na lista abaixo, ou o nome dela.",
                   "type the column number from the list below, or its name."),
    }.get(tipo, ("digite o novo valor.", "type the new value."))[i]
    fim = " Enter keeps the current one." if i else " Enter mantem o atual."
    return base[:1].upper() + base[1:] + fim


def colunas_da_tabela(caminho: Any, variavel_dados: str = "", variavel_eixo: str = "",
                      maximo: int = 30) -> List[Tuple[str, str]]:
    """[(coluna, exemplos)] das colunas de texto/metadado da tabela: ficam de fora as de nome numerico
    (os numeros de onda). Arquivo ausente ou ilegivel devolve lista vazia."""
    if not caminho or not os.path.isfile(str(caminho)):
        return []
    try:
        from guaraci.dados_io import _ler_tabela_csv
        df = _ler_tabela_csv(str(caminho), variavel_dados=variavel_dados, variavel_eixo=variavel_eixo)
    except Exception:  # noqa: BLE001 -- a explicacao nunca derruba a edicao
        return []
    saida: List[Tuple[str, str]] = []
    for col in df.columns:
        nome = str(col).strip()
        try:
            float(nome.replace(",", "."))
            continue
        except ValueError:
            pass
        valores = df[col].dropna().astype(str).unique()
        ex = ", ".join(valores[:3]) + (", ..." if len(valores) > 3 else "")
        saida.append((str(col), ex))
        if len(saida) >= maximo:
            break
    return saida


def coluna_escolhida(digitado: str, colunas: List[Tuple[str, str]]) -> Optional[str]:
    """Nome da coluna para o numero digitado; None se nao for um numero da lista."""
    d = digitado.strip()
    if d.lower().startswith("r:"):          # "r:2" = resposta numerica na coluna 2
        nome = coluna_escolhida(d[2:], colunas)
        return f"r:{nome}" if nome else None
    if d.isdigit() and 1 <= int(d) <= len(colunas):
        return colunas[int(d) - 1][0]
    return None


# Efeito de cada opcao das listas das telas-formulario: (chave do campo, valor) -> PT/EN.
OPCOES_FORMULARIO: Dict[Tuple[str, str], PT_EN] = {
    ("grade", ""): ("cada grafico fica com a grade que o programa ja usa.", "each chart keeps the grid the program already uses."),
    ("grade", "true"): ("linhas de grade em todos os graficos.", "grid lines on every chart."),
    ("grade", "false"): ("nenhum grafico com grade.", "no chart has a grid."),
    ("sem_titulos", ""): ("cada figura sai com o titulo que o programa escreve.", "each figure keeps the title the program writes."),
    ("sem_titulos", "true"): ("nenhuma figura tem titulo; a legenda vai no seu texto.", "no figure has a title; the caption goes in your text."),
    ("alvo", "C"): ("o plano pede sessoes suficientes para a taxa de erro da identificacao da classe.",
                    "the plan asks for enough sessions for the class identification error rate."),
    ("alvo", "D"): ("o plano pede amostras puras suficientes para o teste de pureza de cada especie.",
                    "the plan asks for enough pure samples for each species' purity test."),
    ("metodo", "Kennard-Stone"): ("escolhe para calibrar as amostras mais diferentes entre si no espectro.",
                                  "picks for calibration the samples that differ most in their spectra."),
    ("metodo", "Duplex"): ("reparte os extremos entre calibracao e validacao.", "shares the extremes between calibration and validation."),
    ("metodo", "SPXY"): ("considera o espectro e o teor ao escolher; sem coluna de teor nao roda.",
                         "uses spectrum and content to choose; needs a content column."),
    ("metodo", "EPO"): ("remove dos espectros as direcoes que mudam com o fator incomodo.",
                        "removes from the spectra the directions that change with the nuisance factor."),
    ("metodo", "GLSW"): ("nao remove: diminui o peso do que muda com o fator incomodo.",
                         "removes nothing: lowers the weight of what changes with the nuisance factor."),
    ("metodo", "emsc"): ("testa a correcao de espalhamento e linha de base (EMSC).", "tests the scatter and baseline correction (EMSC)."),
    ("metodo", "osc"): ("testa a retirada da variacao sem relacao com a classe (OSC).", "tests removing variation unrelated to the class (OSC)."),
    ("metodo", "pds"): ("corrige cada ponto usando os vizinhos; serve quando as bandas se deslocam um pouco.",
                        "corrects each point from its neighbours; fits small band shifts."),
    ("metodo", "ds"): ("corrige cada ponto usando o espectro inteiro; pede mais amostras de transferencia.",
                       "corrects each point from the whole spectrum; needs more transfer samples."),
    ("metodo", "games-howell"): ("compara as medias dos grupos sem supor variacao igual entre eles.",
                                 "compares group means without assuming equal spread."),
    ("metodo", "auto"): ("o programa escolhe o teste conforme o numero de unidades e as diferencas de variacao, e diz por que.",
                         "the program picks the test from the number of units and the spread differences, and says why."),
    ("metodo", "tukey"): ("compara medias supondo variacao igual em todos os grupos.", "compares means assuming equal spread in all groups."),
    ("metodo", "kruskal-dunn"): ("compara pela ordem dos valores, sem supor distribuicao normal.",
                                 "compares by the order of the values, without assuming a normal distribution."),
    ("metodo", "recomendar"): ("so diz qual teste serve; nao roda a comparacao.", "only says which test fits; runs no comparison."),
    ("ajuste", "holm"): ("controla a chance de qualquer falso positivo; mais rigido.", "controls the chance of any false positive; stricter."),
    ("ajuste", "bh"): ("controla a fracao de falsos positivos entre os achados; acha mais diferencas, com mais risco.",
                       "controls the share of false positives among findings; finds more, at more risk."),
}


def texto_opcao(chave: str, valor: Any, lang: str = "PT") -> Optional[str]:
    """Efeito de uma opcao de lista num formulario, ou None."""
    t = OPCOES_FORMULARIO.get((chave, str(valor)))
    return t[1 if lang == "EN" else 0] if t else None


# Exemplos dos formularios que tem palavras em portugues: a versao mostrada na interface em ingles.
_EXEMPLOS_EN: Dict[str, str] = {
    "(vazio = a pasta da tabela)": "(empty = the table's folder)",
    "(vazio = a pasta da ultima tabela)": "(empty = the last table's folder)",
    "(vazio = escolhida por validacao)": "(empty = chosen by validation)",
    "3 (vazio = automatico)": "3 (empty = automatic)",
    "C:\\dados\\cubos": "C:\\data\\cubes",
    "ESA=Especie A, ESB=Especie B": "ESA=Species A, ESB=Species B",
    "Teor": "Content", "teor": "content", "teor, umidade": "content, moisture", "amostra": "sample", "lote": "batch",
    "origem": "origin", "classe  |  r:teor": "class  |  r:content", "dados_nir  |  nir.csv": "data_nir  |  nir.csv",
    "dia_de_analise": "analysis_day", "amostras_novas.csv": "new_samples.csv",
    "amostras_novas_predicao.csv": "new_samples_prediction.csv", "dados/especies": "data/species",
    "espectros.csv (1 amostra por linha)": "spectra.csv (1 sample per row)", "escravo.csv": "slave.csv",
    "mestre.csv": "master.csv", "novos.csv": "new.csv", "novos_escravo.csv": "new_slave.csv",
    "fig1_pca_scores=PCA das amostras": "fig1_pca_scores=PCA of the samples",
    "iodo_adulterantes.csv (letra,iodo)": "iodine_adulterants.csv (letter,iodine)",
    "iodo_especies.csv (especie,iodo)": "iodine_species.csv (species,iodine)", "laudo, artigo": "report, paper",
    "meu_modelo.joblib": "my_model.joblib", "nomes.csv (letra,nome)": "names.csv (letter,name)",
    "pdf,xlsx  (pdf, docx, xlsx, tex, pptx ou todos)": "pdf,xlsx  (pdf, docx, xlsx, tex, pptx or todos)",
    "plano_coleta": "sampling_plan", "referencia.csv": "reference.csv", "resultados_pares": "pair_results",
    "resultados_pares/tabela_pares.csv": "pair_results/tabela_pares.csv", "resultados/.../PLSDA_OE_...": "results/.../PLSDA_OE_...",
    "selecao_amostras.csv": "sample_selection.csv", "tabela.csv": "table.csv",
}


def exemplo(texto: str, lang: str = "PT") -> str:
    """O exemplo de um campo de formulario no idioma da interface."""
    if lang != "EN":
        return texto
    return _EXEMPLOS_EN.get(texto, texto.replace("(padrao)", "(default)"))
