"""assistente_operador.py -- o que o assistente do terminal faz pelo operador depois (e antes) de rodar.

Tres perguntas, respondidas por regras fixas (sem LLM, sem rede):

- que rodadas existem (`achar_rodadas`), para ninguem digitar caminho de pasta de memoria;
- o que fazer agora (`plano`, `plano_sem_rodada`): passos em ordem de gravidade, cada um com o motivo e a tela;
- que cuidados valem para este momento (`dicas`).

Nada aqui calcula metrica nem repete a interpretacao: os niveis e textos sao os de `pre_interpretacao`, e as
regras de configuracao sao as de `assistente_regras`. Fora do nucleo congelado. Teste:
tests/test_assistente_operador.py. Documentacao: MANUAL.md, secao 5.4c.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

__all__ = ["Rodada", "Passo", "achar_rodadas", "eh_rodada", "plano", "plano_sem_rodada", "dicas", "o_que_e", "explicar_item"]

_PROFUNDIDADE = 3


@dataclass(frozen=True)
class Rodada:
    pasta: str
    mtime: float

    @property
    def nome(self) -> str:
        return os.path.basename(os.path.normpath(self.pasta))

    def quando(self) -> str:
        return time.strftime("%d/%m/%Y %H:%M", time.localtime(self.mtime))


@dataclass(frozen=True)
class Passo:
    texto: str          # o que fazer
    motivo: str         # o numero ou problema que pede o passo
    tela: str = ""      # id da tela no catalogo ("" = fora do programa)
    leitura: Any = None  # o item da pre-interpretacao que pediu o passo (para a ajuda "?")


def _resumo_de(pasta: str) -> str:
    from guaraci.config import NOME_RELATORIOS, nomes_pasta_execucao
    for sub in nomes_pasta_execucao(NOME_RELATORIOS):
        cam = os.path.join(pasta, sub, "resumo_modelo.txt")
        if os.path.isfile(cam):
            return cam
    return ""


def eh_rodada(pasta: str) -> bool:
    return bool(pasta) and os.path.isdir(pasta) and bool(_resumo_de(pasta))


def achar_rodadas(raizes: Sequence[str], limite: int = 8) -> List[Rodada]:
    """Rodadas terminadas (tem resumo_modelo.txt) ate' 3 pastas abaixo de cada raiz, da mais nova para a mais antiga."""
    achadas: dict = {}
    for raiz in raizes:
        if not raiz or not os.path.isdir(raiz):
            continue
        raiz = os.path.abspath(raiz)
        base = raiz.rstrip(os.sep).count(os.sep)
        for pasta, subpastas, _arquivos in os.walk(raiz):
            subpastas[:] = [s for s in subpastas if not s.startswith(".") and s not in ("node_modules", "__pycache__")]
            resumo = _resumo_de(pasta)
            if resumo:
                try:
                    achadas[pasta] = os.path.getmtime(resumo)
                except OSError:
                    pass
                subpastas[:] = []
            elif pasta.rstrip(os.sep).count(os.sep) - base >= _PROFUNDIDADE:
                subpastas[:] = []
    ordem = sorted(achadas.items(), key=lambda kv: kv[1], reverse=True)
    return [Rodada(p, m) for p, m in ordem[:limite]]


# ------------------------------------------------------------------ o que fazer agora
# prefixo do id da leitura -> (tela, o que fazer PT, o que fazer EN). A primeira entrada que casa vale.
_ACOES: Tuple[Tuple[str, str, str, str], ...] = (
    ("sem_resumo", "rodar", "Rode a análise de novo: a pasta não tem o resumo.", "Run the analysis again: the folder has no summary."),
    ("auditoria:", "auditoria", "Corrija o delineamento (grupos, réplicas, sessões) antes de citar qualquer número e rode de novo.",
     "Fix the design (groups, replicates, sessions) before citing any number, then run again."),
    ("regra:", "checar", "Resolva o achado do assistente abaixo e confira de novo.", "Solve the assistant finding below and check again."),
    ("garantia_agrupamento", "dados", "Confirme a coluna de grupo: réplicas da mesma amostra precisam ficar do mesmo lado.",
     "Confirm the group column: replicates of one sample must stay on the same side."),
    ("holdout_vs_acaso", "validacao", "Junte mais amostras independentes no teste ou reveja pré-processamento e classes; o acerto não está separado do acaso.",
     "Add independent test samples or review pre-processing and classes; the hit rate is not separated from chance."),
    ("sem_holdout", "validacao", "Separe um conjunto de teste (holdout) e rode de novo.", "Hold out a test set and run again."),
    ("acerto_por_classe", "", "Abra o gráfico da matriz de confusão e veja com qual classe a pior se confunde; colete mais amostras dela.",
     "Open the confusion matrix plot, see which class the worst one is confused with, and collect more samples of it."),
    ("ic_nao_estimavel", "planejamento", "Há poucas unidades por classe para dar incerteza: planeje mais amostras independentes.",
     "Too few units per class to state uncertainty: plan more independent samples."),
    ("holdout_vs_cv", "validacao", "O teste discorda da validação cruzada: confira grupos, sessões e amostras extremas.",
     "The test disagrees with cross-validation: check groups, sessions and extreme samples."),
    ("r2", "preproc", "O modelo explica pouco do teor: confira a referência de laboratório, o pré-processamento e a faixa usada.",
     "The model explains little of the content: check the lab reference, pre-processing and the range used."),
    ("rpd", "modelo", "Compare o RMSEP com o erro aceito pelo seu método; se não servir, amplie a faixa de teores ou o número de amostras.",
     "Compare RMSEP with the error your method accepts; if it does not fit, widen the content range or add samples."),
    ("loq_", "", "Não reporte como quantificação teores abaixo do LOQ.", "Do not report contents below the LOQ as quantification."),
    ("intervalo_predicao_", "planejamento", "Junte grupos independentes (19 ou mais) antes de dar margem de erro por amostra.",
     "Gather independent groups (19 or more) before giving a per-sample error margin."),
    ("fora_", "", "Veja no gráfico de T² e Q (pasta Graficos) as amostras fora do limite e se vêm da mesma sessão ou lote.",
     "Look at the samples outside the limits in the T² and Q plot (Plots folder) and whether they share a session or batch."),
    ("pca_separacao", "preproc", "As classes se misturam na PCA: olhe o modelo supervisionado e teste outro pré-processamento.",
     "Classes mix in the PCA: look at the supervised model and try another pre-processing."),
    ("pca_sem_numeros", "rodar", "Rode de novo para ter a leitura da PCA.", "Run again to get the PCA reading."),
    ("sem_auditoria", "rodar", "Rode de novo: sem a auditoria não se sabe se a validação é honesta.",
     "Run again: without the audit it is unknown whether validation is honest."),
)


def plano(pi: Any, lang: str = "PT") -> List[Passo]:
    """Passos para a rodada lida em `pre_interpretacao` (`pi.leituras` ja' vem da mais grave para a menos)."""
    en = str(lang).upper() == "EN"
    passos: List[Passo] = []
    feitos: set = set()
    for x in pi.leituras:
        if x.nivel not in ("ruim", "inconclusivo", "medio"):
            continue
        for prefixo, tela, pt_txt, en_txt in _ACOES:
            if x.id == prefixo or (prefixo.endswith((":", "_")) and x.id.startswith(prefixo)):
                texto = en_txt if en else pt_txt
                if prefixo == "regra:" and x.texto:
                    texto = x.texto          # a propria regra ja' diz a causa e a acao
                if texto not in feitos:
                    feitos.add(texto)
                    passos.append(Passo(texto, f"{x.titulo}" + (f": {x.numero}" if x.numero else ""), tela, x))
                break
    if any(x.id.startswith("auditoria:") for x in pi.leituras):
        return passos                        # com problema critico nao se sugere relatorio nem predicao
    ruim = any(x.nivel == "ruim" for x in pi.leituras)
    passos.append(Passo(
        ("Write the report, citing the caveats above." if passos else "Write the report of this run.") if en else
        ("Gere o relatório, citando as ressalvas acima." if passos else "Gere o relatório desta rodada."),
        "Keeps numbers, plots and settings together." if en else "Guarda números, gráficos e configuração juntos.", "relatorios"))
    if not ruim and pi.tipo in ("classificacao", "quantificacao"):
        passos.append(Passo(
            "Before routine use, test on new samples the model has never seen (batch prediction)." if en else
            "Antes de usar na rotina, teste em amostras novas que o modelo nunca viu (predição em lote).",
            "Internal validation does not replace new samples." if en else "Validação interna não substitui amostra nova.", "predicao"))
    return passos


def plano_sem_rodada(cfg: Any, lang: str = "PT") -> List[Passo]:
    """Ainda nao ha' rodada: o que falta para a primeira, a partir da configuracao."""
    from guaraci import assistente_regras as ar
    en = str(lang).upper() == "EN"
    passos: List[Passo] = []
    modo = str(getattr(cfg, "mode", "") or "")
    pasta, arquivo = str(getattr(cfg, "input_folder", "") or ""), str(getattr(cfg, "csv_file", "") or "")
    if modo != "sintetico" and not (os.path.isdir(pasta) or os.path.isfile(arquivo)):
        passos.append(Passo("Point to your data (folder or table)." if en else "Aponte os seus dados (pasta ou tabela).",
                            "No data file or folder found in the configuration." if en else
                            "Nenhum arquivo ou pasta de dados na configuração.", "dados"))
        passos.append(Passo("No data yet? Run the guided example to see what comes out." if en else
                            "Ainda sem dados? Rode o exemplo guiado para ver o que sai.", "-", "exemplo"))
        return passos
    for a in ar.avaliar(cfg, None, None, "EN" if en else "PT", momentos=["config"]):
        if a.severidade in ("critico", "aviso"):
            passos.append(Passo(a.fazer, a.mensagem, "checar"))
    passos.append(Passo("Check the data before running (classes, groups, format)." if en else
                        "Confira os dados antes de rodar (classes, grupos, formato).",
                        "It is cheaper than finding out after the run." if en else
                        "Sai mais barato que descobrir depois da rodada.", "checar"))
    passos.append(Passo("Run the analysis." if en else "Rode a análise.",
                        "The reading of the results comes with it." if en else "A leitura dos resultados vem junto.", "rodar"))
    return passos


# ------------------------------------------------------------------ dicas
def dicas(cfg: Any, pi: Optional[Any] = None, lang: str = "PT") -> List[str]:
    """Poucas dicas, escolhidas pelo momento: configuracao atual e tipo da ultima rodada."""
    en = str(lang).upper() == "EN"
    out: List[Tuple[str, str]] = []
    modo = str(getattr(cfg, "mode", "") or "")
    if modo == "sintetico":
        out.append(("Você está em dados sintéticos: servem para aprender, não para citar.",
                    "You are on synthetic data: good for learning, not for citing."))
    elif not (getattr(cfg, "group_column", "") or getattr(cfg, "group_by_mae_id", False) or getattr(cfg, "group_file", "")):
        out.append(("Tem réplicas da mesma amostra? Declare o grupo em Dados, senão o acerto sai inflado.",
                    "Replicates of the same sample? Declare the group in Data, or the hit rate comes out inflated."))
    out.append(("Nunca escolha pré-processamento ou número de variáveis latentes olhando o conjunto de teste.",
                "Never choose pre-processing or latent variables by looking at the test set."))
    tipo = getattr(pi, "tipo", "")
    if tipo == "classificacao" and any(x.id == "regra:acuracia_perfeita" for x in pi.leituras):
        out.append(("Acerto de 100 % é motivo para desconfiar: procure classe confundida com sessão ou lote.",
                    "A 100 % hit rate is a reason for suspicion: look for class confounded with session or batch."))
    elif tipo == "quantificacao":
        out.append(("Reporte o erro (RMSEP) na unidade do seu teor, não só o R².",
                    "Report the error (RMSEP) in the unit of your content, not only R²."))
    elif tipo == "exploratorio":
        out.append(("PCA mostra agrupamentos, não prova classificação: para isso é preciso um modelo validado.",
                    "PCA shows groupings, it does not prove classification: that needs a validated model."))
    out.append(("No relatório, informe quantas amostras físicas há, não só quantas leituras.",
                "In the report, state how many physical samples there are, not only how many readings."))
    out.append(("Salve a configuração (menu 1.4) antes de mudar opções: assim a rodada pode ser repetida.",
                "Save the configuration (menu 1.4) before changing options, so the run can be repeated."))
    return [e if en else p for p, e in out]


# ------------------------------------------------------------------ "o que e' isto?" (sob demanda, na ajuda ?)
# Termos que o glossario do catalogo nao tem (os demais vem de `assistente.explicar`).
_TERMOS_EXTRA = {
    "DModX": ("distância de uma amostra ao modelo: quanto do espectro dela o modelo não consegue descrever.",
              "distance of a sample to the model: how much of its spectrum the model cannot describe."),
    "T²": ("quão longe a amostra está do centro, dentro do modelo (amostra extrema).",
           "how far the sample is from the centre, inside the model (extreme sample)."),
    "Q": ("o que sobra do espectro depois do modelo (resíduo): algo que o modelo não viu.",
          "what is left of the spectrum after the model (residual): something the model has not seen."),
    "R²": ("fração da variação do teor que o modelo explica; 1 é tudo, 0 é o mesmo que prever a média.",
           "fraction of the content variation the model explains; 1 is all, 0 is no better than the mean."),
    "PCA": ("resumo dos espectros em poucos eixos, sem usar as classes; mostra agrupamentos, não classifica.",
            "summary of the spectra in a few axes, without using the classes; shows groupings, does not classify."),
}
# trecho do titulo do item -> termo do glossario
_NO_TITULO = (("DModX", "DModX"), ("T²", "T²"), (" Q ", "Q"), ("R²", "R²"), ("R2", "R²"), ("RPD", "rpd"), ("LOQ", "loq"),
              ("RMSEP", "rmsep"), ("RMSECV", "rmsecv"), ("PCA", "PCA"), ("holdout", "holdout"), ("PLS-DA", "PLS-DA"),
              ("validação cruzada", "validacao cruzada"), ("cross-validation", "validacao cruzada"))


def o_que_e(titulo: str, lang: str = "PT") -> List[str]:
    """Explicacao curta dos termos que aparecem no titulo de um item (glossario do catalogo + os que faltam nele)."""
    from guaraci import assistente as ass
    en = str(lang).upper() == "EN"
    out: List[str] = []
    texto = f" {titulo} "
    for trecho, termo in _NO_TITULO:
        if trecho.lower() not in texto.lower():
            continue
        if termo in _TERMOS_EXTRA:
            linha = f"{termo}: {_TERMOS_EXTRA[termo][1 if en else 0]}"
        else:
            e = ass.explicar(termo, "EN" if en else "PT")
            if e is None:
                continue
            linha = ass.formatar_explicacao(e).splitlines()[0]
        if linha not in out:
            out.append(linha)
    return out


def explicar_item(x: Any, pasta: str = "", lang: str = "PT") -> str:
    """Texto da ajuda de um item lido: o que e', o numero, por que o veredito (criterio e fonte) e onde ver."""
    from guaraci.pre_interpretacao import NIVEIS
    en = str(lang).upper() == "EN"
    _s, pt_nivel, en_nivel = NIVEIS[x.nivel]
    partes: List[str] = []
    termos = o_que_e(x.titulo, lang)
    if termos:
        partes.append(("What it is: " if en else "O que é: ") + "\n".join(termos))
    for rot_pt, rot_en, valor in (("Veredito", "Verdict", en_nivel if en else pt_nivel), ("Número", "Number", x.numero),
                                  ("Por quê", "Why", x.criterio), ("O que indica", "What it indicates", x.texto),
                                  ("Fonte", "Source", x.fonte),
                                  ("Onde ver", "Where to look", ", ".join(os.path.join(pasta, f) for f in x.figuras))):
        if valor:
            partes.append(f"{rot_en if en else rot_pt}: {valor}")
    return "\n\n".join(partes)
