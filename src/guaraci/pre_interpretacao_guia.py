"""pre_interpretacao_guia.py -- os textos que ensinam a ler a pre-interpretacao: por item, o que pode indicar, o que
nao permite concluir e o que fazer; e o glossario dos termos (tela "Termos dos resultados" do terminal e o fim de
pre_interpretacao.md).

So' dados, PT e EN. Regra de redacao: nada aqui afirma uma causa. O programa calcula numeros; "pode indicar" lista
explicacoes possiveis que ele NAO testou, e por isso cada item tambem diz o que o numero nao permite concluir.
"""
from __future__ import annotations

import re
from typing import Dict, List, NamedTuple, Tuple

__all__ = ["AVISOS", "AVISOS_AUDITORIA", "GUIA", "TERMOS", "Termo", "orientar", "orientar_aviso", "termos_dos_itens"]

Par = Tuple[str, str]
Trio = Tuple[Par, Par, Par]        # (pode indicar, nao permite concluir, o que fazer)

#: chave = comeco do id do item; dentro, por nivel ("*" = qualquer outro).
GUIA: Dict[str, Dict[str, Trio]] = {
    "holdout_vs_acaso": {
        "ok": (("Há informação nos espectros que acompanha as classes. Se cada classe foi medida em um dia, lote ou preparo próprio, o que acompanha pode ser isso, e não a amostra: o número não distingue.",
                "There is information in the spectra that follows the classes. If each class was measured on its own day, batch or preparation, what it follows may be that and not the sample: the number cannot tell."),
               ("Não diz por que o modelo separa as classes, nem que ele acerta em amostras de outra origem, safra, lote ou aparelho.",
                "It does not say why the model separates the classes, nor that it works on samples of another origin, season, batch or instrument."),
               ("Antes de citar: confira na ficha anti-vazamento como as amostras foram separadas, informe o intervalo junto do acerto e teste com amostras coletadas depois.",
                "Before citing: check in the leakage sheet how samples were split, report the interval with the hit rate and test on samples collected later.")),
        "medio": (("O teste pode ser pequeno demais para mostrar a diferença, ou o modelo pode acertar pouco além do chute.",
                   "The test may be too small to show the difference, or the model may do little better than guessing."),
                  ("Não dá para dizer que o modelo funciona, nem que não funciona.", "It cannot be said that the model works, nor that it does not."),
                  ("Separe mais amostras independentes para o teste (réplicas da mesma amostra não contam como novas).",
                   "Set aside more independent samples for testing (replicates of the same sample do not count as new ones).")),
        "ruim": (("Os espectros podem não ter a diferença entre as classes, o pré-processamento pode estar apagando essa diferença, ou há rótulos trocados. O programa não testou qual.",
                  "The spectra may not carry the difference between classes, pre-processing may be removing it, or labels may be swapped. The program did not test which."),
                 ("Não prova que as classes são iguais, só que este modelo, com estes dados, não as separou no teste.",
                  "It does not prove the classes are the same, only that this model, on these data, did not separate them on the test."),
                 ("Não use o modelo. Confira os rótulos, olhe os espectros por classe e compare outros pré-processamentos sem escolher pelo resultado do teste.",
                  "Do not use the model. Check the labels, look at the spectra by class and compare other pre-processing without choosing by the test result.")),
        "*": (("Com um problema crítico de delineamento, o acerto pode vir de algo que não é a classe.",
               "With a critical design problem, the hit rate may come from something that is not the class."),
              ("Este número não pode ser julgado nem citado.", "This number can be neither judged nor cited."),
              ("Resolva primeiro o problema crítico listado no delineamento e rode de novo.",
               "Fix the critical problem listed under design first and run again.")),
    },
    "sem_holdout": {"*": (
        ("O desempenho em amostras novas pode ser pior do que o da validação cruzada.", "Performance on new samples may be worse than in cross-validation."),
        ("Não dá para dizer quanto o modelo erra em amostras que ele nunca viu.", "It cannot be said how much the model misses on samples it has never seen."),
        ("Reserve um conjunto de teste (holdout) antes de montar o modelo, ou colete amostras novas para testar.",
         "Set aside a test (holdout) set before building the model, or collect new samples to test it."))},
    "acerto_por_classe": {
        "ok": (("As classes parecem ter dificuldade parecida para este modelo.", "The classes seem about equally difficult for this model."),
               ("É da validação cruzada: não vale como acerto em amostras novas.", "It comes from cross-validation: it does not count as the hit rate on new samples."),
               ("Nada a corrigir aqui; confirme no teste (holdout).", "Nothing to fix here; confirm on the test (holdout) set.")),
        "*": (("A classe que mais erra pode ter poucas amostras, variar muito por dentro ou ter espectro parecido com o de outra. O programa não testou qual.",
               "The most missed class may have few samples, vary a lot inside, or have spectra close to another one. The program did not test which."),
              ("Não diz com qual classe ela se confunde nem por quê.", "It does not say which class it is confused with, nor why."),
              ("Abra a matriz de confusão, veja com quem ela se confunde e confira quantas amostras essa classe tem.",
               "Open the confusion matrix, see which class it is mixed with and check how many samples it has.")),
    },
    "ic_nao_estimavel": {"*": (
        ("Acontece quando todas as reamostragens dão o mesmo valor, o que é comum com acerto de 100 % ou poucos grupos por classe.",
         "It happens when every resample gives the same value, common with a 100 % hit rate or few groups per class."),
        ("Não quer dizer que a incerteza é zero.", "It does not mean the uncertainty is zero."),
        ("Cite o acerto com o número de unidades independentes; para ter margem de erro, teste com mais amostras independentes.",
         "Cite the hit rate with the number of independent units; to get an error margin, test on more independent samples."))},
    "holdout_vs_cv": {
        "ok": (("A validação cruzada não parece ter sido otimista.", "Cross-validation does not seem to have been optimistic."),
               ("Não diz se o erro é pequeno o bastante para o seu uso.", "It does not say whether the error is small enough for your use."),
               ("Compare o RMSEP com o erro que o seu método aceita.", "Compare the RMSEP with the error your method accepts.")),
        "*": (("A validação cruzada pode estar otimista (grupos parecidos entre as partes, variáveis latentes demais) ou as amostras de teste podem estar na borda da faixa. O programa não testou qual.",
               "Cross-validation may be optimistic (similar groups across folds, too many latent variables) or the test samples may sit at the edge of the range. The program did not test which."),
              ("Não dá para usar o erro da validação cruzada como o erro do método.", "The cross-validation error cannot be used as the method error."),
              ("Informe o RMSEP do teste, não o RMSECV; confira os teores das amostras de teste e o número de variáveis latentes.",
               "Report the test RMSEP, not the RMSECV; check the contents of the test samples and the number of latent variables.")),
    },
    "sem_holdout_reg": {"*": (
        ("O erro em amostras novas pode ser maior que o RMSECV.", "The error on new samples may be larger than the RMSECV."),
        ("Não dá para dizer quanto o modelo erra em amostras que ele nunca viu.", "It cannot be said how much the model errs on samples it has never seen."),
        ("Reserve um conjunto de teste antes de montar o modelo.", "Set aside a test set before building the model."))},
    "r2": {
        "ok": (("O previsto acompanha o valor de referência ao longo da faixa medida.", "Predictions follow the reference values over the measured range."),
               ("R² alto não diz que o erro é pequeno: uma faixa larga de teores já aumenta o R².", "A high R² does not say the error is small: a wide content range already raises R²."),
               ("Decida pelo RMSEP, comparado com o erro aceito pelo seu método.", "Decide by the RMSEP, compared with the error your method accepts.")),
        "*": (("O espectro pode carregar pouca informação sobre o teor, a referência pode ter erro grande ou a faixa de teores é estreita. O programa não testou qual.",
               "The spectrum may carry little information on the content, the reference may have a large error or the content range is narrow. The program did not test which."),
              ("Não dá para quantificar com este modelo.", "This model cannot be used to quantify."),
              ("Confira os valores de referência, veja o gráfico predito × referência e procure amostras muito fora da reta.",
               "Check the reference values, look at the predicted × reference plot and search for samples far from the line.")),
    },
    "rpd": {
        "ok": (("O erro é pequeno em comparação com a variação dos teores destes dados.", "The error is small compared with the spread of the contents in these data."),
               ("O RPD cresce com uma faixa mais larga: não garante que o erro serve ao seu uso.", "RPD grows with a wider range: it does not guarantee the error suits your use."),
               ("Compare o RMSEP com o erro aceito pelo método oficial.", "Compare the RMSEP with the error the official method accepts.")),
        "*": (("O erro do modelo é grande perto da variação dos teores; pode servir, no máximo, para triagem, conforme a faixa acima.",
               "The model error is large next to the spread of the contents; at most it may serve for screening, according to the band above."),
              ("Não dá para relatar o teor previsto como resultado de análise.", "The predicted content cannot be reported as an analytical result."),
              ("Mais amostras espalhadas pela faixa e referência mais precisa costumam ser o primeiro passo.",
               "More samples spread over the range and a more precise reference are usually the first step.")),
    },
    "loq": {
        "ok": (("Os teores da faixa validada estão acima do limite calculado.", "The contents in the validated range are above the computed limit."),
               ("O LOQ calculado usa só o ruído entre réplicas: o limite real tende a ser maior.", "The computed LOQ uses only the noise between replicates: the real limit tends to be higher."),
               ("Não cite o LOQ sem dizer como foi calculado.", "Do not cite the LOQ without saying how it was computed.")),
        "medio": (("Os teores mais baixos da faixa podem estar abaixo do que o método mede.", "The lowest contents of the range may be below what the method measures."),
                  ("Valores previstos abaixo do LOQ não são quantificação.", "Values predicted below the LOQ are not quantification."),
                  ("Relate esses casos como abaixo do limite, ou estreite a faixa declarada.", "Report those cases as below the limit, or narrow the declared range.")),
        "*": (("O ruído entre réplicas é muito menor que o erro do modelo, então o cálculo sai otimista.", "The noise between replicates is much smaller than the model error, so the calculation comes out optimistic."),
              ("Não dá para afirmar qual é o limite de quantificação deste método.", "The quantification limit of this method cannot be stated."),
              ("Não relate este LOQ. Determine o limite com amostras de teor baixo conhecido.", "Do not report this LOQ. Determine the limit with samples of known low content.")),
    },
    "intervalo_predicao": {"*": (
        ("Há poucos grupos para calibrar a margem de erro.", "There are too few groups to calibrate the error margin."),
        ("Não dá para dizer quanto o teor de uma amostra nova pode estar errado.", "It cannot be said how far off the content of a new sample may be."),
        ("Aumente o número de grupos independentes (amostras físicas diferentes).", "Increase the number of independent groups (different physical samples)."))},
    "fora_": {
        "ok": (("A quantidade de amostras distantes é a que o limite de 95 % já prevê.", "The number of distant samples is what a 95 % limit already predicts."),
               ("Não garante que não há amostra estranha.", "It does not guarantee there is no odd sample."),
               ("Se houver amostras listadas, confira uma a uma; não as remova só por passarem do limite.",
                "If samples are listed, check them one by one; do not remove them just for passing the limit.")),
        "medio": (("Pode haver erro de medida, um lote ou sessão diferente, ou amostras de natureza diferente. O programa não testou qual.",
                   "There may be measurement errors, a different batch or session, or samples of a different nature. The program did not test which."),
                  ("Estar acima do limite não prova que a amostra está errada.", "Being above the limit does not prove the sample is wrong."),
                  ("Olhe o gráfico de T² e Q, abra os espectros dessas amostras e veja se vêm do mesmo dia ou lote; só exclua com motivo registrado.",
                   "Look at the T² and Q plot, open those spectra and see whether they come from the same day or batch; exclude only with a recorded reason.")),
        "*": (("As duas medidas usam limites calculados de formas diferentes.", "The two measures use limits computed in different ways."),
              ("Não dá para dizer se há excesso de amostras fora do modelo.", "It cannot be said whether there are too many samples outside the model."),
              ("Decida olhando o gráfico de T² e Q e os espectros.", "Decide by looking at the T² and Q plot and the spectra.")),
    },
    "pca_sem_numeros": {"*": (
        ("A rodada é de uma versão que não gravava esses números.", "The run comes from a version that did not save these numbers."),
        ("Nada sobre os gráficos da PCA.", "Nothing about the PCA plots."),
        ("Rode a análise de novo.", "Run the analysis again."))},
    "pca_variancia": {"*": (
        ("Quanto menor a soma, mais da variação dos espectros fica fora do gráfico de scores.", "The lower the sum, the more of the spectral variation is left out of the score plot."),
        ("Porcentagem alta não quer dizer modelo bom: a variação pode ser linha de base ou espalhamento.", "A high percentage does not mean a good model: the variation may be baseline or scatter."),
        ("Veja as próximas componentes no scree e nas cargas quais regiões pesam.", "See the next components in the scree plot and which regions weigh in the loadings."))},
    "pca_separacao": {
        "ok": (("A maior diferença entre os espectros acompanha as classes. Pode ser a química, ou algo que anda junto com a classe (dia, lote, preparo).",
                "The largest difference between spectra follows the classes. It may be chemistry, or something that goes with the class (day, batch, preparation)."),
               ("Não é acerto de classificação nem validação.", "It is neither a classification hit rate nor validation."),
               ("Confira se cada classe foi medida em mais de um dia ou lote.", "Check that each class was measured on more than one day or batch.")),
        "*": (("A diferença entre as classes pode ser pequena perto de outras variações, ou estar em componentes além da segunda.",
               "The difference between classes may be small next to other variation, or lie beyond the second component."),
              ("Mistura na PCA não prova que as classes são inseparáveis.", "Mixing in the PCA does not prove the classes cannot be separated."),
              ("Olhe outras componentes e o resultado do modelo supervisionado no teste.", "Look at other components and at the supervised model on the test set.")),
    },
    "sem_auditoria": {"*": (
        ("Pode ser uma rodada antiga ou incompleta.", "It may be an old or incomplete run."),
        ("Ausência de auditoria não é ausência de problema.", "No audit does not mean no problem."),
        ("Rode de novo para gerar a auditoria.", "Run again to produce the audit."))},
    "auditoria:": {"*": (
        ("Os números podem estar medindo outra coisa (sessão, réplica, cópia) em vez do que você quer medir.", "The numbers may be measuring something else (session, replicate, copy) instead of what you want to measure."),
        ("Nenhum resultado desta rodada deve ser citado.", "No result of this run should be cited."),
        ("Corrija o que a mensagem aponta e rode de novo.", "Fix what the message points to and run again."))},
    "garantia_agrupamento": {
        "ruim": (("Réplicas da mesma amostra podem ter ido para o treino e para o teste, o que infla o acerto.", "Replicates of the same sample may have gone to both training and test, which inflates the hit rate."),
                 ("Os números da validação não podem ser citados.", "The validation numbers cannot be cited."),
                 ("Informe a coluna ou a estrutura de grupos (amostra física, lote, sessão) e rode de novo.", "Give the group column or structure (physical sample, batch, session) and run again.")),
        "*": (("Se os grupos declarados não separam de fato sessão, lote ou dia, o acerto sai maior que o real.", "If the declared groups do not really separate session, batch or day, the hit rate comes out higher than real."),
              ("O programa não confirma que os grupos são independentes.", "The program does not confirm that the groups are independent."),
              ("Confira a coluna de grupos: réplicas da mesma amostra precisam ter o mesmo código.", "Check the group column: replicates of the same sample need the same code.")),
    },
    "avisos_auditoria": {"*": (
        ("São pontos fracos do delineamento que podem limitar o que você afirma.", "They are weak points of the design that may limit what you can claim."),
        ("Não invalidam sozinhos o resultado.", "On their own they do not invalidate the result."),
        ("Leia cada um na seção 'Avisos que o programa emitiu nesta rodada'.", "Read each one under 'Warnings the program raised in this run'."))},
    "regra:": {"*": (
        ("", ""),
        ("O alerta vem de um padrão nos números, não de uma prova de que há erro.", "The warning comes from a pattern in the numbers, not from proof that something is wrong."),
        ("", ""))},
    "etapa_falhou": {"*": (
        ("A causa que a rodada registrou está acima.", "The cause the run recorded is above."),
        ("Os números que sobraram não respondem à pergunta principal.", "The remaining numbers do not answer the main question."),
        ("Corrija a causa e rode de novo.", "Fix the cause and run again."))},
    "sem_resumo": {"*": (
        ("A pasta indicada pode não ser a de uma rodada, ou a rodada não terminou.", "The folder may not be a run folder, or the run did not finish."),
        ("Nada sobre o resultado.", "Nothing about the result."),
        ("Aponte para a pasta que tem Relatorios/resumo_modelo.txt.", "Point to the folder that has Reports/resumo_modelo.txt."))},
}


def orientar(ident: str, nivel: str, pt: bool) -> Tuple[str, str, str]:
    """(pode indicar, nao permite concluir, o que fazer) do item. A chave mais longa que abre o id vence."""
    achadas = [k for k in GUIA if ident == k or ident.startswith(k + "_") or (k[-1] in ":_" and ident.startswith(k))]
    if not achadas:
        return "", "", ""
    por_nivel = GUIA[max(achadas, key=len)]
    trio = por_nivel.get(nivel) or por_nivel.get("*") or next(iter(por_nivel.values()))
    i = 0 if pt else 1
    return trio[0][i], trio[1][i], trio[2][i]


class Termo(NamedTuple):
    chave: str
    nome: Par
    o_que_e: Par
    como_ler: Par
    nao_diz: Par
    itens: Tuple[str, ...]        # comecos de id dos itens que usam o termo


TERMOS: List[Termo] = [
    Termo("marcas", ("Marcas ✓ ~ ✗ ? i", "Marks ✓ ~ ✗ ? i"),
          ("O selo de cada item da pré-interpretação.", "The label of each item of the preliminary interpretation."),
          ("✓ o critério conferido foi cumprido; ~ há ressalva; ✗ não foi cumprido; ? faltam dados; i só para registro.",
           "✓ the checked criterion was met; ~ there is a caveat; ✗ it was not met; ? data are missing; i for the record only."),
          ("✓ não quer dizer que o método serve ao seu uso.", "✓ does not mean the method suits your use."), ()),
    Termo("holdout", ("Teste (holdout)", "Test (holdout) set"),
          ("Amostras separadas antes de montar o modelo, que não participam de nenhuma escolha.", "Samples set aside before building the model, taking no part in any choice."),
          ("É o desempenho que melhor representa amostras novas do mesmo tipo.", "It is the performance that best represents new samples of the same kind."),
          ("Não representa outra origem, safra ou aparelho.", "It does not represent another origin, season or instrument."),
          ("holdout_vs_acaso", "sem_holdout", "holdout_vs_cv", "sem_holdout_reg")),
    Termo("validacao_cruzada", ("Validação cruzada", "Cross-validation"),
          ("Os dados são divididos em partes e cada parte é prevista por um modelo feito com as outras.", "The data are split into parts and each part is predicted by a model built on the others."),
          ("Serve para escolher o modelo e ter uma primeira estimativa do erro.", "It serves to choose the model and get a first estimate of the error."),
          ("Costuma ser otimista, porque participa das escolhas.", "It tends to be optimistic, because it takes part in the choices."),
          ("sem_holdout", "acerto_por_classe", "holdout_vs_cv")),
    Termo("acuracia", ("Acurácia balanceada e acaso", "Balanced accuracy and chance"),
          ("Média dos acertos de cada classe. Acaso é o que se acertaria no chute (1 em 3, com 3 classes).", "Mean of the hit rates of the classes. Chance is what guessing would give (1 in 3 with 3 classes)."),
          ("Quanto mais acima do acaso, melhor.", "The further above chance, the better."),
          ("Não diz qual classe erra, nem por quê.", "It does not say which class is missed, nor why."),
          ("holdout_vs_acaso", "acerto_por_classe")),
    Termo("intervalo", ("Intervalo de confiança (95 %)", "Confidence interval (95 %)"),
          ("Faixa em que o acerto verdadeiro provavelmente está.", "The range where the true hit rate probably lies."),
          ("Faixa larga = poucas amostras independentes. Olhe o limite de baixo.", "A wide range = few independent samples. Look at the lower end."),
          ("Não cobre erro de delineamento (sessão ou lote misturado com a classe).", "It does not cover design errors (session or batch mixed with the class)."),
          ("holdout_vs_acaso", "ic_nao_estimavel")),
    Termo("rmsep", ("RMSEP e RMSECV", "RMSEP and RMSECV"),
          ("Erro típico da previsão, na unidade do teor: no teste (RMSEP) e na validação cruzada (RMSECV).", "Typical prediction error, in the unit of the content: on the test set (RMSEP) and in cross-validation (RMSECV)."),
          ("Compare com o erro que o seu método aceita.", "Compare it with the error your method accepts."),
          ("Não é o erro máximo: algumas amostras erram mais.", "It is not the maximum error: some samples err more."),
          ("holdout_vs_cv", "sem_holdout_reg")),
    Termo("r2", ("R²", "R²"),
          ("Quanto da diferença de teor entre as amostras o modelo explica: 1 é tudo, 0 é o mesmo que usar a média.", "How much of the content difference between samples the model explains: 1 is all, 0 is the same as using the mean."),
          ("Perto de 1 é bom; negativo é pior que a média.", "Close to 1 is good; negative is worse than the mean."),
          ("Não diz o tamanho do erro.", "It does not give the size of the error."), ("r2",)),
    Termo("rpd", ("RPD", "RPD"),
          ("Quantas vezes a variação dos teores é maior que o erro do modelo.", "How many times the spread of the contents is larger than the model error."),
          ("Quanto maior, mais o modelo distingue teores diferentes.", "The larger, the better the model tells contents apart."),
          ("Depende da faixa dos seus dados; os cortes usados são convenção.", "It depends on the range of your data; the cuts used are a convention."), ("rpd",)),
    Termo("loq", ("LOD e LOQ", "LOD and LOQ"),
          ("Menor teor que o método detecta (LOD) e que mede com número confiável (LOQ).", "Lowest content the method detects (LOD) and measures with a trustworthy number (LOQ)."),
          ("Teores abaixo do LOQ não devem ser relatados como quantificados.", "Contents below the LOQ should not be reported as quantified."),
          ("O cálculo daqui usa só o ruído entre réplicas e tende a ser otimista.", "The calculation here uses only the noise between replicates and tends to be optimistic."), ("loq",)),
    Termo("intervalo_predicao", ("Intervalo de predição", "Prediction interval"),
          ("Margem de erro do teor previsto para uma amostra nova.", "Error margin of the predicted content of a new sample."),
          ("Só tem garantia com grupos independentes suficientes.", "It is only guaranteed with enough independent groups."),
          ("Não vale para amostras de tipo diferente das usadas.", "It does not hold for samples unlike the ones used."), ("intervalo_predicao",)),
    Termo("t2", ("T² de Hotelling", "Hotelling's T²"),
          ("Quanto uma amostra está longe do centro das outras, dentro do que o modelo descreve.", "How far a sample is from the centre of the others, within what the model describes."),
          ("Acima do limite = amostra extrema.", "Above the limit = an extreme sample."),
          ("Extrema não quer dizer errada.", "Extreme does not mean wrong."), ("fora_T²",)),
    Termo("q", ("Resíduo Q e DModX", "Q residual and DModX"),
          ("A parte do espectro que o modelo não reconstrói. DModX mede a mesma sobra em outra escala.", "The part of the spectrum the model cannot reconstruct. DModX measures the same leftover on another scale."),
          ("Acima do limite = o espectro tem algo que o modelo não conhece.", "Above the limit = the spectrum has something the model does not know."),
          ("Não diz o que é essa coisa.", "It does not say what that something is."), ("fora_Q", "fora_DModX")),
    Termo("pca", ("PCA, scores e variância explicada", "PCA, scores and explained variance"),
          ("A PCA resume os espectros em poucos eixos, sem usar as classes. O gráfico de scores é o mapa das amostras nesses eixos.", "PCA summarises the spectra in a few axes without using the classes. The score plot is the map of samples on them."),
          ("Amostras próximas têm espectros parecidos. A variância diz quanto cada eixo mostra.", "Close samples have similar spectra. The variance says how much each axis shows."),
          ("Não valida modelo nem prova o motivo de uma separação.", "It does not validate a model nor prove why a separation happens."), ("pca_",)),
    Termo("auditoria", ("Auditoria de delineamento e grupos", "Design audit and groups"),
          ("Confere se o jeito de coletar e separar as amostras permite confiar nos números. Réplicas da mesma amostra, sessão ou lote ficam no mesmo grupo.",
           "Checks whether the way samples were collected and split allows the numbers to be trusted. Replicates of a sample, session or batch stay in one group."),
          ("Problema crítico = não cite o resultado.", "A critical problem = do not cite the result."),
          ("Não enxerga o que você não declarou (por exemplo, o dia da medida).", "It cannot see what you did not declare (for instance, the day of measurement)."),
          ("sem_auditoria", "auditoria:", "garantia_agrupamento", "avisos_auditoria")),
]


def termos_dos_itens(ids: List[str]) -> List[Termo]:
    """Termos usados pelos itens de uma rodada, na ordem do glossario ('marcas' sempre)."""
    return [t for t in TERMOS
            if not t.itens or any(i == k or i.startswith(k + "_") or (k[-1] in ":_" and i.startswith(k))
                                  for i in ids for k in t.itens)]


# ------------------------------------------------------------------ avisos da rodada
#: (trecho do aviso em portugues, o que pode indicar, o que fazer). So' entra orientacao que a propria mensagem
#: sustenta; aviso sem entrada aqui aparece como foi emitido, sem palpite.
AVISOS: List[Tuple[str, Par, Par]] = [
    (r"alcancavel",
     ("Há poucas unidades independentes de calibração para o nível de confiança pedido.", "There are too few independent calibration units for the requested confidence level."),
     ("Colete mais amostras físicas independentes (réplicas não contam) ou use um alpha maior; sem isso não cite garantia de cobertura.", "Collect more independent physical samples (replicates do not count) or use a larger alpha; without that, do not claim coverage.")),
    (r"(?i)dom[ií]nio de aplicabilidade.*poucos grupos",
     ("O limite que decide se uma amostra nova é reconhecida foi calculado com poucas amostras físicas por classe.", "The limit that decides whether a new sample is recognised was computed from few physical samples per class."),
     ("Aumente as amostras físicas das classes citadas antes de confiar no 'dentro/fora do domínio'.", "Add physical samples to the classes named before trusting the inside/outside domain answer.")),
    (r"treino atipica",
     ("Algumas réplicas de treino ficam longe das demais da mesma classe; elas não foram removidas.", "Some training replicates lie far from the others of their class; they were not removed."),
     ("Abra os espectros dessas amostras antes de decidir; só exclua com motivo registrado.", "Open those spectra before deciding; exclude only with a recorded reason.")),
    (r"VALIDACAO NAO AGRUPADA|sem chave de grupo",
     ("Réplicas da mesma amostra podem estar no treino e no teste, o que infla o acerto.", "Replicates of one sample may be in both training and test, which inflates the hit rate."),
     ("Informe coluna_grupo ou arquivo_grupos e rode de novo; até lá, não cite os números.", "Give coluna_grupo or arquivo_grupos and run again; until then, do not cite the numbers.")),
    (r"grupo DECLARADO",
     ("A validação confia nos códigos de grupo que você informou.", "Validation relies on the group codes you gave."),
     ("Confira se réplicas, sessão e lote da mesma amostra têm o mesmo código.", "Check that replicates, session and batch of one sample share the same code.")),
    (r"HOLDOUT SAIU BEM PIOR",
     ("A validação cruzada pode estar otimista, ou as amostras de teste diferem das de treino.", "Cross-validation may be optimistic, or the test samples differ from the training ones."),
     ("Informe o RMSEP do teste, não o RMSECV.", "Report the test RMSEP, not the RMSECV.")),
    (r"PREDITO fora da faixa",
     ("Essas amostras caem fora da faixa de teor que o modelo aprendeu.", "These samples fall outside the content range the model learned."),
     ("Não relate esses valores como quantificação; confira as amostras.", "Do not report these values as quantification; check the samples.")),
    (r"LOD .*ABAIXO do RMSEP",
     ("O limite de detecção calculado é menor que o erro real do modelo.", "The computed detection limit is smaller than the real model error."),
     ("Não cite esse LOD; use o RMSEP como o menor valor que o modelo distingue.", "Do not cite that LOD; use the RMSEP as the smallest value the model tells apart.")),
    (r"Saturacao",
     ("Parte do sinal chegou ao teto do detector e não carrega informação da amostra.", "Part of the signal reached the detector ceiling and carries no information about the sample."),
     ("Veja no aviso o que foi removido; se for comum, meça com menor caminho óptico ou diluição.", "See in the warning what was removed; if frequent, measure with a shorter path length or dilution.")),
    (r"excluir_amostras",
     ("Você pediu para deixar amostras de fora.", "You asked to leave samples out."),
     ("Informe no relatório quais saíram e por quê.", "State in your report which ones were left out and why.")),
    (r"pulados na leitura",
     ("O resultado não inclui todos os arquivos da pasta.", "The result does not include every file in the folder."),
     ("Abra a lista de arquivos ignorados e corrija os que deveriam entrar.", "Open the list of ignored files and fix the ones that should be in.")),
    (r"FORA do holdout|todas ficam no treino",
     ("Há classe com poucas amostras independentes: ela não é testada.", "A class has too few independent samples: it is not tested."),
     ("Colete mais amostras independentes dessa classe, ou diga que o teste não a cobre.", "Collect more independent samples of that class, or state that the test does not cover it.")),
    (r"Savitzky-Golay",
     ("Há pedaços do eixo curtos demais para a janela do pré-processamento.", "Some axis segments are too short for the pre-processing window."),
     ("Considere excluir esses pedaços isolados.", "Consider excluding those isolated segments.")),
    (r"Sem efeito nesta execucao",
     ("Alguma escolha sua não se aplica a este tipo de análise.", "One of your choices does not apply to this kind of analysis."),
     ("Nada a fazer, a menos que você esperasse esse efeito.", "Nothing to do unless you expected that effect.")),
    (r"PROTOTIPO",
     ("O modo usado ainda não foi validado com dados reais.", "The mode used has not been validated on real data."),
     ("Trate os resultados como exploratórios.", "Treat the results as exploratory.")),
    (r"(?i)falhou|nao calculad|nao (?:foi possivel )?gravad|nao foi possivel|INCOMPLETO",
     ("Alguma saída da rodada pode estar faltando.", "Some output of the run may be missing."),
     ("Leia a mensagem, confira se o arquivo ou a parte citada existe e rode de novo se precisar.", "Read the message, check whether the file or part named exists and run again if needed.")),
]

#: orientacao por checagem da auditoria (nome -> o que fazer)
AVISOS_AUDITORIA: Dict[str, Par] = {
    "agrupamento": ("Declare o grupo de cada amostra física (coluna_grupo ou arquivo_grupos).", "Declare the group of each physical sample (coluna_grupo or arquivo_grupos)."),
    "unidade_independente": ("Confira se o grupo declarado é a amostra física, o lote ou a sessão, o que for independente de verdade.", "Check that the declared group is the physical sample, batch or session, whichever is truly independent."),
    "confundimento_classe_sessao": ("Meça cada classe em mais de um dia ou lote.", "Measure each class on more than one day or batch."),
    "grupo_em_varias_classes": ("Confira os códigos de grupo: o mesmo grupo aparece em classes diferentes.", "Check the group codes: one group appears in different classes."),
    "classe_unica": ("Acrescente ao menos uma segunda classe.", "Add at least a second class."),
    "duplicatas": ("Confira os espectros repetidos e mantenha uma cópia de cada.", "Check the repeated spectra and keep one copy of each."),
    "sinal_suspeito": ("Abra os espectros citados; meça de novo os que estiverem sem sinal ou com valor absurdo.", "Open the spectra named; measure again those with no signal or absurd values."),
    "n_insuficiente": ("Colete mais amostras físicas independentes.", "Collect more independent physical samples."),
    "faixa_validacao_uso": ("Compare a faixa calibrada com a faixa em que você vai usar o modelo.", "Compare the calibrated range with the range in which you will use the model."),
    "validacao_externa": ("Teste com amostras suas coletadas em outro momento.", "Test on your own samples collected at another time."),
}


def orientar_aviso(mensagem: str, pt: bool) -> Tuple[str, str]:
    """(pode indicar, o que fazer) de um aviso emitido pela rodada; ("", "") quando nao ha' orientacao."""
    i = 0 if pt else 1
    for padrao, pode, fazer in AVISOS:
        if re.search(padrao, mensagem):
            return pode[i], fazer[i]
    return "", ""
