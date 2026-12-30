# -*- coding: utf-8 -*-
"""Ajuda de cada ITEM de menu (o "?" seguido do numero do item), alem da frase curta da linha.

A linha da tela ja' diz o que o item faz em uma frase. A ajuda do item acrescenta o que nao
cabe nela: explicacao, quando usar e quando nao usar, o que precisa ter, o que acontece depois,
um exemplo e um cuidado. A linha "No seu caso" (montada em guaraci.py com a configuracao atual)
fica fora daqui porque depende da sessao.

Campos de cada item (todos (PT, EN)): explica (obrigatorio, diferente da frase da linha),
use, nao_use, precisa, depois, exemplo, cuidado. `tests/test_ajuda_itens.py` confere que todo
item listado nas telas tem entrada aqui, com explicacao nova e pelo menos "use" e "depois".
"""
from __future__ import annotations

from typing import Dict, Tuple

T = Tuple[str, str]
Item = Dict[str, T]

CAMPOS: Tuple[str, ...] = ("explica", "use", "nao_use", "precisa", "depois", "exemplo", "cuidado")

ROTULOS: Dict[str, T] = {
    "explica": ("Explica:", "Explains:"), "use": ("Use quando:", "Use when:"),
    "nao_use": ("Nao use:", "Avoid when:"), "precisa": ("Precisa de:", "You need:"),
    "depois": ("Depois:", "Next:"), "exemplo": ("Exemplo:", "Example:"),
    "cuidado": ("Cuidado:", "Watch out:"), "caso": ("No seu caso:", "In your case:"),
}

# ---------------------------------------------------------------- [1.2] perfis
_PERFIS: Dict[str, Item] = {
    "explorar": {
        "explica": ("Liga o nivel N1 com objetivo exploratorio: PCA, HCA e espectros medios por classe. Nenhum "
                    "classificador e' treinado, entao nao ha acuracia nem teste de permutacao.",
                    "Sets level N1 with the exploratory goal: PCA, HCA and mean spectra per class. No classifier "
                    "is trained, so there is no accuracy and no permutation test."),
        "use": ("for o primeiro contato com os dados: ver se as classes se separam, achar amostras estranhas "
                "e conferir os rotulos antes de modelar.",
                "it is your first look at the data: see whether classes separate, find odd samples and check "
                "labels before modelling."),
        "nao_use": ("ja' souber que quer um modelo que preveja amostras novas: escolha Discriminar ou Quantificar.",
                    "you already want a model that predicts new samples: pick Discriminate or Quantify."),
        "precisa": ("espectros de pelo menos 2 classes; rotulo de classe no nome ou no titulo do arquivo.",
                    "spectra of at least 2 classes; class label in the file name or title."),
        "depois": ("a pergunta seguinte escolhe o rigor. Rode com [R]; as figuras de PCA e HCA ficam em Figuras/.",
                   "the next question picks the rigour. Run with [R]; the PCA and HCA figures go to Figures/."),
        "cuidado": ("separacao no PCA nao prova que um modelo vai acertar amostras novas; e' so' um indicio.",
                    "separation in the PCA does not prove a model will get new samples right; it is only a hint."),
    },
    "autenticar": {
        "explica": ("Liga o DD-SIMCA com modelos so' das classes puras (nivel N2). Cada classe vira um modelo "
                    "proprio; a amostra nova e' aceita como da classe ou rejeitada como estranha.",
                    "Turns on DD-SIMCA with models of the pure classes only (level N2). Each class becomes its "
                    "own model; a new sample is accepted as that class or rejected as foreign."),
        "use": ("a pergunta for 'esta amostra e' pura?' e voce nao conhece todos os adulterantes possiveis.",
                "the question is 'is this sample pure?' and you do not know every possible adulterant."),
        "nao_use": ("quiser saber QUANTO de adulterante ha': isso e' Quantificar.",
                    "you want to know HOW MUCH adulterant there is: that is Quantify."),
        "precisa": ("varias amostras puras independentes de cada classe (lotes ou fornecedores diferentes). "
                    "Com uma amostra pura por classe o DD-SIMCA nao tem como estimar a variacao normal.",
                    "several independent pure samples per class (different lots or suppliers). With one pure "
                    "sample per class DD-SIMCA cannot estimate the normal variation."),
        "depois": ("escolha o rigor e rode; o relatorio traz sensibilidade, especificidade e o grafico de aceitacao.",
                   "pick the rigour and run; the report has sensitivity, specificity and the acceptance plot."),
        "cuidado": ("replicatas da mesma garrafa contam como uma amostra so'; o modelo fica otimista se elas "
                    "parecerem independentes.",
                    "replicates of the same bottle count as one sample; the model is optimistic if they look "
                    "independent."),
    },
    "discriminar": {
        "explica": ("Liga a classificacao (nivel N1, objetivo classificacao) com PLS-DA ou PLS-LDA, validacao "
                    "cruzada por grupo e teste de permutacao. Responde a que classe conhecida a amostra pertence.",
                    "Turns on classification (level N1, classification goal) with PLS-DA or PLS-LDA, grouped "
                    "cross-validation and a permutation test. Answers which known class a sample belongs to."),
        "use": ("todas as classes possiveis estao nos seus dados (especies, origens, fornecedores).",
                "every possible class is in your data (species, origins, suppliers)."),
        "nao_use": ("a amostra nova puder ser de uma classe que o modelo nunca viu: o PLS-DA sempre escolhe uma "
                    "das classes conhecidas. Para isso, Autenticar.",
                    "a new sample may come from a class the model never saw: PLS-DA always picks one of the "
                    "known classes. For that, Authenticate."),
        "precisa": ("pelo menos 2 classes, cada uma com mais de uma amostra fisica independente.",
                    "at least 2 classes, each with more than one independent physical sample."),
        "depois": ("a pergunta seguinte escolhe o rigor; Publicacao acrescenta comparacao com outros modelos e selecao de variaveis.",
                   "the next question picks the rigour; Publication adds the comparison with other models and variable selection."),
        "cuidado": ("acuracia de 100% com poucas amostras costuma ser lote confundido com classe; confira a "
                    "auditoria de delineamento no relatorio.",
                    "100% accuracy with few samples is often lot confounded with class; check the design audit "
                    "in the report."),
    },
    "quantificar": {
        "explica": ("Liga a regressao PLS (nivel N3): estima um numero continuo, como teor de adulterante, e "
                    "calcula RMSECV, R2, RPD, LOD e LOQ. Com varias especies, um PLS-DA escolhe antes a especie.",
                    "Turns on PLS regression (level N3): estimates a continuous number such as adulterant content "
                    "and computes RMSECV, R2, RPD, LOD and LOQ. With several species, a PLS-DA picks the species first."),
        "use": ("cada amostra tiver o valor de referencia medido ou preparado (ex.: 5 %, 10 %, 15 %).",
                "each sample has a measured or prepared reference value (e.g. 5 %, 10 %, 15 %)."),
        "nao_use": ("so' tiver classes (puro / adulterado) sem o valor: use Discriminar ou Autenticar.",
                    "you only have classes (pure / adulterated) without the value: use Discriminate or Authenticate."),
        "precisa": ("o teor de cada amostra: no nome do arquivo .dx (dx_teor_no_nome) ou numa coluna do CSV "
                    "(coluna_concentracao).",
                    "each sample's content: in the .dx file name (dx_teor_no_nome) or in a CSV column "
                    "(coluna_concentracao)."),
        "depois": ("escolha o rigor e rode. Para um modelo por par especie x adulterante, use `guaraci pares`.",
                   "pick the rigour and run. For one model per species x adulterant pair, use `guaraci pares`."),
        "exemplo": ("misturas com 1 a 15 % de adulterante: o modelo so' vale dentro dessa faixa.",
                    "blends with 1 to 15 % adulterant: the model is only valid inside that range."),
        "cuidado": ("o modelo nao extrapola: teor fora da faixa da calibracao sai com erro grande e sem aviso "
                    "do PLS (o Guaraci avisa pela saturacao).",
                    "the model does not extrapolate: a content outside the calibration range comes out with a "
                    "large error and no PLS warning (Guaraci warns through saturation)."),
    },
    "imagem": {
        "explica": ("Muda o modo de entrada para imagem: cada foto vira um vetor de cor (RGB, HSV, Lab) e "
                    "textura, e esse vetor e' classificado como um espectro.",
                    "Switches the input mode to image: each photo becomes a colour (RGB, HSV, Lab) and texture "
                    "vector, which is classified like a spectrum."),
        "use": ("a diferenca entre as classes aparece na cor ou na textura.",
                "the difference between classes shows in colour or texture."),
        "nao_use": ("tiver cubos hiperespectrais (ENVI): eles ficam na tela [3.6].",
                    "you have hyperspectral cubes (ENVI): they belong to screen [3.6]."),
        "precisa": ("uma pasta por classe com as fotos (JPG/PNG), de preferencia com a mesma luz e o mesmo fundo.",
                    "one folder per class with the photos (JPG/PNG), ideally with the same light and background."),
        "depois": ("escolha o rigor, confira a pasta em [2.3] Dados e rode com [R].",
                   "pick the rigour, check the folder in [2.3] Data and run with [R]."),
        "cuidado": ("varias fotos do mesmo objeto sao uma amostra so'; a validacao agrupa por objeto.",
                    "several photos of the same object are a single sample; validation groups by object."),
    },
    "transferir": {
        "explica": ('Nao muda a configuracao: abre [3.5] Tecnicas especiais; o item 10 converte espectros de um instrumento novo para o espaco do instrumento em que o modelo foi feito (DS ou PDS).',
                    'Does not change the configuration: opens [3.5] Special techniques; item 10 converts spectra from a new instrument into the space of the instrument the model was built on (DS or PDS).'),
        "use": ('o modelo foi calibrado num aparelho e voce precisa usar em outro.',
                    'the model was calibrated on one instrument and you need to use it on another.'),
        "nao_use": ("os dois aparelhos ja' dao espectros iguais na mesma amostra; ai' basta aplicar o modelo.",
                    'both instruments already give the same spectra on the same sample; just apply the model.'),
        "precisa": ('3 CSV: as mesmas amostras medidas no mestre e no escravo, e os espectros novos do escravo.',
                    '3 CSVs: the same samples measured on master and slave, and the new spectra from the slave.'),
        "depois": ('escolha o item 10 na tela que abre; `guaraci exemplo transferir --rodar` mostra um caso pronto.',
                    'choose item 10 on the screen that opens; `guaraci exemplo transferir --rodar` shows a ready case.'),
        "cuidado": ('as amostras de transferencia devem cobrir a faixa de composicao das amostras novas.',
                    'the transfer samples must cover the composition range of the new samples.'),
    },
    "pares": {
        "explica": ('Nao muda a configuracao: abre [3.7], que ajusta um modelo PLS por par especie x adulterante e grava a tabela de figuras de merito.',
                    'Does not change the configuration: opens [3.7], which fits one PLS model per species x adulterant pair and writes the figures-of-merit table.'),
        "use": ('cada especie tem as proprias misturas com o teor conhecido.',
                    'each species has its own mixtures of known content.'),
        "nao_use": ("ha' um analito so', sem pares: use Quantificar teor.",
                    'there is a single analyte, no pairs: use Quantify content.'),
        "precisa": ('uma subpasta por especie, com espectros puros e misturas com o teor no nome.',
                    'one subfolder per species, with pure spectra and mixtures with the content in the name.'),
        "depois": ("escolha 'Rodar os pares' na tela que abre.",
                    "choose 'Run the pairs' on the screen that opens."),
        "cuidado": ("com poucos niveis de teor o LOD/LOQ de um par e' pouco confiavel.",
                    'with few content levels the LOD/LOQ of a pair is not very reliable.'),
    },
    "comparar": {
        "explica": ('Nao muda a configuracao: abre [4.1], que compara a media de uma resposta entre grupos (ANOVA sobre a unidade independente).',
                    'Does not change the configuration: opens [4.1], which compares the mean of a response between groups (ANOVA on the independent unit).'),
        "use": ('a pergunta for se grupos diferem numa grandeza medida (teor, indice).',
                    'the question is whether groups differ in a measured quantity (content, index).'),
        "nao_use": ('quiser classificar amostras pelo espectro: use Discriminar.',
                    'you want to classify samples from spectra: use Discriminate.'),
        "precisa": ('uma tabela CSV com a resposta, o grupo e a unidade independente.',
                    'a CSV table with the response, the group and the independent unit.'),
        "depois": ('preencha os campos da tela que abre.',
                    'fill in the fields of the screen that opens.'),
        "cuidado": ('replicatas nao contam como amostras novas: informe a coluna da unidade.',
                    'replicates do not count as new samples: give the unit column.'),
    },
    "monitorar": {
        "explica": ('Nao muda a configuracao: abre [4.2], que calibra o dominio do processo em lotes de referencia e alarma lotes novos.',
                    'Does not change the configuration: opens [4.2], which calibrates the process domain on reference batches and flags new ones.'),
        "use": ('um processo gera lotes ao longo do tempo e voce quer saber quando um deles muda.',
                    'a process yields batches over time and you want to know when one changes.'),
        "nao_use": ("so' ha' um conjunto de amostras, sem lotes.",
                    'there is one set of samples, with no batches.'),
        "precisa": ('um CSV de lotes em controle, um CSV de lotes novos e a coluna do lote.',
                    'a CSV of in-control batches, a CSV of new batches and the batch column.'),
        "depois": ('preencha os campos da tela que abre.',
                    'fill in the fields of the screen that opens.'),
        "cuidado": ('o alarme diz que o processo mudou, nao a causa.',
                    'an alarm says the process changed, not why.'),
    },
    "hsi": {
        "explica": ('Nao muda a configuracao: abre [3.6], que le cubos ENVI, segmenta e classifica por pixel.',
                    'Does not change the configuration: opens [3.6], which reads ENVI cubes, segments and classifies per pixel.'),
        "use": ("cada amostra e' uma imagem com um espectro por pixel.",
                    'each sample is an image with one spectrum per pixel.'),
        "nao_use": ('sao fotos comuns: use Analisar imagens.',
                    'they are ordinary photos: use Analyse images.'),
        "precisa": ('pasta com o manifesto e os cubos ENVI.',
                    'folder with the manifest and the ENVI cubes.'),
        "depois": ('aponte a pasta na tela que abre.',
                    'point to the folder on the screen that opens.'),
        "cuidado": ('fluxo ainda em validacao: confira com objetos de classe conhecida.',
                    'flow still under validation: check with objects of known class.'),
    },
    "especiais": {
        "explica": ('Nao muda a configuracao: abre [3.5] Tecnicas especiais (ASCA, EPO/GLSW, MCR-ALS, fusao multibloco, PARAFAC, COW, VIP).',
                    'Does not change the configuration: opens [3.5] Special techniques (ASCA, EPO/GLSW, MCR-ALS, multiblock fusion, PARAFAC, COW, VIP).'),
        "use": ('quiser separar efeitos do delineamento, resolver misturas ou alinhar cromatogramas.',
                    'you want to split design effects, resolve mixtures or align chromatograms.'),
        "nao_use": ('quiser um modelo para prever amostras novas: use Discriminar ou Quantificar.',
                    'you want a model to predict new samples: use Discriminate or Quantify.'),
        "precisa": ('cada tecnica diz o que precisa na propria tela.',
                    'each technique states what it needs on its own screen.'),
        "depois": ('escolha a tecnica na tela que abre.',
                    'choose the technique on the screen that opens.'),
        "cuidado": ('sao ferramentas de exploracao: os resultados nao sao validacao de um modelo.',
                    'these are exploration tools: their results do not validate a model.'),
    },
    "rapido": {
        "explica": ("50 permutacoes, ate' 15 componentes e nenhuma etapa extra (sem benchmark, SHAP, OPLS-DA, "
                    "Monte Carlo ou selecao de variaveis). Termina em segundos a poucos minutos.",
                    "50 permutations, up to 15 components and no extra step (no benchmark, SHAP, OPLS-DA, Monte "
                    "Carlo or variable selection). Finishes in seconds to a few minutes."),
        "use": ("quiser so' saber se os dados leem e a configuracao roda do comeco ao fim.",
                "you only want to know whether the data load and the configuration runs end to end."),
        "nao_use": ("for usar o numero num relatorio: 50 permutacoes dao p-valor minimo de cerca de 0,02.",
                    "you will use the number in a report: 50 permutations give a minimum p-value of about 0.02."),
        "depois": ("depois de rodar sem erro, troque para Padrao e rode de novo.",
                   "once it runs without error, switch to Standard and run again."),
        "cuidado": ("sem a escolha aninhada de componentes, as metricas saem um pouco otimistas.",
                    "without nested component selection the metrics come out slightly optimistic."),
    },
    "padrao": {
        "explica": ("200 permutacoes, ate' 30 componentes e escolha de componentes por validacao aninhada, que "
                    "nao usa as amostras de teste para decidir o modelo.",
                    "200 permutations, up to 30 components and component choice by nested validation, which "
                    "does not use the test samples to decide the model."),
        "use": ("for o resultado que voce vai interpretar; e' o recomendado para quase todo caso.",
                "it is the result you will interpret; it is the recommended setting for almost every case."),
        "nao_use": ("precisar comparar com outros modelos ou ter figuras para artigo: Publicacao.",
                    "you need a comparison with other models or figures for a paper: Publication."),
        "depois": ("rode com [R] e leia o resumo; o assistente [G] comenta o resultado.",
                   "run with [R] and read the summary; the assistant [G] comments on the result."),
    },
    "publicacao": {
        "explica": ("O Padrao mais: comparacao com outros modelos (benchmark), SHAP, OPLS-DA, selecao de "
                    "variaveis e figuras em 600 dpi. Na quantificacao, o que e' so' de classificacao fica de fora.",
                    "Standard plus: comparison with other models (benchmark), SHAP, OPLS-DA, variable selection "
                    "and 600 dpi figures. In quantification, classification-only steps are left out."),
        "use": ("o resultado vai para artigo, monografia ou relatorio formal.",
                "the result goes into a paper, thesis or formal report."),
        "nao_use": ("ainda estiver ajustando dados ou pre-processamento: cada rodada demora bem mais.",
                    "you are still adjusting data or preprocessing: each run takes much longer."),
        "depois": ("rode; o tempo medido no exemplo aparece no resumo antes de aplicar.",
                   "run; the time measured on the example shows in the summary before applying."),
        "cuidado": ("a selecao de variaveis so' conta se for validada por fora (o Guaraci aninha a selecao).",
                    "variable selection only counts if validated outside (Guaraci nests the selection)."),
    },
    "maximo": {
        "explica": ("Publicacao mais 500 permutacoes, Monte Carlo com 200 repeticoes e figuras em PDF; na "
                    "quantificacao tambem o protocolo de robustez (ruido, deriva, variantes de pre-processamento).",
                    "Publication plus 500 permutations, Monte Carlo with 200 repetitions and PDF figures; in "
                    "quantification also the robustness protocol (noise, drift, preprocessing variants)."),
        "use": ("precisar da estimativa mais estavel possivel e o tempo nao for problema.",
                "you need the most stable estimate possible and time is not an issue."),
        "nao_use": ("os dados forem grandes ou o computador fraco: pode levar horas.",
                    "the data are large or the computer weak: it can take hours."),
        "depois": ("rode com o computador na tomada e sem suspender.",
                   "run with the computer plugged in and without sleep."),
    },
    "gravar": {
        "explica": ("Grava TODOS os campos da sessao atual num arquivo YAML na pasta de perfis do usuario, com o "
                    "nome que voce der. Nada e' rodado.",
                    "Writes ALL fields of the current session to a YAML file in the user profiles folder, under "
                    "the name you give. Nothing is run."),
        "use": ("a configuracao estiver boa e voce quiser repetir depois ou mandar a um colega.",
                "the configuration is good and you want to repeat it later or send it to a colleague."),
        "depois": ("o perfil aparece em 'carregar salva' e em 'apagar salva'.",
                   "the profile shows in 'load saved' and in 'delete saved'."),
        "cuidado": ("um nome igual a um perfil existente substitui o arquivo.",
                    "a name equal to an existing profile replaces the file."),
    },
    "carregar": {
        "explica": ("Lista os perfis gravados e troca a configuracao da sessao pelo perfil escolhido.",
                    "Lists the saved profiles and replaces the session configuration with the chosen one."),
        "use": ("quiser voltar a uma configuracao que ja' funcionou.",
                "you want to go back to a configuration that already worked."),
        "depois": ("confira a pasta de dados em [2.3] e rode com [R]. Dentro da lista, A N tambem apaga.",
                   "check the data folder in [2.3] and run with [R]. Inside the list, D N also deletes."),
        "cuidado": ("os campos da sessao que voce nao gravou sao substituidos pelos do perfil.",
                    "session fields you did not save are replaced by the profile's."),
    },
    "apagar": {
        "explica": ("Lista os perfis gravados e apaga o arquivo do numero que voce digitar, depois de "
                    "confirmar com s. So' atua na pasta de perfis do usuario.",
                    "Lists the saved profiles and deletes the file of the number you type, after you confirm "
                    "with y. It only acts on the user profiles folder."),
        "use": ("um perfil antigo nao serve mais ou foi gravado por engano.",
                "an old profile is no longer useful or was saved by mistake."),
        "depois": ("a lista volta sem o perfil; a configuracao da sessao nao muda.",
                   "the list comes back without the profile; the session configuration does not change."),
        "cuidado": ("nao da para desfazer. Os objetivos e rigores desta tela vem com o programa e nao sao apagados.",
                    "it cannot be undone. The goals and rigour levels on this screen ship with the program and "
                    "are not deleted."),
    },
}

# ---------------------------------------------------------------- [1.1] exemplos
_EX_USE: Dict[str, T] = {
    "explorar": ("quiser ver PCA e loadings antes de mexer nos seus dados.", "you want to see PCA and loadings before touching your data."),
    "classificar": ("quiser ver uma classificacao completa com validacao por lote.", "you want to see a full classification with lot validation."),
    "quantificar": ("quiser ver as figuras de merito de uma regressao (RMSECV, R2, LOD).", "you want to see a regression's figures of merit (RMSECV, R2, LOD)."),
    "multielementar": ("trabalhar com ICP ou outro perfil de elementos, com valores abaixo do limite.", "you work with ICP or another element profile, with values below the limit."),
    "comparar": ("quiser comparar medias de grupos sem inflar o n com replicatas.", "you want to compare group means without inflating n with replicates."),
    "imagem": ("quiser classificar fotos pela cor.", "you want to classify photos by colour."),
    "hsi": ("tiver cubos hiperespectrais e quiser ver o fluxo antes.", "you have hyperspectral cubes and want to see the flow first."),
    "transferir": ("for levar um modelo de um aparelho para outro.", "you will move a model from one instrument to another."),
    "validacao_metodo": ("for validar um metodo de teor com amostras em niveis conhecidos.", "you are validating a content method with samples at known levels."),
    "biblioteca": ("tiver espectros de referencia de materiais e quiser triar um desconhecido.", "you have reference spectra of materials and want to screen an unknown."),
    "experimentos": ("quiser otimizar extracao, formulacao ou uma corrida cromatografica.", "you want to optimise an extraction, a formulation or a chromatographic run."),
    "sensibilidade": ("tiver a classe verdadeira e a classe que o modelo deu a amostras de teste.", "you have the true class and the model's class for test samples."),
    "basicos": ("tiver espectros com teor ou classe e quiser comparar metodos.", "you have spectra with content or class and want to compare methods."),
    "vies": ("tiver predicoes e o valor de referencia das mesmas amostras.", "you have predictions and the reference value of the same samples."),
    "monitorar": ("quiser acompanhar lotes de um processo ao longo do tempo.", "you want to follow process lots over time."),
    "pares": ("quiser um modelo por par especie x adulterante, como no exemplo `pares`.", "you want one model per species x adulterant pair, as in the `pares` example."),
    "fluorescencia_eem": ("tiver matrizes de fluorescencia excitacao-emissao.", "you have excitation-emission fluorescence matrices."),
    "cromatograma_gcms": ("tiver cromatogramas de GC-MS.", "you have GC-MS chromatograms."),
    "vip": ("quiser saber quais variaveis importam de forma estavel.", "you want to know which variables matter stably."),
}

_EX_GRUPO: Dict[str, T] = {
    "explorar": ("exploracao", "exploration"), "classificar": ("classificacao", "classification"),
    "quantificar": ("quantificacao", "quantification"), "comparar": ("comparacao de grupos", "group comparison"),
    "imagens": ("imagem", "imaging"), "monitorar": ("monitoramento", "monitoring"), "modelar": ("modelagem", "modelling"),
}


def item_exemplo(chave: str, ex: Dict) -> Item:
    """Ajuda de um cenario de [1.1]: o especifico (use) mais o que vale para todo exemplo."""
    g = _EX_GRUPO.get(str(ex.get("grupo", "")), ("analise", "analysis"))
    esperado = ", ".join(ex.get("esperado", ()))
    cmd = str(ex.get("comando", ""))
    return {
        "explica": (f"Gera dados sinteticos com resposta conhecida e a configuracao pronta; serve para ver o fluxo "
                    f"de {g[0]} funcionando de ponta a ponta antes de usar os seus dados.",
                    f"Generates synthetic data with a known answer and a ready configuration; shows the {g[1]} "
                    f"flow working end to end before you use your own data."),
        "use": _EX_USE.get(chave, ("quiser ver este fluxo com dados de teste.", "you want to see this flow with test data.")),
        "nao_use": ("quiser numeros para relatar: os dados sao inventados.", "you want numbers to report: the data are made up."),
        "depois": (f"pede a pasta (padrao GUARACI_Exemplo/{chave}), mostra `{cmd}` e pergunta se carrega ou roda "
                   f"agora. Resultado principal: {esperado}.",
                   f"asks for the folder (default GUARACI_Exemplo/{chave}), shows `{cmd}` and asks whether to load "
                   f"or run now. Main output: {esperado}."),
        "cuidado": ("carregar o exemplo troca a configuracao da sessao; grave a sua antes em [1.2] se quiser voltar.",
                    "loading the example replaces the session configuration; save yours first in [1.2] to come back."),
    }


# ---------------------------------------------------------------- [5.x] codificacao
_CODIFICACAO: Dict[str, Item] = {
    "1": {"explica": ("Mostra a tabela codigo -> classe usada para ler o rotulo do nome dos arquivos, marcando os "
                      "codigos que vem com o programa (Pipeline) e os que voce cadastrou (Usuario).",
                      "Shows the code -> class table used to read the label from file names, marking which codes "
                      "ship with the program (Pipeline) and which you registered (User)."),
          "use": ("um arquivo cair na classe errada ou como desconhecido.", "a file lands in the wrong class or as unknown."),
          "depois": ("se faltar um codigo, cadastre em [2] ou importe em [3].", "if a code is missing, register it in [2] or import it in [3]."),
          "exemplo": ("codigo AND -> classe Andiroba: o arquivo AND_S_5%.dx vira Andiroba.", "code AND -> class Andiroba: file AND_S_5%.dx becomes Andiroba.")},
    "2": {"explica": ("Pergunta o codigo (2 a 4 letras, como aparece no nome do arquivo) e o nome da classe, e "
                      "grava na sua tabela de usuario.",
                      "Asks for the code (2 to 4 letters, as it appears in the file name) and the class name, and "
                      "saves it in your user table."),
          "use": ("tiver uma especie ou origem nova nos dados.", "you have a new species or origin in the data."),
          "depois": ("a proxima leitura dos dados ja' usa o codigo; confira em [1].", "the next data read already uses the code; check it in [1]."),
          "cuidado": ("escreva o codigo como ele aparece no nome do arquivo.", "write the code as it appears in the file name.")},
    "3": {"explica": ("Le varios codigos de uma vez de um CSV com duas colunas, codigo e especie, separadas por "
                      "virgula ou ponto e virgula.",
                      "Reads many codes at once from a CSV with two columns, code and species, separated by comma "
                      "or semicolon."),
          "use": ("tiver muitas classes ou receber a tabela de um colega.", "you have many classes or got the table from a colleague."),
          "precisa": ("o caminho do CSV.", "the CSV path."),
          "depois": ("mostra quantos codigos entraram; os repetidos sao atualizados.", "shows how many codes went in; repeated ones are updated.")},
    "4": {"explica": ("Grava os codigos que VOCE cadastrou em codigos_exportados.csv, na pasta do usuario do Guaraci.",
                      "Writes the codes YOU registered to codigos_exportados.csv in the Guaraci user folder."),
          "use": ("for levar a tabela para outro computador ou guardar junto com os dados.", "you will take the table to another computer or keep it with the data."),
          "depois": ("o caminho do arquivo aparece na tela; ele pode ser importado com [3].", "the file path shows on screen; it can be imported with [3].")},
    "5": {"explica": ("Remove um codigo que voce cadastrou, ou todos, depois de confirmar. Os codigos do programa ficam.",
                      "Removes a code you registered, or all of them, after confirmation. The program codes stay."),
          "use": ("um codigo foi cadastrado errado.", "a code was registered wrongly."),
          "depois": ("os arquivos com esse codigo voltam a ser lidos pelo codigo do programa ou como desconhecidos.",
                     "files with that code are read again by the program code or as unknown."),
          "cuidado": ("nao da para desfazer; exporte em [4] antes se tiver duvida.", "it cannot be undone; export in [4] first if in doubt.")},
}

_HARDWARE: Dict[str, Item] = {
    "1": {"explica": ("Roda o `guaraci doctor`: versao do Python, de cada biblioteca obrigatoria e opcional, e o que "
                      "falta para cada modo de entrada. O texto fica em guaraci_doctor.txt.",
                      "Runs `guaraci doctor`: Python version, each required and optional library, and what is "
                      "missing for each input mode. The text goes to guaraci_doctor.txt."),
          "use": ("algo nao abrir ou um modo de entrada disser que falta biblioteca.", "something does not open or an input mode says a library is missing."),
          "depois": ("anexe guaraci_doctor.txt ao pedir ajuda; ele nao contem dados seus.", "attach guaraci_doctor.txt when asking for help; it has none of your data.")},
}

_SOBRE: Dict[str, Item] = {
    "1": {"explica": ("Lista o que o Guaraci verifica e outros programas costumam deixar ao usuario: validacao por "
                      "grupo, ficha anti-vazamento, selos de confianca e limites declarados.",
                      "Lists what Guaraci checks that other programs usually leave to the user: grouped validation, "
                      "anti-leakage sheet, confidence badges and stated limits."),
          "use": ("for explicar a escolha do programa num trabalho.", "you will justify the choice of program in a paper."),
          "depois": ("as referencias de cada tecnica estao em [4].", "each technique's references are in [4].")},
    "2": {"explica": ("Quem mantem o Guaraci (ORCID, GitHub) e onde pedir ajuda (Discussions do repositorio).",
                      "Who maintains Guaraci (ORCID, GitHub) and where to ask for help (repository Discussions)."),
          "use": ("achar um erro ou quiser contribuir.", "you find a bug or want to contribute."),
          "depois": ("ao relatar erro, anexe o guaraci_doctor.txt da tela de hardware.", "when reporting a bug, attach guaraci_doctor.txt from the hardware screen.")},
    "3": {"explica": ("Mostra a citacao nos formatos APA, ABNT e BibTeX.",
                      "Shows the citation in APA, ABNT and BibTeX formats."),
          "use": ("usar resultados do Guaraci em artigo, monografia ou relatorio.", "you use Guaraci results in a paper, thesis or report."),
          "depois": ("cite tambem os metodos usados, listados em [4].", "also cite the methods used, listed in [4].")},
    "4": {"explica": ("Artigos de origem das tecnicas implementadas, com DOI, para citar o metodo e nao so' o programa.",
                      "Source papers of the implemented techniques, with DOI, to cite the method and not only the program."),
          "use": ("escrever a metodologia.", "you write the methods section."),
          "depois": ("o model card de cada execucao lista as referencias das etapas que rodaram.", "each run's model card lists the references of the steps that ran.")},
}

_AJUDA: Dict[str, Item] = {
    "N": {"explica": ("Cada numero da lista abre o painel completo daquele campo: o que faz, quando usar e quando "
                      "nao, impacto, padrao, faixa, exemplos, do que depende e o estado dele agora.",
                      "Each number on the list opens that field's full panel: what it does, when to use it and "
                      "when not, impact, default, range, examples, what it depends on and its state now."),
          "use": ("tiver duvida sobre uma opcao antes de muda-la.", "you have a question about an option before changing it."),
          "depois": ("Enter volta para a lista.", "Enter goes back to the list.")},
    "0": {"explica": ("Abre o manual empacotado com o programa, o mesmo de `guaraci manual`, por topico.",
                      "Opens the manual shipped with the program, the same as `guaraci manual`, by topic."),
          "use": ("quiser a explicacao longa de um fluxo, nao so' de um campo.", "you want the long explanation of a flow, not just of a field."),
          "depois": ("escolha o topico pelo numero.", "pick the topic by number.")},
    "txt": {"explica": ("Digite parte do nome do campo (help vip, por exemplo) para abrir a ajuda dele sem achar o numero.",
                        "Type part of the field name (help vip, for example) to open its help without finding the number."),
            "use": ("souber o nome mas nao o numero.", "you know the name but not the number."),
            "depois": ("abre o primeiro campo que combinar.", "opens the first matching field.")},
}

_TEC: Dict[str, Item] = {
    "1": {"explica": ("Decompoe a variacao em partes atribuidas a cada fator do delineamento e testa cada parte "
                      "contra permutacoes. Mostra se 'dia' ou 'operador' pesa tanto quanto 'especie'.",
                      "Splits the variation into parts attributed to each design factor and tests each part against "
                      "permutations. Shows whether 'day' or 'operator' weighs as much as 'species'."),
          "use": ("houver fatores controlados (especie, dia, lote) e voce quiser saber quais importam.", "there are controlled factors (species, day, lot) and you want to know which matter."),
          "precisa": ("os dados de [2.3] e os fatores em colunas ou no nome.", "the data from [2.3] and the factors in columns or the name."),
          "depois": ("mostra a fracao da variancia de cada fator e o p da permutacao.", "shows each factor's share of the variance and the permutation p.")},
    "2": {"explica": ("Estima a direcao em que um fator indesejado muda os espectros e a remove antes do modelo.",
                      "Estimates the direction in which an unwanted factor changes the spectra and removes it before the model."),
          "use": ("temperatura, umidade ou aparelho mudarem os espectros sem mudar a classe.", "temperature, humidity or instrument change the spectra without changing the class."),
          "precisa": ("amostras medidas em mais de uma condicao do fator.", "samples measured in more than one condition of the factor."),
          "depois": ("grava os espectros corrigidos (X_corrigido_*.csv); compare o modelo com e sem eles.", "writes the corrected spectra (X_corrigido_*.csv); compare the model with and without them."),
          "cuidado": ("se o fator estiver confundido com a classe, a correcao apaga a classe junto.", "if the factor is confounded with the class, the correction erases the class too.")},
    "3": {"explica": ("Separa os espectros em espectros puros e perfis de concentracao, com restricoes como nao negatividade.",
                      "Splits the spectra into pure spectra and concentration profiles, with constraints such as non-negativity."),
          "use": ("quiser ver os componentes que formam a mistura.", "you want to see the components that make up the mixture."),
          "precisa": ("os dados de [2.3]; o teor conhecido melhora a solucao.", "the data from [2.3]; the known content improves the solution."),
          "depois": ("grava mcr_concentracoes_C.csv e mcr_espectros_puros_S.csv.", "writes mcr_concentracoes_C.csv and mcr_espectros_puros_S.csv."),
          "cuidado": ("a solucao pode nao ser unica (ambiguidade rotacional).", "the solution may not be unique (rotational ambiguity).")},
    "4": {"explica": ("Junta dois blocos medidos nas mesmas amostras, cada um com peso proprio, num modelo so'.",
                      "Joins two blocks measured on the same samples, each with its own weight, in a single model."),
          "use": ("tiver duas tecnicas na mesma amostra (NIR e Raman, por exemplo).", "you have two techniques on the same sample (NIR and Raman, for example)."),
          "precisa": ("2 pastas, com as amostras identificadas do mesmo jeito.", "2 folders, with the samples identified the same way."),
          "depois": ("pede as duas pastas e o formato de cada uma e mostra o resultado do modelo fundido.", "asks for both folders and each one's format and shows the fused model's result.")},
    "5": {"explica": ("Decompoe o cubo amostra x excitacao x emissao em fatores com perfil de excitacao, emissao e escore.",
                      "Decomposes the sample x excitation x emission cube into factors with excitation, emission and score profiles."),
          "use": ("tiver matrizes de fluorescencia excitacao-emissao.", "you have excitation-emission fluorescence matrices."),
          "precisa": ("dados no modo EEM.", "data in EEM mode."),
          "depois": ("grava parafac_fator_amostra.csv e mostra a consistencia do nucleo (CORCONDIA); compare 2, 3, 4 componentes.", "writes parafac_fator_amostra.csv and shows the core consistency (CORCONDIA); compare 2, 3, 4 components."),
          "cuidado": ("espalhamento Rayleigh e Raman atrapalha; confira eem_espalhamento.", "Rayleigh and Raman scatter get in the way; check eem_espalhamento.")},
    "6": {"explica": ("Corta o cromatograma em segmentos e os desloca para casar com a referencia (COW).",
                      "Cuts the chromatogram into segments and shifts them to match the reference (COW)."),
          "use": ("os picos mudarem de tempo de retencao entre corridas.", "peaks shift retention time between runs."),
          "precisa": ("cromatogramas no modo de cromatografia.", "chromatograms in chromatography mode."),
          "depois": ("grava cromatogramas_alinhados.csv.", "writes cromatogramas_alinhados.csv.")},
    "7": {"explica": ("Roda o PLS com e sem EMSC ou OSC nas mesmas particoes por grupo e so' aceita a correcao se o erro cair.",
                      "Runs PLS with and without EMSC or OSC on the same grouped partitions and accepts the correction only if the error drops."),
          "use": ("suspeitar de espalhamento ou de variacao sistematica que nao e' da resposta.", "you suspect scatter or systematic variation unrelated to the response."),
          "precisa": ("os dados de [2.3].", "the data from [2.3]."),
          "depois": ("mostra o erro de cada correcao; a configuracao nao muda, a decisao de usar e' sua.", "shows each correction's error; the configuration does not change, using it is your call.")},
    "8": {"explica": ("Para cada especie, compara o erro do modelo unico (todas as especies) com o de um modelo so' daquela especie.",
                      "For each species, compares the error of the single model (all species) with a model of that species alone."),
          "use": ("houver varias especies e voce quiser saber se vale um modelo por especie.", "there are several species and you want to know whether one model per species pays off."),
          "precisa": ("dados de quantificacao com varias especies.", "quantification data with several species."),
          "depois": ("mostra, por especie, o erro dos dois modelos.", "shows, per species, the error of both models.")},
    "9": {"explica": ("Recalcula o VIP em cada dobra agrupada e mostra a media e a dispersao por variavel.",
                      "Recomputes VIP in each grouped fold and shows the mean and spread per variable."),
          "use": ("quiser apontar regioes do espectro que importam sem depender de uma particao so'.", "you want to point out spectral regions that matter without relying on one partition."),
          "precisa": ("uma tabela CSV com classe e grupo.", "a CSV table with class and group."),
          "depois": ("grava vip_estabilidade.csv (e a figura, salvo --sem-figuras).", "writes vip_estabilidade.csv (and the figure, unless --sem-figuras).")},
    "10": {"explica": ("Usa amostras medidas nos dois aparelhos para aprender a conversao (DS ou PDS) e aplica aos espectros novos.",
                       "Uses samples measured on both instruments to learn the conversion (DS or PDS) and applies it to new spectra."),
           "use": ("o modelo foi feito num aparelho e sera usado em outro.", "the model was built on one instrument and will be used on another."),
           "precisa": ("3 CSV: mestre, escravo e novos do escravo.", "3 CSVs: master, slave and new slave spectra."),
           "depois": ("novos_no_espaco_do_mestre.csv, pronto para o modelo.", "novos_no_espaco_do_mestre.csv, ready for the model.")},
}

ITENS: Dict[str, Dict[str, Item]] = {
    "perfis": _PERFIS, "codificacao": _CODIFICACAO, "hardware": _HARDWARE, "sobre": _SOBRE,
    "ajuda": _AJUDA, "tecnicas_avancadas": _TEC,
}


def item(tid: str, chave: str) -> Item:
    """Entrada de ajuda do item `chave` da tela `tid` ({} se nao houver)."""
    if tid == "exemplo":
        from guaraci import exemplos as _ex
        ex = _ex.EXEMPLOS.get(chave)
        return item_exemplo(chave, ex) if ex else {}
    return dict(ITENS.get(tid, {}).get(chave, {}))
