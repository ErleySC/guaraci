# Limitações conhecidas

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

O que este projeto **não garante**, escrito junto da evidência de cada ponto. Fonte única: se uma limitação some do código, some daqui no mesmo commit.

## 1. Seleção de variáveis e validação aninhada

**O que foi medido (2026-10-06, `scripts/prova_selecao_aninhada.py`, 30 sementes).** Rótulos sorteados e 200 variáveis de ruído puro, 60 amostras, 3 classes (acaso = 0,333). Acerto balanceado médio:

| método | aninhado (como o pipeline faz) | ingênuo (máscara escolhida com todos os dados) |
|---|---|---|
| VIP ≥ 1 | 0,344 | 0,715 |
| SR (10% melhores) | 0,341 | 0,632 |
| sPLS-DA | 0,346 | 0,689 |
| CARS | 0,339 | 0,537 |
| iPLS (melhor intervalo) | 0,318 | 0,406 |
| SPA/APS | 0,316 | 0,339 |

O aninhado fica no acaso nos seis métodos; o ingênuo passa muito do acaso em VIP, SR, sPLS-DA e CARS (o teste tem poder para enxergar vazamento). Evidência: `docs/qualidade/selecao_aninhada_rotulos_aleatorios.json`; teste de regressão: `tests/test_selecao_aninhada_rotulos_aleatorios.py`. O Auto-Benchmark de classificação e o de regressão usam o pré-processamento dentro do `Pipeline` por dobra e hiperparâmetros fixos (sem ajuste por validação interna), então não há seleção que vaze.

**O que continua sendo limitação:**

- **Escolha ENTRE métodos.** Cada método reescolhe as variáveis dentro da dobra, mas escolher o melhor método da tabela da Etapa 4 usa a mesma validação que mede o resultado: o vencedor é otimista. O programa imprime esse aviso (`AVISO_ESCOLHA_ENTRE_METODOS`). Para um número honesto do método escolhido, use uma validação externa que não participou da escolha.
- **Número de variáveis latentes.** A Etapa 4 recebe o `n_opt` que o pipeline escolheu por validação cruzada nos mesmos dados; o número de componentes não é reescolhido dentro de cada dobra da Etapa 4.
- **Quantificação (2026-11-29).** Na regressão de modelo único (uma espécie, ou cada par do `guaraci pares`) a chave `selecao_variaveis_etapa4` roda Full, iPLS e VIP ≥ 1 com CV aninhada na calibração, com o pré-processamento e o número de VLs reajustados dentro de cada dobra (`selecao_variaveis_regressao.py`, `tests/test_selecao_variaveis_regressao.py`: com resposta sorteada nenhum método passa de R²cv 0,15). Vale o mesmo aviso de escolha entre métodos; o modelo final continua com todas as variáveis. Com várias espécies (regressão por espécie) a seleção não roda e o log diz isso.
- **Pré-processamento ajustado uma vez.** `X_processed` usa um pré-processador ajustado em todas as amostras (para as figuras e a PCA) e é a entrada da Etapa 4. SNV, Savitzky-Golay e AirPLS agem espectro por espectro (não há o que vazar); MSC, PQN e EMSC usam um espectro de referência calculado com todas as amostras, o que vaza só informação não supervisionada (sem rótulo), de efeito pequeno. O OSC usa o rótulo e é opcional; com ele ligado essa entrada deixa de ser independente do rótulo.

## 2. Método padrão do `guaraci anova` (simulação com verdade conhecida)

**O que foi medido (2026-10-07, `scripts/simular_politicas_anova.py`, 600 repetições por cenário).** Cinco políticas (Tukey fixo, Games-Howell fixo, `auto` por Levene, `recomendar`, Kruskal-Wallis/Dunn) rodaram sob a hipótese nula de médias iguais, em variância 1:1 a 1:16, n = 4 a 30, k = 3 a 10, distribuições normal, lognormal, t de 3 graus e contaminada. A **calibração** (104 cenários) escolheu a política; uma **confirmação independente** (136 cenários, outros n, razões, k e sementes) a conferiu. O critério era erro por família (FWER) ≤ 0,06 em todos os cenários e, entre as que cumprissem, o maior poder. Evidência: `docs/qualidade/politicas_anova_simulacao.md` e `.json`.

**Resultado: nenhuma política cumpre o critério.** O padrão passou a ser o **Games-Howell**, a política com menos cenários acima do limite (18 de 104 na calibração, 25 de 136 na confirmação, contando a margem de Monte Carlo). Tukey (30 e 35) e a recomendação (31 e 33) ficaram atrás nas duas grades; o `auto` empatou na confirmação (25) com poder maior (0,75 contra 0,69). O Tukey só roda a pedido (`--metodo tukey`); com `--bloco` o padrão é `auto`, porque o Games-Howell não tem versão com bloco aqui.

**Onde o padrão falha (FWER do Games-Howell, calibração / confirmação):**

| classe de cenário | FWER médio | FWER máximo |
|---|---|---|
| n e variância iguais entre grupos | 0,053 / 0,049 | 0,143 / 0,182 (n = 4 com assimetria ou caudas pesadas) |
| n desigual | 0,051 / 0,051 | 0,093 / 0,108 |
| variância maior nos grupos grandes | 0,045 / 0,043 | 0,075 / 0,085 |
| **variância maior no grupo de poucas unidades** | **0,090 / 0,087** | **0,207 / 0,270** |

- Com premissas razoáveis (normal, variâncias iguais) o Games-Howell fica em 0,063 no pior caso; o Tukey, em 0,067 e 0,062.
- A falha concentra-se em **variância alta no grupo de poucas unidades**, mais forte com dado assimétrico (lognormal) e n ≤ 8. Nesse caso nenhuma política testada controla o erro; com menos de 6 unidades por grupo trate o resultado como exploratório.
- O poder médio do Games-Howell é 0,68 (Tukey 0,79): é o preço do controle melhor do erro.
- **A recomendação perdeu para o padrão** nas duas grades (FWER máximo 0,63 e 0,53, contra 0,21 e 0,27) e foi rebaixada: `--metodo recomendar` mostra o diagnóstico de premissas e a sugestão, mas **roda o padrão** e diz o que foi sugerido. Para usar a sugestão, peça o método explicitamente.
- O **Kruskal-Wallis/Dunn** compara distribuições, não médias: sob médias iguais e variâncias diferentes ele rejeita muito (FWER até 0,63). Use quando a pergunta for de dominância estocástica ou quando o dado não permitir comparar médias.

Uma simulação anterior (2000 repetições por cenário, `docs/qualidade/anova/recomendacao_simulacao.md`) mediu a regra da recomendação isoladamente: acerta pouco em n = 4 e em caudas pesadas. Está mantida como evidência; a decisão acima é a que vale para o padrão.

O teste `tests/test_anova_fwer_politica.py` refaz na CI um cenário que o padrão cumpre e um que ele não cumpre: se o erro mudar, esta seção muda junto.

## 3. Kruskal-Wallis e Dunn

Comparam distribuições (dominância estocástica). Só equivalem a "diferença de medianas" se as formas dos grupos forem parecidas. O Dunn também não é robusto a variâncias muito diferentes com n desigual (erro por família 0,114 no cenário 1:10 com n desigual, mesma simulação).

## 4. VIP com estabilidade

O VIP resume a importância das variáveis **no modelo PLS ajustado**; não é seleção. `guaraci vip` mostra em quantas dobras agrupadas cada variável passa do limiar, mas não reduz o espectro. Reduzir variáveis pelo VIP só vale dentro da validação aninhada da Etapa 4 (item 1).

## 5. Canais e ambientes

- **Comparação de grupos (`comparar`/`anova`) e `guaraci vip`: só linha de comando.** Não há página no canal web (decisão D-S, `app_nav.TELAS_SO_NO_CLI`).
- **Versões do Python.** O projeto declara `>=3.11` desde a 1.0.0: o Python 3.10 saiu de suporte em outubro de 2026 e o Pillow com as correções de segurança (13.0) exige 3.11. O CI (`.github/workflows/test.yml`) cobre 3.11 a 3.13 em Linux e Windows e 3.11 e 3.13 em macOS (este só no push para o master). O 3.14 não está na CI: a suíte foi rodada nele à mão no Linux, e o `rainbow-api` (pastas `.D` de HPLC/GC) não tem versão para ele.

## 6. Plataforma, escopo e unidade independente

- **O resultado depende da unidade independente.** Réplicas, espectros e dobras de validação cruzada não são unidades independentes: tratados como tal, o p-valor e a acurácia saem otimistas (medido: 57% de falsos positivos com réplicas contra 4,8% agregando por unidade). Os comandos pedem a unidade e o relatório diz qual foi usada; quando o delineamento tem sessões ou lotes além das réplicas, compare com `unidade_agrupamento: sessao` antes de citar um número.
- **macOS só na CI (não suportado nesta versão).** A suíte completa passa no macOS da CI (Python 3.11 e 3.13). A verificação manual cobre Windows (Python 3.12) e Linux (Python 3.11 e 3.13, via WSL); no macOS não houve uso real.
- **Docker só na CI.** A CI constrói a imagem e confere que o app web sobe em modo servidor, sem root e sem carregar pickle. Análises dentro do contêiner não são testadas.
- **HSI com dado real só foi validado localmente.** O fluxo por pixel roda com cubos próprios, offline e sob dado sintético na suíte; o desempenho em dado real de imageamento hiperespectral não tem resultado publicável (o conjunto usado não tem licença formal).
- **Leitores de formato: arquivo sintético × arquivo real.** Os importadores têm testes de contrato contra a especificação de cada formato, com arquivos gerados pelo próprio projeto. Esses arquivos seguem a especificação, mas não reproduzem as variações de arquivos reais de instrumento (campos opcionais, versões de firmware, preenchimentos fora do padrão). A rodada contra arquivos reais de fabricante só existe no checkout do mantenedor; fica registrada sem os arquivos (contagens e hash do resultado, `docs/qualidade/rodada_local_formatos_reais.json`). OPUS, ANDI-MS (GC-MS), Agilent e Waters foram conferidos também com arquivos públicos de outros projetos (4 arquivos OPUS de amostra, 8 ANDI-MS e 12 pastas Agilent/Waters; ver o manual, seção 4), sem comparação com o software do fabricante. Quem usar um formato que nunca viu um arquivo real do seu instrumento deve conferir a leitura de uma amostra conhecida antes de confiar.
- **Leitores novos (2026-11): o que foi conferido com arquivo real e o que não.** O leitor de `.mat` foi conferido com 126 arquivos gravados pelo próprio MATLAB (versões 4.2c a 8 e v7.3, de projetos públicos; `docs/qualidade/leitores_publicos.json`), mas nenhum deles é um cubo hiperespectral nem um `.mat` de toolbox de quimiometria: um DataSet do PLS_Toolbox ou uma `table` do MATLAB não são lidos (a mensagem diz como converter). O GC-FID por pasta `.D` foi conferido com um único arquivo FID real público, sem comparação com o software da Agilent; no Python 3.14 a pasta `.D` não é lida (o `rainbow-api` não tem versão para ele: use Python 3.13 ou exporte CSV). LC-MS e FRX/XRF entram como tabela: os testes usam o layout documentado das exportações (MZmine/XCMS, FRX portátil), não um arquivo de equipamento. Antes de confiar, leia uma amostra conhecida do seu instrumento e confira.
- **Python 3.14 fora da CI.** A CI roda a suíte em 3.11, 3.12 e 3.13. No 3.14 a suíte foi rodada uma vez, à mão, no Linux (2026-11-20, sem o `rainbow-api`, que não instala nessa versão); não há verificação contínua. Versões anteriores a 3.11 ou posteriores a 3.14 não foram testadas.
- **Savitzky-Golay e buracos no eixo (corrigido em 2026-11-29).** `faixas_excluir` e a saturação removem colunas antes do pré-processamento. O SG agora roda em cada trecho contíguo do eixo e não atravessa o buraco (`tests/test_savgol_por_trechos.py`). Continuam passando por cima do buraco o AirPLS (a linha de base é suavizada sobre o espectro emendado), o SNV, o MSC e o EMSC (que usam o espectro inteiro que sobrou); para eles o buraco só muda quais variáveis entram na média e no desvio, o que é o comportamento esperado, mas a linha de base do AirPLS na junção não foi medida.
- **Arquivos malformados (bateria de 2026-11-20).** A mesma tabela em CSV (vírgula/ponto, `;`/vírgula decimal, TAB, latin-1, UTF-8 com BOM, UTF-16 do "Texto Unicode" do Excel), Excel e `.mat` v5/v7.3 dá o mesmo X, eixo, classes e grupos, e o `guaraci run` de quantificação dá o mesmo RMSEP nos cinco formatos (`tests/test_leitores_sem_falha_silenciosa.py`). Quatro falhas foram achadas e corrigidas: (1) `.dx` truncado virava espectro completo, com o trecho que faltava preenchido por um valor constante, sem aviso (agora é recusado se faltar mais de max(2, 1 %) dos pontos); (2) CSV UTF-16 era lido como lixo e o erro acusava a coluna de classe; (3) linha toda vazia de planilha virava amostra e o erro acusava a coluna de grupo; (4) arquivo pulado numa pasta de dados aparecia só numa linha do log (agora vai para `ARQUIVOS_IGNORADOS.txt`, para o model card e para o resumo final). NaN e Inf param o pré-voo dizendo amostra e variável. **Ainda não coberto:** a lista de arquivos ignorados vale para a leitura de pasta de espectros (JCAMP e afins), não para os modos imagem, HSI e EEM; arquivo pulado não muda o código de saída do `guaraci run` (continua 0, com aviso). Uma classificação com uma classe só passou a terminar com código 1 e `ETAPAS_COM_FALHA.txt` (2026-11-29).
- **Holdout de regressão que não generaliza.** Com um conjunto público de NIR o holdout saiu com R² = −5,1 contra RMSECV 0,81 e era impresso como "número publicável". Agora, quando o R² do holdout é negativo ou o RMSEP passa de 2× o RMSECV, o log e o resumo dizem que o modelo não generalizou. Além disso, uma amostra do holdout predita muito fora da faixa de calibração (mais de metade da amplitude além dos extremos) gera um [ALERTA] com a contagem. A causa em si (amostra fora do domínio, número de VLs alto) continua sem diagnóstico por amostra (leverage, resíduo Q) no holdout. **RPD:** a coluna `rpd` é calculada na validação interna (split 70/30 da calibração, o mesmo conjunto que já serviu para escolher o pré-processamento); desde 2026-11-29 o holdout externo tem `rpd_holdout`, `sep_holdout` e `rer_holdout`, que são os que se podem citar.
- **Classificador `auto` e limite de 100 unidades.** O corte entre PLS-LDA e PLS-DA foi escolhido a partir de poucos conjuntos públicos (um deles com 96 amostras e 7 classes) e não é um limiar demonstrado; perto de 100 unidades, fixe `classificador` e compare. A primeira versão pública usava só PLS-DA: resultados antigos com poucas amostras podem mudar.
- **Pergunta livre ao assistente fica para a v1.1+.** Hoje o assistente responde só a partir do catálogo, por regra, offline; fora das regras ele diz que não sabe.
- **Valores padrão são ponto de partida.** Os valores padrão seguem a literatura citada e não são universais; nenhum resultado com dado que não acompanha o programa é publicado. Ajuste por opção e confirme com validação externa própria.
- **Sem uso externo ainda.** Não há usuário externo, release nem citação; o guia para quem quiser testar é `docs/usuario/guia_do_testador_externo.md`.

## 7. O que a verificação por mutação cobre (e o que não)

- **Escopo da mutação.** O ANOVA, a CLI do ANOVA e o VIP têm a rodada completa (`docs/qualidade/anova_blindagem.md`). Nos demais módulos do núcleo, a mutação foi aplicada só às **linhas alteradas** desde a última verificação completa (`docs/qualidade/mutacao_linhas_alteradas.md`): 99 de 100 mutantes mortos e o sobrevivente classificado como equivalente. Linhas antigas desses módulos não foram mutadas nesta rodada.
- **Mutação não executada** em `hsi_extras` e `auditoria_delineamento` (linhas alteradas): decisão de escopo por tempo e carga da máquina; entra na v1.1.
- **Mutantes equivalentes são classificados à mão.** Os 20 sobreviventes de `anova_cli` e o de `pipeline` estão em `docs/qualidade/anova/mutantes_classificados.json`, cada um com a razão; uma amostra foi reverificada por execução (`docs/qualidade/anova/equivalentes_amostra.md`). Mutantes estéticos (tamanho de fonte, espessura de linha) não são afirmados por teste.
- **Cobertura de 100% não prova correção.** A cobertura mede o que foi executado, não o que foi conferido; a conferência é a mutação e os oráculos independentes. O escopo medido é src/guaraci, com 50 linhas excluídas e registradas (≈99,90 % sem exclusões); app_quimiometria.py e scripts fora do escopo.

## 8. Achados da auditoria de 2026-11-10 que seguem abertos

A auditoria independente do commit final corrigiu DS/PDS, Selectivity Ratio, o veredito de linearidade, o aviso sobre o nome no PyPI, o "%" fixo do LOD/LOQ, os avisos de classificação em execuções de quantificação e a atribuição dos cortes do RPD; depois da 1.0.0, a semente do Kennard-Stone e do Duplex passou a ser exata (igual ao algoritmo de livro, `tests/test_kennard_stone_exato.py`) (ver `CHANGELOG.md`). Ficaram abertos, e estão aqui sem maquiagem:

- **Faixas de RPD.** Os cortes (2,0 / 2,5 / 3,0 / 5,0) são uma convenção prática de NIR agrícola, sem fonte única verificada: o código não os atribui a Williams (2014, citado só pela definição do RPD) nem à AACC 39-00.01, porque o texto original não foi conferido e há escalas publicadas com cortes diferentes. Trate a faixa como orientação (Esbensen et al. 2014 criticam cortes fixos) e compare o RMSEP com o critério do seu método oficial.
- **LOD e LOQ omitem leverage e erro da referência.** Só o ruído de réplica entra; o valor tende a subestimar e o programa avisa quando o LOD cai abaixo do RMSEP.
- **Nomes de classificação em execução de quantificação.** Desde 2026-11-20 a pasta de saída de uma quantificação se chama `PLSR_OE_...` (e a de uma exploração, `PCA_OE_...`). O arquivo `modelo_plsda.joblib` (e `modelo_plsda.portatil.json`) mantém o prefixo `PLSDA` mesmo numa quantificação: renomeá-lo quebraria o contrato de formato lido pela predição, pelo app web e pelos modelos já salvos. Os números e os avisos são os da regressão.
- **Figuras: idioma e separador decimal.** As figuras seguem o idioma da sessão (inglês até alguém escolher português com [I] no menu ou `GUARACI_IDIOMA=pt`); um script que chama o pipeline direto precisa da variável. Em português os números das figuras saem com vírgula desde 2026-11-29 (`GUARACI_DECIMAL=ponto` volta ao ponto); as tabelas CSV seguem com ponto, de propósito, para serem lidas por outros programas.
- **Idioma do console.** Sem idioma escolhido tudo sai em inglês. O núcleo ainda escreve o log em português e o tradutor do console (`idioma_console`) o passa para inglês linha a linha; a cobertura é o que os 13 exemplos guiados, o `demo` e os comandos curtos imprimem (testado em `tests/test_idioma_console.py`). Mensagens de caminhos que esses fluxos não percorrem podem sair em português. Continuam em português o arquivo de log gravado em disco, o resumo `.txt` do `transferir` e o `manual`.
- **Testes de DS/PDS e VIP/SR.** Os mutantes sobreviventes da auditoria foram fechados com oráculos independentes (Ridge do scikit-learn, fórmulas fechadas): 15 de 16 mutantes mortos na checagem manual; o sobrevivente (centrar o mestre no DS) é equivalente, e a divisão `b/‖b‖` do SR também (o SR é invariante à escala de b). Os demais módulos do núcleo seguem com a cobertura de mutação descrita na seção 7.
- **DD-SIMCA em dado limpo.** Marca de 2 a 12 amostras como atípicas em 300 pontos gaussianos limpos (no demo, 6 de 27). Com alpha = 0,05 isso é esperado por construção (cerca de 5 %): leia as "atípicas" como candidatas à inspeção, não como defeito.
- **Oráculos externos em R (corrigido em parte).** PLS1 (coeficientes e predição), VIP, MSC, SNV, T², Q e os limites de T² e Q são conferidos contra o R (pacote `pls`, `prcomp`, `qf`/`qchisq`; `tests/oraculos_r/`, `tests/test_oraculo_pls_r.py`) e batem até a precisão de máquina; o SNV difere só pela convenção do desvio-padrão (populacional no Guaraci, amostral no R), conferida. Desde 2026-11-29 o PLS-DA (PLS2 do `pls` sobre a matriz indicadora: classe idêntica, Y predito a ~1e-5, diferença que é o critério de parada do NIPALS) e o Savitzky-Golay (escrito do zero em R base, bordas incluídas, precisão de máquina) também (`tests/test_oraculo_plsda_sg_r.py`). Seguem sem oráculo em R: DD-SIMCA, OPLS e o VIP do ropls. mdatools e ropls continuam fora de alcance (CRAN e Bioconductor bloqueados no ambiente de geração; só o `pls` do repositório do Ubuntu instala). No DD-SIMCA há um motivo a mais: o Guaraci calcula o Q por deixa-um-grupo-fora e calibra pelo grupo físico, de propósito, então nem o mdatools seria um oráculo direto; ele continua conferido contra fórmulas fechadas e simulação.
- **Escala (medida só até milhares).** `scripts/medir_escala.py`, N2 com 300 pontos, dado sintético, 4 núcleos: 216 espectros em 22 s (pico 890 MB), 972 em 44 s (900 MB) e 4.752 em 138 s (952 MB); o tempo cresce menos que linear nessa faixa e a memória quase não muda (`docs/qualidade/escala.json`). Não há medida para dezenas de milhares de espectros nem para espectros longos (milhares de pontos por espectro); a rodada maior foi interrompida e não foi refeita. Kennard-Stone e SPXY são O(n²) em tempo; o par inicial do KS foi medido isolado (20.000 × 500: 9 s).
