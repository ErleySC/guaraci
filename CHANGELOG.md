# Changelog — GUARACI

**Público:** todos · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Histórico de versões do GUARACI, do mais novo para o mais antigo, no estilo
[Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/). A versão atual vive em
`guaraci.__version__` (hoje `1.1.0`). A política de compatibilidade está em
`docs/contribuir/compatibilidade_da_api.md`.

## v1.1.0 — não publicado

### Avisos quando um número não sai (2026-12-30)

- Predição de amostra nova: `teor_alerta` avisa quando o modelo de teor tem R²cv < 0,5 (antes entregava o teor sem
  ressalva) ou não tem LOD/LOQ. Modelos salvos antes da 1.1.0 não guardam o R²cv e precisam ser treinados de novo.
- LOD/LOQ ausente passa a dizer o motivo e o que fazer (modelo sem validação, ou treino sem réplicas), no resumo,
  model card, relatórios e leitura preliminar.
- "Não publicável" por teste pequeno diz o mínimo de amostras. A tela [4.6] mostra o limite do SIMCA.

### Nove falhas encontradas no uso da 1.0.1 (2026-12-29)

- A aba web passa a dar o teor da amostra nova (o menu já dava, na entrada acima). Comando novo:
  `guaraci prever MODELO.joblib NOVAS.csv`.
- Quantificação de um material: saem o bloco de classificação zerado ou 1,0000 e o alerta crítico de "uma classe só";
  o resumo passa a dizer PLS-R.
- Notas metodológicas só dos métodos que rodaram.
- **Muda o que é exibido:** RPD do teste em primeiro lugar e o interno marcado como otimista; LOD/LOQ viram "não
  estimável" quando R²cv < 0,5 (resumo, relatório, model card e pacote do modelo).
- Teor escrito entre aspas com vírgula decimal (`"0,00"`) é aceito.
- `guaraci demo` usa o cenário novo `demonstracao` (cada amostra numa sessão própria) e não abre mais com alertas
  críticos. Isso é propriedade do dado inventado, não evidência sobre o método.
- Trechos em português que ainda apareciam na saída em inglês foram traduzidos.

### Referências sem uso saem do registro (2026-12-29)

Nenhum número calculado muda.
- 34 entradas do registro de referências não eram citadas em nenhum arquivo do projeto e saíram (métodos que o
  programa não tem, leitura de fundo e atribuições já retiradas).
- A referência de Kucheryavskiy, Rodionova & Pomerantsev (2024), que era citada sem DOI, passa a trazer o DOI.
- Comentários do código, um teste e `validacao_numerica.md` ainda atribuíam o limite de resíduos Q a
  Jackson-Mudholkar; passam a citar Box (1954) e Nomikos e MacGregor (1995), como o manual.

### Conferência dos métodos contra referências independentes (2026-12-29)

**Cinco números mudam.**
- **LOD/LOQ:** o ruído vinha de todas as leituras de um mesmo grupo. Se o grupo juntava teores diferentes (animal,
  lote, sessão), a diferença de teor contava como ruído: num caso medido o LOD saía mais de dez vezes maior que o erro do modelo.
  Só leituras do mesmo grupo **e** mesmo teor contam como réplica (depois da correção, da ordem do erro). Quem agrupa uma
  amostra com um único teor não vê diferença.
- **CV-ANOVA:** usava A e n−A graus de liberdade; passa a usar 2A e n−1−2A, como no artigo (Eriksson et al., 2008).
  O p-valor antigo era otimista. Q2 não muda.
- **OSC:** a variação removida podia correlacionar com y (até 0,64 em dado sintético). Passa ao algoritmo direto de
  Fearn (2000), em que ela é ortogonal a y no treino. Muda o resultado de quem usa `OSC`.
- **N-PLS (imagem hiperespectral):** y era regredido um componente por vez, sobre escores que não são ortogonais, e o
  número de componentes era limitado pela menor dimensão do tensor. Agora segue Bro (1996). Muda a predição com 2 ou
  mais componentes.
- **GLSW:** faltava a raiz no peso. Era `1/(λ/α+1)`; passa a `1/√(λ/α+1)`, como na fórmula publicada. Com o mesmo
  `alpha`, a atenuação fica mais fraca que antes (o peso antigo equivalia a aplicar o filtro duas vezes).
- Testes novos contra bibliotecas e código independentes (prospectr, EMSC, multiway, airPLS dos autores,
  scikit-posthocs, pingouin, statsmodels, astartes, pyMCR): ver `docs/cientifico/validacao_numerica.md`.

### Teor de amostra nova na predição (2026-12-27)

Nenhum número de treino ou validação muda; a predição passa a dar um número onde antes não dava.
- `3.3 Predição em lote`: modelos de quantificação sem identificação de adulterante passam a estimar o teor
  pelo modelo da classe prevista, com o risco de classe errada exposto (`classe_errada_no_treino`,
  `teor_se_outra_classe`, `teor_alerta`). Com identificação, o fluxo cego continua igual, inclusive o bloqueio.
- A tela aceita uma pasta de `.dx` e, quando há a resposta certa, mostra o erro do teor separado por classe certa e
  errada.
- O pacote do modelo passa a guardar a faixa de teor calibrada e o erro de classe da validação cruzada. **Modelos
  salvos antes precisam ser retreinados** para ter essas duas informações.

### Menu do terminal: acesso, perfis e clareza (2026-12-27)

Nenhum número calculado muda.
- Menu principal: em modo imagem, EEM, GC-MS, multielementar e HSI, o programa deixava de reconhecer os dados já
  apontados e pedia para apontá-los de novo. A barra de status e o "Próximo passo" agora seguem o modo de entrada.
- Cabeçalho e resumo da execução não chamam mais de "FT-NIR" dados de fotos, cromatografia, fluorescência, ICP ou
  tabela sem técnica declarada.
- `1.2 Perfis prontos`: cada rigor redefine as mesmas opções (antes "padrão" depois de "máximo" mantinha PDF e o
  protocolo de robustez); o programa avisa quando o modo de entrada continua em "imagem"; novos objetivos que
  abrem a tela própria (transferir, par, ANOVA, lotes, hiperespectral, técnicas especiais).
- `3.3 Predição em lote`: o texto da tela passa a dizer o que ela de fato pede (ver a seção acima).
- Painel de execução: etapas em português na sessão em português e sem "10/3 planejadas".
- Manual: a tabela de telas usava as teclas antigas (letras).

### Mensagens em ingles (2026-12-28)
- Erros, avisos, mensagens de execucao e a ajuda de `monitorar`, `transferir` e `relatorio` que so' existiam em
  portugues saem em ingles quando a interface esta' em ingles (nos comandos, no painel e no menu). O texto em
  portugues e o calculo nao mudaram. Telas web ficaram de fora.

### Referencias que faltavam no Sobre (2026-12-28)
- Sobre 6.3 passa a citar PCA, HCA (Ward), algoritmo genetico, os modelos de comparacao (Random Forest,
  Gradient Boosting, XGBoost, Ridge, Lasso, Elastic Net), Kubelka-Munk e o dominio de aplicabilidade.
- Correcao de atribuicao: o limite de Q-residuos e' g.chi2(h) por momentos (Box, 1954; Nomikos e MacGregor,
  1995). O manual o atribuia a Jackson-Mudholkar, cuja formula e' outra. O calculo nao mudou.
- As referencias novas foram conferidas por busca web; falta rodar `scripts/verificar_citacoes.py` onde o
  Crossref for acessivel.

### Textos de telas apontados em uso (2026-12-28)
- Fim da rodada: a pre-interpretacao diz quantos itens ficaram so no arquivo (antes cortava no oitavo sem avisar);
  "nenhum problema" das regras do assistente nao aparece mais como aprovacao logo antes das ressalvas; RPD que
  nao vem do teste deixa de ser marcado como bom quando o erro no teste passa do dobro da validacao cruzada.

- O pre-voo nao avisa mais sobre opcoes `icp_*` que ninguem escolheu: um campo opcional vazio era lido como alterado depois de salvar e carregar a configuracao.
- Um erro que o proprio programa explica (por exemplo eixo repetido no CSV) nao termina mais em "Erro sem codigo conhecido".
- O manual completo tem versao em ingles, usada quando a interface esta em ingles (`guaraci manual`).

### Telas explicam cada campo ao editar (2026-12-28)

Nenhum número calculado muda.
- Editar um campo de configuração ou de formulário mostra o que é, o valor atual, como mudar, o efeito e o
  significado das palavras usadas; listas explicam cada opção.
- Campos de nome de coluna listam as colunas da sua tabela, com exemplos, e aceitam o número.
- 12 campos de formulário sem explicação ganharam uma; textos de grupo, classe e unidade de agrupamento reescritos.
- Assistente de confiança: primeiro quantos itens há em cada nível e o que o nível quer dizer ("validado: 0"
  aparece), depois os itens do nível.
- `6.2 Ajuda`: campos separados por tela, em vez de uma lista única, com busca por palavra.
- Documentos (`6.2`, opção 0): abrem em resumo curto; o texto inteiro só se pedido, com o caminho do arquivo local.
- Interface em inglês: exemplos dos formulários e dois nomes de pasta que saíam em português.
- Limitações, segurança, suporte, privacidade e termos ganharam versão em inglês (`docs/usuario/en/`). O manual ganhou a versão em inglês depois.

## Não lançado — pré-interpretação mais informativa (2026-12-28)

Nenhum número do modelo muda.

- Cada item passa a dizer o que o resultado significa, o que pode indicar, o que não permite concluir e o que fazer.
- O relatório abre com "o que fazer agora" e termina com os termos usados na rodada.
- Os avisos da rodada ficam guardados (`Relatorios/avisos_execucao.json`) e aparecem no relatório.
- Nova tela **Ajuda > T (Termos dos resultados)** no terminal.
- O resumo do modelo ganha uma versão organizada em tabelas (`resumo_modelo_legivel.md`); o `resumo_modelo.txt` não muda.
- A pré-interpretação sai também em uma página (`pre_interpretacao_resumo.md`), separada da completa.
- O fim da rodada no terminal mostra um resumo curto em blocos e onde está a interpretação completa.
- Um RPD que não vem do teste não sai mais como aprovado quando o erro no teste passa do dobro do da validação cruzada.

### Formato dos documentos gerados (2026-12-28)

- PDF: as figuras seguem o texto, sem pagina quase vazia e sem distorcer.
- PowerPoint: figuras na proporcao original; figura larga fica sozinha no slide.
- Excel: 4 casas (notacao cientifica para valores muito pequenos, sem alterar o valor gravado), cabecalho
  fixo, largura das colunas e ajuste de impressao a uma pagina de largura.
- Acentos em portugues na ficha anti-vazamento, no model_card, no relatorio HSI, no rotulo de
  pre-processamento e no README dos graficos.
- `Graficos/README.txt` lista so os grupos de figuras que existem na pasta.

## v1.0.1 — 2026-12-28

## Não publicado

- Curva de calibração univariada e adição de padrão: tela [3.8] e `guaraci curva`, em português e inglês, com
  requisitos mostrados antes de rodar, intervalo de confiança por amostra, LOD, LOQ, teste de falta de ajuste
  e exemplo sintético (`guaraci exemplo curva`). Conferida contra o R e contra exemplos publicados (NIST,
  Massart, DIN 32645, um artigo de adição de padrão); o intervalo da adição de padrão é o de Fieller, assimétrico
  (`docs/cientifico/metodo_curva.md`). Avisa curvatura (Mandel), ponto que destoa, preparações que discordam e
  brancos dispersos; milhares de amostras não travam (no máximo 50 figuras de adição). Ainda sem conjunto real
  com valor de referência.

## v1.0.1 — 2026-12-26

## Não lançado

### Ressalvas nos números que saíam otimistas

- A trava de 10 no holdout da quantificação conta amostras físicas, não espectros (antes, 4 amostras com 3 réplicas
  passavam como "número publicável").
- Autenticar uma única espécie (N2, DD-SIMCA treinado em puros) não termina mais como rodada incompleta; a
  pré-interpretação mostra sensibilidade e especificidade e marca ✗ abaixo de 50 % (heurística).
- "puros" e "adulteradas" na linha do DD-SIMCA contam amostras.
- Com uma classe só, o resumo não mostra mais acerto, intervalo nem permutação; o terminal mostra a linha do DD-SIMCA.
- O RPD da validação interna sai no resumo marcado como otimista, com o RPD do holdout ao lado quando existe.
- Na pré-interpretação, o RPD só recebe ✓ quando foi medido no teste.
- Novo `scripts/sorteio_otimismo.py`: compara o que o programa mostra com o erro em amostras escondidas.

## Não publicado

### PCR, kNN, SIMCA clássico e escalas comparados com o PLS (`guaraci basicos`, tela `[4.6]` "Comparar modelos")

- Validação cruzada aninhada por amostra física, ou validação num CSV separado (`--teste`). Escalas centrar,
  autoescalar e Pareto. Nenhum modelo é gravado; o núcleo congelado não mudou.
- Limites: com poucas amostras por classe o SIMCA recusa mais amostras da própria classe que os 5 % nominais; só há
  uma coluna de agrupamento (a amostra física), então várias amostras de um mesmo lote ou animal não são mantidas
  juntas nas dobras.

### Sensibilidade e especificidade por amostra (`guaraci sensibilidade`, tela `[4.5]` "Acerto por classe")

- Taxas por classe contando amostras físicas (maioria das leituras; empate contra o modelo), com intervalo de
  Wilson. `--classe` para autenticação de uma classe.
- Limite: o programa não verifica se as amostras ficaram fora do treino.

### Planejamento de experimentos (`guaraci doe`, tela `[3.10]`)

- Gera fatorial de dois níveis com centrais ou composto central (face centrada por padrão) em ordem sorteada, e
  analisa: coeficientes com teste t, R² (ajustado e de predição), falta de ajuste e ponto estacionário, avisando
  quando ele cai fora da região ensaiada. Coeficientes, erros padrão e p conferidos contra o statsmodels.
- Limites: não há fatorial fracionado nem misturas; os resíduos não são testados.

### Busca em biblioteca de espectros (`guaraci biblioteca`, tela `[3.9]`)

- Semelhança por correlação da 1ª derivada com SNV; o limite de aceitação sai dos espectros repetidos da própria
  biblioteca, e o programa mostra, antes das respostas, quantos reconhece e **quantos compostos ausentes ainda
  passariam** (retirando um material por vez).
- Limites: só dado sintético até aqui; sem réplicas não há recusa; semelhança não confirma identidade.

### O assistente olha a quantificação

- As regras de resultado só cobriam classificação: um modelo de teor com R² de teste negativo saía como "nenhum
  problema" (também na v1.0.0 e na 1.0.1). Agora R² negativo (teste, validação cruzada ou de uma espécie) é crítico
  e R² abaixo de 0,5 é aviso.

### Validação do método por nível (`guaraci validar-metodo`, tela `[4.4]`)

- Na unidade do teor: viés por amostra com intervalo e recuperação, repetibilidade, precisão intermediária
  (componentes de variância), erro total e taxa de detecção por nível com intervalo de Wilson. Aprova ou reprova
  só pelo critério que o usuário declarar.
- `--sessao dia,analista` junta os dois fatores. A tabela mostra o número de sessões e o intervalo de 95 % de
  s_ip; com o dia cruzado com as amostras, o intervalo do viés passa a contar os dias (contando só amostras, cobria
  44 % em simulação, em vez de 95 %). Sessão vazia é recusada em vez de sumir.
- Limites: não é incerteza no sentido do GUM nem perfil de exatidão com intervalo de tolerância; o programa não
  verifica se as amostras são independentes da calibração.

### Conferir o modelo em uso (`guaraci vies`, tela `[4.3]`)

- Compara a predição com o método de referência: viés (teste t, intervalo e o menor viés que o teste enxergaria com
  aquele número de amostras), inclinação contra 1, SEP e, com o erro da validação em `--sep`, cartas EWMA e CUSUM.
  O `monitorar` olha só o espectro e deixa passar um desvio pequeno na direção do analito.
- Região conjunta de intercepto e inclinação nas duas direções (EJCR, predito × referência, com a faixa que a
  elipse aceita; e referência × predito). Alerta (código 1) só quando as duas rejeitam ou o viés médio é
  significativo: a EJCR sozinha acusava em 63 % das simulações um modelo sem viés que encolhe para a média
  (n = 30). Com isso um erro proporcional pode sair só como atenção.
- Limites: "não detectado" não prova ausência de viés; sem `--sep` não há cartas; réplicas entram como média.

### Pacote reprodutível `.eln`

- `guaraci pacote PASTA` junta uma execução num `.eln` (RO-Crate 1.2, formato do ELN Consortium) com o SHA-256 de
  cada arquivo; `--dados` inclui os dados originais só se baterem com a impressão da execução;
  `guaraci pacote --conferir X.eln` recalcula tudo. Também na tela de relatórios (`[5.2]`).
- Limite: o pacote não é assinado; a conferência mostra integridade, não autoria.

### Impressão dos dados de entrada

- Cada execução pelo terminal ou pela web grava `procedencia_entrada.json` (SHA-256 de cada arquivo de entrada e do
  conjunto) e uma seção no model card. Se o dado mudar durante a execução, o card diz. Não muda nenhum número.
- Limites: em modo de pasta entram todos os arquivos presentes, inclusive os que o leitor pulou; a API Python
  (`pipeline.executar`) e o modo `pares` ainda não registram.

## v1.0.1 — 2026-12-28

Primeira versão com etiqueta nunca movida e a primeira pensada para Release com DOI e para o PyPI (`guaraci-lab`).
Muda número, como descrito abaixo, no LOD e no LOQ, nos conjuntos escolhidos por **DUPLEX** e nas execuções com CSV **sem**
`coluna_grupo`, que agora são recusadas no pré-voo. O Python mínimo continua 3.11.

### Figura 15 da transferência usava outro alpha (2026-12-28)

- Sem `--alpha`, o `guaraci transferir` escolhia o alpha por validação para converter os espectros e escrever o
  resumo, mas a figura 15 era desenhada com alpha 1,0 e mostrava outro erro. Os espectros convertidos e o resumo
  estavam certos. Agora a figura usa o mesmo alpha; refaça figuras geradas sem `--alpha`.

### PCA com semente fixa (2026-12-27)

- Em matrizes grandes o scikit-learn usa um solver com sorteio, e a PCA rodava sem semente: duas rodadas iguais
  gravavam modelos com limites de domínio um pouco diferentes (Nh, variâncias dos escores). Agora toda PCA fixa a
  semente (`seed` da configuração no pipeline). Existe desde a 1.0.0; modelos já salvos continuam válidos, mas só
  os retreinados são reproduzíveis.

### Resíduo Q sem espaço de resíduo (2026-12-27)

- Com tantas componentes quanto variáveis (poucas variáveis, como no perfil multielementar) o Q é zero por
  construção, mas saía como erro de arredondamento e pesava na decisão dentro/fora do domínio e nos alertas de Q.
  Agora vale zero e o domínio decide só pelo T². Existe desde a 1.0.0; **retreine** os modelos nessa situação.

### Código de amostra deixa de ser lido como adulterante (2026-12-27)

- Código de grupo como `A000`, `S001` ou `lote-A12` (CSV ou arquivo de grupos) era lido como código de adulterante. O
  modelo ganhava uma identificação falsa, que podia sair como **validada** e dar "adulterante A" e teor a amostra pura.
  Existe desde a 1.0.0. Arquivos `.dx` com `##TITLE` no padrão não são afetados. **Retreine** os modelos treinados com
  códigos assim. Sem perfil que declare os códigos, o adulterante só é reconhecido em `prefixo-A1.05` (duas casas).

### Nome de classe ou de amostra não vira fórmula na planilha (2026-12-27)

- Um nome como `=1+1` era gravado cru nos CSV e XLSX e a planilha o executava. Agora sai com um apóstrofo na
  frente (CSV) ou como texto (XLSX). Números e nomes comuns, inclusive os que começam com `-` ou `+`, não mudam.

### Leitura de arquivos: números errados sem aviso (2026-12-27)

- Documentação: as afirmações sobre leitores, macOS, HSI e seleção de variáveis passaram a dizer só o que foi conferido (e o que não foi: EEM).

Presentes também na 1.0.0.

- Texto de duas colunas (`.txt`, `.csv`, `.spectrum` no modo `dx`) separado por vírgula com eixo inteiro:
  `4000,0.512` era lido como 512, não 0,512. Linha com vírgula ambígua ou separador de milhar agora é recusada.
- `.dx` com vírgula decimal (`1000 0,1 0,2`) era lido como `0, 1, 0, 2`.
- `.dx`: o marcador `?` (dado inválido) era ignorado e os pontos seguintes da linha andavam uma posição.
- `.dx` comprimido (forma DIF) com rótulo de abscissa arredondado: pontos deslocados em uma posição (no arquivo de teste
  oficial `SPECFILE.DX`, 732 de 1801).
- Pasta `.dx` misturando unidades declaradas (cm⁻¹ com nm, absorbância com transmitância) agora é recusada.
- `.spc` com vários espectros no arquivo: continua lendo só o 1º, agora com aviso.
- Foto com orientação no EXIF era lida deitada, e o recorte relativo pegava outra região.
- HPLC de fabricante com vários canais passa a dizer qual arquivo e canal leu; EEM passa a avisar linhas descartadas.
- A ficha anti-vazamento dizia "uma leitura por unidade" quando não havia chave de amostra física.
- Ajuda dos modos `rmn`, `hplc` e `gcms` deixava de dizer que JCAMP é o modo `dx` e tabela é o modo `csv`.

### Sinal bruto conferido na predição e no treino (2026-12-27)

- Um modelo salvo aceitava como válido o espectro com sinal invertido, 100 ou 1000 vezes maior, 100 vezes menor ou
  deslocado em +5, porque o pré-processamento remove escala e deslocamento antes do domínio de aplicabilidade. O pacote
  do modelo passa a guardar a faixa do sinal bruto do treino; o espectro fora dela sai com `aceito = False`, sem teor e
  com o motivo na coluna `sinal_fora_do_treino`. **Modelos salvos antes precisam ser retreinados** para ter a conferência.
- É uma heurística do GUARACI para erro grosseiro: não detecta desvio pequeno (por exemplo, caminho óptico 25 % maior).
- Espectro zerado ou constante no treino passa a ser achado crítico da auditoria de delineamento (o veredito diz para
  não citar a rodada); ponto muito fora de todos os outros espectros vira aviso, com a posição da amostra.

### Rodada sem o resultado principal não sai mais como "utilizável" (2026-12-27)

- Quando a quantificação não rodava (poucos teores, teores iguais, vazios ou negativos), a pré-interpretação e o
  cartão de resultado podiam dizer "Utilizável com ressalvas". Agora dizem para não citar a rodada e mostram o
  motivo registrado em `ETAPAS_COM_FALHA.txt`.

### Referências conferidas uma a uma (2026-12-27)

- Corrigidos periódico, páginas ou autoria de: Robertson & Zaragoza (BM25), Immerkaer, Gadaleta, a curva DET
  (Martin et al.), o sPLS-DA (Lê Cao 2011) e o livro de bootstrap (Chapman & Hall).
- A tela de referências deixa de citar método que o programa não faz: conjunto conformal adaptativo (Romano),
  validação cruzada dupla repetida (Filzmoser), Q2 externo (Consonni), PCA composicional (Filzmoser) e
  imputação composicional (Palarea-Albaladejo). A restrição de correlação do MCR-ALS deixa de ser atribuída a
  Bayat et al., que descrevem a restrição por área.
- Na pré-interpretação e no manual, três cortes que são do próprio GUARACI passam a ser ditos como tais; a
  referência ao lado sustenta só o princípio. Nenhum número calculado mudou.

### LOD e LOQ pela fórmula de Allegrini & Olivieri (2026-12-27)

**Muda número:** LOD e LOQ, e por consequência a faixa "não detectável / zona cinzenta / quantificado" na predição.
Modelo e predições de teor não mudam. Ver `docs/cientifico/metodo_lod.md`.
- O LOD leva a alavancagem e, com a nova chave `erro_referencia`, o erro do método de referência; é o limite superior
  da faixa (o inferior sai como "LOD mínimo"). O ruído passa a ser medido na predição (pega ruído correlacionado).
- Sem `erro_referencia`, usa o erro de calibração (RMSEC), como o artigo. "Não detectável" só abaixo do LOD mínimo.
- Equações conferidas contra o artigo publicado; a Tabela 1 dele é reproduzida em teste (5 de 7 linhas).
- Núcleo congelado alterado: `chemometric_stats.py`, `pipeline.py`, `config.py`, `config_io.py`.

### ASCA em delineamento desbalanceado (também na v1.0.0)

- Com grupos de tamanhos diferentes, o ASCA podia marcar como significativo um fator sem efeito (em simulação com
  grupos 16/4 e um segundo fator forte, em todas as repetições). Agora cada fator é ajustado pelos outros (ASCA+,
  soma de quadrados parcial, permutação de Freedman-Lane); no mesmo cenário o falso positivo fica em cerca de 5 %.
  Em delineamento balanceado a decomposição é a mesma de antes, mas o p-valor pode mudar, porque o teste agora
  compara com o resíduo. Quem usou o ASCA com grupos desiguais deve refazer.
- Fatores totalmente confundidos saem sem p-valor, e um fator que muda entre réplicas da mesma amostra passa a ser
  recusado (antes valia o nível da primeira réplica, sem aviso).

### Três defeitos achados com conjuntos públicos (também na v1.0.0)

- Eixo gravado arredondado (428, 429, 431...) era lido como dezenas de lacunas e a derivada saía errada sem aviso
  (num conjunto de fermentação, erro de validação 10,75 contra 2,60 com o eixo regular). Quem rodou derivada num eixo
  assim deve refazer.
- Poucos picos muito altos faziam a linha de base ser lida como saturação e todos os espectros serem removidos.
- MIR de 600 a 4000 cm⁻¹ na configuração padrão sobrava com uma variável; agora usa o eixo inteiro.

- O RMSEP de teste saía rotulado "número publicável" mesmo com 3 amostras ou validação cruzada negativa. Agora o
  rótulo só aparece com pelo menos 10 amostras de teste e R²cv de 0,5 ou mais (limites do programa, não de norma);
  com R²cv até zero o cartão diz "não cite".

### Outros cinco defeitos dos conjuntos públicos

- **Cerca de 2.000 amostras não terminava.** O limite Q deixava um grupo de fora por vez. Acima de 500 grupos, eles
  passam a sair em 100 blocos (grupos inteiros, sempre os mesmos blocos). Muda número só acima de 500 grupos: em
  simulações com 800 amostras o limite Q mudou menos de 0,1 % (o Q de uma amostra isolada chega a mudar 25 %).
- **Eixo de pontos (1, 2, 3... 5000) era cortado pela faixa de NIR.** Agora, na faixa padrão, um eixo de índice é
  usado inteiro. Um eixo em outra unidade que só se sobreponha em parte a 4000-10000 (tempo em segundos, por exemplo)
  ainda é cortado, com aviso: defina a faixa.
- **Classe com 2 amostras derrubava a validação cruzada.** As duas ficam no treino, a classe não é testada no holdout
  e o programa diz isso.
- **`transferir` agora diz que a diferença entre espectros não é o erro de predição**, com alerta próprio para DS com
  menos amostras que variáveis (num conjunto público o DS levou o erro de 6,0 para 19,3 e a diferença caiu). O cálculo
  não mudou e o programa não detecta o caso sozinho: confira em amostras de referência.
- **Pré-interpretação da exploratória** não diz mais "não há números suficientes" quando há descrição dos dados.

### Web e exemplos

- Na interface web, só uma análise roda por vez no servidor: duas abas ou duas pessoas ao mesmo tempo misturavam log,
  paleta e figuras. A segunda recebe um aviso.
- Os exemplos de EEM e GC-MS dão a cada arquivo um nome único entre as classes, para o arquivo de grupos não juntar
  amostras de classes diferentes. Ao criar o arquivo de grupos, nomes repetidos entre pastas são recusados.

### Requisitos visíveis no menu do terminal

- A tela Dados e o checklist antes de rodar mostram o que a leitura e o objetivo exigem (grupos de réplicas, amostras
  por classe, quando o erro de teste é publicável, faixa do eixo), em português e inglês.
- Nova ação **Grupos de réplicas** na tela Dados: informar o arquivo, criar um modelo para preencher ou declarar que
  não há réplicas. O modelo sai com a coluna `amostra` vazia, e o programa o recusa até ser preenchido.

### Modos de um arquivo por medida sem `arquivo_grupos` (também na v1.0.0)

- **`opus`, `spc`, `sp`, `spa`, `rmn`, `hplc`, `gcms` e `eem` agora são recusados no pré-voo** quando o objetivo valida
  modelo, como o CSV sem `coluna_grupo`. Antes o programa seguia e réplicas da mesma amostra podiam cair em treino e
  teste (num conjunto público de azeite em EEM, acerto 1,00 sem valor). Quem não tem réplicas declara um grupo por
  arquivo, ou usa `--sem-preflight`.
- **`dx` cujos arquivos não dizem a amostra no `##TITLE=`** recebe a mesma recusa; se só alguns não dizem, sai um
  aviso com a contagem.

### CSV com cabeçalhos de eixo repetidos (2026-12-27)

- **Agora é recusado, dizendo quais colunas.** Antes o programa terminava normalmente com o eixo errado: `40, 40` virava
  `40, 40.1`, e `0.5, 0.5` (que vira `0.5.1`, não numérico) trocava o eixo pela posição da coluna, e a faixa espectral
  cortava quase todas as variáveis. Vale para CSV (treino e predição) e Excel. Nomes de coluna repetidos e números
  escritos de formas diferentes (`40` e `40.0`) continuam sendo lidos como antes.

### Ressalva quando o LOD não se sustenta (2026-12-27)

Nenhum número muda. Se o LOD fica abaixo do erro de predição (RMSECV ou RMSEP), o `resumo_modelo.txt` e o
`model_card.md` passam a dizer para não citá-lo como limite de detecção.

### Relatórios citam só o que foi calculado (2026-12-26)

Nenhum número muda; muda o texto dos relatórios.
- LOD/LOQ: deixa de atribuir o intervalo a Allegrini & Olivieri (2014). A fórmula deles (alavancagem da amostra e
  erro de referência) não é usada; o intervalo é a incerteza da estimativa do ruído de réplica.
- Modelo LaTeX: não afirma mais OPLS-DA, DD-SIMCA ou "comparação de pipelines" que não rodaram, nem "poder
  discriminante significativo" ou "desempenho satisfatório"; a escolha de VLs deixa de citar Chong & Jun (artigo
  do VIP). Bibliografia só com o que o texto cita.
- PDF e Word: a lista de referências e a capa só trazem os métodos que a execução rodou.

### Pré-interpretação dos resultados (2026-12-26)

Nenhum número do modelo muda; a rodada grava dois arquivos a mais.

- Correção: um LOQ menor ou igual ao erro fora da amostra (RMSEP do teste ou, sem teste, RMSECV) deixou de
  sair como "próximo do indicado"; passa a "não dá para concluir". O cálculo do LOD/LOQ não mudou.
- **`Relatorios/pre_interpretacao.md`** (MANUAL §5.4b): ao fim da rodada (terminal, `guaraci run` e web), uma leitura
  preliminar que liga cada gráfico aos números e diz se o resultado está próximo do indicado, intermediário, fora do
  indicado ou se não dá para concluir, sempre com o número, o critério, a fonte e os gráficos onde se vê. Regras fixas,
  sem IA; os achados de resultado são os mesmos das regras do assistente, e um problema crítico de delineamento põe teto
  na leitura. O terminal mostra o resumo dos itens; a tela Validação da web, o texto inteiro.
  Sai em português ou inglês conforme a interface em uso, e cada item explica o termo e o motivo da marca (na web, no `?`).
- **`guaraci checar CONFIG --resultado PASTA --interpretar`** grava e mostra a pré-interpretação de uma rodada já pronta.
- **`Tabelas/pca_resumo.json`**: variância explicada por componente e separação das classes no plano PC1 × PC2, os
  números que o gráfico de scores e o scree desenham.

### Dois resultados que não valiam (2026-12-26)

- **Conjunto de uma única classe** (por exemplo, quantificação de uma só espécie): o PLS-DA não tem o que separar, os
  scores saíam zerados e o **T² valia zero para toda amostra**, no relatório e na predição de amostra nova. T² e Q
  passam a ser calculados na PCA (PCs até 95 % da variância, mínimo 2), o resumo diz isso em `Espaço de T2/Q`, a tabela
  por amostra traz colunas `PC` e o modelo exportado leva esse espaço. Com duas classes ou mais nada muda. Um modelo
  de uma classe treinado antes precisa ser treinado de novo.
- **DD-SIMCA sem amostra de treino** (N2 em modo `puros` sem amostra pura): todas as amostras saíam como
  "desconhecidas". Agora o resumo diz que o DD-SIMCA **não foi calibrado** (o resto da rodada sai normalmente).
  Classe sem modelo, quando outras têm, ganha um aviso próprio. O exemplo sintético de autenticação não tem amostra
  pura, então é o caso que ele mostra hoje.

### O modo exploratório roda só PCA (2026-12-26)

Muda o que o objetivo `exploratorio` grava. Classificação e quantificação não mudam.
- Antes ele ajustava um PLS-DA interno e gravava resumo "PLS-DA Model Summary", métricas sem valor de validação e um
  modelo exportado. Agora não há PLS-DA, validação cruzada nem modelo: resumo, *model card*, tabela por amostra (scores
  em PCs) e relatórios são da PCA.
- T² e Q passam a ser calculados no espaço da PCA (PCs até 95 % da variância), então os valores e as amostras acima do
  limite diferem dos que saíam antes (espaço do PLS).
- Pastas exploratórias antigas continuam abrindo como estavam.

### Nomes, títulos e escolha de gráficos (2026-12-26)

Só figura e tela; nenhum número muda. Sem as chaves novas, as figuras saem byte a byte iguais.
- **Seção `estilo:` ganha 5 chaves** (MANUAL 6.3): `nomes_classes` (código da classe ou do adulterante vira o nome por
  extenso nas legendas, títulos e rótulos de categoria; as tabelas mantêm o código), `titulos` (título de uma figura pelo
  nome do arquivo; `""` tira), `sem_titulos` (tira todos, para figura de artigo), `cores_classes` (cor fixa de uma
  classe pelo nome, estável entre corridas) e `estilos_linha` (traço das linhas por classe). Também na tela de estilo do
  terminal (tecla `E` em 5.1).
- **Escolha de gráficos na interface web**: Modelo > Figuras > Gráficos gerados (essenciais, todos ou só os marcados).
  A chave `graficos:` já existia; antes ela só aparecia como texto livre em "Parâmetros avançados".

### Limite do DModX

- "Amostras fora do DModX" contradizia os outliers Q (33 % contra 0 % no exemplo de classificação).
  O limite F do SIMCA supõe resíduos independentes por variável; em espectro rejeitava muito mais que
  os 5 % nominais. Agora o DModX crítico é o próprio limite Q na escala DModX, e as duas contagens
  coincidem. **A v1.0.0 publicada tem esse defeito**, em classificação e quantificação: quem citou
  o número de amostras fora do DModX deve refazê-lo.

### Interface web e dependências

- O menu abre sem carregar scipy/sklearn mesmo quando o config salvo tem `faixas_excluir`.
- `guaraci web` passa a abrir o navegador (a ajuda já dizia que abria).
- `requirements-lock.txt` ganhou `glasbey`, `colorcet` e `colorspacious` (extra `cores`), e o
  `guaraci doctor` passa a listar esse extra.

### R2Y, Q2, CV-ANOVA e Wold no PLS-LDA

- Com `classificador: plslda` (o que `auto` escolhe abaixo de 100 unidades) essas quatro medidas
  eram calculadas sobre a probabilidade da LDA, não sobre a regressão PLS, e chegavam a 1,0 em
  dado bem separado. Agora usam a regressão. Classificação, matriz de confusão e AUC não mudam.
  **A v1.0.0 publicada tem esse defeito**: quem usou Q2, R2Y, CV-ANOVA ou Wold de uma classificação
  com PLS-LDA deve refazê-los. A regressão (quantificação) não é afetada.
- O golden numérico foi regravado: o padrão passou a PLS-LDA (5 para 4 variáveis latentes no
  conjunto sintético) e o golden antigo era de PLS-DA. A CI agora roda essa comparação com as
  versões fixadas; antes ela era sempre pulada porque a CI instala versões mais novas.

### O caminho do README cumpre o que o README promete (2026-12-26)

Achados de uma auditoria de uso que seguiu o README literalmente, como quem acabou de instalar.
- **CSV sem `coluna_grupo` não roda mais classificação nem quantificação em silêncio.** Antes, quem copiava o
  `config.example.yaml` (que não tinha o campo) e apontava para um CSV recebia métricas sem validação agrupada, 100 %
  de acerto e saída 0; o pré-voo dizia "aviso" e a auditoria dizia "crítico". Agora a regra `grupo_nao_declarado` é
  **crítica** quando o objetivo valida modelo: `guaraci run` não começa e `guaraci checar` sai com 1, como o MANUAL já
  dizia; `--sem-preflight` roda assim mesmo, com o aviso. No objetivo exploratório (só PCA/HCA) a regra não dispara.
  O `config.example.yaml` ganhou o campo `coluna_grupo`, com a explicação.
- **Notebook do Colab** volta a funcionar: procurava a pasta `Relatorios/`, mas a sessão em inglês (o padrão no Colab)
  grava `Reports/`; agora usa `pasta_execucao()` e mostra as figuras que existem (inclusive em subpastas). O teste do
  notebook passa a rodar sem `GUARACI_IDIOMA`, que a suíte fixava em português e escondia o defeito. Novo
  `tests/test_padrao_sem_idioma.py`: comando desconhecido e `guaraci demo` no idioma padrão de quem acabou de instalar.
- "Comando desconhecido" sai no idioma da sessão (antes, sempre em português).
- **`.[all]` não inclui mais o `benchmark`** (xgboost e shap): no Linux ele puxava cerca de 400 MB, com uma biblioteca
  CUDA, para uma comparação que vem desligada. `pip install ".[all,benchmark]"` traz tudo.
- **Linux Mint, Ubuntu e Debian**: README e guia de instalação explicam o erro `externally-managed-environment`
  (PEP 668) e a instalação por `pipx`; novo `iniciar_guaraci.sh` abre o menu sem ativar o ambiente. `guaraci doctor
  --instalar` num ambiente sem `pip` (pipx, uv tool) diz o comando que funciona, em vez de culpar a conexão.
- **README**: a frase "toda técnica da lista tem perfil" estava errada (`guaraci perfis` lista 8, de NIR, Vis-NIR e
  imagem). Agora diz o que cada técnica tem: entrada no catálogo (`tecnica_analitica`) e testes.
- **Segurança (CI)**: piso do `pypdf` (extra `[dev]`, só testes) sobe para 7.2, correção do CVE-2026-150312. O
  CVE-2026-137940 do Pillow 13.0.0 (sem versão corrigida, em `ImageMath`, que o GUARACI não usa) fica ignorado no
  `pip-audit` com o motivo registrado em `SECURITY.md`.
- `--perfil=` com nome desconhecido responde no idioma da sessão; se o nome é de uma técnica (`raman`, `mir`...), diz
  que técnica e perfil de matriz são coisas diferentes e mostra a chave `tecnica_analitica`.
- Assistente: "how do I use my CSV file?" recebia a resposta de arquivo que não abre; agora tem resposta própria
  (modo `csv`, `coluna_classe`, `coluna_grupo`, `guaraci checar`).
- A instalação deixa de mostrar os avisos "Package would be ignored" do setuptools (`assets`, `dados_docs` e
  `perfis_matriz` declarados como subpacotes de dados; o conteúdo do wheel não muda).

### Oráculos externos e correção do DUPLEX (2026-12-26)

Muda número só no DUPLEX (conjuntos de calibração e validação escolhidos por ele); o resto é teste e documentação.
- **Oráculos externos automatizados** (`tests/test_oraculo_*.py`, saídas gravadas em `tests/oraculos_python/` e
  `tests/oraculos_r/`; a CI só lê os JSON): DD-SIMCA contra `ddsimca` e `mdatools`, conformal contra MAPIE e crepes,
  OPLS-DA e VIP contra `ropls`, Selectivity Ratio contra `mdatools`, Kennard-Stone contra `prospectr`. Tudo bate; as
  diferenças achadas estão em `docs/cientifico/validacao_numerica.md` (seção "Oráculos externos").
- **DD-SIMCA**: o padrão do Guaraci (Q de calibração leave-one-out) muda a decisão em 0 a 12 de 30 objetos por caso
  frente às referências; com p ≫ n a referência rejeita 12 de 15 membros novos e o Guaraci 0 a 1. Registrado no teste.
- **DUPLEX corrigido** (`dados_io.duplex_split`, tela [2.8] Seleção de amostras): cada ponto novo passa a ser o mais
  distante do **próprio** conjunto que o recebe, como diz a docstring e como faz o laço do `duplex` do prospectr. Antes a
  distância de cada conjunto era atualizada também com os pontos que iam para o outro, o que tornava a escolha uma espécie
  de Kennard-Stone alternado. Achado pelo oráculo do prospectr: em 4 conjuntos sintéticos, 30 % a 35 % do treino mudam.
  Conjuntos escolhidos por DUPLEX antes desta versão não se reproduzem. Teste:
  `tests/test_oraculo_prospectr.py::test_duplex_usa_a_distancia_ao_proprio_conjunto` (falha nos 8 casos sem a correção).
  Manifesto do núcleo regenerado.

### Preparação da Release e do PyPI (2026-12-26)

Nada foi publicado; nenhum número muda. Deixa pronto o que a primeira Release com DOI e o envio ao PyPI precisam
(`docs/contribuir/publicar_release.md`).
- **A distribuição passa a se chamar `guaraci-lab`** (era `guaraci-chemometrics`, nunca publicada). O módulo e o
  comando continuam `guaraci`, e modelos `.joblib` salvos seguem abrindo. Quem instalou a partir da pasta deve rodar
  `pip uninstall guaraci-chemometrics` antes de reinstalar.
- **Comando `guaraci-lab`**, o mesmo programa que `guaraci`, para `uvx guaraci-lab` e `pipx run guaraci-lab`.
- **Aviso de colisão:** o pacote `guaraci` do PyPI (outro projeto) instala o mesmo módulo e o mesmo comando
  `guaraci`; os dois não podem ficar no mesmo ambiente (READMEs e `docs/usuario/instalacao.md`).
- **Commit no pacote do PyPI.** O wheel construído a partir do sdist (o caminho do `python -m build` e do PyPI) saía
  sem commit, e a tela Sobre dizia `commit desconhecido`. O `setup.py` agora grava o commit na cópia do sdist.
- **README do PyPI sem link quebrado.** Os 17 links relativos do README (LICENSE, SECURITY.md, docs/...) viravam 404
  na página do PyPI; o `setup.py` os troca por links do GitHub fixos no commit do build.
- **Workflow `publicar-pypi.yml`**, só disparado à mão, com Trusted Publishing (sem token guardado), TestPyPI ou PyPI,
  aprovação no ambiente e as conferências de `scripts/conferir_release.py` (versão igual em todo lugar, conteúdo do
  pacote, commit gravado, instalação limpa).
- **Workflow `scorecard.yml`** (OpenSSF Scorecard), que só lê o repositório.
- **`CITATION.cff`**: `date-released` passa de 2026-11-10 para 2026-12-09, a data da etiqueta `v1.0.0` atual.

### Interface: Dados enxuta, cartão de resultado, Explorar amostras (2026-12-26)

Da pesquisa de interface de 2026-12-26 (nível 2). MANUAL §6, §6.1c e §6.1d.
- **Tela Dados do web**: modo de entrada primeiro e depois só os campos que valem para ele, em blocos (Arquivo →
  Classes e grupos → Eixo e faixa); opções do modo e de saída recolhidas. Antes eram ~50 campos de uma vez, HSI, ICP
  e EEM inclusive. Aviso quando falta grupo no CSV.
- **Idioma**: o web abre no idioma do menu e dos relatórios e o repassa ao motor (tela em português gerava resultado
  em inglês). Sem escolha gravada, um sistema em português abre em português (antes, sempre inglês), no menu também.
- **Cartão de resultado** no topo da Validação e do Início: métrica do teste com o intervalo BCa e um veredito de uma
  linha com as ressalvas. Só lê o que o pipeline já grava.
- Telas novas no mesmo modelo das demais, com explicação "?" (PT/EN) nos termos, opções e vereditos; botões do topo
  deixam de ser cortados abaixo de ~1366 px.
- **Explorar amostras** (tela nova, Plotly): scores, T² × Q, espectros e loadings ligados por seleção com laço ou caixa,
  com a tabela das marcadas. Dependência nova no extra `web`: `plotly`.
- **`excluir_amostras`** (+ `excluir_amostras_motivo`, `excluir_amostras_total`): exclusão de espectros citados como
  `#posição@impressão` (impressão = hash curto do espectro; recusa se a ordem de leitura mudou, mesmo com o mesmo
  total), aplicada antes da partição, com motivo obrigatório e registro no model card e na ficha
  anti-vazamento. **Muda arquivos do núcleo** (`config.py`, `config_io.py`, `pipeline.py`): o manifesto do núcleo foi
  regravado com `scripts/congelar_nucleo.py` (núcleo aberto para a 1.0.1 por decisão do autor). Sem a chave, nenhum número muda.
- CLI: o "Próximo passo" aponta a tela onde está o campo da fonte ([2.2] para a pasta, [2.3] para o CSV; antes ia
  sempre para [2.3], onde a pasta não aparece); "ainda não escolhida" em vez de "Pasta inválida" na primeira abertura;
  `guaraci run` sem caminho avisa quando o menu guarda outro config.
- Web: sem o botão *Deploy* no modo local; a instrução de tema saiu do topo das telas; Início com botão para a
  demonstração sintética e sem o texto-padrão "a matriz analisada" na linha Técnica.

### Leitor Thermo OMNIC `.spa` (2026-12-26)

- **Modo de entrada `spa`**: lê espectros Thermo OMNIC `.spa` (um espectro por arquivo, `.spa` ou `.SPA`), sem
  dependência extra. Leitura portada do orange-spectroscopy (GPL-3.0-or-later, aviso em `THIRD_PARTY_NOTICES.md`), com
  portões que o original não tem: interferograma, série `.srs`, seção fora do arquivo e número de pontos que não bate
  são recusados com mensagem, em vez de virarem um eixo 0..n-1. `.spg` não é lido.
- **Conferido com 85 arquivos reais de FT-IR** de dois projetos abertos (cópias fora do repositório): nos 84 espectros, a
  intensidade é idêntica à do leitor do SpectroChemPy e o eixo difere em menos de 0,001 cm⁻¹; o interferograma é
  recusado. Registro em `docs/qualidade/leitores_publicos_spa.json`; script em `scripts/conferir_spa_publicos.py`.
  Arquivos em nm, de Raman, reflectância ou %T não foram conferidos (nenhum real encontrado).
- Nos formatos de FT-NIR e MIR da [2.4], `Thermo OMNIC (.spa)` aparece entre as opções. Mexe no núcleo congelado
  (`importadores_proprietarios.py`, `leitores_avancados.py`, `config_io.py`): manifesto regenerado.

### Rótulos de figura e de relatório (2026-12-09)

Só texto; nenhum número muda. Achado ao conferir as figuras de um trabalho acadêmico contra o programa.
- **"Teste externo" / "holdout externo" viram "teste" / "holdout"** em figuras, relatórios, console, ajuda e README. O
  holdout do Guaraci é sempre um corte dos dados que você entrega (misturas separadas antes da calibração), nunca um
  conjunto de outro lote ou de outra sessão; "externo" prometia mais do que o programa faz. Nas figuras de regressão a
  legenda diz "Teste, misturas não usadas na calibração". As chaves do `config.yaml` (`holdout_fracao` etc.) não mudam.
- **Predito × medido**: os triângulos são a **validação interna** (divisão SPXY 70/30 da calibração) e a faixa cinza é o
  RMSEP dessa validação; a legenda agora diz isso (antes: "Validation"). O painel (c) da figura `figS2_pls_regressao`
  (resíduos da validação interna) passa a usar a cor e o marcador da validação interna, e não o verde do teste.

## v1.0.0 — revisão de 2026-12-07 (mesma versão)

A etiqueta `v1.0.0` foi movida de novo para incluir o que segue. Uma cópia da `v1.0.0` baixada antes de 2026-12-07
não tem estas mudanças; `guaraci --version` mostra o commit e diz qual código está rodando.

Acesso pelo terminal (2026-12-05/06). Nenhum número muda; mudam as telas e há opções novas na linha de comando:
- **Telas de formulário** (MANUAL §6.1b) no lugar das perguntas soltas: 2.6, 2.7, 2.8, 3.3, 3.5 (as dez técnicas), 3.6, 4.1, 4.2, 5.2, 6.5 e 3.7.
  Campos numerados com valor atual e exemplo, ações numeradas, `?` por campo, voltar a um campo já respondido.
- **3.7 em três itens**: rodar os pares; iodo sobre uma rodada pronta (`guaraci pares --iodo-sobre`); comparar rodadas.
- **`guaraci pares --comparar A B C ...`**: mais de duas rodadas contra uma referência, com o Holm refeito sobre todas as
  comparações; uma figura por comparação. Antes só aceitava duas tabelas.
- **Estilo das figuras no menu** (5.1, tecla `E`): os 11 ajustes de `estilo:` como formulário, com figura de teste.
- **Preferências da tela Visualização em toda rota de figura** (pares, comparar, iodo, monitorar, ANOVA...). Antes só a
  rodada principal as lia, e a fonte escolhida era desfeita ao desenhar. Só valem as gravadas; a API não lê nada.
- CSV de iodo com cabeçalho `letra,iodo` deixa de dar erro (primeira linha não numérica é ignorada).

## v1.0.0 — revisão de 2026-12-03 (mesma versão)

A etiqueta `v1.0.0` foi movida de novo (terceira vez) para incluir o que segue. Uma cópia da `v1.0.0` baixada antes
de 2026-12-03 não tem estas mudanças. Nenhum número das tabelas existentes muda: só há colunas, tabelas e figuras novas.

Versão com commit (2026-12-05):
- **Commit ao lado da versão** na tela Sobre (CLI e web) e em `guaraci --version`, para saber qual código está
  rodando (MANUAL, "Qual versão está rodando nesta máquina"). Vem do git do clone, de `_commit_build.txt` gravado
  pelo `setup.py` na instalação por pip, ou do ZIP do GitHub (`export-subst`); sem nenhum deles, `commit
  desconhecido`. Não entra em nenhum cálculo.

Estilo das figuras (2026-12-04):
- **Seção opcional `estilo:` no `config.yaml`**: paleta e símbolos das classes, troca de cores fixas, fonte, escala do
  texto, espessura de linhas e símbolos, opacidade dos pontos e grade, para todas as figuras (MANUAL §6.3). Sem a
  seção, as figuras saem byte a byte iguais (teste `tests/test_estilo_figuras.py`). Chave ou valor inválido é erro ao
  ler o config.

`guaraci pares` (2026-12-03):
- **PCA da série.** Cada par grava `pca_serie.csv` e `fig_pca_serie`: a PC1 de uma PCA só com os espectros
  pré-processados daquela série contra o teor rotulado, com as misturas suspeitas destacadas. Mostra mistura fora da
  linha e série que dobra sem depender do modelo PLS. O sinal da PC1 é orientado para crescer com o teor.
- **Espectros dos puros.** `fig_pares_espectros_puros` e `Tabelas/espectros_medios_puros.csv`: espectro médio bruto
  dos puros de cada espécie no eixo inteiro, com a parte fora da análise (faixa e `faixas_excluir`) e as regiões
  saturadas sombreadas, e o VIP médio dos pares embaixo.
- **`--sem-suspeitas`.** Roda de novo, sem as misturas suspeitas, cada par que teve alguma, e grava
  `tabela_pares_sem_suspeitas.csv` com a série completa e a reduzida lado a lado. É análise de sensibilidade
  (otimista), não modelo final.
- **Valor-p na regressão por postos** (`--iodo-*`): teste t de cada coeficiente, com n − 3 graus de liberdade.
- **Figuras de resumo no padrão do programa.** Cor e marcador por adulterante (paleta do programa), legendas fora da área dos dados, sem bordas de
  cima e da direita. Com mais de 12 pares, R² da validação cruzada contra R² do teste numera só os pares que
  divergem (|R²cv − R²teste| > 0,3 ou R²cv < 0,5), com a lista num quadro, e mostra o R² do teste real até −3 (antes
  cortava em −1). `--nomes-adulterantes CSV` (`letra,nome`) troca a letra pelo nome nas legendas.

## v1.0.0 — revisão de 2026-12-02 (mesma versão)

Sem uso conhecido além do autor, a etiqueta `v1.0.0` foi movida para incluir tudo abaixo; não houve versão
nova. Uma cópia da `v1.0.0` baixada antes de 2026-12-02 não tem estas mudanças.

Ajuda e assistente (2026-12-02):
- **Ajuda de item de menu deixou de repetir a linha.** `?` + número abre Explica, Use quando, Não use, Precisa de,
  Depois, Exemplo e Cuidado em todas as telas com lista (perfis, exemplos, códigos, hardware, sobre, ajuda, técnicas
  especiais, passos do planejamento). Um teste exige a entrada de todo item e que a explicação não repita a linha.
- **"No seu caso".** A ajuda do item e a do campo dizem, com a configuração atual, o que muda, o objetivo que vale,
  o que fica sem efeito e o que falta. Depois de aplicar um perfil ou mudar um campo, "Guaraci comenta" mostra os
  avisos do assistente sobre a configuração resultante.
- **Rigor Máximo** não liga mais o protocolo de robustez fora da quantificação (ficava ligado e sem efeito).
- **Validação por grupo desligada** passa a ser comentada já na configuração (antes só no pré-voo, com os dados).
- **`guaraci pares`: resolução das figuras decidida uma vez.** Com menos de 6 GB de RAM livre o Guaraci baixa as
  figuras para 300 dpi; nos pares isso era decidido par a par, e numa rodada 131 de 210 pares saíram em 300 dpi e o
  resto em 600. Agora a decisão vale para a rodada inteira e aparece no console. Nenhum número muda.
  O aviso segue o idioma da sessão (no macOS do CI, com 3 GB livres, ele saía em português numa rodada em inglês).

Diagnóstico da quantificação por par e menu (2026-12-01):

- **Apagar configuração salva.** Em [1.5] Carregar configuração, `A N` (em inglês, `D N`) apaga a configuração N depois
  de confirmação `s/N`; só atua na pasta de perfis do programa. A tela de perfis ganhou o item visível "apagar
  salva" (antes só o atalho `A N` dentro de "carregar salva" fazia isso, e ninguém o achava).
- **`rpd_cv` na tabela de pares.** DP(teor da calibração)/RMSECV. A coluna `rpd` usa a validação interna, de poucas
  misturas, e pode ser incoerente com o R²cv. O `rpd` continua como antes.
- **Sinal, ruído e razão sinal/ruído por par** (`sinal_por_1pct`, `ruido_replicas`, `razao_sinal_ruido`), sobre o
  espectro pré-processado das amostras do modelo (sem o holdout externo).
- **Intervalo de 95 % do RMSECV e do RMSEP do teste externo** (`rmsecv_ic_*`, `rmsep_holdout_ic_*`; não do
  `rmsep` da validação interna) por bootstrap que reamostra misturas; vazio com menos de 4 misturas.
- **Opção `misturas_suspeitas`** (padrão `false`; `guaraci pares` liga sozinho): validação deixando uma mistura de
  fora, grava `Tables/misturas_suspeitas.csv` e `n_misturas_suspeitas`. Só alerta; nada é excluído.
- **`guaraci pares --iodo-*`** correlaciona LOD, RMSECV, RMSEP, sinal, ruído e razão com o contraste de iodo
  (Spearman com p ajustado por Holm) e faz a regressão por postos do RMSECV.
- **`guaraci pares --comparar A.csv B.csv`**: Wilcoxon pareado com Holm entre duas tabelas de pares.
- **Windows:** o `guaraci.exe` do `pip` é bloqueado por Controle de Aplicativo/Smart App Control; use
  `python -m guaraci`. Documentação corrigida (repetir o comando não resolve).
- **Documentação:** o código `DD-MM-AAAA` do nome do arquivo é "código de amostra", não data de coleta.
- **Opções que dependem de outras.** Ligar SPA, AG, CARS ou UVE liga a seleção de variáveis; ligar o SHAP liga o
  benchmark; ligar `monte_carlo_incluir_todos` liga o Monte Carlo; `comparar_hca` liga `figuras_detalhadas` (classificação). Antes o método ficava ligado e
  não rodava, sem aviso. Cada ajuste aparece no log com a receita para desfazer.
- **Opção sem efeito deixa de ser silenciosa:** etapa-mãe desligada, outro objetivo ou outro modo de entrada aparecem
  ao mudar o campo, na linha "Precisa de" da ajuda (terminal e web), no pré-voo/`guaraci checar`, no log da
  execução e em `ajustes_automaticos.json`. A revisão da configuração mostra o estado de todas as opções; as linhas
  escritas à mão que ela tinha (e que diziam "DD-SIMCA desativado" até em quantificação) saíram. Entram na varredura
  as opções do leitor `.dx` com outra entrada, `protocolo_robustez` fora da quantificação, `figuras_detalhadas` fora
  da classificação e a seleção de variáveis no exploratório.
- **Figura R² CV × R² teste dos pares:** rótulos de pontos vizinhos não se sobrepõem mais (descem uma linha com fio
  até o ponto); a legenda foi para o canto vazio.
- **A ajuda mostrava padrões errados** em 9 opções: OPLS-DA, DD-SIMCA, seleção de variáveis e CV-ANOVA apareciam
  ligados, o nível como N2, o lambda do AirPLS como 1e5, a unidade de agrupamento como `mae_id`, as elipses ligadas
  e a pasta de saída como `resultados`. O programa sempre usou desligado, N1, 100, `auto`, desligadas e
  `resultados_guaraci`. A ajuda foi corrigida (nada muda no cálculo) e um teste passa a exigir que ela mostre o
  padrão real.
- **Assistente:** nova dúvida "opção ligada que não rodou".
- **Modelo único de quantificação passa a ir para o pacote exportado.** Com uma espécie só (caso de `guaraci pares`)
  o `modelo_plsda.joblib` tinha só o classificador, e Quantificar em amostra nova respondia "sem modelo de regressão
  para a espécie". Agora leva a regressão (com LOD/LOQ), como já acontecia no caminho por espécie.
- **Resumo "Configuração Científica"** mostrava sempre "Modelo: PLS-DA" e as linhas de OPLS-DA, DD-SIMCA,
  benchmark, Monte Carlo e SHAP até na quantificação. Agora mostra o modelo do objetivo (PLS-R, PCA/HCA, PLS-DA ou
  PLS-LDA) e só as etapas que valem nele, já com o ajuste automático.
- **Pastas de figuras sem sobra** (`graficos_compactos`, padrão `true`): série com menos de 4 figuras sobe para a
  pasta do grupo e grupo com uma figura só sobe para `Graficos/`. Nada é renomeado nem sobrescrito.
- **Árvore dos pares enxuta:** `SAIDA/<par>/<execução>/` em vez de `<par>/<par>/Quantificacao/<execução>/`; a cópia
  dos espectros em `_entradas/` é apagada e substituída por `arquivos_de_entrada.txt`. `--idioma` passa a valer para
  pastas e figuras.
- **Figuras-resumo dos pares** em `SAIDA/Graficos/`: R²cv × R² de teste, RMSECV com IC, RMSECV × sinal/ruído, VIP
  médio, iodo (com `--iodo-*`) e comparação de rodadas (com `--comparar`).
- **Limites que continuam:** LOD sem termo de alavancagem (subestima); sem IC para o RMSEP com menos de 4 misturas.

Limitações abertas corrigidas (2026-11-29):

- **Savitzky-Golay não atravessa mais as faixas removidas.** `faixas_excluir` e a remoção de variáveis saturadas
  tiram colunas antes do pré-processamento; a janela do SG passava por cima do buraco e a derivada ligava variáveis que
  não são vizinhas (degrau artificial na junção). Agora o eixo é dividido em trechos contíguos e o SG roda em cada um
  (também no modelo exportado e no JSON portátil). Trecho menor que a janela usa a maior janela que cabe nele e gera
  aviso. **Muda resultados** de execuções com `faixas_excluir` ou com saturação removida e pré-processamento com SG;
  sem buraco no eixo, nada muda.
- **Seleção de variáveis na quantificação.** `selecao_variaveis_etapa4: true` era ignorada em silêncio na regressão
  (e portanto em cada par do `guaraci pares`). Agora a regressão de modelo único compara Full, iPLS e VIP ≥ 1 com CV
  aninhada na calibração (pré-processamento e VLs reajustados dentro de cada dobra) e grava
  `Tables/selecao_variaveis_regressao.csv`; a tabela de figuras de mérito e a `tabela_pares.csv` ganham
  `selecao_melhor`, `rmsecv_selecao`, `rmsecv_full_aninhado` e `faixa_selecao`. O modelo final continua com todas as
  variáveis.
- **RPD do holdout externo.** A coluna `rpd` usa a validação interna (split 70/30 da calibração). Entram
  `sep_holdout`, `rpd_holdout` e `rer_holdout`, calculados no holdout externo, e uma linha no log.
- **Painel da execução sem cópias empilhadas.** Os processos das permutações em paralelo escreviam avisos do
  scikit-learn/numpy direto no terminal (o redirecionamento do CLI não os alcança); cada linha intrusa fazia o painel
  ao vivo ser redesenhado abaixo dela, e a pessoa via o painel repetido. Os avisos agora voltam ao processo principal
  e vão para o log, uma linha por aviso distinto.
- **Figuras em português com vírgula decimal** (eixos, títulos, legendas e tabelas). `GUARACI_DECIMAL=ponto` mantém
  o ponto. Identificadores com ponto (amostra `T1.2`, versão `1.0.0`) não mudam.
- **Classificação com uma classe só termina com erro.** O `guaraci run` sai com código 1 e a pasta recebe
  `ETAPAS_COM_FALHA.txt`, porque as métricas são 1,0 por construção.
- **Oráculos em R para PLS-DA e Savitzky-Golay** (`tests/test_oraculo_plsda_sg_r.py`): PLS2 do pacote `pls` sobre a
  matriz indicadora e SG escrito do zero em R base, bordas incluídas.

Rodada da CLI (2026-11-20):

- **Instalação em passos curtos para Windows, macOS e Linux.** O README (PT e EN) e o guia `instalacao.md` trazem 3 a 5 passos por sistema, com `python -m guaraci` no lugar de `guaraci` (evita o bloqueio do `guaraci.exe` e problemas de PATH). O aviso do `pip install guaraci` (outro projeto no PyPI) e as versões do Python ficam em "Avisos". Novo: seção do macOS no guia, com o aviso de que o `.[all]` precisa de `brew install libomp` por causa do `xgboost`. O texto sobre o macOS diz "verificado só pelos testes automáticos".

- **Aviso de RAM baixa também sai em inglês.** A linha `[AUTO-AJUSTE DE EXTRA POR RAM]` ficava em português com a interface em
  inglês. Só aparece com pouca RAM livre (< 4 a 6 GB), por isso a CI do macOS achou e as outras máquinas não. Não muda
  nenhum resultado.

- **Console em inglês sem português no meio.** Sem idioma escolhido (padrão: inglês), o log do pipeline, a auditoria, o
  `checar`, o `--help`, o `--version`, o `exemplo`, o `perfis`, o `demo`, o `vip` e o `anova` saem em inglês. Amplia o
  tradutor `idioma_console` (ver abaixo): os comandos de linha passam stdout e stderr por ele, com as etiquetas também
  em inglês (`[WARNING]`, `[AUDIT][CRITICAL]`); na execução pelo menu as etiquetas que o painel lê seguem em
  português. Os 13 exemplos guiados e o `demo` rodam em inglês no teste e não deixam palavra em português.
- **IC BCa sem `[nan, nan]`.** Quando toda reamostragem dá o mesmo valor (ex.: acerto 1,0), o relatório diz que o IC não
  é estimável e por quê.
- **Quantificação com nome de quantificação.** A pasta da execução passa a ser `PLSR_OE_...` (quantificação) ou
  `PCA_OE_...` (exploração); classificação continua `PLSDA_OE_...`. O aviso de holdout pequeno da quantificação fala de
  RMSEP (faixa do qui-quadrado), não de taxa de acerto; as regras de permutação valem só para classificação.
- **Exemplos sem disparar os próprios avisos.** Os exemplos usam 200 permutações (padrão) e `max_lvs` 15; LVs no teto
  passa a aviso e entra na contagem da checagem final.
- **DD-SIMCA:** os avisos por classe das dobras do LOGO e do PV-set do PCV descem para DEBUG; só o modelo final avisa.
- **Menu:** `[r]` no exemplo guiado carrega e roda direto, sem repetir ID e confirmação; o aviso de alterações não
  salvas não conta mais a configuração do exemplo já gravada.
- **Python 3.14:** `--version` e `doctor` dizem quais extras não instalam neste Python (hoje o leitor Agilent/Waters,
  `rainbow-api`); o README avisa.

Classificador e faixa espectral automáticos (2026-11-20):

- **`classificador: auto` (novo padrão):** PLS-LDA com menos de 100 unidades independentes, PLS-DA a partir daí;
  `plsda` e `plslda` fixam o método. **Muda o resultado de classificações pequenas em relação à 1.0.0**; para
  reproduzir um resultado antigo, escreva `classificador: plsda`. A escolha fica em `ajustes_automaticos.json`.
- **Faixa padrão 4000–10000 cm⁻¹ deixa de barrar dados fora do NIR em número de onda:** se não cruza o eixo, usa o
  eixo inteiro (registrado). Faixa escrita pelo usuário nunca é alterada.
- Aviso de "apenas uma classe" sai uma vez por corrida (eram ~40); alerta no holdout de regressão para predições
  fora da faixa de calibração; `etapas_pre_processamento` sem `Personalizado` avisa em vez de ser ignorada.
- PLS-LDA não quebra em dobras com tantas amostras quanto classes (usa as frequências de classe).
- Menu: a pasta da tela [3.1] que guarda o classificador passa a se chamar "Classificadores" (era "DD-SIMCA e
  OPLS-DA"). As linhas de ajuste automático seguem o idioma da sessão. Ler um config salvo não avisa mais sobre
  `etapas_pre_processamento` quando a lista é a padrão.
- PLS-LDA ganha selo próprio em `guaraci confianca pls_lda` e entrada no catálogo; `guaraci ajuda classificador`
  mostra o novo padrão.
- Alerta de holdout em dois níveis: R² do holdout abaixo de 0 continua "o modelo não generalizou"; só o RMSEP acima
  de 2× o RMSECV (com R² ainda positivo) passa a dizer que a validação cruzada está otimista.
- Documentação conferida contra o programa: o manual dizia que `divisao_calibracao`, `sintetico_adulterantes`, `tag`
  e `imagem_recorte` não eram chaves do `config.yaml` (são); versões do Python alinhadas (3.11 a 3.13 na CI, 3.14 sem
  o leitor `.D`); tempos do guia do testador medidos de novo; nomes das pastas de saída em inglês documentados.

Leitores conferidos com arquivos reais públicos e limitações da seção 8 (2026-11-18):

- **Leitor `.mat` conferido com 126 arquivos gravados pelo MATLAB** (4.2c a 8 e v7.3: os 111 que acompanham o
  scipy e 15 do projeto mat7.3; `scripts/conferir_leitores_publicos.py`, registro em
  `docs/qualidade/leitores_publicos.json`). Corrigido o que a varredura achou: matriz esparsa voltava como objeto
  vazio; número complexo virava real em silêncio (agora recusa com o motivo); uma variável `string` do MATLAB
  derrubava o arquivo inteiro; no v7.3, os pedaços internos de esparsa e os objetos `string`/`table` apareciam como
  matrizes numéricas falsas; célula e struct array (`c{2}`, `s(2).campo`) eram ignoradas; `.mat` em HDF5 puro (Octave
  `-hdf5`) não abria; arquivo truncado dava erro sem o nome. Quando nada é numérico, a mensagem lista o que foi
  ignorado (tabela, DataSet do PLS_Toolbox, célula, complexo) e como salvar de novo no MATLAB.
- **GC-FID `.D` conferido com um arquivo FID real público** (Agilent, `FID1A.ch`, 10 197 pontos, igual à referência).
  A mensagem sem o `rainbow-api` deixa de mandar instalar no Python 3.14, onde o pacote não existe.
- **FRX/XRF**: colunas de incerteza (`Zr 2σ`, `Zr 2s`, `Fe ±`, `Pb SD`) viravam elementos (`Zr 2σ` era lido como
  "Zr massa 2"); `Mg Concentration` passa a ser `Mg`. **LC-MS**: tabela de picos com amostras nas colunas
  (MZmine, XCMS, MS-DIAL) recebe a dica de transpor em vez de só "coluna de classe não existe".
- **Kennard-Stone e Duplex com semente exata** (par mais distante, calculado em blocos, sem a matriz n×n): o
  conjunto escolhido é igual ao do algoritmo de livro, inclusive com empates (antes diferia em 45 de 200 sorteios).
  Conjuntos de calibração escolhidos por KS ou Duplex podem mudar em relação à 1.0.0.
- **Console no idioma escolhido.** A execução (`run`, `demo`, menu) e o `--help` seguem o idioma da sessão; num
  `demo` em inglês, as linhas com português caíram de 71 de 192 para nenhuma, e numa quantificação de 21 de 140
  para nenhuma vinda do pipeline. As etiquetas que o painel lê (`[AVISO]`, `[N/7]`) não mudam. O quadro final do
  `demo` deixa de citar "acurácia 1,000" (o número mudou com a CV aninhada).
- **Oráculo externo em R** para PLS1, VIP, MSC, SNV, T² e Q e seus limites (pacote `pls` do R,
  `tests/oraculos_r/`): igual até a precisão de máquina. mdatools e ropls seguem sem oráculo (não instaláveis no
  ambiente de geração).
- **Escala medida**: `scripts/medir_escala.py` (resultados em `docs/qualidade/escala.json`).

Partida e técnicas (2026-11-18):

- **Tela `2.4`: três técnicas novas.** `GC-FID` (pasta Agilent `.D` com detector FID, ou tabela CSV de sinal ou de áreas
  de picos), `LC-MS` (tabela amostra × pico exportada do equipamento) e `FRX/XRF` (tabela amostra × elemento, mesmo
  leitor do ICP). Escolher GC-FID grava `hplc_detector: FID`; escolher HPLC volta para `UV`. Sem validação com dado real
  de equipamento.
- **O motor carrega em segundo plano.** Com o menu na tela (terminal interativo), o programa importa scikit-learn,
  scipy, pandas, matplotlib e o `pipeline` numa thread; o pré-processamento `2.5`, as checagens e o início da análise
  deixam de congelar na primeira vez (medido num terminal simulado: tela `2.5` aberta 4 s depois do menu, 1,0 s → 0,01 s).
  Desliga com `GUARACI_SEM_PRECARGA=1`; com entrada redirecionada nada é carregado de antemão.
- Perfis de matriz YAML lidos com o carregador em C (libyaml) quando o PyYAML o traz.

Leitura de MATLAB, NumPy, HDF5 e Excel (2026-11-18):

- **Modo `hsi` lê cubos em `.mat` (v5 e v7.3), `.npy`/`.npz` e `.h5`**, além do ENVI, na mesma convenção
  de subpasta por classe. O cubo, o vetor de comprimentos de onda e a posição das bandas são detectados;
  quando há mais de uma possibilidade o programa para e lista as candidatas. Novos campos
  `arquivo_variavel_dados`, `arquivo_variavel_eixo` e `hsi_eixo_espectral` (`auto`/`ultimo`/`primeiro`/`meio`).
  Calibração branco/escuro também para esses cubos, com as referências como variáveis `white`/`dark` no
  próprio arquivo ou como `WHITEREF`/`DARKREF` em qualquer formato.
- **Modo `csv` lê Excel (`.xlsx`) e matriz `.mat`/`.npz`/`.h5`** (matriz amostras × variáveis + vetor de
  eixo + vetores por amostra, que viram colunas). Vale também no CSV de predição e no upload da web.
- **Conversão do sinal bruto dentro do programa** (`sinal_entrada`, nos modos `dx`, `csv`, `opus`, `spc`,
  `sp`): transmitância, reflectância (log 1/R), Kubelka-Munk e feixe simples contra o branco
  (`sinal_referencia`: arquivo ou classe). Roda antes do corte de faixa e da saturação; o pacote do modelo e
  o JSON portátil guardam a conversão e a predição a reaplica. Absorbância marcada como T é recusada.
- Novo extra `hdf5` (h5py) para `.mat` v7.3 e `.h5`, incluído em `.[all]`; sem ele a mensagem diz o comando.
- Corrigido: a checagem da fonte de dados (`validar_fonte_de_dados`) do modo `hsi` caía na regra do `.dx`.

Menu e ajuda (2026-11-16):

- **`?` explica cada valor das listas de escolha** (novo `catalogo_valores.py`, com teste que exige texto PT/EN
  para todo valor de todo campo) e responde também às perguntas soltas (`catalogo_perguntas.py`). O
  Personalizado do pré-processamento aceita várias etapas (`2,5,6`) e o painel "Pipeline ativo" lista as etapas reais.
- **Codificação DX (`2.9`)**: abre sem importar o pipeline inteiro (era a demora que parecia travamento) e ganhou
  `5` Remover código. **Tela `3.5`** no molde das demais telas da seção.
- **Tela `3.5`**: sem coluna de ícone (os nomes cabem numa linha) e com títulos de coluna (`Precisa de` explica a coluna verde).
  **Primeira análise**: o carregamento do motor (alguns segundos) agora mostra "Carregando o motor de análise..." em vez de parecer travado.
- Nomes de matriz de exemplo retirados do CHANGELOG, de um comentário e de testes.

Leitor, quantificação por par e VIP/SR (2026-11-14):

- **Leitor `.dx`: a amostra pura não é mais descartada.** O eixo comum é a interseção dos eixos; um arquivo
  exportado em outra faixa (por exemplo 299–4000 cm⁻¹, sem NIR) encolhia a grade e jogava fora os
  espectros que cobriam a faixa pedida. Agora, com a faixa de trabalho conhecida, só ficam os arquivos
  que cobrem pelo menos 95 % dela; os demais são listados no aviso. A conferência antes de rodar
  (`prescan_dx`) usa o mesmo critério e passa a ler também o `##FIRSTX`.
- **Rótulo de classe por subpasta.** Um erro de digitação no código do `##TITLE` criava classes
  fantasmas de uma amostra; o código dominante da subpasta (pelo menos 80 %) passa a valer.
- **`divisao_calibracao: spxy`** (Galvão et al. 2005) para quantificação, para reproduzir protocolos
  que particionam por Kennard-Stone estendido; use junto com `validacao_group_aware: false`.
- **Quantificação:** `Tables/regressao_figuras_de_merito.csv` (LOD, LOQ, SEN, SEL, RMSEC/CV/P por
  modelo) e `Tables/regressao_vip_sr.csv` com a figura VIP × SR do PLS final.
- **Tela `[3.7]` Quantificação por par no menu** e `guaraci pares PASTA_DADOS [--saida PASTA]` (com `--ajuda`, `--idioma` e o cenário `guaraci exemplo pares`, como os demais comandos): um modelo por par espécie × adulterante e
  `tabela_pares.csv`; opcionalmente a correlação de Spearman do LOD com o contraste de índice de iodo.

Saturação do detector (2026-11-14):

- **Espectros inteiramente no teto não passam mais em silêncio.** Quando 10 % ou mais dos espectros
  eram retas no teto (detector cego), todas as variáveis eram marcadas como saturadas, a detecção
  desistia (`ativo=False`) e o dado saturado entrava no modelo sem aviso nenhum. Agora os
  espectros mortos (50 % ou mais das variáveis no teto) saem primeiro e a banda saturada dos outros
  continua detectada.
- **Quantificação: a faixa de teor que sobrou é registrada e avisada.** O espectro saturado é o de
  maior teor, então a remoção encolhe a curva (exemplo: de 0–15 % para 0–8 %).
  `saturacao.json` ganhou `removidos_por_classe`, `espectros_total`, `espectros_mortos`,
  `faixa_teor_antes`/`faixa_teor_depois` e `inutilizavel`; o resumo mostra "X de N espectros".
- **Predição: espectro novo no teto não é mais aceito nem quantificado.** O pacote do modelo guarda
  `saturacao` (teto, tolerância, regiões descartadas); `predict_samples` ganha `saturacao_frac_%` e
  `saturado`, força `aceito=False` (critério "espectro saturado") e avisa; o fluxo cego devolve
  `espectro_saturado` em vez de um teor; o JSON portátil leva a mesma chave. Pacotes antigos não têm a
  chave e predizem como antes (sem as colunas novas).
- **`model_card.md` e resumo** passam a trazer a linha "Saturação do detector" (contagens, faixa de
  teor antes/depois e se algo foi removido).
- **Sem dado útil, `saturacao: auto` recusa a análise** (menos de 3 espectros, variáveis ou, em
  quantificação, teores distintos) com mensagem dizendo o que refazer; `avisar` segue por conta do
  usuário. Classe que perde todos os espectros é avisada pelo nome.

Análise crítica do repositório público (2026-11-11):

- **Etapa principal que falha não termina mais como "concluído".** Se a regressão de uma Quantificação
  falha inteira, se o RMSEP do holdout externo não é calculado ou se o modelo de regressão não entra no
  pacote exportado, a execução segue para salvar o resto, mas o resumo final diz "Pipeline INCOMPLETO",
  a pasta ganha `ETAPAS_COM_FALHA.txt`, o `model_card.md` lista as etapas que faltaram e `guaraci run`
  sai com código 1. Antes isso era uma linha `[AVISO]` no meio do log e o código de saída era 0.
- **Documentação alinhada com a CI:** README, manual, guia de instalação e `limitacoes.md` diziam que
  macOS e Docker não eram verificados, mas a CI roda a suíte completa no macOS (3.11 e 3.13) e constrói
  a imagem Docker; o texto agora diz exatamente o que é conferido e o que não é. Saiu a menção ao
  Python 3.10, que não é mais suportado.
- **README:** a tabela comparativa passa a citar `mdatools`, scikit-learn e `chemotools` pelo que eles
  de fato oferecem, e há uma seção dizendo quando outra ferramenta é melhor escolha.

CI da publicação (2026-11-11): no primeiro CI do repositório público os testes passaram em todos os jobs
(nenhuma falha), mas o job fechava vermelho por configuração:

- **Segurança:** o piso do `pypdf` (extra `[dev]`, só usado nos testes) subiu de 6.1 para 6.21.4, a última
  correção de segurança apontada pelo `pip-audit`.
- **Testes na CI:** o job instala também o extra `[imagem]` (scikit-image + tifffile), o único que faltava,
  e o perfil `ci` da guarda de pulados aceita o pulo "bash utilizavel ausente" (até 8 testes), porque o
  runner Windows do Actions não tem a distro WSL.

Correções da auditoria de 2026-11-10, sobre o commit `11a3202`:

- **`guaraci transferir` (DS/PDS):** o `alpha` padrão deixou de ser 1,0 fixo e passou a ser escolhido por
  validação deixando uma amostra de transferência de fora. Em escala de absorbância o 1,0 zerava a
  transformação: o erro de predição depois de transferir igualava o desvio do teor, enquanto a tela
  mostrava melhora. Quem passa `--alpha` não é afetado.
- **LOD, LOQ e faixa de validação:** saem na unidade do teor de referência, sem o "%" fixo que o terminal, o
  resumo e o model card imprimiam mesmo quando o teor não era porcentagem.
- **Instalação:** nenhum texto manda mais instalar por nome pelo PyPI (o pacote não está lá e o nome pertence a
  outro projeto); a instalação é sempre `pip install ".[extra]"` de dentro do clone.
- **Avisos de classificação em quantificação:** acerto perfeito, p-valor de permutação, R2Y × Q2 e CV × holdout
  deixam de aparecer numa execução de quantificação (vinham do modelo auxiliar). Os nomes de arquivo `PLSDA` ficam.
- **RPD:** o código não atribui mais os cortes de interpretação a Williams nem à AACC (não conferidos).
- **Testes:** DS/PDS, VIP e Selectivity Ratio ganharam oráculos independentes (Ridge do scikit-learn, fórmulas
  fechadas) que matam os mutantes sobreviventes da auditoria.
- **Selectivity Ratio:** X é centrado dentro do cálculo. O resultado só mudava com pré-processamento sem
  centragem na média (preset `custom` sem mean-centering).
- **Linearidade:** quando o erro puro vem só de réplicas técnicas, a rejeição aparece como "não conclusiva"
  e a ressalva sai no model card e no console; antes dizia "curvatura detectada".
- **Documentação:** o README e o guia de instalação avisam que o nome `guaraci` no PyPI é de outro projeto;
  `docs/cientifico/validacao_numerica.md` foi reescrito.

**Saturação do detector (absorbância no teto)**
- Novo `guaraci.saturacao`: detecta o teto do detector (plato de valores idênticos, ex.: A = 3,0
  com cubeta de 10 mm em líquidos) nos modos `dx`, `opus`, `spc`, `sp` e `csv`. Variável com 10 % ou
  mais das amostras no teto (alargada em 3 pontos de cada lado) e espectro com 20 % ou mais das
  variáveis no teto saem do modelo (nova opção `saturacao`: `auto` remove e registra, padrão;
  `avisar` só avisa; `nenhuma` não procura; independe de `ajuste_automatico`).
- O que saiu fica no aviso do terminal, em `Relatorios/saturacao.json` e na linha "Saturação do
  detector" do resumo. Dado sem plato no teto nunca é tocado.
- Medido numa coleção real de espectros NIR de líquidos (cubeta de 10 mm): 279 variáveis e 68 espectros fora.
  RMSEP do holdout 4,22 → 3,82 e R² 0,04 → 0,16; é ganho real, mas modesto (o limite é a faixa
  de teor de 1 a 15 %, não o software).

**Regressão (teor)**
- A CV da regressão não herda mais o número de dobras da classificação (limitado pela classe com
  menos grupos): usa `n_splits_cv` e só é limitada pelo número de grupos do próprio ajuste.

**Q-resíduo**
- `q_residuals_limit`: com cauda pesada (h < 1) e limite abaixo da mediana de Q, usa o percentil
  empírico em vez do ajuste chi² por momentos, que fazia quase toda amostra virar outlier Q.

## v1.0.0 — primeiro release público (2026-11-10)

Primeiro release coberto pela política de SemVer: mudar de forma incompatível a assinatura de
função pública, o formato de dataclass de resultado, o esquema de `config.yaml` ou o nome de
coluna de saída exige versão maior.

**Validação sem vazamento por padrão**
- Validação cruzada group-aware: réplicas da mesma amostra física nunca ficam em dobras de
  treino e de teste diferentes (CV, holdout estratificado por classe e grupo, bootstrap BCa,
  seleção de variáveis SPA/AG/CARS/iPLS).
- Seleção do número de variáveis latentes por CV aninhada: a métrica reportada não reusa os
  folds que escolheram o modelo.
- Unidade de agrupamento declarável (`auto`, `mae_id` ou `sessao`) e testes de permutação.
- **Padrão alterado:** `unidade_agrupamento: auto`. O GUARACI valida por sessão quando cada sessão tem uma
  classe só e isso é possível (pelo menos 3 sessões e toda classe em 2 ou mais sessões). Quando alguma classe
  tem uma única sessão, ele fica em `mae_id` e o log diz o que falta coletar. Se você escolher a unidade, ela
  nunca é trocada. A tela de Auditoria mostra o plano de coleta: por classe, quantas sessões faltam para um
  resultado honesto (5) e para a garantia conformal (19).

**Métodos**
- Classificação: PLS-DA, OPLS-DA (Trygg & Wold, 2002, sem ortogonalização extra; `predict`
  equivalente ao PLS1 com k+1 componentes), DD-SIMCA com limites estimados por grupo e
  sensibilidade leave-one-group-out, SVM/RF de referência.
- Quantificação: PLS-R com intervalos e RMSEP de holdout; transferência de calibração (DS/PDS).
- Exploração e interpretação: PCA, VIP, SR, SHAP, MCR-ALS, PARAFAC/N-PLS, ASCA, EPO/GLSW.
- Monitoramento: MSPC (T² e Q) e sentinela de deriva.
- Imagem hiperespectral: classificação por pixel com agregação por objeto físico.

**Entrada de dados**
- CSV/XLSX, JCAMP-DX e leitores de instrumento (OPUS, SPC, PerkinElmer `.sp`, RMN Bruker
  processado, cromatogramas Agilent/Waters, ANDI-MS, EEM), cubos ENVI e pastas de imagens.
- Metadados que identificam a amostra de origem nunca são gravados em disco; um teste varre os
  artefatos gerados.

**Interfaces**
- Terminal bilíngue (PT/EN) com menu inicial em seis grupos numerados, modo básico e avançado,
  ajuda por campo e rodapé de teclas único.
- App web Streamlit (modo servidor por padrão: só upload, pasta de sessão isolada, modelo só
  em JSON portátil; `guaraci web` liga o modo local).
- API Python com contrato público versionado (`tests/golden/contrato_api_publica.json`).

**Validação numérica**
- Conferência contra as fórmulas de definição e oráculo externo em R para Dual-sPLS (ver
  `docs/cientifico/validacao_numerica.md`). Limites conhecidos em `docs/cientifico/limitacoes.md`.

**Integração final (CLI v2, desempenho, assistente, métodos isolados)**

**CLI antes do lançamento**
- Quem abre o programa pela primeira vez vê a interface em inglês; a escolha feita com `I` continua gravada em
  `~/.guaraci`. Os testes de tela fixam o português por conta própria (`conftest.py`).
- Voltar sobe um nível só: a lista de técnicas especiais, o assistente e as telas de passos (seleção de
  amostras, predição, comparar, monitorar, HSI, relatórios, hardware) reabrem depois de rodar e só saem com
  voltar. Entrada encerrada (EOF) ou Ctrl+C conta como voltar, para a tela não reabrir sem fim.
- O número de uma tela avançada oculta abre a tela direto (antes pedia `[+]` e um segundo toque).
- Textos em português que apareciam no modo inglês: opções dos campos, faixas e erros de validação, paletas,
  grade, tipos de arquivo, perfis de matriz, ajuda, Sobre, `doctor`, níveis de hardware. Perguntas em inglês
  usam `(y/n)`. Nomes reais de pasta e coluna (`dados`, `resultados`, `classe`, `Amostra`) não são traduzidos.
- `docs_pacote.lista(idioma="PT")`: parâmetro novo, opcional; a chamada sem argumento não muda.
- `guaraci relatorio --formato all` vale o mesmo que `todos`.
- Painel de execução (travamento relatado): o `Live` do Rich trocava `sys.stdout` e, ao sair, devolvia o buffer do
  log da análise. O log escapava para a tela (painel parado em "0.0% Starting...") e, no fim, o painel de erro ou de
  conclusão e o "Enter para continuar" iam para o buffer: a tela parecia travada para sempre. Agora o `Live` não
  mexe em `sys.stdout` e a saída real é restaurada depois da análise.
- Classe com uma só unidade independente: antes de rodar, o menu oferece retirar essas classes (`excluir_classes`)
  em vez de "rodar mesmo assim" uma análise que para com erro de validação cruzada. A regra de dobras não diz mais
  "nada a corrigir" quando a menor classe tem 1 unidade.
  Se a falta de unidades só aparece depois do holdout, a análise levanta `ValidacaoCruzadaImpossivel` com as
  classes, e o menu oferece retirá-las e rodar de novo sem repetir as perguntas.
- Objetivo exploratório (só PCA/HCA/loadings): não reserva mais holdout e não para por classe com uma só unidade;
  os gráficos usam todas as amostras e classes. O PLS-DA interno usa divisão simples, marcada como não validada.
- Painel de execução: no Windows desliga a edição rápida do console enquanto roda (um clique na janela
  pausava a saída e parecia travamento); sem linha nova no log por 120 s, grava a pilha de todas as threads
  em `~/.guaraci/travamento_*.txt` e avisa no painel, sem interromper a análise.
- Tecla `?` com um painel só em toda tela (Tela/Campo, Onde, Faz, Use quando, Nao use, Impacto, Padrão, Faixa,
  Exemplos e a lista de opções com o que cada uma faz). Antes: algumas telas imprimiam uma linha cinza, outras
  uma lista solta, outras nada; o menu de grupo mostrava a ajuda da última tela aberta (a ajuda registrada não
  era limpa ao voltar). Menu principal, menus de grupo, telas de configuração (com as opções ocultas também),
  exemplo guiado, perfis, técnica, técnicas especiais, codificação, Sobre, hardware, assistente `G`, confiança
  e as escolhas internas (paleta, fonte, grade, método de seleção, extras HSI) explicam cada opção; `N` ou
  `?N` abre o detalhe. Faixas escritas em inglês no catálogo (“Valid system path”) e `True`/`False` aparecem
  em português na tela em português. O `?` pergunta primeiro o número ou a letra e mostra só aquela opção
  (Enter = painel da tela inteira), para não despejar a tela toda antes da pergunta.
  `tests/test_ajuda_unificada.py` percorre todas as telas, grupos e campos.

**Documentação**
- Valores padrão descritos como o que são: ponto de partida, não universais, ajustáveis por opção. Sai a frase
  "calibrados em dados de referência", que apontava para dados que não acompanham o programa (catálogo de
  confiança, auditoria de delineamento, MANUAL, limitações, artigo).
- README em inglês e em português reescritos; MANUAL com o Exploratório sem holdout, a retirada de classes com
  uma só unidade e o painel de execução (seções 1.1, 1.2, 2.2 e 10).

**Dependências**
- Pisos novos para fechar vulnerabilidades conhecidas apontadas pelo `pip-audit` (como na CI): Pillow 13.0 (cinco
  corrigidas na 13.0) e fpdf2 2.8.8 (duas); no lock, certifi 2026.10.23.
- **Python mínimo passa a ser 3.11.** O 3.10 saiu de suporte em outubro de 2026, e o Pillow 13.0 (com as correções
  acima), o numpy 2.3+ e o scipy 1.16+ já exigem 3.11. CI em 3.11, 3.12 e 3.13.

**Métodos isolados (sem ligação ao pipeline)**
- `robpca`: ROBPCA (Hubert, Rousseeuw & Vanden Branden 2005) em numpy/scipy. Conferido número a número
  contra `rrcov::PcaHubert` 1.7-5 em 9 conjuntos (`tests/oraculos_metodos/`); em 60 conjuntos aleatórios, 56
  coincidem e nos 4 restantes o próprio rrcov varia com a semente. Sem o modo `skew` do rrcov.
- `pcv_regressao`: Procrustes cross-validation para PLS (Kucheryavskiy, Rodionova & Pomerantsev 2023).
  Conferido contra o pacote R `pcv` 1.2.0 em 7 conjuntos; a parte ortogonal do pseudo-conjunto é
  aleatória nos dois e é conferida pela definição. Teste de verdade conhecida mostra o comportamento em um cenário.
  Sem PCR.
- `test_alcance_modulos`: tetos subiram de 3 para 5 (bibliotecas não expostas) e de 20 para 22 (total) para
  declarar esses dois módulos; reverter é apagar os módulos ou ligá-los ao CLI.

- Assistente: "Revisar configuracao" volta a avisar sobre espectro sem pre-processamento (raw), max_lvs acima de 40 e holdout fora de 15-35%, agora como regras do registro (valem tambem no pre-voo e em `guaraci checar`).

**Assistente**
- Registro único de regras (`assistente_regras`): cada regra lê configuração, resumo dos dados
  ou `resumo_modelo.txt`, tem severidade, causa, ação e referência com DOI. `sugerir` passou a
  usar o registro (parâmetro novo opcional `dados`).
- Pré-voo pela linha de comando: `python -m guaraci.assistente_checar config.yaml [--dados]
  [--resultado PASTA] [--ficha]`; sai com 1 quando há achado crítico.
- Códigos de erro estáveis `GUA-E001` a `GUA-E013` (`assistente_erros`), com causa e ação, casados
  com as mensagens reais do scikit-learn, do Python e dos leitores; a mensagem original nunca é
  escondida. `guaraci assistente GUA-E005` explica um código.
- Ficha anti-vazamento (`assistente_vazamento`) no formato de Kapoor & Narayanan (2023): o que o
  programa não sabe vira pergunta ao autor, nunca "ok".
- Conjuntos de avaliação de perguntas em `tests/perguntas_assistente/` rodados nos testes;
  nenhuma resposta direta errada é aceita.
- Busca BM25 com sinônimos (`assistente_busca`): ranqueia as dúvidas por relevância, recusa pergunta
  sem relação com o catálogo e só responde direto quando uma dúvida se destaca com folga; em dúvida,
  mostra lista. Quatro respostas diretas erradas medidas nos conjuntos cegos viraram acerto ou lista.
- Corrigido: o gatilho "erra" do sobreajuste casava "errada" (adjetivo); palavra solta só responde em
  pergunta curta ou de definição.
- Corrigido: negação ("Q2 não está baixo") deixava de casar com a dúvida errada; "o que é VIP"
  respondia com o gráfico em vez do termo.

Mudanças aditivas (versão menor pela política de compatibilidade).

**Desempenho e máquinas fracas**
- A barra de progresso não fica mais parada no fim da execução. A CV do domínio de
  aplicabilidade, que roda ao salvar o modelo, passou a registrar cada fold
  (`[7d/7] ... fold k/N`), e o painel mostra o contador. As permutações em paralelo também
  passam a mostrar o progresso.
- O Q leave-one-out (`q_residuals_loo`) usa a matriz de Gram quando n ≤ p, com os mesmos
  valores (diferença de ~1e-13). A CV do domínio ficou 31 vezes mais rápida em 243 × 1500.
- A seleção do número de VLs faz um ajuste de PLS por fold, e não um por VL e fold. As
  predições são as mesmas.
- Durante `executar()` o BLAS roda com 1 thread. Para outro valor, use
  `GUARACI_BLAS_THREADS` ou `OMP_NUM_THREADS`.
- `auto_adjust_hardware_config` limita as figuras a 300 dpi quando há menos de 6 GB de RAM
  livre. Também limita `n_jobs_permutation` aos núcleos físicos, com ~0,4 GB por processo.
  Nenhum número muda.
- Execução completa em dados sintéticos de 243 × 1500 com a configuração padrão: de 260 s
  para 55 s, com os mesmos valores do golden de pipeline.

**Pré-processamento**
- Remoção de raios cósmicos para Raman (`RemocaoRaiosCosmicos`; Whitaker & Hayes 2018,
  DOI 10.1016/j.chemolab.2018.06.009): chaves `remover_raios_cosmicos` (padrão `false`),
  `raios_cosmicos_limiar` (6) e `raios_cosmicos_janela` (5). Ligada, entra antes de
  qualquer preset. No cenário sintético `raman` o R²cv do teor volta de 0,80 para 0,91.

**Modo sintético realista**
- Novo `simulador_espectral` e chave `sintetico_cenario` (`nir`, `raman`, `rmn` ou
  `classico`). Os cenários realistas incluem:
  - mistura de Beer-Lambert com composição que varia entre amostras;
  - espalhamento e linha de base do tipo MSC/EMSC;
  - réplicas correlacionadas e efeito de lote;
  - ruído que cresce com o sinal;
  - espectros anômalos;
  - fluorescência e raios cósmicos no Raman, e deslocamento por pH no RMN.
- **Muda o padrão:** o modo sintético passa a gerar o cenário `nir`. Para o gerador
  antigo, use `sintetico_cenario: classico`.

**Tela [2.4] grava a unidade do eixo e a técnica (R6)**
- Novas chaves de configuração `eixo_unidade` (`cm-1`, `nm`, `raman_shift`, `min`, `ppm`, `ms`,
  `indice`; vazio = não declarada) e `tecnica_analitica`. A tela [2.4] as grava a cada técnica
  (e limpa a da técnica anterior; o Genérico não declara unidade). Só mudam rótulo, orientação
  e texto: nenhum número do modelo muda.
- Figuras: o eixo ganha o rótulo da unidade ("Wavelength (nm)", "Raman shift (cm-1)", "Retention
  time (min)", "Chemical shift (ppm)", "Drift time (ms)", "Variable index") em vez de "Spectral
  variable", e **só vai do maior para o menor em cm-1 e ppm**. **Mudança de padrão:** antes, todo
  dado em modo `csv` saía com o eixo invertido (NIR dispersivo, UV-Vis, fluorescência,
  cromatografia, IMS e Raman em CSV); agora esses saem crescentes. Sem unidade declarada
  (configs antigas) o comportamento antigo continua (rótulo neutro; orientação pelo modo de entrada).
  Um perfil de matriz em cm-1 cujo `rotulo_eixo` diz "Raman" também deixa de inverter o eixo.
- Resumo: `Faixa espectral (nm)` etc. com a unidade certa e `Tecnica (perfil)` com a técnica da [2.4]
  (antes `-`). Em `parametros_efetivos` entram `faixa_espectral` e `unidade_eixo`; o campo antigo
  `faixa_espectral_cm1` fica quando a unidade é cm-1 ou Raman (e quando nenhuma foi declarada) e
  some quando a unidade declarada é outra, porque ali o nome mentia.

**Raman (R7)**
- Novo preset `airpls_snv_sg_mc` (AirPLS, SNV, Savitzky-Golay, centragem na média). **Mudança de
  padrão:** a [2.4] do Raman passa a gravar esse preset (antes `airpls_sg_mc`) e
  `remover_raios_cosmicos: true`. Motivo: a intensidade Raman absoluta depende de potência, foco e
  densidade da amostra, e só o SNV a remove; no Raman sintético de quantificação (CV agrupada),
  R² do holdout 0,55 (padrão anterior) e R²cv 0,86 foram para 0,96 e 0,99. Sair do Raman na [2.4]
  desliga de novo a remoção de raios cosmicos; quem a ligou à mão sem passar pelo Raman não é afetado.
- A exportação portátil do modelo (`modelo_plsda.portatil.json`) passa a aceitar `airpls_sg_mc`,
  `airpls_snv_sg_mc` e a etapa de raios cosmicos (com os parâmetros usados no treino); a predição
  portátil bate com a do `.joblib`. O preset `custom` segue recusado.

**Formatos que dependem de pacotes opcionais (P6)**
- A tela [2.4] escreve `(extra: pip install ...)` ao lado do formato (OPUS, SPC, RMN Bruker, HPLC
  Agilent/Waters) quando o pacote não está instalado, avisa na hora da escolha e avisa dos recursos
  opcionais da técnica (PARAFAC na fluorescência 3D, textura na imagem). `guaraci doctor` e
  `guaraci checar` listam os extras ausentes e as técnicas que afetam; `guaraci checar` reprova
  (crítico) config cujo `modo_entrada` precisa de um pacote ausente. Os extras seguem opcionais;
  `pip install "guaraci-chemometrics[all]"` instala todos.

**Leitores (fase 2 do checkup)**
- **CSV genérico com cabeçalhos nomeados ou mistos** (`dados_io`): colunas com nome (`pH`, `composto_a`) viram variáveis
  nomeadas (eixo = posição 1..k), mesmo misturadas com cabeçalhos numéricos; metadado (`classe`, `grupo`, `conc`, `lote`)
  continua fora. Se os cabeçalhos numéricos formam um bloco espectral (monotônico e ≥ 4× as colunas nomeadas), o CSV segue
  sendo espectro e as colunas nomeadas são ignoradas com aviso, como antes. Os nomes aparecem nos eixos das figuras
  (até 40 variáveis; o eixo fica crescente, na ordem do arquivo) e no resumo do modelo.
- **GUA-E007 não diagnostica mais cabeçalho de CSV.** O texto do erro de "menos de 2 colunas de variáveis" ganhou o código novo
  `GUA-E014` (`GUA-E001` a `GUA-E014`); `GUA-E007` ficou só para faixa que não cruza o eixo.
- **Reamostragem do eixo avisada** (`dx`, `opus`, `spc`, `sp`, `rmn`, `hplc`, `gcms`): quando o eixo comum tem menos pontos que
  alguma amostra, o log e o resumo do modelo dizem "n original → n final", o método e o passo. Chaves novas:
  `espectro_max_pontos` (padrão 2000, o teto de sempre) e `cromatograma_max_pontos`.
- **Mudança de padrão (cromatogramas `hplc`/`gcms`): sem teto de pontos** (antes 2000). A decimação pontual por `np.interp`
  fazia a altura de um pico variar até 8,5 % entre injeções idênticas, conforme a fase da amostragem na grade; sem decimar, a
  variação fica abaixo de 1 % (teste). Cromatogramas de dezenas de milhares de pontos geram matrizes maiores: `cromatograma_max_pontos`
  restaura um teto.
- **Mudança de método (todos os leitores que reduzem o eixo):** com razão nativo/grade ≥ 2:1 a redução é média por intervalo, não
  interpolação pontual (sem aliasing: conserva a área de linhas mais finas que o passo). Abaixo de 2:1 e sem redução, o resultado é o mesmo de antes.
- **`cromatografia_canal`** (padrão vazio = comportamento atual): `hplc` lê todos os canais DAD do Agilent/Waters ou uma lista de
  comprimentos de onda; `gcms` lê o espectro de massas por scan agregado em unidades de massa (ANDI-MS, ASTM E1948) ou uma lista de m/z.
  Testado com `.uv` Agilent e ANDI-MS sintéticos; sem arquivo real de fabricante.
- `formatos_sinteticos.escrever_andi_ms` aceita `espectros=` (layout esparso do E1948); `dados_io.load_dx` aceita `max_pontos`.

**EEM (fluorescência 3D) e PARAFAC**
- Espalhamento Rayleigh/Raman de 1ª e 2ª ordem: novas chaves `eem_espalhamento` (`nenhum`|`nan`|`zero`|`interp`),
  `eem_espalhamento_largura_nm` (largura por ordem; padrão 30 nm) e `eem_raman` (Raman da água, 3400 cm⁻¹).
  O padrão **continua `nenhum`** (não muda resultados existentes); com EEM bruta de espalhamento forte e nada
  aplicado, a leitura avisa. Motivo: sobre a EEM bruta o PARAFAC não serve (erro de reconstrução 0,82,
  correlação escore × concentração ≤ 0,51; com `nan` nos dados sintéticos de verificação, correlação ≥ 0,99 e
  congruência de Tucker dos espectros ≥ 0,99).
- PARAFAC com dados faltantes (ALS por EM): a região removida não derruba mais colunas nem amostras; NaN já
  presentes nos arquivos EEM passam a ser lidos como dado faltante (antes todas as amostras sumiam). No
  classificador, a região mascarada vale 0 em todas as amostras e é descartada como constante, igual no
  ajuste e na predição.
- **PARAFAC não-negativo (HALS) desde a v1.0.0** (já era assim; agora está documentado e registrado):
  versões anteriores ou outros programas sem restrição podem dar sinais/ordens diferentes dos fatores; o
  CORCONDIA é reportado. A tela [3.5], `parafac_resumo.json`/`.txt` e a figura trazem uma nota em PT e EN, e o
  resultado grava `restricao` e o algoritmo. Nova chave `parafac_nao_negativo` (padrão `true`); `false` usa o
  ALS livre, com a nota correspondente.
- API: `parafac_eem` ganha `nao_negativo`, `mascara_faltantes`, `max_iter_em` e `tol_em`;
  `ParafacEEMResultado` ganha `restricao`, `algoritmo`, `n_faltantes` e `n_iter_em` (acréscimos, sem quebra);
  `rodar_parafac_eem` ganha `nao_negativo` e `mascara_faltantes`; novas funções em `eem_io`.

**RMN e IMS**
- **Muda o padrão da tela [2.4] para RMN:** escolher a técnica RMN passa a gravar
  `faixas_excluir: [4.5-5.0, -0.5-0.5]` (água residual e TSP/TMS), com aviso na confirmação, no
  checklist e no resumo; escolher outra técnica zera a chave. Motivo: sem a exclusão, a água (30 a
  400 vezes o sinal dos metabólitos) dominava o divisor do SNV e derrubava a acurácia de um conjunto
  sintético de 0,85 para 0,60. No motor geral (`config.yaml`, API) a chave é **vazia por padrão**:
  nenhuma execução existente muda.
- Nova chave `faixas_excluir` (lista de `"a-b"` na unidade do eixo), aplicada depois do corte de faixa e
  antes do pré-processamento. Vai no pacote do modelo (`.joblib` e `.portatil.json`) e a predição reaplica
  a mesma exclusão. Validação de formato (`a < b`), de unidade (faixa fora do eixo é recusada) e aviso
  quando tira mais de 50% da faixa; `guaraci checar` ganhou três regras (`faixas_excluir_fora_do_eixo`,
  `faixas_excluir_mais_da_metade`, `rmn_sem_faixas_excluir`).
- Novo preset nomeado `pqn_mc` (seletor *PQN+MC*, no fim da lista): PQN + mean-centering, exportável no JSON
  portátil. O padrão do RMN **continua** `snv_mc`: nos dados sintéticos, com a água excluída, SNV+MC foi
  igual ou melhor que PQN+MC em todos os cenários testados.
- Novas chaves opcionais `normalizacao` (`nenhuma`, `rip`, `area`; padrão `nenhuma`) e `ims_rip_janela`:
  normalização por espectro antes do pré-processamento, sem estado e reaplicada na predição. O padrão do IMS
  na tela [2.4] **não muda** (ver o manual, seção 5.12, para a evidência).
- Contrato da API pública (`tests/golden/contrato_api_publica.json`) regravado: só acrescenta as quatro chaves
  novas, os três campos novos da `Config` e a opção `PQN+MC`.

**HSI (imageamento hiperespectral)**
- Calibração radiométrica branco/escuro opt-in (`hsi_calibracao: branco_escuro`, `hsi_referencia_branco`,
  `hsi_referencia_escuro`): R = (I − D)/(W − D) com WHITEREF/DARKREF no padrão Specim (ao lado do cubo, na
  pasta da sessão ou por caminho), com recusa se W ≤ D, branco saturado, referência de outra câmera ou cubo
  sem referência. A mensagem de rejeição de cubos em DN aponta para a chave.
- Eixo de bandas comparado entre cubos (tolerância 1 nm): duas câmeras com o mesmo número de bandas deixam de
  ser misturadas sem aviso (recusa com mensagem); `hsi_eixo_bandas: reamostrar` interpola até meia banda.
- **Padrão alterado:** a validação interna do HSI passa a ser a validação cruzada por OBJETO sobre todos os objetos
  (`hsi_validacao: cv_objetos`, 5 dobras; `hsi_cv_dobras: 0` = leave-one-object-out) no lugar de um único holdout de
  20% (1 a 3 objetos de teste), com IC de Clopper-Pearson e número de objetos por classe, e a confiança por objeto
  passa a ser fora da amostra (antes era do modelo aplicado aos próprios objetos). Motivo: com 3 objetos de teste a
  sensibilidade por classe se apoiava em 1 ou 2 objetos. `hsi_validacao: holdout` volta ao comportamento anterior.
  O `hsi_relatorio.txt` ganhou linhas e passou a ser acompanhado de `hsi_relatorio.json`.
- Cubos lidos por `np.memmap` em blocos de linhas; controle de qualidade, segmentação (PC1 por covariância em blocos)
  e extração de pixels sem copiar o cubo para float64. Sem mudança de resultado nos dados de teste; menos memória.
- Arquivos `WHITEREF_*`/`DARKREF_*` deixam de ser lidos como amostras (antes entravam como cubos e eram rejeitados
  ou, pior, viravam objetos de uma classe).

**Imagem digital**
- `imagem_referencia` (cartão cinza/branco, coordenadas relativas): divide cada canal pela média do cartão, por
  foto, para tirar o efeito multiplicativo da iluminação da sessão. Desligado por padrão. Fotografe com o mesmo
  cartão em todas as sessões.
- `imagem_segmentacao: otsu | distancia_fundo`: estatísticas de cor só do objeto. Desligado por padrão.
- Aviso quando, sem segmentação nem recorte, o fundo ocupa mais da metade da foto ou a cor do fundo separa as
  classes. Parâmetros de recorte/cartão/segmentação gravados no modelo exportado (`imagem`).

**Relatórios (PDF, DOCX, XLSX, PPTX, LaTeX) e ficha anti-vazamento** (fase 2 do checkup)
- Quantificação (PLS-R): o relatório mostra as métricas de regressão (RMSEP do holdout externo e
  do interno, RMSECV, R2cv, RMSEC, R2cal, viés, SEP/RER/RPD com a faixa de uso, LOD/LOQ, tabela por
  espécie) com a base de cada número, e deixa de mostrar o molde de classificação (R2Y/Q2Y/R2X
  zerados, "Classes 1", "Balanced accuracy -"). Motivo: o PDF/DOCX tinha só o molde PLS-DA e as
  métricas de regressão só apareciam no XLSX. Classificação não mostra métricas de regressão.
  Execuções antigas continuam legíveis (o relatório lê o `resumo_modelo` como sempre).
- O pré-processamento aparece inteiro (por exemplo SNV -> centragem na média) em todos os
  formatos; antes a linha era cortada no primeiro passo. Muda o texto do relatório, não o modelo.
- `resumo_modelo.txt` ganha a linha `R2cv` (1 - PRESS/SS_tot sobre as mesmas predições de
  validação cruzada do RMSECV). Valor novo, nenhum existente muda.
- HSI: a ficha anti-vazamento tem ramo próprio e diz só o que o código HSI faz, lendo
  `hsi_relatorio.json` (o `.txt` nas execuções antigas): tipo de validação (CV por objeto, o padrão, ou
  holdout único), calibração branco/escuro quando ligada, eixo de bandas, IC de Clopper-Pearson, n de
  objetos avaliados, confiança por objeto fora ou dentro da amostra, SNV por pixel só se o preset tiver
  SNV; antes herdava MSC/EMSC, validação aninhada e holdout de 20% que o HSI não usa.
  `guaraci relatorio PASTA_HSI` gera PDF, DOCX, XLSX e LaTeX (PPTX não; a mensagem diz isso), com o
  tipo de validação, sensibilidade/especificidade com IC e n por classe. `hsi_relatorio.txt` ganha a
  linha "Aviso: ..." quando há menos de 10 objetos AVALIADOS fora da amostra (na CV são todos os
  objetos; no holdout, só os de teste): sensibilidade/especificidade são métrica indicativa.
- Multielementar (ICP): nova linha `Tipo=CRM_CERT` (valor certificado do material de referência, uma
  só) dá o denominador da recuperação do MRC; sem ela o relatório diz que a recuperação NÃO foi
  calculada, e o mesmo vale para brancos sem `Tipo=LD` e para o padrão interno ausente. Mais de uma
  linha `CRM_CERT` é erro. O arquivo do exemplo (`guaraci exemplo multielementar`) passou a trazer
  as linhas `ld`, `branco`, `crm` e `crm_cert` (as amostras e os resultados do modelo não mudam).
- Multielementar: PDF/DOCX/XLSX/LaTeX trazem a tabela de ANOVA por elemento (com a correção de
  comparações múltiplas), a sensibilidade à censura e os alertas de QC (deriva do padrão interno,
  branco acima do LD, recuperação do MRC); a faixa espectral e o SNR não aparecem.
- API pública (contrato regravado, só acréscimos): `resumo_parse.modo_do_resumo`, `parse_regressao`,
  `parse_hsi_relatorio`, `N_TESTE_HSI_INDICATIVO`; `assistente_vazamento.itens_hsi`;
  `relatorio_blocos.renderizar_tex_corpo`; campo `crm_certificado` em `TabelaMultielementar`.

Nos três blocos seguintes (P2, R14, R9) nenhum padrão mudou: tudo é aviso novo ou chave opt-in (sem a chave, o resultado é o de antes).

**Quantificação com mais de uma classe (P2)**
- Aviso (resumo, model card, console, PDF/Word/Excel) quando a acurácia balanceada da classificação
  que escolhe o modelo de teor fica abaixo de 0,80: a validação pode ficar instável (R2 agregado
  negativo numa varredura sintética) e o aviso indica a saída (`coluna_classe` constante).
- Nova chave `quantificacao_rotulo_treino: verdadeiro` (padrão `previsto`): treina o teor com a classe
  verdadeira e valida roteando pela prevista. Sintético: R2 de validação -2,17 -> 0,995.

**Classes ordenadas (R14)**
- Detecção objetiva de classes em rampa (colinearidade das médias de classe no espaço dos scores,
  espaçamento regular e queda de sensibilidade da classe do meio) com aviso no resumo e nos relatórios.
- Nova chave `classificador: plslda` (padrão `plsda`): LDA com encolhimento de Ledoit-Wolf sobre os
  scores do PLS, que resolve o mascaramento da classe do meio. Exportação portátil em JSON passa a
  `versao_formato` 3 quando o modelo é PLS-LDA (os arquivos antigos continuam lidos).
- Texto do exemplo `imagem`: o 0,88 vem do PLS-DA.

**Alinhamento de cromatogramas (R9, parte do pipeline)**
- Nova chave `alinhamento: cow` (padrão desligado; `alinhamento_segmentos`, `alinhamento_folga`):
  COW dentro de cada dobra da CV, com a referência escolhida só nos dados de treino da dobra; a mesma
  referência e os mesmos segmentos valem para o teste e para a previsão, e o alinhador vai no pacote
  exportado. Registrado no log, no resumo e no model card.
- O COW ficou vetorizado (nós idênticos ao da versão em laço, 25-40x mais rápido) e com cache.

**Pendências pequenas da fase 2 (nenhum padrão mudou)**
- `guaraci checar CONFIG --resultado PASTA_HSI` lê a pasta de uma execução HSI (que não grava `resumo_modelo.txt`) e a ficha
  descreve o que o HSI fez; uma pasta inexistente dá mensagem e saída 2, não traceback.
- Código novo `GUA-E015` (`GUA-E001` a `GUA-E015`): `faixas_excluir` ou `ims_rip_janela` fora do eixo, ou `faixas_excluir`
  que apaga todas as variáveis. Antes saíam como "Erro sem código conhecido".
- `guaraci exemplo hsi` grava `pre_processamento: snv_mc` e a faixa aberta (0 a 999999), como a tela [2.4]; a execução do
  exemplo não avisa mais que o preset não se aplica ao HSI.
- A prévia da web (aba Dados) não mostra as variáveis dentro de `faixas_excluir`, e diz quantas tirou.
- Os extras do HSI (tela [X]) leem os cubos com a mesma calibração branco/escuro e a mesma checagem do eixo de bandas do
  modelo principal. A faixa espectral e o SNV por pixel continuam sem ser aplicados nos extras.

**JCAMP-DX conferido com arquivos reais públicos (124 arquivos)**
- Comparado com o pacote `jcamp` nos 124 arquivos da suíte oficial de teste do JCAMP-DX e nos espectros de gás do NIST:
  58 batiam, agora 90. Três erros reais corrigidos no leitor `.dx`: (1) arquivos AFFN com os rótulos de abscissa das linhas
  deslocados em um ponto (o formato do NIST) perdiam um valor por linha e distorciam o espectro sem erro; quando os valores
  lidos somam exatamente `NPOINTS`, a ordem do arquivo manda e os rótulos só conferem; (2) comentário `$$` depois dos dados
  (`$$No of bytes of data = ...`, do INTTODX) fazia o arquivo ser lido como ASDF e falhar, e comentário `$$` num valor de
  cabeçalho quebrava a conversão; (3) rótulos com espaço antes do `=` (`##NPOINTS = 8192`) não eram reconhecidos e o
  espectro vinha vazio (a norma ignora espaços, hífens, barras e caixa no rótulo).
- Arquivo composto (vários blocos ou `##BLOCKS=`), tabela de picos (`##PEAK TABLE=`) e `##NTUPLES=` agora dão erro dizendo o
  que são, em vez de espectro misturado ou vazio. Um `.dx` com várias `##XYDATA=` antes lido como o primeiro bloco agora é recusado.
- Também conferidos com arquivos reais, sem diferença: SPC (11 arquivos, Galactic e Thermo), `.sp` do PerkinElmer e o RMN Bruker
  de teste do `nmrglue` (idêntico ao `nmrglue`). Sem arquivo real público para OPUS, Agilent e Waters: continuam só com arquivos
  sintéticos.

**Dados de quem usa o GUARACI pela primeira vez**
- O aviso "N arquivos com ##TITLE= fora do padrão" tratava a convenção de título opcional como se fosse a esperada. Agora, se
  **nenhum** arquivo a segue (o caso normal de quem tem os próprios dados), o log é um `[INFO]` que diz de onde vêm classe e
  grupo e como informar o grupo (`arquivo_grupos`); o aviso só aparece quando **alguns** seguem e outros não.
- A auditoria crítica `agrupamento` (sem proteção contra vazamento de réplica) passa a dizer como resolver: `arquivo_grupos`,
  `coluna_grupo` ou uma subpasta por amostra física. A tradução para o relatório em inglês acompanha.
- Manual: seção 4.1 "Como organizar os seus dados" (de onde vêm classe e grupo em cada modo, o `##TITLE=` opcional, o CSV de
  grupos). Corrigidas três afirmações: o modo `dx` não "sempre tem `mae_id`"; os órfãos só existem quando alguns títulos casam;
  e a referência a `tests/fixtures/{spc,sp,...}`, que não existem no repositório, virou a descrição da rodada local com arquivos
  reais (registro em `docs/qualidade/rodada_local_formatos_reais.json`).

**Instalação completa: `guaraci doctor --instalar`**
- O `doctor` já listava o que faltava; agora também instala. `guaraci doctor --instalar` (com `--sim` para não perguntar) monta o
  comando `pip` com os requisitos exatos do projeto (lidos dos metadados do pacote instalado, já filtrados pelo marcador de
  Python, por exemplo `rainbow-api` só para Python < 3.14) e instala o navegador (`web`), os relatórios (`reports`) e os extras
  de formato/recurso (OPUS, SPC, RMN, HPLC, PARAFAC, textura, PCV) que ainda não estão no ambiente. O `benchmark` (xgboost, shap;
  ~1 GB) fica de fora de propósito: só serve à comparação com outros algoritmos.
- Se o GUARACI roda direto da pasta de fontes (sem metadados), o comando imprime `pip install -e ".[extras]"` em vez de adivinhar.
- README e `docs/usuario/instalacao.md` passam a instalar `".[web,reports]"` e a rodar `doctor --instalar`.

**Decisões de padrão e leitores conferidos com arquivos públicos**
- Decididos pelo autor e mantidos: `eem_espalhamento = nenhum` (`nan` só para quem vai rodar PARAFAC), `quantificacao_rotulo_treino = previsto` e
  os seis padrões da fase 2 (preset Raman + raios cósmicos, eixo crescente para nm/min/ms, cromatograma sem limite de pontos, `cv_objetos` na HSI, `faixas_excluir` na RMN,
  `unidade_agrupamento = auto`). Nada muda no comportamento.
- Conferidos com arquivos reais públicos de outros projetos (cópias fora do repositório): 4 arquivos OPUS de FT-IR (spectrochempy; o valor em 2303,87 cm⁻¹ bate com o da suíte deles),
  8 arquivos ANDI-MS de GC-MS (PyMassSpec; TIC exato e matriz tempo × m/z igual a um laço independente) e 12 pastas Agilent/Waters do `rainbow-api` (UV/DAD, FID, CAD, ELSD, MS),
  com o GUARACI devolvendo exatamente o que o `rainbow` lê. A decodificação Agilent/Waters é do `rainbow` e não foi comparada com o software do fabricante.
- **Correção (OPUS):** um arquivo só de background (`rf`/`igrf`) ou de série (vários espectros num arquivo, que o `brukeropus` não abre) era lido como se fosse uma amostra, e um
  interferograma entrava como espectro. Agora o fallback recusa referência, interferograma, fase e traço com `ValueError` explicando o motivo; e os espectros derivados `atr`, `km`, `logr`, `ra`,
  `e`, `p`, `pas` passam a ser preferidos ao background quando não há `a`/`t`/`r`.
- Pasta Agilent sem nenhum detector cromatográfico (MassHunter Q-TOF, ICP-MS) agora diz isso, em vez de `disponiveis: []`.
