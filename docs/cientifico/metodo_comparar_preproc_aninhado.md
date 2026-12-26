# Comparacao de pre-processamentos com validacao cruzada aninhada e agrupada

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Modulo: `src/guaraci/comparar_preproc_aninhado.py`, funcao `comparar_pre_processamentos_aninhado`.
Teste: `tests/test_comparar_preproc_aninhado.py`. Opcao de biblioteca: nao esta ligada ao pipeline nem ao CLI,
e nao muda nenhum resultado padrao.

## O que e'

`pipeline.compare_pipelines` (nucleo, nao alterado) avalia 8 sequencias de pre-processamento para PLS-DA e, para
cada uma, escolhe o numero de variaveis latentes (VL) pela mesma validacao cruzada (CV) cujo numero reporta. O
leitor depois escolhe o melhor preset da tabela. O numero do vencedor e' o maximo de 8 x `max_lv` estimativas
ruidosas e e' otimista: vies de selecao (Varma & Simon, *BMC Bioinformatics* 7:91, 2006; Cawley & Talbot,
*JMLR* 11:2079-2107, 2010).

Este modulo mede a PROCEDURA inteira ("escolher preset e n de VL por CV e ajustar"):

1. CV externa agrupada: `GroupKFold` (regressao) ou `StableStratifiedGroupKFold` do Guaraci (classificacao:
   estratificada, agrupada e com particao estavel entre versoes do scikit-learn).
2. Em cada dobra externa, CV interna agrupada feita so' com o treino da dobra. Para cada preset e cada
   n de VL = 1..`max_vl`, calcula o erro quadratico medio em cada dobra interna (em y; na classificacao, na
   codificacao 0/1 das classes) e tira a media entre dobras (a mesma regra do `GridSearchCV` com
   `neg_mean_squared_error`). Escolhe o menor. Empate exato: o primeiro na ordem (preset na ordem do dict,
   n de VL crescente). Candidato que falha numericamente em alguma dobra e' descartado.
3. O par escolhido e' reajustado no treino da dobra externa e prediz a dobra externa uma unica vez.
4. O pre-processamento e' ajustado so' no treino de cada ajuste (passos sklearn num `Pipeline`).

Saidas (`ResultadoComparacaoAninhada`):

* `metricas_aninhadas`: RMSE e Q2 (= 1 - PRESS/SS em torno da media global, igual ao `r2_score` das
  predicoes externas) e, na classificacao, acuracia e acuracia balanceada; Q2/RMSE da classificacao sao sobre
  a codificacao 0/1.
* `escolhas` por dobra externa (preset, n de VL, erro interno) e `frequencia_presets`.
* `tabela_otimista_nao_aninhada` e `melhor_otimista`, rotulados como OTIMISTAS: para cada preset, o n de VL de
  menor PRESS na propria CV externa (regra de `compare_pipelines`), e o melhor preset dessa tabela.

Modelos: regressao com `PLSRegression(scale=False)`; classificacao com PLS-DA (`PLSRegression(scale=False)`
sobre a codificacao 0/1 das classes presentes no treino; classe = argmax).

Presets padrao (`presets_padrao(sg_janela=25, sg_ordem=2, sg_derivada=1)`, mesmos padroes do `Config`):
MC, Autoescala, SNV + MC, MSC + MC, SG + MC, SG -> SNV + MC, SNV -> SG + MC, MSC -> SG + MC. Os parametros do
SG sao explicitos; o SG por trechos do eixo (`segmentos`) nao e' usado aqui.

Sem `grupos`: cada amostra vira um grupo e sai um `UserWarning` (tambem em `avisos`).

## Como foi conferido

**Referencia independente da orquestracao**: scikit-learn 1.10 `GridSearchCV` (um `Pipeline` com o passo de
pre-processamento como parametro e `n_components` na grade, um dict por preset para fixar a ordem de
desempate) dentro de `cross_validate(return_estimator=True)` e `cross_val_predict`, com o mesmo divisor
externo, o mesmo divisor interno (passado como `cv` do `GridSearchCV`) e os mesmos grupos (`params={"groups": g}`).

* Regressao (18 grupos x 3 replicas, p = 60, 4 dobras externas, 3 internas, `max_vl` = 4): mesmas dobras,
  mesmas escolhas nas 4 dobras (SG + MC/2, SG + MC/2, MC/3, SG + MC/2), mesmo erro interno (rtol 1e-10),
  predicoes externas iguais a < 1e-10, Q2 igual a < 1e-12.
* Classificacao (24 grupos x 2 replicas, 3 classes, p = 50; PLS-DA de referencia escrito no teste com
  `ClassifierMixin` e scorer -MSE da codificacao 0/1): mesmas escolhas (Autoescala/2, MSC + MC/2,
  Autoescala/2, MC/2), saidas continuas iguais a < 1e-10 por dobra, rotulos preditos identicos, acuracia
  balanceada igual.

Isso confere que nada da dobra externa entra na escolha, que a regra de selecao e desempate e' a declarada e que
o resultado e' o mesmo de uma montagem padrao do scikit-learn. Nao confere SNV/MSC/SG nem o PLS em si: sao os
mesmos objetos nas duas pontas (ja conferidos em outros testes do projeto).

**Teste de vies (y sem relacao com X)**, regressao, y aleatorio por grupo:

| cenario | Q2 aninhado: media (min, max) | Q2 otimista (melhor preset): media (min, max) |
|---|---|---|
| teste, 8 repeticoes, 16 grupos x 2, p = 40, `max_vl` = 3, 4/3 dobras | -0.466 (-0.782, -0.149) | -0.156 (-0.413, 0.017) |
| fora do teste, 20 repeticoes, 20 grupos x 2, p = 60, `max_vl` = 5, 5/4 dobras | -0.452 (-1.86, 0.043) | -0.072 (-0.267, 0.258) |

No segundo cenario o otimista ficou acima do aninhado em 19 de 20 repeticoes. Na classificacao com 2 classes
aleatorias por grupo (mesmo cenario, 20 repeticoes) a acuracia balanceada aninhada teve media 0.483
(0.298 a 0.636), no nivel do acaso (0.5), e o maior valor da tabela nao aninhada teve media 0.613 (0.45 a 0.75),
acima da aninhada em 19 de 20.

## Limites honestos

* O Q2 aninhado sob y aleatorio fica ABAIXO de zero (nao em zero): a grade nao tem um modelo "sem VL"
  (so' a media), entao a procedura sempre ajusta pelo menos 1 VL ao ruido. Q2 <= 0 deve ser lido como
  "sem poder preditivo demonstrado".
* Com poucos grupos por dobra a estimativa aninhada e' muito variavel (no cenario acima, de -1.86 a 0.04
  sem sinal nenhum). Ela e' honesta quanto ao vies, nao precisa.
* Q2 da classificacao sobre a codificacao 0/1 pode ser dominado por uma dobra em que o modelo escolhido
  extrapola (no caso do teste: acuracia 0.75 com Q2 de -1.22, por uma dobra com saidas ate' 5.4). Para
  classificacao, leia primeiro a acuracia balanceada.
* O criterio interno e' a media do MSE entre dobras internas; a tabela otimista usa o PRESS agregado.
  Com dobras de tamanhos diferentes os dois podem ordenar candidatos de modo levemente diferente.
* Classe ausente do treino de uma dobra: nao e' prevista naquela dobra (coluna 0 na codificacao).
* Custo: (dobras externas x dobras internas + dobras externas) x n de presets ajustes de pre-processamento e
  `max_vl` vezes isso em PLS. Comece com `max_vl` pequeno.
* `GroupKFold` sem embaralhamento: `seed` so' afeta a classificacao (ou os divisores passados).
* A frequencia de escolha de presets mostra a instabilidade da escolha; ela NAO e' uma probabilidade de o
  preset ser o melhor.

## O que NAO foi conferido

* Nenhum oraculo em outro pacote (R caret/pls, MATLAB): a referencia e' o scikit-learn montado de forma
  independente. Os passos de pre-processamento sao compartilhados com a referencia.
* Nao ha' comparacao com `compare_pipelines` numero a numero (as regras de escolha diferem de proposito:
  ele usa Q2 agregado e dobras passadas pelo pipeline).
* SG por trechos de eixo com faixas excluidas, presets customizados com passos que dependem de y
  (ex.: OSC) e dados com valores ausentes nao foram testados.
