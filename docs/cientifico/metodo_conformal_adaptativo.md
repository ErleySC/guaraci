# Predicao conformal adaptativa agrupada (`conformal_adaptativo`)

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Modulo de biblioteca: `src/guaraci/conformal_adaptativo.py`. Nao esta ligado ao pipeline nem ao CLI e nao muda
nenhum resultado existente. Testes: `tests/test_conformal_adaptativo.py`; fixture:
`tests/oraculos_metodos/oraculo_conformal_adaptativo.json` (gerador `gen_oraculo_conformal_adaptativo.py`).

## O que e'

`conformal.conformal_margin_regression` da' a mesma margem `yhat +- q` para toda amostra. Este modulo traz tres
variantes adaptativas, todas com a regra do Guaraci: replicas da mesma amostra fisica nao sao permutaveis; a unidade
permutavel e' o GRUPO, e o `n` da garantia (`achievable_alpha(n)`, `k = ceil((n+1)(1-alpha))`) e' o numero de grupos.
Alpha inalcancavel devolve `alcancavel=False` e limites `nan`.

| Funcao/classe | Metodo | Escore por grupo | Garantia (grupos permutaveis) |
|---|---|---|---|
| `ConformalRegressaoNormalizada` | split conformal normalizado; Mondrian por faixa de `yhat` opcional | max das replicas de `|y-yhat|/(sigma+beta)`; faixa do grupo = faixa da media de `yhat` | todas as replicas do grupo novo cobertas com prob. >= 1-alpha (por faixa, no Mondrian) |
| `DificuldadeKnnResiduos` | `sigma(x)` = media dos residuos absolutos fora-da-dobra (GroupKFold no TREINO) dos k vizinhos | -- | nao afeta a validade, so' a forma do intervalo |
| `ConformalMondrianClasse` | LAC `1 - p(classe verdadeira)`, um limiar por classe | max das replicas | por classe: >= 1-alpha; `alcancavel` por classe |
| `cv_plus_agrupado` | CV+ / jackknife+ com dobras agrupadas | `R_g = max_j |y_j - yhat_-k(g)(x_j)|` | **1-2alpha** (nao 1-alpha), mais termo de amostra finita para K < n |

Definicoes exatas:

* Normalizado: intervalo `yhat +- q * (sigma + beta)`, `q` = k-esimo menor escore de grupo da faixa.
  `sigma` deve vir de um modelo ajustado SEM o conjunto de calibracao (o `DificuldadeKnnResiduos` usa so' o treino).
  Sem `sigma` o metodo coincide com `conformal_margin_regression(groups=...)` (testado, diferenca 0).
* CV+: para x novo, `superior = k-esimo menor de {yhat_-k(g)(x) + R_g}` e
  `inferior = (n+1-k)-esimo menor de {yhat_-k(g)(x) - R_g}` (= `floor(alpha(n+1))` em aritmetica exata), n = grupos.
  Toda replica do grupo g fica na mesma dobra (GroupKFold); um divisor `cv` que separe replicas e' recusado.
* Mondrian por classe: classe sem grupos suficientes fica em `classes_sem_garantia` e fora dos conjuntos (nao e'
  aceita nem rejeitada com garantia). O crepes, nesse caso, inclui sempre a classe.

## Referencias

* Papadopoulos H., Gammerman A. & Vovk V. (2008). Normalized nonconformity measures for regression conformal
  prediction. Proc. IASTED Int. Conf. on Artificial Intelligence and Applications, 64-69.
* Lei J., G'Sell M., Rinaldo A., Tibshirani R. J. & Wasserman L. (2018). Distribution-free predictive inference for
  regression. J. Am. Stat. Assoc. 113:1094-1111 (secao sobre a versao "locally weighted").
* Vovk V., Gammerman A. & Shafer G. (2005). Algorithmic Learning in a Random World. Springer (conformal Mondrian).
* Sadinle M., Lei J. & Wasserman L. (2019). J. Am. Stat. Assoc. 114:223-234 (escore LAC).
* Barber R. F., Candes E. J., Ramdas A. & Tibshirani R. J. (2021). Predictive inference with the jackknife+.
  Ann. Statist. 49(1):486-507 (jackknife+ e CV+; garantia 1-2alpha).

Paginas, teoremas e titulos foram citados de memoria e NAO foram reconferidos no texto original nesta rodada.

## Como foi conferido

### Contra referencia independente (sem grupos: cada amostra e' o seu grupo)

| Caso | Referencia | Entradas | Maior diferenca |
|---|---|---|---|
| Normalizado, 1 faixa (n=100, 57) | crepes 0.9.1 `ConformalRegressor.fit(residuos, sigmas=sigma+beta)` | 25 intervalos cada | 0 (identico em ponto flutuante) |
| Normalizado + Mondrian por faixa (n=150, 3 faixas; n=80, 2 faixas) | crepes 0.9.1, `bins=np.digitize(yhat, limites)` | 25 intervalos cada | 0 |
| Mondrian por classe, 3 classes (n=150, 90) | crepes 0.9.1 `ConformalClassifier` com `bins=y` (como `WrapClassifier(class_cond=True)`), `smoothing=False` | 40 x 3 inclusoes cada | 0 discordancias |
| CV+ (K=5, n=60; jackknife+ n=33; K=4, n=45), Ridge | MAPIE 1.6.0 `CrossConformalRegressor(method="plus")` com as mesmas dobras (`PredefinedSplit`) | 15 intervalos cada | 0 |

Tolerancia exigida nos testes: 1e-12 (crepes) e 1e-10 (MAPIE); a diferenca observada foi zero.

**Definicao do quantil.** Guaraci usa `k = ceil((n+1)(1-alpha))` (reusa `conformal.conformal_threshold`).
MAPIE usa `np.quantile(..., ceil((1-alpha)(n+1))/n, method="lower")`, que da' o mesmo k; o limite inferior do CV+
vem de `reverse=True`, que da' o `(n+1-k)`-esimo menor -- mesmo do Guaraci. O crepes ordena os escores em ordem
decrescente e usa o indice `int((1-confidence)*(n+1)) - 1`; em aritmetica exata da' o mesmo k, mas como
`1 - 0.9 = 0.09999999999999998` em ponto flutuante, quando `alpha(n+1)` e' inteiro (alpha=0.1 com n=9, 19, 29...;
alpha=0.2 com n=4, 9, 14...) o crepes usa **k+1** (intervalo mais largo, ainda valido). Varrendo n=1..400 e
alpha em {0.01, 0.05, 0.1, 0.2, 0.25, 0.3}: 120 discordancias, todas desse tipo, todas com o k do Guaraci igual ao
k exato (calculado com `fractions.Fraction`); a lista esta no JSON (`fronteira_quantil`). Para alpha=0.05 o erro de
ponto flutuante vai no outro sentido e nao aparece. Os casos do oraculo evitam essa fronteira. No classificador o
crepes inclui a classe quando o p-valor (sem suavizacao) `>= 1-confidence`, que e' equivalente a `escore <= q`
fora da mesma fronteira.

### Com grupos: simulacao de cobertura (nao ha' referencia externa)

Nem crepes nem MAPIE colapsam replicas no maximo do grupo (o MAPIE aceita `groups` para as dobras, mas conta cada
espectro como uma unidade no quantil). Dados simulados (`dados_agrupados`): 3 replicas por grupo com efeito de
grupo `u_g ~ N(0,1)` e ruido de replica 0,3 (correlacao entre replicas ~0,9), ruido heteroscedastico
`0,3 + |x1|`, alpha = 0,1, 300 repeticoes. "Cobertura de grupo" = fracao de grupos novos com TODAS as replicas
dentro do intervalo; "por espectro" = fracao de espectros. EP = erro-padrao de Monte Carlo.

| Simulacao | Versao | Cobertura de grupo (EP) | Cobertura por espectro |
|---|---|---|---|
| Normalizado split (30 grupos treino, 30 calibracao, kNN) | agrupada (max, n=30) | 0,896 (0,004) | 0,929 |
| | por espectro (n=90) | 0,847 (0,004) | 0,893 |
| CV+ (20 grupos, K=5, kNN k=3) | GroupKFold + max por grupo | 0,938 (0,004) | 0,957 |
| | KFold por espectro (CV+ ingenuo) | 0,650 (0,007) | 0,737 |
| Mondrian por classe (25 grupos/classe, 3 classes) | agrupada | 0,921 / 0,921 / 0,931 por classe | 0,948 |
| | por espectro | 0,862 / 0,861 / 0,864 por classe | 0,900 |

Leitura:

* A versao agrupada cobre o nominal. O valor esperado exato da cobertura de grupo no split e' `k/(n+1) = 28/31 =
  0,903`; o 0,896 desta semente esta' a 2 EP disso. Tres sementes extras com 600 repeticoes cada (no JSON,
  `normalizado_sementes_extra`) deram 0,907, 0,905 e 0,907.
* A versao por espectro (sem vazamento: treino/calibracao/teste separados por grupo) acerta a cobertura POR ESPECTRO
  (~0,90), mas subcobre a unidade fisica: 0,85 contra 0,90 para cobrir as 3 replicas de uma amostra nova.
* No CV+ o efeito e' muito maior porque a dobra por espectro deixa a replica irma no treino: o residuo
  fora-da-dobra fica otimista e a cobertura cai para 0,74 por espectro e 0,65 por grupo -- abaixo ate' da
  garantia fraca 1-2alpha = 0,8. Com dobras agrupadas a cobertura (0,94) ficou acima de 1-alpha neste cenario; a
  teoria so' garante 1-2alpha.

Os testes rodam versoes menores (100-150 repeticoes) com criterio de 3 EP.

## Limites honestos

* A garantia vale sob permutabilidade dos GRUPOS (amostras fisicas) entre calibracao e uso. Lotes, dias ou
  instrumentos diferentes violam isso; nenhuma das variantes corrige deriva.
* Cobertura e' MARGINAL (no Mondrian, marginal dentro da faixa/classe), nao condicional a cada x. O escore
  normalizado melhora a adaptacao, mas nao a garante: se `sigma` for ruim, o intervalo continua valido e fica so'
  mal distribuido.
* Escore do grupo = maximo das replicas: cobre todas as replicas ao mesmo tempo e e' conservador por espectro
  (0,93-0,96 por espectro para 0,90 nominal nas simulacoes). Uma variante por espectro com massa 1/n_g por grupo
  (como `conformal_threshold_agrupado`) daria intervalos menores com garantia so' por espectro; nao foi feita.
* Mondrian divide os grupos: cada faixa/classe precisa de n >= (1-alpha)/alpha grupos (9 para alpha=0,1; 19 para
  0,05). Faixas sao fixadas por cortes do TREINO (`limites_bins_por_quantis`); cortes tirados da calibracao
  tornam a permutabilidade so' aproximada.
* CV+: garantia teorica 1-2alpha; o teorema para K dobras supoe dobras de tamanho igual, o que GroupKFold so'
  aproxima quando o numero de grupos nao e' multiplo de K.
* `DificuldadeKnnResiduos` usa distancia euclidiana no espaco dado; em espectros brutos de alta dimensao e' melhor
  passar scores de um PLS/PCA ajustado no treino.

## O que NAO foi conferido / nao foi feito

* Nenhuma referencia externa para a versao COM grupos (so' simulacao).
* `sigma` por alavancagem/distancia no espaco de scores PLS nao foi implementado (so' kNN de residuos).
* Os p-valores suavizados do crepes, `ConformalPredictiveSystem` e o `DifficultyEstimator` do crepes nao foram
  comparados (aqui `sigma` e' entrada; so' a parte conformal foi comparada).
* Conjuntos adaptativos de classificacao (APS/RAPS) e CV+ para classificacao nao foram feitos.
* O escore de classificacao foi comparado com probabilidades sinteticas; nao com a `Y_norm` do PLS-DA do Guaraci.
