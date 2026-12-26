# Método: PLS local kNN-LWPLSR (`guaraci.pls_local`)

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

## O que é

Regressão PLS **local**: para cada amostra nova, em vez de um único modelo PLS para toda a calibração,
ajusta-se um PLS só com as *k* amostras de calibração mais parecidas com ela, ponderadas pela distância.
Serve para relações não lineares ou heterogêneas (vários "sub-regimes" na calibração) que um PLS global
aproxima mal. É a estratégia kNN-LWPLSR de Lesnoff, Metz & Roger (2020).

Passos, para cada amostra nova *x* (`PLSLocal.predict`):

1. **Distância** de *x* a cada amostra de calibração: euclidiana ou de Mahalanobis, nos dados X brutos
   (`n_vl_global=0`) ou nos scores de um PLS **global** com `n_vl_global` variáveis latentes. A Mahalanobis
   usa a covariância dos scores com divisor *n* (como o `rchemo`).
2. **Vizinhos:** as `n_vizinhos` (*k*) amostras mais próximas.
3. **Pesos** (`wdist` do `rchemo`): `w = exp(-d / (h·mad(d)))` se `d < mediana(d) + cri·mad(d)`, senão 0;
   depois `w / max(w)` e piso de 1e-5. `h` pequeno concentra o peso nos vizinhos mais próximos;
   `h = cri = inf` dá pesos uniformes.
4. **PLS ponderado** (algoritmo kernel, centrado pelas médias ponderadas) com `n_vl` variáveis latentes,
   ajustado só nos *k* vizinhos.
5. **Predição** de *x* por esse modelo local. Com resposta única e todos os vizinhos com o mesmo *y*,
   a predição é esse *y*.

`selecionar_pls_local` escolhe (*k*, `n_vl`) pelo menor RMSECV numa validação cruzada **agrupada**
(`GroupKFold` com os grupos de réplicas). Em cada dobra, o PLS global da distância, os vizinhos e os modelos
locais vêm **só do treino** daquela dobra. Sem `grupos` usa `KFold` e emite um aviso. O resultado traz
também o RMSECV do PLS global com as mesmas dobras, para comparação.

## Referência

- M. Lesnoff, M. Metz, J.-M. Roger. *Comparison of locally weighted PLS strategies for regression and
  discrimination on agronomic NIR data.* J. Chemometrics 34 (2020) e3209.
  <https://doi.org/10.1002/cem.3209>. Título, autores e DOI foram copiados de `man/lwplsr.Rd` do pacote
  `rchemo`. O artigo não foi lido aqui e o DOI não foi conferido no Crossref (bloqueado nesta rede).
- Implementação de referência: `lwplsr` do pacote R `rchemo` 0.1-4 (dos mesmos autores; espelho
  <https://github.com/cran/rchemo>).

## Como foi conferido

| O quê | Contra o quê | Maior diferença |
|---|---|---|
| vizinhos, distâncias, pesos e predições (todas as `n_vl` pedidas) em 9 conjuntos sintéticos | `rchemo::lwplsr` 0.1-4 (R 4.3.3, FNN 1.1.4), arquivos do pacote lidos com `source()` | vizinhos idênticos; ≈ 9e-13 nas predições (o teste exige ≤ 1e-8) |
| *k = n*, `h = cri = inf` (pesos 1) | `sklearn.cross_decomposition.PLSRegression(scale=False)` | ≤ 1e-10 (teste) |
| PLS ponderado | NIPALS escrito de outro jeito no teste (dados centrados × √w) | ≤ 1e-10 (teste) |

Os nove conjuntos do fixture (`tests/oraculos_metodos/oraculo_pls_local.json`, gerado por
`gen_oraculo_pls_local.R`) cobrem: distância euclidiana e de Mahalanobis, em X bruto e nos scores; *h*
pequeno (vizinhos cortados com peso 1e-5); *k = n*; *k = 1*; PLS2 (duas respostas); *p > n*; e *y* discreto
com vizinhanças de *y* constante. Os dados do fixture têm 4 casas decimais para caberem exatos no JSON.

**Selecionar por CV agrupada (sem referência externa).** O teste confere que cada predição de uma dobra é a
de um `PLSLocal` ajustado só no treino daquela dobra, que as réplicas de um grupo caem na mesma dobra e que
nenhum vizinho de uma amostra de teste é do mesmo grupo. Num cenário não linear simulado (50 amostras
× 3 réplicas, 40 variáveis, `GroupKFold` com 5 dobras, semente 0):

| Validação | PLS local (melhor *k*, `n_vl`) | PLS global (melhor `n_vl`) |
|---|---|---|
| agrupada (GroupKFold) | **0,2256** (*k* = 15, `n_vl` = 1) | 0,5485 (`n_vl` = 2) |
| sem grupos (KFold) | 0,0781 | 0,5225 |

Sem agrupar, o RMSECV do PLS local cai para um terço: o vizinho mais próximo passa a ser a própria réplica.
É o vazamento que a validação agrupada evita. Esses números valem para **um** cenário simulado. Não garantem
que o PLS local supere o global em outros dados.

## Limites honestos

- **Degeneração:** se um componente do PLS local tiver variância ponderada nula (por exemplo, `n_vl` ≥
  número efetivo de vizinhos), o `rchemo` devolve NaN. Aqui o componente e os seguintes são ignorados, e a
  predição fica a do último componente válido. Os casos do fixture não exercitam essa diferença.
- **Empates de distância:** são desfeitos pela ordem na calibração. O FNN do R pode desempatar de outro
  jeito, mas com dados contínuos não há empates.
- **Custo:** um PLS por amostra nova, ou seja, `O(m · k · p · n_vl)`, além da distância a todas as *n*
  amostras. A seleção multiplica esse custo pelo número de dobras e pelo tamanho da grade de *k*.
- **Escolha de hiperparâmetros:** `h`, `cri`, `n_vl_global` e a métrica não são escolhidos pela seleção;
  ficam fixos (os padrões `h = 2`, `cri = 4` e `n_vl_global = 5` são escolhas razoáveis, não ótimos gerais).
  O RMSECV mínimo da grade é otimista como estimativa de erro de predição, porque a mesma CV escolhe e
  avalia. Para um erro honesto, use um conjunto de teste externo ou uma CV aninhada.

## O que NÃO foi conferido

- A seleção (*k*, `n_vl`) por CV agrupada não foi comparada com nenhuma referência externa. O `gridcv` do
  `rchemo` não aceita grupos.
- O pacote `resemble` (`mbl`) não foi usado: a regressão local dele não pondera o PLS pelos pesos de
  distância da mesma forma, então não seria uma comparação equivalente.
- O artigo de 2020 não foi lido nem reproduzido; a conferência é contra o pacote dos autores.
- Não implementado: discriminação (`lwplsrda`, `lwplsprobda`), agregação de modelos (`lwplsr_agg`) e
  escalonamento de X/Y dentro do modelo local.

O módulo é uma opção de biblioteca: não está ligado ao pipeline nem ao CLI e não muda nenhum resultado padrão.
