# OPLS para regressão, RPD/RPIQ e número de VL por parcimônia (`guaraci.opls_regressao`)

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

> Opção de biblioteca. Não está ligada ao pipeline, ao CLI nem à interface; nenhum resultado padrão do
> Guaraci muda por causa deste módulo. Fecha três itens do ROADMAP ("Técnicas e métricas"): OPLS para
> regressão, RPIQ junto de RPD e RMSEP, e número de VL da regressão por parcimônia.

## OPLS para regressão (`OPLSRegressao`)

Trygg & Wold (2002, *J. Chemometrics* 16:119-128, DOI 10.1002/cem.695), para `y` de uma coluna: remove de
X centrado (ou autoescalado, `escala=True`) `n_ortogonais` componentes cujos escores são ortogonais a `y` e
ajusta um componente preditivo no X filtrado. `transform` devolve os escores (preditivo e ortogonais) de
amostras novas; `r2x_ortogonal_` e `r2x_preditivo_` dão a fração da variação de X em cada parte.

**O OPLS não prevê melhor que o PLS.** Com `y` de uma coluna, as predições do OPLS com `k` componentes
ortogonais são idênticas às do PLS1 com `k + 1` VL (Trygg & Wold 2002, seção 3; conferido abaixo). O ganho
é de interpretação: separar a variação de X ligada a `y` da variação sistemática que não tem relação com
`y` (linha de base, espalhamento). Escolha o total de VL pela validação, como no PLS.

Não feito: O2PLS (Y multivariado), escolha automática de `n_ortogonais`, S-plot para regressão.

## RPD e RPIQ (`metricas_rpd_rpiq`)

- `RMSEP = sqrt(média((y - ŷ)²))`, `RPD = DP(y_ref, ddof=1) / RMSEP`, `RPIQ = (Q3 - Q1)(y_ref) / RMSEP`
  (Bellon-Maurel et al. 2010, *TrAC* 29:1073-1081, DOI 10.1016/j.trac.2010.05.006).
- Quartis pela regra linear do numpy, que é a regra padrão do R (`quantile(type = 7)`).
- Alguns autores usam SEP (desvio-padrão dos resíduos, corrigido do viés) no lugar do RMSEP. Aqui é o RMSEP;
  `vies` e `sep` também saem no resultado.
- Limiares como "RPD > 3 é bom" não são universais: dependem da faixa de `y` e do uso. A função devolve os
  números, sem veredito. O RPIQ existe porque o RPD supõe `y` aproximadamente normal.

## Número de VL por parcimônia (`predicoes_cv_por_vl`, `escolher_vl_parcimonia`)

`predicoes_cv_por_vl` gera as predições de CV de PLS (`scale=False`) para 0 a `max_vl` VL; a coluna 0 é a
média de `y` no treino da dobra. As dobras são agrupadas (GroupKFold) quando há grupos; sem grupos sai um
aviso. `escolher_vl_parcimonia` aplica uma de três regras e devolve também o mínimo global (`n_vl_minimo`),
que é o critério de hoje:

| regra | o que faz | de onde vem |
|---|---|---|
| `um_sigma` | menor `a` com `RMSECV(a) − EP(a) < RMSECV(melhor)`, EP = DP dos resíduos / √n | `pls::selectNcomp(method = "onesigma")` |
| `aleatorizacao` | menor `a` cujo p-valor contra o melhor passa de `alpha` (sorteio de sinais da diferença de quadrados) | van der Voet (1994, *Chemom. Intell. Lab. Syst.* 25:313); `selectNcomp(method = "randomization")` |
| `wold` | primeiro `a` em que PRESS(a+1)/PRESS(a) ≥ 0,95 | critério R de Wold (sem referência de software) |

**Com grupos de réplicas**, a unidade independente é o grupo: o EP de `um_sigma` e o sorteio de sinais da
aleatorização usam o resíduo médio (ou a diferença média) de cada grupo. Isso é adaptação deste módulo; sem
grupos, o resultado é o do pacote pls.

## Como foi conferido

| o quê | referência | resultado |
|---|---|---|
| pesos, cargas e escores ortogonais, X filtrado (4 casos, com e sem autoescala, p > n) | pyopls 20.3.post1 | diferença ≤ 1e-8 (a menos do sinal) |
| predição do OPLS com `k` ortogonais | `sklearn` `PLSRegression(scale=False)` com `k + 1` VL | ≤ 1e-8 |
| predições de CV por VL (5 casos, segmentos fixos) | R pls 2.8.3, `plsr(method = "kernelpls")` | ≤ 6e-13 |
| quartis, IQR, DP, RPD, RPIQ | R 4.3.3 `quantile(type = 7)`, `IQR`, `sd` | ≤ 1e-10 |
| escolha `um_sigma` (5 casos; escolhas 0, 2, 2, 3, 4) | `selectNcomp(method = "onesigma")` | igual nos 5 |
| p-valores e escolha da aleatorização (5 casos) | `selectNcomp(method = "randomization")` e `randomiz.test` com 200 000 permutações | p-valores dentro do erro de Monte Carlo; escolha igual nos 5 |

Fixtures: `tests/oraculos_metodos/oraculo_opls_pyopls.json` (gerado por `gen_oraculo_opls_pyopls.py`) e
`oraculo_opls_regressao_r.json` (gerado por `gen_oraculo_opls_regressao.R`). Os testes rodam sem pyopls e
sem R.

## Diferenças e o que não foi conferido

- **0 componentes:** o pls calcula o erro do modelo só com a média por leave-one-out, em qualquer esquema de
  CV. Aqui é a média do treino de cada dobra, coerente com a CV agrupada. Por isso o RMSECV com 0 VL e o
  p-valor de 0 VL contra o melhor diferem do pls; a escolha coincidiu nos 5 casos.
- A versão com grupos de `um_sigma` e da aleatorização não tem referência externa.
- O critério de Wold não tem referência de software; o teste confere só a aritmética.
- Escolher VL por qualquer regra nesta curva ainda usa a mesma CV que mede o erro: o RMSECV do escolhido
  continua otimista. Para uma estimativa honesta, use teste externo ou CV aninhada.
- Referências citadas de memória; DOIs não reconferidos nesta sessão (Crossref bloqueado).
