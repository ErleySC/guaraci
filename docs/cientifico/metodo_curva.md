# Curva de calibração univariada e adição de padrão

**Público:** quem usa a tela [3.8] ou `guaraci curva`, e quem revisa a conta. **Estado:** manual.

## O que é calculado

| item | como | onde |
|---|---|---|
| reta `sinal = a + b·x` | mínimos quadrados; peso opcional 1, 1/x ou 1/x² | `curva_univariada.ajustar_reta` |
| concentração de uma amostra | regressão inversa `x0 = (y0 − a)/b` | `estimar_amostra` |
| erro de `x0` | `s/abs(b) · raiz(1/(m·w0) + 1/Σw + (y0 − ȳ)²/(b²·Sxx))`, fórmula aproximada de Miller & Miller, *Statistics and Chemometrics for Analytical Chemistry* | idem |
| adição de padrão | `x_E = a/b`; erro `s/b · raiz(1/n + ȳ²/(b²·Sxx))`, mais a parcela do branco descontado | `adicao_padrao` |
| LOD e LOQ | `3,3·σ/b` e `10·σ/b` (definição do guia ICH Q2); σ = desvio residual ou dos brancos; com os dois, o maior | `limites` |
| linearidade | teste de falta de ajuste (Draper & Smith, *Applied Regression Analysis*) | `falta_de_ajuste` |

A unidade da conta é uma preparação independente. Releituras marcadas com a mesma `preparo` viram a média.
Sem a coluna `preparo`, cada linha conta como preparação independente: releituras não marcadas deixam os
intervalos estreitos demais.

## O que o programa recusa

Menos de 3 concentrações; inclinação que não se distingue de zero; peso 1/x ou 1/x² com padrão em zero;
adição de padrão em que o sinal cai; CSV com valor não numérico (a linha é informada).

## O que o programa marca no resultado

`abaixo do LOD` (o número não é mostrado no texto), `abaixo do LOQ`, `FORA da faixa dos padrões` e
`NÃO CONFIÁVEL` quando a reta é reprovada na falta de ajuste.

## Como foi conferido

`tests/test_curva_univariada.py` compara com o R: `lm`/`anova` (coeficientes, erros, falta de ajuste),
`chemCal::inverse.predict` (regressão inversa, com e sem peso) e `investr::invest` (adição de padrão sem
branco). O R só é usado para gerar `tests/oraculos_r/oraculo_curva.json`; não é dependência. Uma simulação
com o modelo correto mede a cobertura do intervalo de 95 % (entre 93,5 % e 96,5 %).

Não têm referência externa: a parcela do branco no erro da adição de padrão, o peso da amostra `w0` quando
há peso (avaliado na concentração estimada, nunca abaixo do menor padrão; conferido contra o R só para este
caso de amostra dentro da faixa) e os avisos (dispersão que cresce, amostra dispersa), que são regras práticas
do programa e não testes estatísticos.

## Limites

- Só reta, um sinal por leitura. Não ajusta curva quadrática nem escolhe faixa sozinho.
- Sem réplica de preparação, a linearidade não é testada; R² alto não a demonstra.
- Não corrige deriva, interferência espectral nem efeito de matriz. A adição de padrão só compensa efeito
  proporcional, e exige branco correto.
- Os intervalos supõem erro só no sinal, resíduos normais e a variância escolhida pelo peso. Erro dos padrões,
  da diluição e do preparo da amostra original não entra.
- O LOD não considera a incerteza da inclinação nem do intercepto.
- Validado só com dados sintéticos; falta um conjunto real com valor de referência.
