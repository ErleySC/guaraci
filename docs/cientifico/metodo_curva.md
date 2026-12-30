# Curva de calibração univariada e adição de padrão

**Público:** quem usa a tela [3.8] ou `guaraci curva`, e quem revisa a conta. **Estado:** manual.

## O que é calculado

| item | como | onde |
|---|---|---|
| reta `sinal = a + b·x` | mínimos quadrados; peso opcional 1, 1/x ou 1/x² | `curva_univariada.ajustar_reta` |
| concentração de uma amostra | regressão inversa `x0 = (y0 − a)/b` | `estimar_amostra` |
| erro de `x0` | `s/abs(b) · raiz(1/(m·w0) + 1/Σw + (y0 − ȳ)²/(b²·Sxx))`, fórmula aproximada de Miller & Miller, *Statistics and Chemometrics for Analytical Chemistry* | idem |
| adição de padrão | `x_E = a/b`; intervalo por inversão (Fieller): os `x` em que `(a − x·b)² = t²·[s²·(1/n + (x̄+x)²/Sxx) + s_br²/n_br]`; `ep` é o erro linearizado | `adicao_padrao` |
| LOD e LOQ | `3,3·σ/b` e `10·σ/b` (definição do guia ICH Q2); σ = desvio residual ou dos brancos; com os dois, o maior | `limites` |
| linearidade | teste de falta de ajuste (Draper & Smith, *Applied Regression Analysis*), que exige réplica, e teste de Mandel (termo em x²), que não exige | `falta_de_ajuste`, `teste_curvatura` |
| ponto que destoa | maior resíduo estudentizado externo, com correção de Bonferroni; só avisa (p < 0,01), nada é removido. Sem peso e com dispersão que cresce, o aviso manda testar 1/x antes (a dispersão sozinha o produz) | `ponto_suspeito` |
| preparações da amostra | teste F da dispersão delas contra o ruído da curva (1 %) | `preparacoes_discordam` |

A unidade da conta é uma preparação independente. Releituras marcadas com a mesma `preparo` viram a média.
Sem a coluna `preparo`, cada linha conta como preparação independente: releituras não marcadas deixam os
intervalos estreitos demais.

Na adição de padrão o intervalo é assimétrico. Com o intervalo simétrico `x_E ± t·ep`, que alguns livros usam, a
cobertura total fica perto de 95 %, mas o valor verdadeiro escapa mais por cima do que por baixo (na simulação,
3 a 5,5 % contra 0,6 a 2 %, conforme o ruído): o limite superior sai baixo, o lado errado quando se compara com
um máximo permitido. A inversão erra por igual dos dois lados e reproduz o exemplo publicado abaixo.

Com 2 ou mais brancos, `s_br²/n_br` é a variância da média deles e o `t` usa os graus de liberdade efetivos de
Welch-Satterthwaite (guia GUM, JCGM 100, anexo G). Com um branco só, essa parcela não entra, e o programa avisa.

## O que o programa recusa

Menos de 3 concentrações; inclinação que não se distingue de zero; peso 1/x ou 1/x² com padrão em zero;
adição de padrão em que o sinal cai; CSV com valor não numérico (a linha é informada).

## O que o programa marca no resultado

`abaixo do LOD` (o número não é mostrado no texto), `abaixo do LOQ`, `FORA da faixa dos padrões`, `NÃO CONFIÁVEL
(reta reprovada)` quando a falta de ajuste dá p < 0,05 ou o teste de Mandel p < 0,01, e `NÃO CONFIÁVEL (preparações
discordam)`.

Há avisos para: menos de 5 concentrações, falta de réplica, inclinação mal determinada, dispersão que cresce com a
concentração, pontos exatamente na reta (nesse caso o LOD pelo resíduo não é calculado), estimativa acima de 5 vezes
a maior adição e resultado negativo além do erro.

## Como foi conferido

`tests/test_curva_univariada.py` compara com o R: `lm`/`anova` (coeficientes, erros, falta de ajuste),
`chemCal::inverse.predict` (regressão inversa, com e sem peso) e `investr::invest` (adição de padrão sem
branco, erro e intervalo). O R só é usado para gerar `tests/oraculos_r/oraculo_curva.json`; não é dependência.
Uma simulação com o modelo correto mede a cobertura do intervalo de 95 % da curva externa (entre 93,5 % e 96,5 %).

Exemplos publicados com resposta conhecida (`tests/oraculos_publicados/curva_publicados.json`):

| exemplo | o que confere | resultado |
|---|---|---|
| NIST StRD, Norris (36 pontos) | intercepto, inclinação, erros, desvio residual, R² | igual aos valores certificados |
| Massart et al. (1997), cap. 8, exemplo 7 | regressão inversa: 6,1 ± 4,9; 43,9 ± 4,9; 43,9 ± 3,2 | igual |
| dados da DIN 32645 | meio-intervalo 0,07434 (α = 0,01) | igual |
| Steliopoulos (2015), *MethodsX* 2:353-359, Tabela 1 | adição de padrão: 1,98, intervalo 1,56 a 2,54 | igual (o intercepto impresso no artigo tem um dígito errado) |

**O branco na adição de padrão não tem exemplo publicado.** Foi conferido só por simulação com o modelo correto:
com 2 a 7 brancos e branco até 3 vezes mais ruidoso, a cobertura do intervalo ficou entre 93 % e 96,6 % na maior
parte dos casos, e em 90,8 % no pior (4 pontos, ruído grande, 7 brancos, quando 1 em cada 5 conjuntos é recusado).
Sem a parcela do branco ela caía até 66 %.

O LOD do programa (3,3·σ/b) **não** é o limite de detecção da DIN 32645 nem o de Massart, que levam em conta a
incerteza da reta: nos dados da DIN dá 0,066, contra 0,087 (Massart, α = β = 0,05) e 0,14 (DIN, α = β = 0,01).

Não têm referência externa: a parcela do branco no erro da adição de padrão (ver acima), o peso da amostra `w0` quando
há peso (avaliado na concentração estimada, nunca abaixo do menor padrão; conferido contra o R só para este
caso de amostra dentro da faixa) e os avisos (dispersão que cresce, amostra dispersa, adição pequena), que são regras práticas
do programa e não testes estatísticos.

## Quanto ele erra sem avisar

Simulação com 1500 casos aleatórios (semente fixa) por categoria: 4 a 8 concentrações, 1 a 3 réplicas desiguais,
3 a 7 brancos. "Calado" = resultado sem aviso forte com o valor verdadeiro fora do intervalo de 95 %. Em dado limpo
o esperado é perto de 5 %, que é o próprio intervalo.
Para repetir: `python scripts/simular_cenarios_curva.py` (só na cópia do repositório).

| categoria | curva externa: calado / avisou / recusou | adição: calado / avisou / recusou |
|---|---|---|
| linear, ruído de 0,3 a 2 % | 2,9 / 22 / 0 | 5,1 / 11 / 0 |
| ruído de 5 a 25 % | 0,8 / 84 / 0,1 | 0,7 / 90 / 0 |
| ruído que cresce com a concentração | 3,0 / 46 / 0 | 2,3 / 16 / 0 |
| curvatura (perda de 3 a 25 % no topo) | 1,1 / 90 / 0 | **6,1** / 92 / 0 |
| um ponto discrepante | 0,0 / 96 / 0 | 0,1 / 93 / 0 |
| ponto mais alto abaixo da reta | 0,3 / 99 / 0,9 | 0,0 / 99 / 0,5 |
| tudo junto | 0,7 / 76 / 18 | 1,1 / 82 / 16 |

(valores em %; o restante é acerto sem aviso. "Avisou" em dado limpo inclui amostra fora da faixa dos padrões,
que é legítimo, e alarmes falsos dos testes, da ordem de 1 em 10.)

**Adição de padrão com curva é o pior caso:** quando há curvatura, o intervalo quase nunca contém o valor verdadeiro
(5 % das vezes), e o programa só sabe disso pelos testes. Faça 6 ou mais adições, com réplica.

O que nenhum teste vê, e o programa aceita sem avisar: deriva do aparelho ao longo da sequência, efeito de matriz
na curva externa, fundo não descontado na adição sem branco, erro no preparo dos padrões que desloque todos juntos.

## Limites

- Só reta, um sinal por leitura. Não ajusta curva quadrática nem escolhe faixa sozinho.
- Sem réplica de preparação, a linearidade não é testada; R² alto não a demonstra.
- Não corrige deriva, interferência espectral nem efeito de matriz. A adição de padrão só compensa efeito
  proporcional, e exige branco correto.
- Os intervalos supõem erro só no sinal, resíduos normais e a variância escolhida pelo peso. Erro dos padrões,
  da diluição e do preparo da amostra original não entra.
- O LOD não considera a incerteza da inclinação nem do intercepto.
- Validado só com dados sintéticos; falta um conjunto real com valor de referência.
