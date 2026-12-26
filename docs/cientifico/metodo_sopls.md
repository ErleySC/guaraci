# SO-PLS — PLS sequencial e ortogonalizado para fusão de blocos (`guaraci.sopls`)

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

> Opção de biblioteca. Não está ligada ao pipeline, ao CLI nem à interface; nenhum resultado padrão do
> Guaraci muda por causa deste módulo. Hoje a fusão multibloco do Guaraci (`fusao_multibloco.py`) só
> concatena blocos; o SO-PLS é uma alternativa para comparar, não uma substituição.

## O que é

SO-PLS (*Sequential and Orthogonalized PLS*) regride `y` (uma ou várias respostas) em dois ou mais blocos
`X1, X2, ...` medidos nas mesmas amostras, **na ordem dada**:

1. PLS de `y` em `X1` com `a1` variáveis latentes (VLs) → escores `T1`;
2. `X2` é ortogonalizado em relação a `T1` e um PLS do `X2` ortogonalizado sobre o resíduo de `y` dá `a2` VLs;
3. o bloco 3 é ortogonalizado em relação a `[T1 T2]`, e assim por diante.

O modelo final é linear (`y = média + Σ Xb·Bb`). Cada bloco tem seu próprio número de VLs, a ordem dos blocos
importa (o bloco seguinte só entra com o que é *novo* em relação aos anteriores) e o resultado não depende da
escala relativa dos blocos — diferente da concatenação, em que um bloco de magnitude maior domina o PLS.

Referências: Jørgensen, Mevik & Næs, *Chemometr. Intell. Lab. Syst.* 88 (2007) 154–166 (método original);
Næs, Tomic, Mevik & Martens, *J. Chemometrics* 25 (2011) 28–40; Smilde, Næs & Liland, *Multiblock Data Fusion
in Statistics and Machine Learning*, Wiley (2022). Os artigos não foram relidos aqui; a conferência foi feita
contra o pacote R dos autores (abaixo).

## Como usar

```python
from guaraci.sopls import SOPLS, sopls_cv_agrupada, tabela_mage

cv = sopls_cv_agrupada([X1, X2], y, max_vl_por_bloco=(6, 6), grupos=mae_id, n_segmentos=5)
print(tabela_mage(cv).query("envoltoria"))      # menor RMSECV para cada total de VLs
modelo = SOPLS(n_vl_por_bloco=cv.melhor).fit([X1, X2], y)
y_novo = modelo.predict([X1_novo, X2_novo])
```

- Centragem por bloco aprendida no treino; `escala=None | "variavel" | "bloco"`. A escala **de bloco**
  (um escalar por bloco) não muda as predições do SO-PLS — o teste confere — e serve só para comparar
  pesos/escores entre blocos. A autoescala (`"variavel"`) muda.
- `sopls_cv_agrupada` percorre toda a grade `0 ≤ ab ≤ max_b` (opcionalmente `Σ ab ≤ max_total`) com
  **GroupKFold**: réplicas da mesma amostra física ficam sempre no mesmo segmento. Sem `grupos` emite aviso e
  usa KFold. Centragem e escala são reaprendidas no treino de cada segmento.
- `tabela_mage` é o “gráfico de Måge” em forma de tabela: RMSECV de cada combinação contra o total de VLs, com
  a envoltória inferior marcada. `cv.melhor` é a combinação de menor RMSECV (empate: menos VLs). A escolha final
  (por exemplo, preferir menos VLs quando o ganho é pequeno) fica com o analista.

## Como foi conferido

**Referência independente: pacote R `multiblock` 0.8.11** (K. H. Liland, coautor do livro), R 4.3.3, `pls`
2.8-3, instalado do espelho `github.com/cran/multiblock` com as dependências também tiradas de espelhos
`github.com/cran/*` e do apt. Gerador: `tests/oraculos_metodos/gen_oraculo_sopls.R`; fixture:
`tests/oraculos_metodos/oraculo_sopls.json` (versões gravadas no JSON). O teste roda offline a partir do JSON.

| Caso | Blocos (p) | y | VLs máx. | Escala | Conferido |
|---|---|---|---|---|---|
| S1 | 2 (7, 5) | 1 | (4,4) | não | predição de teste e B de todas as 25 combinações; RMSECV com 10 grupos |
| S2 | 3 (6, 4, 5) | 1 | (3,2,3), total ≤ 6 | não | idem, 44 combinações; RMSECV com 9 grupos |
| S3 | 2 (6, 6) | 2 | (3,3) | não | idem; RMSECV com 8 grupos |
| S4 | 2 (5, 7) | 1 | (3,3) | autoescala | predição de teste e B |
| S5 | 3 (4, 5, 3) | 2 | (2,2,2) | autoescala | predição de teste e B |
| S6 | 2 (25, 20), n = 16 | 1 | (3,3) | não | predição de teste e B; RMSECV com 8 grupos |

Tolerância exigida no teste: 1e-8. **Maior diferença observada: 6e-14** (predições), 4e-14 (coeficientes),
2e-15 (RMSECV).

Propriedades conferidas contra o `PLSRegression` do scikit-learn (independentes do `multiblock`):
`a2 = 0` reproduz o PLS do bloco 1 (y uni e bivariado); com blocos ortogonais o SO-PLS é a soma dos PLS
separados; a definição explícita (ortogonalizar o bloco b em relação aos escores anteriores e ajustar um PLS
sobre o resíduo, 3 blocos) dá as mesmas predições; o atalho da grade na CV (um ajuste por prefixo de blocos)
dá o mesmo que ajustar cada combinação em cada segmento.

### Achados na referência

- `predict.sopls(..., ncomp = c(a1, a2))` e `coef.sopls` do `multiblock` 0.8.11 **não reproduzem os valores
  ajustados do próprio pacote** (`$fitted`) quando mais de um bloco tem componentes (diferença de ~0,7 em `y`
  num exemplo simples). Eles usam `X_todos' ry` para todos os componentes em vez de restringir os pesos ao
  bloco de cada componente. Por isso o oráculo usa o motor `sopls_worker` (o caminho de `$fitted` e da CV do
  pacote) e monta B da decomposição do pacote; o gerador exige que esse B reproduza `$fitted` a 1e-9.
- Com `scale = TRUE`, a CV do `multiblock` padroniza com o desvio-padrão de **todas** as amostras antes de
  separar os segmentos. O Guaraci aprende a escala só no treino de cada segmento; por isso a CV foi conferida
  apenas sem escala.

## Teste sintético: SO-PLS × concatenação (um cenário)

`tests/test_sopls.py::test_sintetico_sopls_vs_concatenacao_rmsecv_agrupada`: 40 amostras físicas × 2 réplicas,
`y = z1 + z2`; o bloco 1 (30 variáveis) vê `z1` sob interferentes de variância grande; o bloco 2 (20 variáveis)
vê `z2`, mas tem magnitude 20 vezes menor. Mesmos 5 segmentos GroupKFold (réplicas juntas), até 12 VLs:

| Modelo | VLs escolhidas | RMSECV agrupada |
|---|---|---|
| SO-PLS (bloco 1 → bloco 2) | (4, 3) = 7 | 0,1611 |
| PLS na concatenação, sem escala de bloco | 12 (limite da grade; com até 20 VLs: 19 → 0,2120) | 0,3052 |
| PLS na concatenação, com escala de bloco* | 7 | 0,1599 |

\* escala de bloco calculada com todas as amostras (atalho só desta comparação).

Leitura honesta: neste cenário a vantagem do SO-PLS sobre a concatenação **vem da diferença de escala entre
blocos**; com escala de bloco a concatenação empata (0,160 × 0,161). Isso é um cenário construído, não prova de
superioridade geral. O ganho próprio do SO-PLS é a interpretação por bloco (quanto cada bloco acrescenta, na
ordem) e a escolha de VLs por bloco.

## Limites e o que NÃO foi conferido

- Só regressão. Não há SO-PLS para classificação, escolha sequencial de VLs (`sequential = TRUE` do pacote),
  teste qui-quadrado de VLs, PO-PLS/ROSA nem gráficos de escores/cargas por bloco.
- A ordem dos blocos é escolha do analista e muda o modelo; o módulo não testa ordens.
- Com muitas combinações e poucos grupos, escolher o mínimo da grade de RMSECV é otimista (seleção sobre a
  própria CV); para estimar o erro de predição use um conjunto de teste ou CV aninhada.
- Componentes que degeneram (bloco sem variação nova depois de ortogonalizar) geram erro no `fit` e RMSECV
  `nan` na grade, com aviso; o `multiblock` usa pseudoinversa nesses casos — comportamento não comparado.
- A CV com autoescala não foi conferida contra a referência (ver “Achados”).
- Os números do teste sintético valem para aquele gerador e semente.
