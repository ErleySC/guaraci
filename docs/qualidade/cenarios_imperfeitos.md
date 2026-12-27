# Cenários sintéticos imperfeitos

**Público:** quem desenvolve ou avalia o Guaraci · **Estado:** manual · **Atualizado em:** 2026-12-27

Dado sintético com **um problema conhecido por vez**, rodado pelo leitor CSV e pelo pipeline de verdade, com o
comportamento esperado conferido por código. Complementa a [matriz de cenários pela CLI](matriz_cenarios.md), que
só usa dado bem comportado.

```bash
python scripts/cenarios_imperfeitos.py --listar
python scripts/cenarios_imperfeitos.py --pasta saida                  # todos (cerca de 9 min em 4 núcleos)
python scripts/cenarios_imperfeitos.py --pasta saida nan_celulas      # um
python scripts/cenarios_imperfeitos.py --pasta saida --nivel dificil controle
```

`--nivel facil|medio|dificil` muda o quanto as classes se separam. As expectativas foram calibradas em `facil`.
`--seed` repete com outro sorteio. Código de saída 1 quando há `FALHA`; `aberto` é limitação conhecida.

## O que há

| Grupo | Exemplos |
|---|---|
| Amostras e rótulos | anômalas, rótulo trocado, réplicas copiadas, sem grupo, desbalanceado, classe rara ou única, mesma amostra em duas classes |
| Sinal | deriva de lote, ruído, saturação, linha de base negativa, canal morto, espectro zerado |
| Arquivo | célula vazia ou infinita, `;` com vírgula decimal, eixo decrescente ou repetido, arquivo GC-MS, EEM, HSI ou foto cortado |
| Teor conhecido (mistura `(1-f)·matriz + f·contaminante`) | 1 a 40 %, traço abaixo do ruído, faixa estreita (9 a 11 %), sem puro, teor faltando, constante ou `<0.5` |
| Autenticação | com e sem amostra pura |

## Técnica × aplicação e prioridade

"Forma de sinal" imita largura de banda, espalhamento e unidade do eixo, **não a física do instrumento**.

| Técnica | Sintético hoje | Aplicações típicas | Prioridade para validar com dado real |
|---|---|---|---|
| NIR | todos os defeitos e teores | sólidos, sedimentos, alimentos, fármacos | 1: há fonte aberta para conferir |
| MIR/FTIR | forma de sinal (classes e teor) | adulterantes, fármacos, polímeros | 2 |
| Raman | forma de sinal (classes e teor) | fármacos, alimentos, contaminantes | 2: pré-processamento padrão vai mal com fluorescência |
| UV-Vis | forma de sinal (classes e teor) | água, fármacos | 3 |
| HPLC e GC (cromatograma) | forma de sinal; arquivo GC-MS cortado; alinhamento na matriz da CLI | contaminantes, fármacos, alimentos | 2: sem dado real de HPLC ou LC-MS testado |
| RMN | forma de sinal (classes e teor) | metabolômica, alimentos | 3 |
| ICP (multielementar) | elemento censurado | água, sedimentos, alimentos | 2 |
| Fluorescência EEM | arquivo cortado | água, líquidos e bebidas | 3 |
| HSI e fotos | arquivo cortado | alimentos, sólidos | 3 |
| IMS | nenhum | - | 4 |

Água com contaminante em traço é o caso `teor_traco`; controle de qualidade de medicamento é o `teor_faixa_estreita`.

## O que só dado real comprova

Passar aqui mostra que o programa **não quebra e não esconde o problema plantado**. Não mostra:

- que um método serve para uma matriz, uma técnica ou um analito;
- limite de detecção, exatidão, robustez ou transferência entre instrumentos;
- que os limites de outlier rejeitam a taxa certa em amostra real;
- que o pré-processamento sugerido é o adequado.

Para isso é preciso conjunto medido, com método de referência e amostras independentes. A rodada com conjuntos
públicos (NIR, Raman, UV, GC) comparada ao scikit-learn está em andamento em trabalho separado.

## Limitações abertas que os cenários mostram

- `lod_coerente`: o LOD vem do ruído das réplicas e pode ficar muito abaixo do erro real de previsão, sem ressalva.
- `tec_raman_teor`: com o pré-processamento padrão (MSC + derivada), o R² de validação cruzada fica negativo em
  Raman com fundo de fluorescência, enquanto um holdout de 3 amostras sai alto. Não confie só no holdout.
