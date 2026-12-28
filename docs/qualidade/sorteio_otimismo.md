# Sorteio de cenários sujos: os números saem otimistas?

**Público:** quem desenvolve ou avalia o Guaraci · **Estado:** manual · **Atualizado em:** 2026-12-28

`scripts/sorteio_otimismo.py` sorteia problemas sintéticos (ruído, rótulos errados, amostras estranhas, poucas
amostras, erro no valor de referência), entrega uma parte a `guaraci run` e esconde o resto da mesma população. O
modelo exportado é aplicado às amostras escondidas, e o erro real é comparado com o que o programa mostrou.

```
python scripts/sorteio_otimismo.py rodar --sorteios 120 --pasta saida_sorteio
python scripts/sorteio_otimismo.py resumo --pasta saida_sorteio
```

## Resultado de 2026-12-28 (sementes 0 a 119 por modo, código de `39fd4bd`)

| Medida | Resultado |
|---|---|
| Classificação: holdout acima da verdade em mais de 0,10 (acurácia balanceada) | 28 de 120 |
| Classificação: holdout abaixo da verdade em mais de 0,10 | 32 de 120 |
| Classificação: holdout de 100 % com verdade abaixo de 90 % | 9 de 36 |
| Quantificação: erro real maior que 1,5 vez o RMSEP do holdout | 25 de 114 |
| Quantificação: rodadas com "número publicável" | 16, todas com menos de 10 amostras físicas no teste |
| Quantificação: dessas, erro real maior que 1,5 vez o mostrado | 3 de 16 |
| Quantificação: LOD abaixo do erro real | 10 de 84, todas com alerta |
| DD-SIMCA de uma classe: rodadas que terminam como incompletas | 77 de 77 |

Como ler: o dado é sintético, então as taxas medem o programa nesta população, não um método analítico. A diferença
média do holdout é pequena (-0,025 em classificação; razão mediana de 1,04 em quantificação): o problema não é um
viés fixo, é a dispersão com poucas amostras, que o número sozinho não mostra.

## Limitações abertas

- A trava de 10 no holdout conta espectros. Com 3 réplicas, 18 espectros são 6 amostras.
- A classificação não tem trava de holdout pequeno.
- DD-SIMCA com uma única classe termina como rodada incompleta por causa das métricas do PLS-DA, que não se aplicam.
- A linha do DD-SIMCA conta espectros em "puros" e "adulteradas", e a pré-interpretação não avalia o DD-SIMCA.
