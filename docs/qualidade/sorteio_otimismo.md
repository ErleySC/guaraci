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

## Corrigido depois desta medida

A trava do holdout passou a contar amostras físicas; a autenticação de uma única espécie não termina mais como
incompleta; o DD-SIMCA conta amostras. A tabela acima é de antes dessas correções.
Repetido depois: 0 de 114 quantificações saem como publicáveis (nenhuma tinha 10 amostras no teste, porque o
sorteio vai até 40 amostras) e 0 de 120 rodadas de DD-SIMCA terminam incompletas.

## Limitações abertas

- A classificação não tem trava de holdout pequeno.
- Sensibilidade e especificidade do DD-SIMCA saem sem intervalo, e com poucas amostras variam muito.
