# LOD e LOQ na calibração multivariada

**Público:** quem cita LOD/LOQ · **Estado:** manual · **Atualizado em:** 2026-12-27

## O que o programa calcula

LOD segundo Allegrini & Olivieri (2014), *Anal. Chem.* 86:7858-7866, para PLS de um analito:

`LOD = 3,3 · sqrt( r² · (1 + h0 + 1/I) + (h0 + 1/I) · var_ref )`, e `LOQ = LOD · 10/3,3`.

- `h0`: alavancagem de um branco. Depende da matriz da amostra, por isso o LOD é uma **faixa**; o valor principal é o
  limite superior (conservador) e o inferior aparece como "LOD mínimo".
- `I`: número de amostras de calibração independentes. Réplicas contam como uma.
- `var_ref`: quadrado de `erro_referencia`, o desvio-padrão do método que mediu o teor. **Sem esse número o LOD sai baixo.**
- `r`: ruído na predição, medido nas réplicas. **Adaptação nossa:** o artigo usa `var_x/SEN²`, que só vale com ruído
  independente entre variáveis; derivada e suavização correlacionam o ruído.

## Que calibração isso exige

1. Réplicas físicas identificadas (`mae_id`), de preferência refazendo o preparo, e não só relendo.
2. Teores de calibração em vários níveis, incluindo perto de zero: calibração longe de zero piora o LOD.
3. O erro do método de referência, em `erro_referencia`.

## Cenários (dados simulados, 600 calibrações cada)

Sinal de um analito e um interferente, ruído 0,005, teor de 0 a 10, 30 amostras. "Real" é 3,3 × desvio-padrão das
predições de brancos; o LOD faz sentido quando a faixa o cobre.

| Cenário | Fórmula antiga | LOD (faixa) | Real | O que mostra |
|---|---|---|---|---|
| Base | 0,008 | 0,009 | 0,009 | todas concordam |
| Só 8 amostras | 0,008 | 0,011 – 0,012 | 0,011 | a antiga ignora a calibração pequena |
| Referência com erro 0,3, informado | 0,008 | 0,37 – 0,50 | 0,41 | o erro de referência domina |
| Referência com erro 0,3, **não** informado | 0,008 | 0,009 | 0,41 | **46 vezes otimista** |
| Calibração de 50 a 60 (longe de zero) | 0,008 | 0,031 | 0,032 | extrapolar até o branco custa caro |
| Ruído correlacionado | 0,009 | 0,021 – 0,022 | 0,021 | a antiga subestima pela metade |

## Limitações

- As equações foram transcritas de fontes secundárias e conferidas contra o LOD univariado clássico e contra a simulação
  (`tests/test_lod_allegrini_olivieri.py`), **não** contra o PDF do artigo nem contra o MVC1 (MATLAB).
- Só PLS de um analito. Não vale para PLS-DA nem para detecção de adulterante fora da calibração.
- Simulação linear: matriz com interação, saturação ou deriva entre dias pode dar um limite real maior.
- O LOD é uma estimativa do modelo. Confirmar um limite exige medir brancos e amostras de teor baixo.
