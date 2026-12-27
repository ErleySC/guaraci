# LOD e LOQ na calibração multivariada

**Público:** quem cita LOD/LOQ · **Estado:** manual · **Atualizado em:** 2026-12-27

## O que o programa calcula

LOD segundo Allegrini & Olivieri (2014), *Anal. Chem.* 86:7858-7866, para PLS de um analito:

`LOD = 3,3 · sqrt( r² · (1 + h0 + 1/I) + (h0 + 1/I) · var_ref )`, e `LOQ = LOD · 10/3,3`.

- `h0`: alavancagem de um branco. Depende da matriz da amostra, por isso o LOD é uma **faixa**; o valor principal é o
  limite superior (conservador) e o inferior aparece como "LOD mínimo".
- `I`: número de amostras de calibração independentes. Réplicas contam como uma.
- `var_ref`: quadrado de `erro_referencia`, o desvio-padrão do método que mediu o teor. Sem esse número o programa
  usa o erro de calibração (RMSEC), como o artigo fez nesse caso, e diz isso no resumo.
- `LOQ = LOD · 10/3,3` é **convenção**; o artigo não define LOQ.
- Na predição, "não detectável" só abaixo do LOD mínimo. Entre o mínimo e o LOQ sai "zona cinzenta".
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
| Base | 0,008 | 0,010 | 0,009 | todas concordam |
| Só 8 amostras | 0,008 | 0,013 – 0,015 | 0,013 | a antiga ignora a calibração pequena |
| Referência com erro 0,3, informado | 0,008 | 0,37 – 0,50 | 0,42 | o erro de referência domina |
| Referência com erro 0,3, **não** informado | 0,008 | 0,37 – 0,50 | 0,42 | o RMSEC cobre o que não foi informado |
| Calibração de 50 a 60 (longe de zero) | 0,008 | 0,043 | 0,031 | sem o erro informado, o RMSEC deixa o LOD acima do real |

"Fórmula antiga" é 3,3 vezes o ruído de réplica. Com ruído correlacionado entre variáveis (derivada, suavização),
ela sai cerca de metade do real.

## Conferência com o artigo

Conferido contra o PDF publicado (repositório do CONICET, handle 11336/95255):

| Item | Artigo | Programa |
|---|---|---|
| Variância da predição e LOD | eqs. 5, 12 e 13, com alavancagem efetiva `h0 + 1/I` | igual |
| Alavancagem | eq. 6 | igual |
| `h0min`, `h0cal`, `h0max` | eqs. 9 a 11 | igual |
| Sensibilidade | `1/‖b‖` | igual |
| Incerteza da concentração desconhecida | erro médio de calibração | RMSEC |
| Ruído | `var(x)`, dos resíduos espectrais | **diferente:** variância de `b·d` nas réplicas |
| LOQ | não define | convenção `LOD·10/3,3` |
| Decisão de detecção | abaixo do LODmin ausente; acima do LODmax presente; no meio, LOD da amostra | **simplificado:** o meio sai como zona cinzenta |

A Tabela 1 do artigo (sistema simulado) foi refeita com o programa: 5 das 7 linhas batem até o segundo algarismo.
Nas duas com incerteza de concentração 0,01 e sinal 0 ou 0,01, o publicado (0,0047/0,0073 e 0,014/0,016) não bate
(programa: 0,0067/0,0104 e 0,0151/0,0174). Com sinal 0 a eq. 12 é proporcional à incerteza da concentração, e a linha
de 0,005 publicada (0,0033/0,0052) dobrada dá 0,0066/0,0104. A leitura mais provável é erro nessas linhas da tabela;
não confirmamos com os autores.

## Limitações

- Não comparado com o MVC1 (MATLAB) nem com os conjuntos experimentais da Tabela 2 do artigo.
- O RMSEC inclui o ruído do sinal e o erro do modelo, e pode sair otimista num modelo sobreajustado.
- Só PLS de um analito. Não vale para PLS-DA nem para detecção de adulterante fora da calibração.
- Simulação linear: matriz com interação, saturação ou deriva entre dias pode dar um limite real maior.
- O LOD é uma estimativa do modelo. Confirmar um limite exige medir brancos e amostras de teor baixo.
