# Condições ruins: o que acontece com cada técnica

**Público:** quem analisa · **Estado:** medido · **Atualizado em:** 2026-12-27

O modelo é treinado em condições boas e recebe amostras novas degradadas. Três números importam:
**acerto**, **aceito** (coluna `aceito` da predição) e **errado e aceito**, que é o único caso em
que o resultado engana.

**Alcance.** Quase tudo aqui é dado sintético. Mostra o comportamento do programa, não os limites do
seu experimento: os números de rejeição valem para treino com pouca variação, como o destes geradores.
"Do método" quer dizer que nenhum programa resolve sem mudar a medida; "do programa", que é escolha ou
falta do GUARACI.

## 1. Fotos (modo `imagem`)

```bash
python scripts/imagem_condicoes.py pasta_de_trabalho     # cubeta com corante, sintética
```

| Foto nova | sem cartão, 9 VLs: acerto / aceito / errado e aceito | com cartão, `max_lvs: 4` (2 VLs) | limite |
|---|---|---|---|
| igual ao treino | 90 / 40 / 7 % | 100 / 63 / 0 % | |
| exposição x0,8 | 100 / 0 / 0 % | 100 / 63 / 0 % | o cartão resolve |
| luz mais fria (R x0,8, B x1,25) | 53 / 0 / 0 % | 100 / 57 / 0 % | o cartão resolve |
| curva de tom de outro aparelho (gama 0,9) | 67 / 27 / **13 %** | 97 / 0 / 0 % | do método: calibre com o mesmo celular |
| sombra lateral até x0,7 | 100 / 0 / 0 % | 33 / 0 / 0 % | do método: o cartão não corrige sombra |
| desfoque 8 px (foto de 1200 px) | 67 / 0 / 0 % | 100 / 0 / 0 % | rejeitada |
| JPEG qualidade 40 | 93 / 0 / 0 % | 87 / 0 / 0 % | rejeitada |
| objeto a 60 % do tamanho (mais longe) | 100 / 0 / 0 % | 100 / 53 / 0 % | fixe a distância |
| objeto a 35 % do tamanho | 97 / 0 / 0 % | 100 / 0 / 0 % | rejeitada |

Nas 45 degradações, o pior "errado e aceito" foi: sem cartão 13 % (30 % com `max_lvs: 4`, na gama 0,9);
com cartão 3 %; com cartão e `max_lvs: 4`, 0 %. Com cartão e VLs automáticas (11 VLs para 18 variáveis
de cor) só 13 % das fotos iguais ao treino foram aceitas: **com cartão, limite `max_lvs`** (4 funcionou
aqui; confira no seu dado).

**Fotos reais** (um conjunto público de licença CC0, que não acompanha o programa: 30 fotos de dois
iPhones sob várias cores de luz). Quatro objetos de cores bem diferentes, treino nas 15 fotos de luz mais
neutra, teste nas 15 de luz mais colorida (60 recortes):

| | acerto | aceito | errado e aceito |
|---|---|---|---|
| sem cartão | 95 % | 77 % | 5 % |
| fundo branco como cartão | 100 % | 70 % | 0 % |

É um caso fácil (cores distintas). Não mede tons próximos, líquidos, cubetas nem Android.

**Outros limites das fotos:**

- **Só classifica.** O modo `imagem` não quantifica teor (do programa).
- **A confiança (%) não protege.** Ficou perto de 100 % também em respostas erradas (do programa: é um escore
  relativo, não uma probabilidade). Use `aceito`.
- **HEIC, WEBP, DNG, AVIF e GIF não são lidos.** No iPhone, grave em "Mais compatível" (JPG). O programa avisa
  no treino e recusa na predição.
- **O cartão precisa ficar na mesma posição** em todas as fotos; girar ou mover a câmera tira a região marcada
  de cima dele.
- **Textura, `.tif` de 16 bits e fotos com mais de um objeto** não foram medidos aqui.
- **Memória:** cerca de 350 MB por foto, de 12 ou de 48 MP.

## 2. Espectros (modelo salvo)

```bash
python scripts/espectros_condicoes.py pasta_de_trabalho
```

Espectros sintéticos (bandas gaussianas, eixo de 4000 a 10000 cm-1, três classes) com MSC+SG+MC,
SNV+SG+MC, AirPLS+SNV+SG+MC, MC e SNV+MC. Vale como teste do caminho comum de predição (`dx`, `csv` e afins),
**não** como estudo de NIR, Raman, UV-Vis, RMN ou cromatografia: nenhum deles tem aqui um gerador próprio.

| Espectro novo | o que acontece | limite |
|---|---|---|
| ruído 2x o do treino | acerto 99 %; quase tudo rejeitado, menos em MC | o domínio é tão largo quanto a variação do treino |
| eixo deslocado de 2 a 10 cm-1 | acerto 100 %; com derivada, tudo rejeitado | instrumento diferente: recalibre ou transfira |
| eixo deslocado de 50 cm-1 ou resolução bem pior | acerto cai até 33 %; rejeitado | do método |
| linha de base ou escala diferentes | SNV/MSC absorvem; MC erra mas rejeita | escolha do pré-processamento |
| saturação leve | aceito em até 92 % com a classe certa | confira a medida no instrumento |
| banda de um composto que não havia no treino | rejeitado quando é forte; em MC e SNV+MC a fraca passa (classe certa) | do método |

Errado e aceito: no máximo 2 %, em um único caso (resolução muito pior com MC).

## 3. O que não foi medido

EEM, imagem hiperespectral (tem fluxo de predição próprio), ICP/FRX, IMS e a quantificação sob degradação.
Os leitores de arquivo foram auditados à parte. Nenhuma medida aqui substitui a validação com as suas
amostras, o seu instrumento e, no caso de fotos, o seu celular.
