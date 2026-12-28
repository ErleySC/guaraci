# Metodos opcionais: pybaselines, ikpls e diPLSlib

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Modulo: `src/guaraci/metodos_opcionais.py`. Testes: `tests/test_metodos_opcionais.py`.
Medicao de tempo: `tests/oraculos_metodos/medir_tempo_cv_pls_rapida.py`.

Tres envoltorios finos para pacotes de terceiros. Sao opcoes de BIBLIOTECA: nada no pipeline, no CLI ou
nos presets usa este modulo, e nenhum resultado padrao do Guaraci muda. Cada pacote so' e' importado
quando o envoltorio e' chamado; se faltar, a mensagem diz qual pacote, para que serve e o comando de
instalacao (`pip install "pacote>=versao"`).

Versoes conferidas: pybaselines 1.2.1, ikpls 6.4.0 (com cvmatrix 3.4.0), diPLSlib 2.5.0,
scikit-learn 1.10.0, numpy 2.5.5, Python 3.13.

| Envoltorio | Pacote (licenca) | Referencia usada na conferencia | Maior diferenca |
|---|---|---|---|
| `LinhaDeBasePybaselines` | pybaselines (BSD-3) | chamada direta ao pybaselines | 0 (identico) |
| `cv_pls_rapida` | ikpls (Apache-2.0) | sklearn `PLSRegression(scale=False)`, mesmas dobras | < 1e-8 (medido ~5e-13) |
| `transferir_sem_padroes` | diPLSlib (GPLv3) | so' o proprio diPLSlib (sem referencia independente) | < 1e-10 |

## 1. `LinhaDeBasePybaselines` (pybaselines)

O que e': transformador sklearn que aplica um metodo de linha de base de `pybaselines.Baseline`
(`"asls"`, `"airpls"`, `"arpls"`, `"modpoly"`, `"imodpoly"`, `"snip"`, ...) a cada espectro e devolve
`X - linha_de_base`. Os `**parametros` vao direto ao metodo do pybaselines; `linha_de_base(X)` devolve as
linhas de base. Referencia do pacote: D. Erb, pybaselines (https://github.com/derb12/pybaselines).

`fit` NAO aprende nada: so' confere que o metodo existe e guarda `n_features_in_`. Cada espectro e'
corrigido sozinho, entao nao ha' vazamento entre dobras de validacao. `get_params`/`set_params` foram
escritos para que `clone`, `Pipeline` e `GridSearchCV` funcionem com os `**parametros`.

Conferencia:

* Igual a chamar o pybaselines diretamente, espectro a espectro, para asls, airpls, arpls e modpoly
  (`assert_array_equal`: diferenca 0).
* Resultado nao depende dos dados de `fit` (sem estado), e `clone` preserva os parametros.

### airpls do pybaselines x `AirPLS` proprio do Guaraci

O `guaraci.preprocessamento.AirPLS` NAO foi alterado. As diferencas:

1. **Padroes diferentes.** pybaselines: `lam=1e6`, `diff_order=2`, `max_iter=50`. Guaraci: `lam=100`,
   `porder=1`, `itermax=15`. Com os padroes de cada um, as linhas de base diferem muito (no espectro
   sintetico do teste, > 1e-2 em unidades de intensidade; num caso parecido medido, 0,048). Nao e'
   erro de nenhum dos dois: sao escolhas diferentes de suavidade (o padrao do Guaraci segue o valor do
   artigo original, Zhang, Chen & Liang 2010).
2. **Contagem de iteracoes.** O `itermax=15` do Guaraci faz 15 resolucoes do sistema de Whittaker; o
   pybaselines faz `max_iter + 1`. O equivalente e' `max_iter=14`.
3. **Peso das pontas (a unica diferenca de definicao).** Com os mesmos parametros (`lam=100`,
   `diff_order=1`, `max_iter=14`, `tol=1e-3`), ainda sobra uma diferenca pequena (medida ~1e-3 de
   intensidade num espectro com fundo ~2-3; maior perto das pontas). Ela vem de um passo que so' o
   Guaraci faz: a cada iteracao fixa `w[0] = w[-1] = exp(i * max(d_neg) / |soma d_neg|)`, como o codigo
   original do airPLS; o pybaselines nao mexe nas pontas. O teste confirma a explicacao: o mesmo laco do
   Guaraci (com o `_whittaker_smooth` dele) SEM o peso das pontas reproduz o pybaselines a 1e-10 (medido
   ~5e-14). O resto da definicao (pesos `exp(i |d| / |soma d_neg|)` nos residuos negativos, zero nos
   positivos, criterio de parada `|soma d_neg| < tol * |x|_1`) e' o mesmo nos dois. O pybaselines ainda
   limita o fator `i` a 50 e para cedo se sobram menos de 2 residuos negativos; com os padroes do Guaraci
   (15 iteracoes) isso nao entra.

## 2. `cv_pls_rapida` (ikpls)

O que e': RMSECV de PLS para 1..`n_vl` VLs, exato, pelo algoritmo de validacao cruzada rapida do ikpls
(O.-C. G. Engstrom et al., J. Open Source Softw., 2024; IKPLS de Dayal & MacGregor,
J. Chemometrics 11(1):73-85, 1997; CV rapida de Engstrom & Jensen, J. Chemometrics 39(3), 2025).
Referencias copiadas dos metadados do ikpls/cvmatrix; DOIs fora do repositorio ate serem conferidos no Crossref.
Devolve `rmsecv` (n_vl,) ou (n_vl, m), `predicoes` de validacao por VL, `dobras` e `agrupado`.

Dobras AGRUPADAS: `GroupKFold(n_dobras)` sobre `grupos` (replicas da mesma amostra fisica sempre na
mesma dobra; o teste confere que nenhum grupo e' dividido). Sem `grupos`, avisa (UserWarning) e trata
cada amostra como grupo proprio. Opcoes do ikpls usadas: `center_X=True, center_Y=True, scale_X=False,
scale_Y=False`, que correspondem a `PLSRegression(scale=False)`: X e Y centrados pela media do TREINO de
cada dobra (o ikpls calcula essas medias por dobra, sem vazamento), sem escalonamento.

Conferencia (referencia independente: scikit-learn):

* y de uma coluna, IKPLS #1 e #2, 12 VLs, 5 dobras agrupadas: predicoes iguais as de
  `PLSRegression(a, scale=False)` ajustado em cada dobra para cada `a`, com diferenca < 1e-8 (medida
  ~5e-13 no caso maior abaixo); RMSECV igual a 1e-10 relativo.
* Y de duas colunas: o NIPALS do sklearn itera o peso de Y ate' uma tolerancia (`|dw|^2 < tol`), entao
  mesmo com `tol=1e-15` fica ~4e-7 do exato (teste exige < 1e-5). Contra um NIPALS exato escrito no
  teste (peso = 1o vetor singular de E'F), a diferenca e' < 1e-8 (medida ~3e-15). Esse NIPALS exato e'
  codigo do proprio teste, nao um pacote independente.

Ganho de tempo (caso medio sintetico: n=300, p=700, 60 grupos de 5 replicas, 10 dobras agrupadas,
VLs 1..20; 2 nucleos, x86_64, mediana de 3 execucoes):

| Forma | Tempo |
|---|---|
| `cv_pls_rapida` (IKPLS #1) | 0,036 s |
| sklearn ingenuo (um `PLSRegression` por dobra e por numero de VLs) | 1,49 s (~42x) |
| sklearn esperto (um ajuste com 20 VLs por dobra, truncando rotacoes) | 0,14 s (~4x) |

A maior parte do ganho sobre o laco ingenuo vem de nao reajustar para cada numero de VLs; o ganho
algoritmico do ikpls (X'X e X'Y por dobra sem recalcular do zero) e' o restante (~4x neste caso).
Tempos dependem da maquina; o script de medicao esta no repositorio.

Limites: so' regressao PLS (PLS1 e PLS2), sem pre-processamento dentro da dobra (aplique antes apenas
transformacoes sem estado, como `LinhaDeBasePybaselines`, SNV, derivadas). `n_vl` deve ser menor que o
menor treino e nao maior que o numero de variaveis.

## 3. `transferir_sem_padroes` (diPLSlib, di-PLS)

O que e': di-PLS (R. Nikzad-Langerodi et al., "Domain-Invariant Partial Least Squares Regression", Anal.
Chem. 90(11), 6693-6701, 2018, doi 10.1021/acs.analchem.8b00498, conforme os metadados do pacote; nao
conferida no Crossref): PLS calibrado no dominio FONTE (Xs, ys) com penalidade `l` que alinha a
variancia dos escores da fonte e do ALVO (Xt, sem y). Transfere calibracao sem amostras-padrao medidas
nos dois instrumentos/condicoes. `l=0` e' o PLS comum aplicado ao alvo centrado na propria media. Devolve
coeficientes, intercepto, media do alvo, `predicoes_alvo`, a discrepancia por VL (do diPLSlib) e
`prever(X)` para novos dados do alvo.

Implementacao: chama `diPLSlib.functions.dipals` com a mesma centragem que
`diPLSlib.models.DIPLS(centering=True, rescale='Target')` faz. Nao usa a classe `DIPLS` diretamente porque
a versao 2.5.0 passa `force_all_finite` ao `check_X_y`/`check_array`, argumento removido do scikit-learn
>= 1.8 (a classe falha com TypeError no sklearn 1.10). A opcao `heuristic=True` do diPLSlib nao e' exposta:
na 2.5.0 com numpy 2.5 ela falha (`opt_l[i] = gamma` com gamma matriz).

**NAO HA' REFERENCIA INDEPENDENTE**: so' existe a implementacao dos autores. O que foi conferido:

* O envoltorio reproduz a classe `DIPLS` dos autores (com uma traducao `force_all_finite ->
  ensure_all_finite` aplicada SO' dentro do teste) para `l` = 0, 100, 1e4 e uma tupla por VL:
  predicoes a 1e-10 e coeficientes a 1e-12; e a funcao `dipals` chamada diretamente (identico).
* Limite `l=0` contra o sklearn (independente): as predicoes batem com `PLSRegression(scale=False)`
  aplicado ao alvo recentrado, a 1e-8. Isso confere a centragem e o PLS de base, NAO a penalidade.
* Caso sintetico com deslocamento de dominio conhecido (tres bandas gaussianas; no alvo entra uma banda
  interferente nova, sobreposta a do analito, com intensidade 0-3; 80 amostras em cada dominio, 3 VLs):
  RMSE no alvo = 1,93 (PLS comum da fonte), 0,92 (so' centrar no alvo, `l=0`), 0,065 (di-PLS `l=1e4`).
  Isso mostra que o envoltorio liga o metodo como esperado NESTE cenario construido para ele; nao e'
  validacao do metodo nem garantia para dados reais.

Limites honestos: nao ha' escolha automatica de `l` nem de `n_vl`; escolher exige y de algumas amostras
do alvo e validacao agrupada nelas. di-PLS alinha so' a variancia dos escores (momentos de 2a ordem);
deslocamentos que nao aparecem assim nao sao corrigidos, e um `l` grande demais tira informacao util da
calibracao (no caso sintetico, o RMSE volta a subir um pouco: 0,072 com `l=1e6`, 0,079 com `l=1e8`). Varios dominios alvo, GCT-PLS,
KDAPLS e EDPLS do diPLSlib nao foram expostos.

## O que NAO foi conferido

* Outros metodos do pybaselines alem de asls, airpls, arpls e modpoly (o envoltorio repassa qualquer um,
  mas so' esses quatro foram comparados com a chamada direta).
* `cv_pls_rapida` com pesos por amostra, dobras nao agrupadas personalizadas ou o backend JAX do ikpls.
* di-PLS em dados reais; sem referencia independente para a penalidade.
