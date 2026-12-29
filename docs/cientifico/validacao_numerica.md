# VALIDAÇÃO — GUARACI vs. implementações e fórmulas de referência

**Público:** quem avalia os métodos e os números · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

> Cartão de visita técnico: por que confiar nos números que o Guaraci produz.
> Cada linha desta tabela corresponde a um teste automatizado, executado a
> cada commit pela suíte `pytest`. Os valores abaixo foram obtidos **rodando
> a suíte nesta revisão** (não são estimativas nem números de literatura
> copiados). Para instalação, ver `README.md`; para como usar cada
> funcionalidade, ver `MANUAL.md`.

## Tabela de validação

| Método | Referência | O que é verificado | Resultado | Teste |
|---|---|---|---|---|
| PLS-DA (`PLSDAClassifier`) | `sklearn.PLSRegression` + argmax manual | max\|Δcoef\| entre o wrapper Guaraci e a reprodução manual sklearn | **0.0** (exato) | `test_plsda_classifier_vs_sklearn_manual` |
| SNV — normalização | Barnes, Dhanoa & Lister (1989) | cada espectro após SNV tem média 0 e desvio-padrão 1 (definição analítica do método) | \|média\| < 1e-9, \|desvio − 1\| < 1e-9 | `test_snv_normaliza_por_amostra` |
| SNV — invariância de espalhamento | Barnes, Dhanoa & Lister (1989) | SNV(a + b·x) = SNV(x) para b>0 (anula ganho/offset por espectro — a justificativa física do método) | \|Δ\| < 1e-10 | `test_snv_invariante_a_escala_e_offset` |
| VIP (Chong & Jun, 2005) | propriedade Σ VIP² = p (nº de variáveis) | `mean(VIP²)` deve ser exatamente 1.0 | 1.0 (tolerância relativa 1e-6) | `test_vip_propriedade_soma_igual_p` |
| MSC | *stateful* (referência do treino) | `ref_` é ajustado **somente** no conjunto de treino (nunca refeito no teste) — a propriedade que evita vazamento | verificado (`ref_` idêntico antes e depois de `transform`) | `test_msc_no_leakage` |
| DD-SIMCA — UCL de T² (`ucl_method="theoretical"`) | Tracy-Young-Mason (1992), fórmula de pequena amostra | limite calculado bate com `hotelling_t2_limit()` (mesma fórmula, computada independentemente no teste) | igual (tolerância relativa 1e-6) | `test_compute_t2_ucl_theoretical_usa_formula_tracy_young` |
| DD-SIMCA — UCL de T² (`ucl_method="chi2"`) | χ²(1−α, k) | limite calculado bate com `scipy.stats.chi2.ppf(0.95, k)` | igual (tolerância relativa 1e-6) | `test_compute_t2_ucl_chi2` |
| DD-SIMCA — UCL de Q-resíduos | Aproximação g·χ²(h) por momentos (Box, 1954; Nomikos e MacGregor, 1995) | limite bate com `g·χ²(1−α, h)` recomputado independentemente (g=var/2μ, h=2μ²/var) | igual (tolerância relativa 1e-12) | `test_q_residuos_limite_bate_com_formula_momentos` |
| DD-SIMCA — regra de decisão (aceitar/rejeitar) | Kucheryavskiy, Rodionova & Pomerantsev (2024) *J. Chemometrics* 38(7):e3556, doi:10.1002/cem.3556, Eq. 3–4: distância combinada f=(T²/h₀)·N_h+(Q/q₀)·N_q ≤ χ²(1−α, N_h+N_q) | **corrigido em 2026-08-08** — a versão anterior aceitava se T²≤UCL(T²) **e** Q≤UCL(Q) independentemente (região retangular, não a do método citado); com alpha independente por eixo a rejeição conjunta efetiva era ~1−(1−α)²≈0.0975, quase o dobro do declarado. Propriedade verificada: o "E" de dois testes só pode aceitar ≤ cada teste isolado (P(A∩B)≤min(P(A),P(B))), sempre verdadeiro; a regra combinada nova não tem essa penalidade estrutural | propriedade estrutural + teste de discordância mensurável entre as duas regras | `test_predict_usa_distancia_combinada_nao_regra_retangular`, `test_predict_e_score_matrix_f_concordam` |
| CV-ANOVA (Eriksson, Trygg & Wold, 2008) | Q² = 1 − PRESS/SS_total | caso com valores manualmente calculados (SS_total=20, PRESS=2 → Q²=0.90) | \|Δ\| < 1e-9 | `test_cv_anova_q2_formula` |
| Bootstrap BCa (Efron & Tibshirani, 1993) | propriedades do intervalo (não simulação de cobertura) | predição perfeita → IC=[1,1]; valor observado sempre dentro do IC e em [0,1]; reprodutível com a mesma seed; `n_boot` baixo devolve NaN em vez de um IC enganoso | 5/5 propriedades verificadas | `test_bca_*` (`tests/test_validacao_estatistica.py`) |
| Teste de permutação (*Y-randomization*) | discriminação sinal × ruído | classes separáveis → p baixo (acc=1.000, **p=0.024**); rótulos aleatórios → p alto (acc=0.475, **p=0.781**) | ambos verificados | `test_permutacao_da_p_baixo_com_sinal_real`, `test_permutacao_da_p_alto_com_rotulos_aleatorios` |
| OPLS-DA (Trygg & Wold, 2002; Bylesjö et al., 2006) | propriedades por construção do algoritmo (sem Gram-Schmidt extra): `t_orth ⟂ y`, `t_orth ⟂ t_pred` e predição igual à do PLS com k+1 componentes (y de uma coluna) | binário e 14 classes (alvo via PLS2); auditoria de 2026-11-10 mediu 3e-13, 2e-14 e 4e-14 | < 1e-6 nos testes; ≈ 1e-13 medido | `test_opls_orthogonality_binary`, `test_opls_orthogonality_multiclass` |
| Selectivity Ratio (Rajalahti et al., 2009) | fórmula escrita de forma independente sobre X centrado | SR de X e de X + constante coincidem; bate com a fórmula | rtol 1e-6 | `tests/test_selectivity_ratio_centragem.py`, `test_selectivity_ratio_bate_com_formula_de_referencia_qualquer_lv` |
| DS/PDS (Wang, Veltkamp & Kowalski, 1991) | ridge por janela; alpha escolhido por validação deixando uma amostra de fora | erro de predição após a transferência, em escala de absorbância, abaixo de metade do desvio do teor | — | `tests/test_transferencia_alpha_automatico.py` |

**Reproduzir:**
```bash
pytest tests/test_pipeline_smoke.py::test_plsda_classifier_vs_sklearn_manual \
       tests/test_pipeline_core.py::test_vip_propriedade_soma_igual_p \
       tests/test_pipeline_core.py::test_snv_normaliza_por_amostra \
       tests/test_pipeline_core.py::test_snv_invariante_a_escala_e_offset \
       tests/test_pipeline_core.py::test_q_residuos_limite_bate_com_formula_momentos \
       tests/test_pipeline_smoke.py::test_msc_no_leakage \
       tests/test_classificadores.py::test_compute_t2_ucl_theoretical_usa_formula_tracy_young \
       tests/test_classificadores.py::test_compute_t2_ucl_chi2 \
       tests/test_validacao_estatistica.py \
       tests/test_pipeline_smoke.py::test_opls_orthogonality_binary \
       tests/test_pipeline_smoke.py::test_opls_orthogonality_multiclass \
       -v
```
Ou, para a suíte inteira (inclui os testes acima entre os demais testes de
funcionalidade — não é uma suíte separada):
```bash
pytest -q
```

## O diferencial real: validação *group-aware*

Nenhuma linha da tabela acima testa isso diretamente porque não é uma
fórmula com "resposta certa" externa — é uma **decisão de arquitetura**: toda
validação cruzada do Guaraci (`GroupKFold`/`GroupShuffleSplit` por `mae_id`)
impede que réplicas físicas da mesma amostra (T1/T2/T3) caiam em treino e
teste ao mesmo tempo. Sem isso, a acurácia reportada mede o modelo
reconhecendo a *própria réplica* que já viu — não a capacidade de
generalizar para uma amostra nova. Esse vazamento é comum na literatura de
espectroscopia e nenhum pacote mainstream (scikit-learn, mdatools,
hyperSpec) protege contra ele por padrão.

Consequência prática, já corrigida nesta revisão (ver `CHANGELOG`/commits):
a sensibilidade do DD-SIMCA é estimada por **leave-one-group-out (LOGO)**
em vez de re-substituição — ver a seção "Limitações" abaixo.

## O que NÃO está validado aqui (limitações honestas)

- **Comparação com pacotes de referência: parcial.** Desde 2026-12-26 há oráculos externos
  automatizados para DD-SIMCA, conformal, OPLS-DA, VIP, Selectivity Ratio e Kennard-Stone (seção
  "Oráculos externos" abaixo). O que segue sem referência externa: o agrupamento por réplica
  (`mae_id`) do DD-SIMCA e do conformal, o DUPLEX (só conferido contra implementação independente, ver abaixo) e o SPXY.
- **Conferências externas feitas uma vez, sem teste automatizado.** Em
  2026-11-10, em dado sintético de verdade conhecida, os números de ANOVA,
  Welch, Tukey, Games-Howell, Kruskal-Wallis e Dunn bateram com `pingouin`,
  `statsmodels` e `scikit-posthocs` (diferença máxima 5e-5, a aproximação do
  próprio `statsmodels`); o VIP bateu com a fórmula fechada (3e-13); o
  conformal teve cobertura empírica 0,95 em permutáveis; MCR-ALS e PARAFAC
  recuperaram os perfis simulados (correlação ≥ 0,9999). Isso não é teste
  de regressão: as bibliotecas de referência não são dependências do projeto.
- **Sensibilidade DD-SIMCA depende dos dados disponíveis.** Com um único
  grupo de réplica pura por classe (`mae_id`), a sensibilidade **não é
  validável por LOGO** (retorna `n/a`, nunca um número inflado por
  re-substituição). Ver `MANUAL.md`, seção 2.1.
- **Padrões de pré-processamento + PLS são ponto de partida**
  (ajustáveis por opção, não universais). Isso **não** cobre DD-SIMCA, OPLS-DA, classificação, nem a validação
  *group-aware* via `mae_id`.
- **Partição de validação cruzada: estável por implementação própria, não
  herdada do scikit-learn.** Achado em 2026-08-05 pelo golden test
  (`tests/test_golden_valores.py`): o `StratifiedGroupKFold` do scikit-learn
  **muda a partição entre versões mesmo com `random_state` fixo** — com dados
  idênticos (72 amostras, 3 classes, 24 grupos, `random_state=42`), **42% das
  amostras caíam em fold diferente** entre 1.7.2 e 1.9.0. Isso tornava `Q2`,
  `RMSECV`, acurácia, F1, kappa e o nº de LVs ótimas dependentes da versão
  instalada — incompatível com a alegação de reprodutibilidade que sustenta o
  projeto. O Guaraci passou a usar `StableStratifiedGroupKFold`
  (`guaraci.validacao_estatistica`), que congela a ordenação por hash
  determinístico do id do grupo. **Verificação:** a partição tem hash
  idêntico em scikit-learn 1.7.2 e 1.9.0 (antes: dois hashes diferentes).
  Testada por 9 testes de propriedade, incluindo o que garante que réplicas
  de um mesmo `mae_id` nunca se separam. Mesmo assim, continua sendo boa
  prática citar o ambiente (`requirements-lock.txt`) junto de números
  publicados — o golden grava numpy/scipy/scikit-learn junto dos valores.
- **Bootstrap BCa: propriedades, não cobertura empírica.** As 5 checagens
  confirmam que o intervalo se comporta como deveria (contém o valor
  observado, é reprodutível, degrada honestamente com poucas reamostragens)
  — não uma simulação de Monte Carlo medindo se o IC 95% nominal realmente
  cobre o valor verdadeiro em ~95% das repetições.
- **AG e SPA (Etapa 4, opcionais): nested-CV.** A *fitness*
  do AG e a pontuação do SPA usavam a MESMA CV (`cv_indices`) cujo
  resultado era depois reportado como número final — double dipping por
  construção (a busca otimizava diretamente contra a partição que media o
  resultado). Corrigido com `_avaliar_busca_nested_cv`: a cada fold
  externo, a busca inteira roda de novo usando só os dados de treino
  daquele fold (com uma CV interna própria, não *group-aware*, só para
  guiar a otimização); a máscara resultante é avaliada no fold de teste
  externo, nunca visto pela busca. Custo: a busca roda ~N vezes mais
  (N = número de folds) — aceitável, pois ambos já são *opt-in* e
  documentados como mais lentos.

## Oráculos externos (2026-12-26)

Saídas gravadas em JSON por geradores fora da CI (`tests/oraculos_python/gen_*.py`,
`tests/oraculos_r/gen_*.R`; versões e commits gravados em cada JSON). A CI só lê os JSON; as
bibliotecas de referência não são dependências do Guaraci (`tests/oraculos_python/requirements-oraculos.txt`
lista as do Python). Dados sintéticos em todos os casos.

| Método do Guaraci | Referência | Resultado | Teste |
|---|---|---|---|
| DD-SIMCA (`DDSimca`) | `ddsimca` 1.1.0 (Python, MIT) e `mdatools` 0.16.0 (R, MIT), dos autores do método | T² e Q de objeto novo idênticos (~1e-8); com Q de treino in-sample e N arredondado, como nas referências, h0, q0, Nh, Nq, f, valor crítico e decisão batem objeto a objeto | `test_oraculo_ddsimca.py`, `test_oraculo_mdatools.py` |
| Conformal (`conformal.py`) | MAPIE 1.6.0 e crepes 0.9.1 (BSD) | margem de regressão e conjunto LAC idênticos ao MAPIE; decisão one-class igual ao valor-p do crepes | `test_oraculo_conformal.py` |
| OPLS-DA binário (`OPLSDAWrapper`) | `ropls` 1.47.0 (Bioconductor) | escores preditivo e ortogonais e Y ajustado a ~1e-14 | `test_oraculo_ropls.py` |
| VIP de PLS-DA | `ropls` 1.47.0 | ~1e-12 | `test_oraculo_ropls.py` |
| Selectivity Ratio | `mdatools` 0.16.0 (`selratio`) | ~1e-15 relativo | `test_oraculo_mdatools.py` |
| Kennard-Stone | `prospectr` 0.2.11 (`kenStone`) | mesma ordem de seleção; só o par inicial sai em ordem trocada | `test_oraculo_prospectr.py` |

Acrescentados em 2026-12-29:

| Método do Guaraci | Referência | Resultado | Teste |
|---|---|---|---|
| SNV, MSC, Savitzky-Golay | `prospectr` 0.2.11 (R) | iguais (SNV difere só pela constante √((p−1)/p); SG no miolo, o `prospectr` corta as bordas) | `test_oraculo_preproc_multiway.py` |
| EMSC polinomial (ordens 2 e 3) | `EMSC` 0.9.4 (R) | ~1e-9 | idem |
| PARAFAC não negativo | `multiway` 1.0-7 (R) | fatores a menos de 1 % do máximo, mesmo erro de reconstrução | idem |
| airPLS | `airPLS.py` dos autores (Zhang et al., 2010) | ~1e-16. O `pybaselines` usa outra variante e difere | `test_oraculo_airpls.py` |
| Dunn (Holm e BH) | `scikit-posthocs` 0.20.0 | ~1e-15 | `test_oraculo_estatistica.py` |
| ANOVA, Welch, Tukey, Games-Howell | `statsmodels` 0.15.0, `pingouin` 0.7.0 | ~1e-14 | idem |
| Falta de ajuste | `statsmodels` `anova_lm` | ~1e-14 | idem |
| ASCA (somas de quadrados tipo III, desbalanceado) | `statsmodels` `anova_lm` | ~1e-14 | idem |
| SPXY e Kennard-Stone | `astartes` 1.3.3 | mesmos conjuntos | idem |
| MCR-ALS | `pyMCR` 0.5.1, mesma partida | mesmo LOF, perfis com correlação > 0,9999 | idem |
| N-PLS com um canal | PLS1 do scikit-learn (equivalência teórica) | ~1e-8 | `test_oraculo_osc_npls.py` |
| OSC | propriedade que o define (removido ortogonal a y) | ~1e-9 | idem |
| PLS-LDA | PLS e LDA do scikit-learn encadeados no teste | ~1e-10 | `test_oraculo_formulas.py` |
| EPO, PQN, SPA, SEP/RPD/RER | fórmulas escritas no teste por outro caminho | iguais | idem |
| BCa | `scipy.stats.bootstrap` | até 2 passos de 1/n: convenção de empate diferente (o Guaraci usa a estrita, de Efron e Tibshirani) | idem |
| GLSW | equações publicadas na documentação da Eigenvector, escritas no teste | iguais (`alpha` de lá = n × `alpha` daqui) | `test_oraculo_glsw.py` |
| COW | força bruta sobre todos os limites possíveis (mesma restrição de folga) | mesmo ótimo | `test_oraculo_alinhamento_selecao.py` |
| iPLS (regressão), teste de Wold | dado com resposta conhecida; reta por mínimos quadrados | iguais | idem |
| UVE, CARS, algoritmo genético | **só propriedade** em dado com resposta conhecida (acha o sinal, repete com a semente) | não são comparados com outra implementação | idem |
| CV-ANOVA, graus de liberdade | `process_improve` 2.9.0 (conferência manual) e o artigo | 2A e n−1−2A | `test_validacao_estatistica.py` |

Os testes deste repositório usam só dados sintéticos. Conferir contra outra implementação mostra que a conta é a mesma, não que o método serve
para a sua amostra.

Três métodos são variantes do artigo que citam: o **COW** limita a posição dos limites, não o comprimento dos
segmentos (desvio acumulado maior que a folga não é corrigido); o **CARS** faz um sorteio só, sem a remoção forçada
em dois passos; o **UVE** usa subamostras sorteadas em vez de leave-one-out. O **teste de Wold** usa no eixo a fração
de rótulos mantidos, não a correlação do gráfico usual.

Diferenças achadas, todas registradas nos testes:

- **DD-SIMCA, padrão do Guaraci.** O Q de calibração de cada espectro de treino é leave-one-out
  (leave-one-group-out com `mae_id`; acima de 500 grupos, 100 blocos de grupos inteiros), e Nh/Nq não são arredondados. As referências usam o Q in-sample e
  N inteiro em [1, 250]. Nos 8 pares caso × componentes contra o `ddsimca`, a decisão sobre 30 objetos
  de teste difere em 2, 1, 4, 0, 11, 12, 0 e 4. Trocar só o arredondamento não muda nenhuma; trocar só
  o Q zera todas. Com p ≫ n (20 espectros, 200 variáveis, 3 e 4 componentes) a referência aceita 3 de 15
  membros novos e o Guaraci 14 e 15 de 15; em 40 variáveis o Guaraci aceita 1 a 2 estranhos a mais.
  Leitura: a escolha do Guaraci se sustenta no regime espectral, e custa um pouco de especificidade
  com n > p. Dado sintético: não generalizar para outros dados sem medir.
- **Conformal.** O MAPIE recusa calibrar com n ≤ 1/alpha (n = 19 com alpha = 0,05); o Guaraci aceita
  n = 19, o mínimo da conta k = ⌈(n+1)(1−alpha)⌉ ≤ n. O crepes dá margem maior em n = 19 com alpha = 0,1
  e 0,2 porque calcula o posto com `int((1-confidence)*(n+1))` e trunca 1,9999999999999996 para 1; o
  posto do Guaraci bate com a conta em fração exata para todo n ≤ 2000 nos alphas usuais. Com alpha
  inalcançável (n = 9, alpha = 0,05) o crepes aceita tudo e o Guaraci não aceita nada e avisa, de propósito.
- **DUPLEX (corrigido em 2026-12-26).** `dados_io.duplex_split` atualizava a distância mínima de cada
  conjunto também com os pontos que iam para o outro; a docstring (e o laço do `duplex` do `prospectr`)
  dizem distância ao próprio conjunto. Em 4 conjuntos sintéticos, 30 % a 35 % do treino mudavam. Agora
  bate com uma implementação independente escrita no teste (`test_duplex_usa_a_distancia_ao_proprio_conjunto`). O `duplex` do `prospectr` não serve de
  oráculo: a segunda semente sai errada (índice convertido com dimensões trocadas; em um caso, um par a
  1,44 de distância em vez de 6,54).

## Referências completas

BARNES, R.J.; DHANOA, M.S.; LISTER, S.J. Standard normal variate
transformation and de-trending of near-infrared diffuse reflectance
spectra. **Applied Spectroscopy**, v. 43, n. 5, p. 772-777, 1989.

BYLESJÖ, M. et al. OPLS discriminant analysis: combining the strengths of
PLS-DA and SIMCA classification. **Journal of Chemometrics**, v. 20, n.
8-10, p. 341-351, 2006.

CHONG, I.-G.; JUN, C.-H. Performance of some variable selection methods
when multicollinearity is present. **Chemometrics and Intelligent
Laboratory Systems**, v. 78, n. 1-2, p. 103-112, 2005.

EFRON, B.; TIBSHIRANI, R.J. **An Introduction to the Bootstrap**. New
York: Chapman & Hall, 1993.

ERIKSSON, L.; TRYGG, J.; WOLD, S. CV-ANOVA for significance testing of PLS
and OPLS models. **Journal of Chemometrics**, v. 22, n. 11-12, p. 594-600,
2008.

BOX, G.E.P. Some theorems on quadratic forms applied in the study of
analysis of variance problems, I. **The Annals of Mathematical Statistics**,
v. 25, n. 2, p. 290-302, 1954.

NOMIKOS, P.; MACGREGOR, J.F. Multivariate SPC charts for monitoring batch
processes. **Technometrics**, v. 37, n. 1, p. 41-59, 1995.

TRACY, N.D.; YOUNG, J.C.; MASON, R.L. Multivariate control charts for
individual observations. **Journal of Quality Technology**, v. 24, n. 2,
p. 88-95, 1992.

TRYGG, J.; WOLD, S. Orthogonal projections to latent structures (O-PLS).
**Journal of Chemometrics**, v. 16, n. 3, p. 119-128, 2002.

---
*Última revisão: 2026-11-10. Os valores das linhas da tabela vieram de execuções de
`pytest` (as linhas anteriores a 2026-11-10, de 2026-07-12) e das medidas da auditoria
descritas acima; nenhum foi estimado. Ver `MANUAL.md` para o manual de uso.*
