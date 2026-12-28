# Known limitations

**Audience:** people assessing the methods and numbers · **Status:** manual · English translation of `docs/cientifico/limitacoes.md`; if they differ, the Portuguese file prevails.

What this project **does not guarantee**, written next to the evidence for each point.

## 1. Variable selection and nested validation

**Measured (2026-10-06, `scripts/prova_selecao_aninhada.py`, 30 seeds).** Random labels and 200 pure-noise variables, 60 samples, 3 classes (chance = 0.333). Mean balanced accuracy:

| method | nested (as the pipeline does) | naive (mask chosen with all data) |
|---|---|---|
| VIP >= 1 | 0.344 | 0.715 |
| SR (best 10%) | 0.341 | 0.632 |
| sPLS-DA | 0.346 | 0.689 |
| CARS | 0.339 | 0.537 |
| iPLS (best interval) | 0.318 | 0.406 |
| SPA | 0.316 | 0.339 |

Nested stays at chance for all six; naive goes well above chance for VIP, SR, sPLS-DA and CARS. Evidence: `docs/qualidade/selecao_aninhada_rotulos_aleatorios.json`; regression test `tests/test_selecao_aninhada_rotulos_aleatorios.py`. Both Auto-Benchmarks use preprocessing inside the per-fold `Pipeline` and fixed hyperparameters.

**Still a limitation:**

- **Choosing BETWEEN methods.** Each method reselects variables inside the fold, but picking the best method of the Stage 4 table uses the same validation that measures the result: the winner is optimistic. The program prints that warning. For an honest number, use an external validation that took no part in the choice.
- **Number of latent variables.** Stage 4 receives the `n_opt` chosen by cross-validation on the same data; it is not reselected inside each Stage 4 fold.
- **Quantification (2026-11-29).** In single-model regression (one species, or each pair of `guaraci pares`) `selecao_variaveis_etapa4` runs Full, iPLS and VIP >= 1 with nested CV in calibration, refitting preprocessing and LV number inside each fold (with a shuffled response no method passes R²cv 0.15). The between-methods warning applies; the final model keeps all variables. With several species the selection does not run and the log says so.
- **Pairs table (2026-12-01).** (a) `rpd` uses internal validation (few mixtures) and may disagree with R²cv; use `rpd_cv` = SD(y)/RMSECV. `rpd_holdout` with 3 mixtures has the same problem. (b) RMSECV and RMSEP have a 95 % bootstrap interval over mixtures; with few mixtures it is wide and the percentile is approximate. (c) LOD follows `metodo_lod.md`. (d) `sinal_por_1pct` and `ruido_replicas` use the spectrum preprocessed with a preprocessor fitted on all samples; noise measures only variation between technical replicates, not preparation error. (e) `misturas_suspeitas` is an alert; excluding mixtures after looking at the result makes the error optimistic.
- **Preprocessing fitted once.** `X_processed` uses a preprocessor fitted on all samples (for figures and PCA) and feeds Stage 4. SNV, Savitzky-Golay and AirPLS act spectrum by spectrum (nothing leaks); MSC, PQN and EMSC use a reference spectrum computed from all samples, which leaks only unsupervised information, a small effect. OSC uses the label and is optional; with it on, that input is no longer independent of the label.

## 2. Default method of `guaraci anova` (simulation with known truth)

**Measured (2026-10-07, `scripts/simular_politicas_anova.py`, 600 repetitions per scenario).** Five policies (fixed Tukey, fixed Games-Howell, `auto` by Levene, `recomendar`, Kruskal-Wallis/Dunn) ran under the null of equal means, variance 1:1 to 1:16, n = 4 to 30, k = 3 to 10, normal, lognormal, t(3) and contaminated distributions. Calibration (104 scenarios) chose the policy; an independent confirmation (136 scenarios) checked it. Criterion: family-wise error (FWER) <= 0.06 in every scenario, then highest power. Evidence: `docs/qualidade/politicas_anova_simulacao.md` and `.json`.

**Result: no policy meets the criterion.** The default became **Games-Howell** (above the limit in 18 of 104 calibration and 25 of 136 confirmation scenarios). Tukey (30 and 35) and the recommendation (31 and 33) were behind; `auto` tied in confirmation (25) with higher power (0.75 vs 0.69). Kruskal-Dunn had fewer scenarios above the limit in confirmation (20) but tests another hypothesis (orders, not means). Tukey runs only on request (`--metodo tukey`); with `--bloco` the default is `auto`, because Games-Howell has no blocked version here.

**Where the default fails (Games-Howell FWER, calibration / confirmation):**

| scenario class | mean FWER | max FWER |
|---|---|---|
| equal n and variance | 0.053 / 0.049 | 0.143 / 0.182 (n = 4 with skew or heavy tails) |
| unequal n | 0.051 / 0.051 | 0.093 / 0.108 |
| larger variance in large groups | 0.045 / 0.043 | 0.075 / 0.085 |
| **larger variance in the small group** | **0.090 / 0.087** | **0.207 / 0.270** |

- With reasonable assumptions (normal, equal variances) Games-Howell is at 0.063 in the worst case; Tukey at 0.067 and 0.062.
- The failure concentrates in **high variance in the group with few units**, stronger with skewed data and n <= 8. No tested policy controls the error there; with fewer than 6 units per group treat the result as exploratory.
- Mean power of Games-Howell is 0.68 (Tukey 0.79): the price of better error control.
- **The recommendation lost to the default** (max FWER 0.63 and 0.53, vs 0.21 and 0.27) and was demoted: `--metodo recomendar` shows the diagnosis and suggestion but **runs the default**.
- **Kruskal-Wallis/Dunn** compares distributions, not means: with equal means and different variances it rejects a lot (FWER up to 0.63).

An earlier simulation (2000 repetitions, `docs/qualidade/anova/recomendacao_simulacao.md`) measured the recommendation rule alone: poor at n = 4 and heavy tails. `tests/test_anova_fwer_politica.py` reruns in CI one scenario the default meets and one it does not.

## 3. Kruskal-Wallis and Dunn

They compare distributions (stochastic dominance). They equal a "difference of medians" only if group shapes are similar. Dunn is also not robust to very different variances with unequal n (FWER 0.114 in the 1:10 unequal-n scenario).

## 4. VIP with stability

VIP summarises variable importance **in the fitted PLS model**; it is not selection. `guaraci vip` shows in how many grouped folds each variable passes the threshold but does not reduce the spectrum. Reducing variables by VIP is only valid inside nested validation (item 1).

## 5. Channels and environments

- **Group comparison (`comparar`/`anova`) and `guaraci vip`: command line only.** No web page.
- **Python versions.** `>=3.11` since 1.0.0. CI covers 3.11 to 3.13 on Linux and Windows, 3.14 on Windows and 3.11 and 3.13 on macOS (only on push to master). On 3.14 `rainbow-api` (HPLC/GC `.D` folders) has no build.

## 6. Platform, scope and independent unit

- **The result depends on the independent unit.** Replicates, spectra and CV folds are not independent units: treated as such, p-values and accuracy come out optimistic (measured: 57% false positives with replicates vs 4.8% aggregating by unit). When the design has sessions or batches besides replicates, compare with `unidade_agrupamento: sessao` before quoting a number.
- **macOS only in CI (not supported in this version).** Manual checks cover Windows (Python 3.12) and Linux (3.11 and 3.13, via WSL).
- **Docker only in CI.** CI builds the image and checks the web app starts in server mode, without root and without loading pickle. Analyses inside the container are not tested.
- **HSI has no citable validation with real data.** The per-pixel flow runs on synthetic data in the suite; real-data work was local, with a set without a formal licence. The ENVI reader was compared on 2026-12-27 with the `spectral` library (42 combinations on generated cubes, not recorded in the repository).
- **Format readers: synthetic vs real files.** Suite tests use files written by the project itself (self-consistency, not validation); for OPUS and Agilent/Waters the reading library is replaced by a stand-in. A run against real vendor files (2026-11-20, before reader changes; reading only) exists only in the maintainer's checkout (`docs/qualidade/rodada_local_formatos_reais.json`). OPUS, ANDI-MS, Agilent and Waters were also checked with public files of other projects (4 OPUS, 8 ANDI-MS, 12 Agilent/Waters), without comparison to vendor software. On 2026-12-27, not versioned: SPC against SpectroChemPy (65 public files: 19 equal, 30 it did not open, 6 refused by GUARACI by version, 10 different: multi-spectrum files where only the first is read with a [CUIDADO] warning, one XYTRACE with a nonsensical reference and axis rounding); `.sp` against `specio` (2 equal); Bruker NMR against `nmrglue` (3 equal). Agilent/Waters are compared with the decoder itself (`rainbow`), so not independent. **Horiba EEM has no independent check at all.** For a format never tested with a real file from your instrument, check one known sample first.
- **Newer readers (2026-11).** `.mat` checked with 126 public test files (122 read, 4 refused; shapes checked, not values); none is a hyperspectral cube or a chemometrics-toolbox `.mat`: a PLS_Toolbox DataSet or MATLAB `table` is not read. GC-FID `.D` checked with a single real public file, not against Agilent software; on Python 3.14 `.D` is not read. LC-MS and XRF come in as tables: tests use documented export layouts, not an instrument file.
- **Python 3.14 only on Windows** in CI (Linux run once by hand on 2026-11-20). Versions before 3.11 or after 3.14 untested.
- **Savitzky-Golay and gaps in the axis (fixed 2026-11-29).** SG runs on each contiguous stretch and does not cross a gap. AirPLS, SNV, MSC and EMSC still work over what remains; the AirPLS baseline at the junction was not measured.
- **Malformed files (2026-11-20 battery).** The same table as CSV variants, Excel and `.mat` v5/v7.3 gives the same X, axis, classes and groups and the same RMSEP. Four silent failures were found and fixed (truncated `.dx`, UTF-16 CSV, empty spreadsheet rows, skipped files only logged). NaN and Inf stop the pre-flight naming sample and variable. **Not covered:** the ignored-files list applies to spectrum folders, not image, HSI and EEM modes; a skipped file does not change the exit code of `guaraci run`.
- **Regression holdout that does not generalise.** When holdout R² is negative or RMSEP exceeds 2x RMSECV, the log and summary say the model did not generalise; a holdout sample predicted far outside the calibration range raises an [ALERTA]. There is still no per-sample diagnosis (leverage, Q residual) on the holdout. **RPD:** `rpd` is computed in internal validation; the holdout has `rpd_holdout`, `sep_holdout` and `rer_holdout`, which are the ones to quote.
- **`auto` classifier and the 100-unit limit.** The cut between PLS-LDA and PLS-DA was chosen from a few public sets and is not a demonstrated threshold; near 100 units, fix `classificador` and compare.
- **Free questions to the assistant are left for v1.1+.** It answers only from the catalogue, by rule, offline.
- **Defaults are a starting point**, following cited literature; they are not universal. Confirm with your own external validation.
- **No external use yet.** No external user, release or citation; the tester guide is `docs/usuario/guia_do_testador_externo.md`.

## 7. What mutation testing covers (and what not)

- ANOVA, its CLI and VIP have the full run (`docs/qualidade/anova_blindagem.md`). In the other core modules mutation was applied only to **lines changed** since the last full check: 99 of 100 mutants killed and the survivor classified as equivalent. Older lines were not mutated in this round.
- **Not mutated:** `hsi_extras` and `auditoria_delineamento` (changed lines), left for v1.1.
- **Equivalent mutants are classified by hand** (`docs/qualidade/anova/mutantes_classificados.json`). Cosmetic mutants are not asserted by tests.
- **100 % coverage does not prove correctness.** It measures what ran, not what was checked. Scope is src/guaraci, with 50 excluded lines; app_quimiometria.py and scripts are out.

## 8. Open findings of the 2026-11-10 audit

The audit fixed DS/PDS, Selectivity Ratio, the linearity verdict and others; after 1.0.0 the Kennard-Stone and Duplex seed became exact (see `CHANGELOG.md`). Still open:

- **RPD bands.** The cuts (2.0 / 2.5 / 3.0 / 5.0) are a practical agricultural-NIR convention without a single verified source. Treat the band as guidance and compare RMSEP with your official method's criterion.
- **LOD and LOQ depend on `erro_referencia`.** Without the reference method error they use the calibration error (RMSEC), which may be optimistic if the model is overfitted. See `metodo_lod.md`.
- **Classification names in quantification runs.** The output folder is `PLSR_OE_...` (exploration: `PCA_OE_...`); the file `modelo_plsda.joblib` keeps the `PLSDA` prefix even in quantification, to keep saved models readable. Numbers and warnings are the regression ones.
- **Figures: language and decimal separator.** Figures follow the session language (English until someone chooses Portuguese with [I] or `GUARACI_IDIOMA=pt`). In Portuguese they use a decimal comma (`GUARACI_DECIMAL=ponto` restores the point); CSV tables keep the point on purpose.
- **Console language.** With no language chosen everything is in English. The core still writes its log in Portuguese and a console translator turns it into English line by line; coverage is what the 13 guided examples, `demo` and the short commands print. Messages from other paths may come out in Portuguese. The log file on disk, the `.txt` summary of `transferir` and the `manual` are still in Portuguese.
- **DS/PDS and VIP/SR tests.** Surviving mutants were closed with independent oracles (15 of 16 killed; the survivor is equivalent). Other core modules keep the coverage of section 7.
- **DD-SIMCA on clean data.** It flags 2 to 12 samples as atypical in 300 clean Gaussian points (6 of 27 in the demo). With alpha = 0.05 this is expected (about 5 %): read "atypical" as candidates for inspection, not defects.
- **External oracles (partly fixed; extended 2026-12-26).** PLS1, VIP, MSC, SNV, T², Q and their limits are checked against R (`pls`, `prcomp`, `qf`/`qchisq`) to machine precision (SNV differs only by the standard-deviation convention). Since 2026-11-29 PLS-DA and Savitzky-Golay too; since 2026-12-26 binary OPLS-DA and PLS-DA VIP against `ropls`, Selectivity Ratio and DD-SIMCA against `mdatools`, Kennard-Stone against `prospectr`, DD-SIMCA against the authors' `ddsimca` Python package, and conformal against MAPIE and crepes. DD-SIMCA matches object by object when its two deliberate choices are swapped for theirs; by default the decision differs in 0 to 12 of 30 objects per case, entirely from the leave-one-out training Q. With p >> n the reference accepts 3 of 15 new members and GUARACI 14 to 15 of 15. The DUPLEX bug was fixed on 2026-12-26; the rest of DUPLEX has no external reference. Replicate grouping (`mae_id`) in DD-SIMCA and conformal has no equivalent in the references and is checked only against closed formulas and simulation.
- **Scale (measured up to ~19,000 spectra).** `scripts/medir_escala.py`, N2, synthetic, 4 cores. With 300 points: 216 spectra in 22 s, 972 in 44 s, 4,752 in 138 s, 9,477 in 281 s, 18,927 in 866 s; peak memory 890 to 953 MB. Time grows faster than linearly beyond ~9,500. **Long spectra cost more than many spectra:** 1,917 spectra of 2,000 points took 697 s. For thousands of points, resample or cut the range first. Kennard-Stone and SPXY are O(n²). No measurement above 19,000 spectra or on another machine.

## Content of a new sample by predicted class

In a model without adulterant identification, screen 3.3 picks the content model by the class PLS-DA predicts. In a synthetic check (three classes, two almost equal, 180 spectra outside training) the class was wrong in 10 and the content error there was 11.9, against 0.71 with the right class; per-sample alerts flagged 2 of the 10. With two classes identical in the spectrum it was wrong in 60 and no alert fired. The program **does not detect a wrong class** per sample: use `classe_errada_no_treino` and `teor_se_outra_classe`, and confirm by a reference method when the class choice would change the decision. The check used synthetic data only.
