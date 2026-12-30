# GUARACI MANUAL — CHEMOMETRICS PLATFORM

**Audience:** everyone · **Status:** manual · **Applies to:** the program version that ships this text (`guaraci --version`); the change history is in `CHANGELOG.md`, on the project page. English translation of `MANUAL.md`; if they differ, the Portuguese file prevails.

> Instruction manual for the project's features. Updated at every relevant
> change of feature, interface or workflow. For installation, citation and
> licence, see `README.md` (on the project page, <https://github.com/ErleySC/guaraci>).

**GUARACI** is a multi-technique chemometrics platform for authenticating and
characterising complex matrices from any spectral or tabular data (FT-NIR,
NIR, MIR, Raman, UV-Vis, chromatography). Whatever is specific to one matrix
lives in a **profile** (`guaraci/perfis_matriz/*.yaml`), never in the source
code; see the section "Technique profiles".
It covers the whole scientific workflow (exploratory analysis,
classification, authentication, quantification and publication reports) with
strict statistical validation and protection against replicate leakage at
every step.

## CONTENTS

0. [First steps (start here)](#0-first-steps-start-here)
1. [The three ways of using it](#1-the-three-ways-of-using-it)
2. [Analysis modes and scientific goal](#2-analysis-modes-and-scientific-goal)
3. [Output structure of the results](#3-output-structure-of-the-results)
4. [Input data sources](#4-input-data-sources)
4b. [Technique profiles and blind mode](#4b-technique-profiles-and-blind-mode)
5. [Scientific features](#5-scientific-features)
6. [Typical flow in the web interface](#6-typical-flow-in-the-web-interface)
7. [Module map (for developers)](#7-module-map-for-developers)
8. [Development](#8-development)
9. [Known limitations](#9-known-limitations)
10. [Frequently asked questions and common problems](#10-frequently-asked-questions-and-common-problems)
11. [Glossary](#11-glossary)
12. [Minimum requirements](#12-minimum-requirements)
13. [How to report an error](#13-how-to-report-an-error)
10. [References](#references)

---

## 0 First steps (start here)

This path takes you from zero to your first result, in order, without knowing
the project or chemometrics. If you get stuck, write down **where** and
**why**: that is the most useful information you can give.

**1. Install** (once; needs Python 3.11 or newer). In the project folder:

```bash
pip install -e .
```

For the visual version and the PDF/Word/Excel reports, also install the extras:
`pip install -e .[web,reports]`.

Some formats and features depend on optional packages that the base install does not bring: `opus`
(Bruker OPUS), `spc` (Thermo/Galactic SPC), `rmn` (Bruker NMR folder), `hplc` (Agilent/Waters
folder), `multiway` (PARAFAC), `imagem` (image texture) and `robusto` (DD-SIMCA PCV).
Screen `[2.4]` writes `(extra: pip install ...)` next to the format when the package is missing and
warns you when you choose it; `guaraci doctor` and `guaraci checar` list what is missing and
which techniques are affected. To install everything at once:
`pip install ".[all]"` (from inside the cloned folder; for development: `pip install -e ".[all]"`).

**Techniques added to screen `[2.4]`:** `GC-FID`, `LC-MS` and `FRX/XRF`. GC-FID reads the Agilent `.D` folder
(`hplc` mode, and the screen records `hplc_detector: FID`; choosing HPLC again sets the detector back to `UV`) or a
CSV table: signal by retention time (mean centring) or peak areas, such as a profile of fatty acid methyl
esters (for few variables on different scales, change the preprocessing to
autoscaling in `[2.3]`). LC-MS reads only the sample × peak table exported by the instrument software
(the raw file is not read; autoscaling after log). XRF uses the same `multielementar` reader as ICP.
None of the three is validated with real instrument data; the evidence for each technique is in `guaraci confianca`.
If you prefer GUARACI to install only what is missing (browser, reports and the readers available for your Python,
without `xgboost` and `shap`), run `guaraci doctor --instalar`: it shows the list, asks for confirmation (`--sim` does not ask)
and uses the `pip` of the same Python as GUARACI.

**2. Check the environment.** This command says whether any dependency is missing (and writes a file
`guaraci_doctor.txt` in the current folder):

```bash
guaraci doctor
```

**3. See it work with test data** (needs no file of yours; takes a few minutes and writes everything to a
`GUARACI_Demo/` folder **inside the folder where you ran the command**; on Windows, when it finishes it opens
the file explorer on that folder):

```bash
guaraci demo
```

At the end it shows the path of the results. Open the figures folder
(`Graficos/`, or `Figures/` in an English session) and the file
`resumo_modelo.txt` in the reports folder (`Relatorios/` or `Reports/`), which holds the numbers.

**4. Use your data.** Organise a folder with **one subfolder per class**
(for example, `data/ClassA/`, `data/ClassB/`), each with the spectra of that
class (`.dx` files), or a CSV table with a class column. Then open the
assistant:

```bash
guaraci
```

In the menu, type **`2`** (Data). The screen lists the fields, each with a
number (numbers may change, so go by the **name**, not the number):
- **Input mode**: `dx` (`.dx` spectra in folders), `csv` (a table), or one of
  the instrument formats (`opus`, `spc`, `sp`, `rmn`, `hplc`, `gcms`, `eem`);
- for `csv`: **CSV file** (path of the file: `.csv`/`.txt`, Excel `.xlsx` or a
  MATLAB/NumPy/HDF5 matrix `.mat`/`.npz`/`.h5`) and **Class column** (name of
  the column that says the class; default `classe`);
- for the others, the **input folder** is on screen **`[2.2]` Project**;
- **Input signal** (`sinal_entrada`): if the instrument exported
  transmittance, reflectance or raw intensity, Guaraci converts it to
  absorbance before anything else: `transmitancia` (A = −log₁₀T),
  `reflectancia` (log 1/R), `kubelka_munk` ((1−R)²/2R) or `feixe_simples`
  (single beam, A = −log₁₀(I/I₀), with the blank I₀ in `sinal_referencia`: a
  `.dx`/`.csv`/`.txt` file or the class name of the blank spectra, which leave
  the study). T and R as fraction or %. Prediction reapplies the same
  conversion; a file that is already in absorbance but declared as T is
  refused with an explanation.

Each change asks for confirmation (`y`) and one Enter to continue. If you have
no data of your own, generate an example file (**invented** numbers):
`python scripts/gerar_dados_exemplo_teste.py` creates `dados_exemplo.csv`.
Go back with **`0`** and type **`R`** (run). The assistant shows a checklist before starting and a progress
panel while running. To run without the menu, from a `config.yaml` file:
`guaraci run config.yaml`. Prefer clicking? `guaraci web` (local mode; `streamlit run app_quimiometria.py` starts server mode, upload only; see `guaraci manual seguranca`)
opens the visual version, with the same steps in the side bar (Project →
Data → Preprocessing → Model → Validation).

**5. Where the results are.** In a new folder inside the output folder
(default `resultados_guaraci/`), with the figures, tables, reports and models
subfolders. `model_card.md`, in the reports folder, is the page that summarises
what the model does and what it does not do.

**6. How to read the result without being a specialist.**
- *Balanced accuracy*: from 0 to 1, how well the model gets **each class**
  right on average (1 = everything right). It is the main score of
  classification.
- If the summary says **"not validated"** or **"n/a"**, that is not a defect:
  the program is refusing to give a number your data do not support (too few
  independent samples). Take it seriously: it is the most important feature of
  GUARACI, not a failure.
- Several measurements of the **same physical sample** are treated as one group
  (never split between training and test). That is why the numbers are lower,
  and more honest, than in programs that do not do this.

**7. Maturity notices, in plain language.**
- *Instrument drift monitoring (MSPC)*: the default thresholds are a starting
  point, not universal, and can be changed by option. Treat it as an alarm to
  confirm, not a verdict; it may take up to one batch to warn.
- *Fusion of two techniques (e.g. NIR + MIR)*: it **does not always improve**
  on the best single technique. Use it only to compare.
- *Data augmentation (VRM)*: small effect (~0.2–1%); experimental and in no
  menu, only by code.
- *Dual-sPLS*: appears in the regression benchmark; may improve some fits and
  be neutral in others. It is not an automatic replacement for PLS.
- *Special techniques (`[3.5]`)*: exploration tools; their results help you
  **understand** the data, they do not replace validation of the main model.
- *Hyperspectral imaging (`[3.6]`)* is terminal only and still a prototype.

Details of each item are in the following sections and in section 9.

---

## 1 The three ways of using it

The code is in the `guaraci` package (in `src/`). Install once with
`pip install -e .` (which provides the `guaraci` command); without installing,
use `PYTHONPATH=src`.

| Way | Command | For whom |
|---|---|---|
| **Web (Streamlit)** | `guaraci web` (local) · `streamlit run app_quimiometria.py` (server mode) | Visual use, side navigation in 4 groups + Home/Visualisation screens. Public demo: <https://guaraci.streamlit.app> |
| **Terminal assistant** | `guaraci` (or `PYTHONPATH=src python -m guaraci.guaraci`) | Interactive colour menu, without editing code |
| **Direct pipeline** | `guaraci run config.yaml` (or `python -m guaraci.pipeline --rodar`) | Automated run from `config.yaml` |

The three share the same engine (`pipeline.py`) and the same configuration
format (`config.yaml` / `Config` class): results do not diverge between them
**when they read the same file**. But each reads a different file:

| Way | Which `config.yaml` |
|---|---|
| Assistant (`guaraci`) | `~/.guaraci/config.yaml` (the path is printed on opening) |
| `guaraci run [file]` | the given `file`; with no argument, `./config.yaml` (the path is printed) |
| Local web (`guaraci web`) | edits and uses the session's configuration; writes to `~/.guaraci/` only what you save |
| Web server | none (upload only; configuration isolated per session) |

Edits made in the assistant's menus apply only to the session until you run or
save; leaving without running does **not** save.

`guaraci run` with no argument warns (`[AVISO] O menu interativo guarda a configuracao em ...`) when there is a
`~/.guaraci/config.yaml` different from `./config.yaml`: to run what you set up in the menu, pass its path.

> **Language of figures:** all figure texts (axes, titles, legends) are in **English**, the publication language; the interface and reports follow the chosen language. In line figures (ROC, mean spectra) each class has, besides colour, its own **line style**, readable with colour blindness and in black-and-white print.

> **Screen reader?** Run the CLI with `GUARACI_MODO_LINEAR=1`: the screen is not cleared at each action and boxes lose their drawing characters, so the reader reads only new content. `NO_COLOR=1` also removes colours and bold.

> **Light-background terminal?** The CLI uses colours designed for a dark background. On white, run with `GUARACI_TERMINAL=claro` (or let the terminal set `COLORFGBG`); all colours then have contrast ≥ 5:1.

### 1.1 Pre-run checklist (terminal)

Before you confirm the run (`[R]`), the terminal assistant shows a checklist
with a cheap scan of the `.dx` files (~0.3 s for thousands of files: it reads
only the JCAMP-DX header, not the 8192 spectral points), which anticipates two
effects that **change the N of the analysis** and used to appear only in the
middle of the log, after the run had started:

- **Discarding for incompatible spectral range**: real datasets may mix
  acquisition windows (e.g. full NIR `[0, 15797]` vs. a narrow range
  `[300, 4000]`); the engine keeps only the dominant range and discards the
  rest. The checklist shows how many spectra will be discarded and of which
  species, before running.
- **Samples without `mae_id`** (the identifier of the physical sample): they
  enter the analysis **without** protection against replicate leakage (the
  central feature of the project). The checklist says how many.

It also shows a **time estimate** (a range, not an exact value, e.g.
`~6-15 min`), calibrated on real measurement, not a rule of thumb. When
`n_jobs_permutacao=1` and there are many permutations, the checklist suggests
raising that value: the result is identical (same seed, same partition), only
the run time changes.

**Class with a single independent unit.** Validation requires at least two units
(physical samples or `mae_id` groups) in each class: a class with only one cannot be
in training and in test at the same time. In Classification and Quantification, before running,
the program lists these classes and asks whether to remove them from this analysis (`(y/N)`;
`(s/N)` in Portuguese). If you answer yes, they go to the `excluir_classes` field and the analysis runs without more
questions; to bring them back, clear the field in **Data**. If the lack of units only
appears after the holdout is set aside, the analysis stops with "Cross-validation impossible",
shows the classes and offers to remove them and run again. In the **Exploratory** goal nothing is
removed (section 2.2).

**Class with two units.** The holdout takes neither: both stay in training, because cross-validation
needs two, and the program warns that this class is not tested in the holdout. Validation then uses 2
folds for all classes.

### 1.2 Real-time progress panel (terminal)

When run through the terminal assistant, the execution is followed by a live
panel (*Rich* library) that shows at each moment: the resolved scientific goal
(section 2), the real percentage of progress and the current step (read
directly from the engine log, not estimated from elapsed time), the estimated
time remaining, the list of figures already finished against the total planned
for the goal, and the non-fatal warnings issued during the run. The same log
capture feeds the progress bar of the web application.

When the analysis ends, with success or error, the panel closes, the screen returns to the terminal
and the summary (or the error message) appears, followed by "Enter to continue". On Windows, console
quick-edit is turned off during the analysis, because a click on the window
paused the output and looked like a freeze. If the log goes 120 s without a new line, the program writes
the stack of all threads to `~/.guaraci/travamento_*.txt`, to attach to an error
report (section 13); the analysis continues.

---

## 2 Analysis modes and scientific goal

The **analysis mode** defines what the pipeline does. In the interface the modes
have friendly names; internally they are identified as N1/N2/N3.

### 2.1 The three levels (N1 / N2 / N3)

> `N1`/`N2`/`N3` is the internal code of `cfg.level` (used in `config.yaml`,
> never shown as the main term in CLI/web). In the name of the output folder
> (section 3), each level becomes a friendly word: `N1`→`PorEspecie`,
> `N2`→`Autenticacao`, `N3`→`Quantificacao` (old versions wrote the raw `N1`/`N2`/`N3` in the folder name).

- **N1: Classification (by species).**
  Identifies which class each sample belongs to (species, variety, type: the
  name comes from the technique profile). Method: **PLS-DA** or **PLS-LDA**
  (field `classificador`, end of this section) with anti-leakage `GroupKFold`
  (the replicates T1/T2/T3 of the same sampling point are never split between
  training and validation).

- **N2: Discrimination (pure vs. adulterated).**
  Authenticates purity **per species** with *one-class* **DD-SIMCA** (T² and Q
  residuals with acceptance limits specific to each class).
  **Sensitivity** (fraction of pure samples accepted) is estimated by
  **leave-one-group-out (LOGO) by `mae_id` replicate**, not by
  resubstitution: for each replicate group the model is retrained on the others
  and tested on the group left out. Every figure, table and report shows the
  **number of groups** next to the sensitivity; with **fewer than 10 groups**
  the value comes with an uncertainty warning (exploratory), and with **only
  1 group** of pure samples it is reported as `n/a (not validated)`: without
  independent replication no validation is possible. Specificity (rejection of
  adulterated samples) remains a legitimate external measure.

  With no training sample (`puros` mode and no pure sample), DD-SIMCA **is not
  calibrated**: the summary says so and no sample is accepted or rejected.

- **A single class in the set** (any level, for example quantification of one
  species only): PLS-DA has nothing to separate, so **T² and Q are computed on
  the PCA** (the summary shows `Espaço de T2/Q`, the space used for T²/Q),
  including for new samples predicted with the exported model.

- **N3: Quantification (% of adulterant).**
  Estimates the adulterant content by **PLS regression calibrated per species**
  (`pls_regression_by_species`). It also reports the **analytical figures of
  merit** (LOD, LOQ, sensitivity, analytical sensitivity γ and selectivity)
  following Valderrama, Braga and Poppi (2009), computed automatically from the
  physical replicates (T1/T2/T3) of each species.
  **LOD/LOQ as an interval, not a point:** the instrumental noise (`delta_x`)
  used in LOD/LOQ is itself an *estimate* with limited degrees of freedom (few
  physical replicates per species), so reporting only the point value hides
  that uncertainty. Each LOD/LOQ comes with a **confidence interval** (95% by
  default, by chi-square on the pooled variance; it is the uncertainty of the
  noise estimate, a GUARACI construction). The LOD itself follows Allegrini and
  Olivieri, 2014: it includes the leverage and the error of the reference method
  (`erro_referencia`; without it, the calibration error), and is the upper limit
  of a range, shown next to the **range and standard deviation of the
  validation set**: a small LOD says nothing on its own if the validation
  content varied little. It appears in the console, in `resumo_modelo.txt` and
  in `model_card.md` always together with the point LOD/LOQ, never alone.
  Besides the text block, these figures of merit have a **dedicated figure**
  (`figS3_merito_regressao.png`, see section 5): LOD/LOQ and selectivity per
  species side by side, with an explicit "n/a" for species without enough
  physical replicates to estimate the noise. **Unit:** LOD, LOQ, RMSEP and the
  validation range are in the unit of the reference content of your data (there
  is no fixed "%"): read the number in the unit in which you gave the
  concentration.
  **Three-state decision range:** every predicted content is categorised:
  `nao_detectavel` (not detectable: below the lowest LOD), `zona_cinzenta`
  (grey zone: between the lowest LOD and the LOQ, detection possible but
  quantification unreliable) and `quantificado_com_confianca` (quantified with
  confidence: ≥ LOQ). The columns `faixa_decisao`, `lod` and `loq` are written
  to the prediction CSV of the **CLI and of the Prediction tab of the web app**
  (parity guaranteed by `tests/test_paridade_predicao_cli_web.py`); on the web
  the column is coloured and a summary counts the samples in each range. When
  the species model has no stored LOD/LOQ (or it cannot be computed, for lack
  of replicates), the range is `None` and the interface says so, never "not
  detectable" by omission.
  **RPD/RER** (`chemometric_stats.rpd_rer`): SD/SEP ratio and range/SEP, with
  Williams' (2014) interpretation bands, included in the pooled result of
  `pls_regression_by_species`. The calibration/validation *split* of this
  regression accepts two methods through `divisao_calibracao` in `config.yaml`
  (in the code, `cal_val_split`; an advanced hyperparameter, like
  `ipls_intervalos` and `vip_limiar`): `"aleatoria"` (default, *group-aware*
  `GroupShuffleSplit`) or `"kennard_stone"` (Kennard and Stone, 1969: most
  representative coverage of the spectral space instead of random; with
  physical replicates, each T1/T2/T3 group is collapsed into a mean spectrum
  before selection, keeping the same rule of never splitting replicates between
  calibration and validation).
  It also produces the **species × adulterant heat map**
  (`fig_heatmap_species_by_adulterant.png`): one **R²cv** (R² in *group-aware*
  cross-validation, which measures how well the content is predicted for
  samples not seen in training) per combination of species and adulterant. It
  exists because a regression that *pools* the adulterants of a species hides
  that some adulterants simply **cannot be quantified** (the signal drowns in
  noise). Each cell **below the acceptance threshold (R²cv = 0.70)** appears
  **hatched and in bold** (it never disappears), a cell without enough data is
  grey with "n/a", and the title and `resumo_modelo.txt` carry the **failure
  count** (e.g. "3/9 combinations below R²cv = 0.70"), so that a quantification
  that works only for some combinations is not read as a general success. The
  adulterant of each sample is derived from `mae_id`. *(In synthetic mode,
  enable with `sintetico_adulterantes` in `config.yaml` (in the code,
  `synthetic_adulterants`), e.g. `["S","M","A"]`.)*

**Classifier (`classificador: auto | plsda | plslda`).** `auto` (default) counts the **independent
units** (physical samples, that is the `mae_id` groups when they exist; otherwise the samples):
with **fewer than 100** it uses PLS-LDA (LDA on the PLS scores, with shrinkage), with 100 or more it uses
PLS-DA. With few samples per class PLS-DA was far behind (0.75 against 0.995 balanced
accuracy on a public set of 96 samples and 7 classes), but it is the reference method when there are
plenty of samples. The choice appears in the log (`[CONTEXTO]`), in `config_efetiva.yaml` and in
`ajustes_automaticos.json` in the reports folder. Writing `plsda` or `plslda` fixes the method and `auto` does not
interfere. It does not decide in quantification or in exploratory mode, and falls back to PLS-DA if there are fewer
than 2 samples per class (LDA cannot estimate the covariance). The limit of 100 is a practical choice measured on
a few datasets, not a theorem; if your case is near the border, fix the method and compare. If you have
results published with the previous program, write `classificador: plsda` to reproduce them.

In PLS-LDA the class decision (accuracy, confusion matrix, AUC) comes from LDA, but **R2Y, Q2,
CV-ANOVA and Wold's test come from the PLS regression**: the LDA probability saturates at 0 and 1 and would give
Q2 = 1.0 on any well-separated set.

### 2.2 Scientific goal: Exploratory, Classification, Quantification

Besides the N1/N2/N3 level, each run resolves a **scientific goal**
(**Exploratory**, **Classification** or **Quantification**) which determines
**exclusively** which figures, calculations and report fields are produced.
This layer (`modos_analise.py`) was introduced after a quality audit found that
levels N2 and N3 produced **exactly the same set of figures** (including the
regression figure inside a classification run, and vice versa), mixing results
of different purposes in the same output folder.

The `objetivo` field (in `Config`/`config.yaml`, default `"auto"`) derives from
the level when not set explicitly, keeping the historical behaviour:

| Level | Derived goal (`auto`) |
|---|---|
| N1 | Classification |
| N2 | Classification |
| N3 | Quantification |

It can be overridden with `"exploratorio"`, `"classificacao"` or
`"quantificacao"`. The **Exploratory mode** produces only the unsupervised
analyses (PCA, HCA, *loadings*, preprocessing), with no PLS-DA or regression:
useful for a first look at the dataset before committing to a supervised model.

In Exploratory mode **only PCA runs**: there is no PLS-DA, cross-validation, holdout or exported model (so there is
no prediction from that folder). The plots use all samples and all classes, even if a class has a single
unit. The run folder receives:

- a PCA-only summary and *model card* (variance per component, T² and Q limits, samples above them);
- `amostras_identificadores.csv` with the scores (`PC1`, `PC2`, ...), with no predicted class;
- its own PCA PDF, Word, Excel, LaTeX and PowerPoint reports.

T² and Q use the smallest number of components reaching 95 % of the variance (at least 2). The limits are computed on the
same samples as the PCA, so Q tends to be optimistic for new samples. The design checks that only judge a
validated model (grouping, independent unit, n per class) do not apply.

**What each goal produces:**

| Goal | Relevant figures/reports |
|---|---|
| **Exploratory** | PCA (*scores*), HCA (dendrogram), PCA *loadings*, PCA *biplot* (scores + loadings overlaid), effect of preprocessing |
| **Classification** | PLS-DA (*scores*), confusion matrix, ROC/AUC, VIP, selection of LVs (latent variables), Selectivity Ratio, DD-SIMCA, OPLS-DA, Stage 4, Wold's test, holdout, Martens' test, Auto-Benchmark, Monte Carlo CV, SHAP |
| **Quantification** | PLS regression + analytical figures of merit (LOD/LOQ/SEN/SEL) |

**General context** figures, namely **mean spectra per class** (band =
±1 standard deviation, raw data before any modelling), PCA *scores* (overview)
and the T²/Q *outlier* panel, appear in **any** goal, because they give valid
chemical and diagnostic context whatever the specific purpose (the first does
not even depend on a fitted model: it is just the raw data grouped by class).

**Performance:** filtering by goal does not only suppress the *figure*, it also
avoids the expensive **computation** that only classification would need. The
permutation test (*Y-randomization*, typically 200 resamples) and the BCa
confidence interval of the classification metrics (accuracy, balanced
accuracy, F1, Cohen's kappa) are computed only when the resolved goal is
Classification; otherwise these steps are skipped entirely (measured: about
75% less total time for a Quantification run compared with an equivalent
Classification run), and the corresponding fields disappear from
`resumo_modelo.txt`/`model_card.md` instead of appearing as values not
computed.

**Figure curation by type of analysis (additional rules):**
- **DD-SIMCA** (authentication of purity) is an **N2** concept. In **N1**
  (classification by species) the toggle `ddsimca`/`run_ddsimca` is
  **ignored with a warning**: it adds nothing to a species identification
  study. In N2 it is always switched on automatically (no need to configure).
- **OPLS-DA** is not specific to any level: in Guaraci it discriminates
  **species** (same target as PLS-DA, via PLS2 when there are more than two
  classes), so it remains available as an extra in the Classification goal.

**Factory default set (~8 to 10 "*core*" figures), any level:** mean spectra
per class, PCA (*scores*), PLS-DA (*scores*), T²/Q *outliers*, confusion matrix,
ROC/AUC, LV selection curve, VIP + Selectivity Ratio, plus *bootstrap* VIP and
*holdout* evaluation when the respective parameters are active (default). N2
adds the DD-SIMCA acceptance figure; N3 adds the PLS regression figure and the
dedicated analytical figure of merit. Everything else (OPLS-DA, Stage 4 variable
selection, PCA *biplot*, comparison of preprocessing *pipelines*, comparative
HCA, Wold's test, CV-ANOVA, Auto-Benchmark, Monte Carlo CV, SHAP, detailed
figures `figuras_detalhadas`) is *opt-in*: you switch it on when you want to go
beyond the default set.

---

## 3 Output structure of the results

Each run writes its results into a folder hierarchy that separates
**sample/dataset**, **scientific goal** (section 2.2) and content by category:

```text
<output_root_folder>/
  <Sample>/
    <Mode>/
      <Run>/
        Graficos/      # Figures/ in an English session
        Tabelas/       # Tables/
        Relatorios/    # Reports/
        Modelos/       # Models/
```

- **`<Amostra>`** (sample): identifier of the dataset. It comes from the free
  label `tag` (key `tag` in `config.yaml`; in the CLI, screen `[2.2]` Project)
  when filled in; otherwise it is derived from the input mode (name of the CSV
  file, name of the spectra folder, or `"sintetico"` for test data).
- **`<Modo>`** (mode): friendly label of the resolved goal:
  `Exploratorio`, `Classificacao` or `Quantificacao`.
- **`<Execução>`** (run): unique identifier of the run (level, preprocessing and
  date/time), in the form `<PREFIXO>_<slug-do-nivel>_<preproc>_<YYYYMMDD_HHMMSS>`, with `PREFIXO` = `PLSDA_OE` (classification), `PLSR_OE` (quantification) or `PCA_OE` (exploration).
  `<slug-do-nivel>` is the friendly name of the level (`PorEspecie`/`Autenticacao`/
  `Quantificacao`; old versions used the raw `N1`/`N2`/`N3` here).
- **`Graficos/`** (`Figures/` in an English session): all figures (`.png`/`.pdf`/`.svg`, according to
  `output_format`). Run through the `guaraci` command, they go into subfolders
  per analysis group (`01_dados_preprocessamento/`, `02_exploracao_PCA_HCA/`,
  `03_PLS-DA/`, ..., `07_DD-SIMCA/`, `10_quantificacao/`): figures in the same
  folder corroborate each other, and the folder's `README.txt` says what each group shows.
  Through the API (`import guaraci`) the folder stays flat, unless
  `guaraci.figuras.ORGANIZAR_POR_GRUPO = True`.
  With `graficos_compactos: true` (default; visualisation screen), at the end of the run a series with fewer than 4
  figures moves up into the group folder, and a group left with a single figure moves up into the figures folder: no
  folder is left for one image. No file is renamed or overwritten (if the name already exists at the destination, the figure stays
  where it was). `false` keeps the full tree, useful to compare folders of different runs.
- **`Tabelas/`** (`Tables/`): tabular data in CSV (sample identifiers,
  metadata, Martens' test, comparison of *pipelines*, benchmarks).
- **`Relatorios/`** (`Reports/`): `resumo_modelo.txt`, `model_card.md`, `resumo_modelo_legivel.md` (the same summary in tables; the `.txt` does not change), `ficha_vazamento.md`, `pre_interpretacao_resumo.md` and `pre_interpretacao.md`
  (preliminary reading that links the figures to the numbers, §5.4b).
- **`Modelos/`** (`Models/`): final exported model (`modelo_plsda.joblib`, plus `.portatil.json` and manifest). The name
  comes from the PLS-DA classifier, which is in every package (in quantification it chooses the species); in quantification the
  same file also carries the PLS-R regression: per species, or the single model when there is only one species (the case of
  `guaraci pares`). The name does not change with the goal because prediction, the web interface and already saved models use it.

Real example (Classification run with `tag="lote_a"`):

```text
resultados_guaraci/lote_a/Classificacao/PLSDA_OE_Autenticacao_MSC-SG1-MC_20260705_222028/
  Graficos/fig1_pca_scores.png
  Graficos/fig2_plsda_scores.png
  ...
  Tabelas/amostras_identificadores.csv
  Relatorios/resumo_modelo.txt
  Relatorios/model_card.md
  Modelos/modelo_plsda.joblib
```

> **Compatibility with earlier results:** the web application still reads
> `resumo_modelo.txt`/`model_card.md` from runs generated before this
> reorganisation (which used the folder `logs/` instead of `Relatorios/`),
> with no manual migration.
- **`procedencia_entrada.json`** (at the root of the run folder): SHA-256 of each input file and of the set, taken
  before the run starts; the model card repeats the fingerprint of the set. To check a file:
  `sha256sum file` (Linux) or `Get-FileHash file` (PowerShell). In folder mode every file present is included, even
  those the reader skipped. Only the terminal and the web write this record (the Python API does not, nor does
  `guaraci pares`).
- **Reproducible package:** `guaraci pacote RUN_FOLDER` (or the "Reproducible package" field of screen `[5.2]`)
  writes an `.eln` next to the folder: a ZIP in the ELN Consortium exchange format, with the SHA-256 of each file.
  `--dados PATH` includes the original data, and is refused if they are not those of the run.
  `guaraci pacote --conferir FILE.eln` points out a changed, missing or added file. The package is **not signed**:
  whoever swaps both the file and the list passes the check. It carries sample names and the trained model; check
  before sharing.

---

## 4 Input data sources

Set through `modo_entrada` (application, CLI or `config.yaml`):

| Mode | Source | Note |
|---|---|---|
| `dx` | JCAMP-DX spectra (FT-NIR/Raman/MIR) | Default; one subfolder per class |
| `csv` | Generic table (spectral columns + one class column): CSV/TXT, Excel `.xlsx` or `.mat`/`.npz`/`.h5` | Any tabular data; see "MATLAB, NumPy, HDF5 and Excel files" |
| `imagem` | Digital colorimetry (prototype with no grouping guarantee in some cases, see below) | See below |
| `hsi` | Hyperspectral imaging: accepts your own cube, offline (see below) | Different from `imagem`: per pixel, not per photo |
| `opus` | OPUS binary (Bruker FT-IR/FT-NIR) | Requires `pip install -e ".[opus]"`; no fixed extension (tries every file) |
| `spc` | SPC (Galactic/Thermo GRAMS), `.spc` | Requires `[spc]` (installed from a pinned git commit: needs `git`); multi-subfile uses only the 1st |
| `sp` | PerkinElmer `.sp` | No extra dependency |
| `spa` | Thermo OMNIC `.spa` (one spectrum per file; `.SPA` too) | No extra dependency; interferogram, `.spg` and `.srs` are refused with a message |
| `rmn` | Bruker NMR, already processed spectrum (`pdata/<N>`) | Requires `[rmn]`; 1 experiment folder = 1 sample |
| `hplc` | Agilent (`.D`)/Waters (`.raw`) chromatogram | Requires `[hplc]` (Python ≤ 3.13: the dependency has no wheel for 3.14); see `hplc_detector` (`UV`/`FID`) and `cromatografia_canal` (below) |
| `gcms` | GC-MS ANDI-MS/netCDF (`.CDF`) | No extra dependency (via `scipy`); TIC by default, mass spectrum per scan with `cromatografia_canal` (below) |
| `eem` | Excitation-emission fluorescence (`.dat`), flattened into a 1D vector | Loses the 2D structure, see note below |
| `multielementar` | Sample × element table from ICP-OES/ICP-MS (CSV) | **Under validation**; requires `icp_unidade` and `coluna_grupo`, see section 5.8 |
| `sintetico` | Simulated data | For tests and demonstration |

**Chromatogram channels (`cromatografia_canal`) and point ceiling.** Default (empty): `hplc` reads the 1st detector channel and `gcms`
reads the TIC (total ion chromatogram). `todos` (all) or a list (`254,280` in `hplc`; `57,71,85` in `gcms`) reads several channels: each sample becomes ONE vector,
the time × channel matrix flattened **by channel** (channel 1 at all times, then channel 2...), and the axis becomes the position
1..n. A single wavelength gives an ordinary chromatogram (axis = time in min). `hplc` reads the Agilent DAD/`.ch` and Waters
channels through `rainbow-api` (requires the same time axis in the chosen channels); `gcms` sums the intensities per unit mass
(m/z rounded to integer) from the sparse layout of ASTM E1948 and requires the same m/z range in all files (otherwise,
list the m/z). More than 500 000 variables (times × channels) require `cromatograma_max_pontos` or fewer channels.
The common axis of spectra (`dx`, `opus`, `spc`, `sp`, `rmn`) has the ceiling `espectro_max_pontos` (default 2000, 0 = no limit); that of
chromatograms (`hplc`, `gcms`) has `cromatograma_max_pontos` (default 0 = no limit). When the axis is reduced, the log and the summary
carry the WARNING "original n → final n", the method and the grid step; reduction with a ratio ≥ 2:1 is an average per interval (never a point
sample). **Not validated with real manufacturer files:** the Agilent `.uv` and the ANDI-MS with spectra used in the tests are synthetic,
written in the layout that `rainbow-api` and ASTM E1948 describe.

**`imagem` mode (digital colorimetry):** extracts colour statistics (mean and
standard deviation per channel in RGB, HSV and Lab: 18 variables) from each
photograph and, optionally, texture (GLCM, requires `pip install
scikit-image`). Same folder convention as `dx` mode (one subfolder per class).
After extraction, the whole chemometric machinery (PCA, PLS-DA, DD-SIMCA,
variable selection, figures of merit) works unchanged: each colour statistic
becomes a "variable", exactly like a wavelength.

**Three levels of grouping guarantee.** Unlike `dx` mode (which only has
`mae_id` when `##TITLE=` follows the optional convention of section 4.1, or
when you give `arquivo_grupos`), `imagem` mode detects automatically which
source of grouping by physical sample is available, in this order of priority:

1. **`high`**: a subfolder per physical sample: `Class/Sample/*.jpg`, an
   optional extra level inside the class subfolder. Each sample subfolder
   becomes a group; the photos inside are replicates of the same group. No name
   parsing, no ambiguity. Detected automatically when **every** class subfolder
   contains only subfolders (never a loose file).
2. **`medium`**: a manual association CSV (`amostras.csv` at the root of the
   data folder, columns `arquivo,id_amostra`, path relative to the root). Used
   when level `high` is absent. **Every** image loaded must appear in the CSV:
   partial coverage fails with an explicit message listing the missing files,
   never processes partially in silence.
3. **`none`**: neither a subfolder per sample nor a CSV: the system still
   accepts processing (direct use, "just drop the photos and run"), but falls
   back to `StratifiedKFold` (no protection against leakage between photos of
   the same sample) and states this explicitly in three places (run log,
   `model_card.md` and the model manifest `*.manifest.json`), never only in an
   internal comment or docstring. The report generators (PDF/Word/LaTeX) stamp
   **"PROTOTYPE OUTPUT — NO GROUPING GUARANTEE"** only at this level.

EXIF is **not** used as a source of grouping: evaluated and discarded, because
recompression or editing by gallery and messaging apps erases the metadata in
practice, and even when present, photos taken within a short time window do not
guarantee "same physical sample".

Acquisition technique profiles (`bancada`/`celular`/`scanner`, i.e. bench,
phone, scanner, in `guaraci/perfis_matriz/`) declare the expected resolution,
accepted formats and the guarantee level **typically** reachable with that
workflow: informative, never restrictive. The real level of each run is always
decided by the data provided.

Minimal example of the three ways of use:

```
# "high" level: folder organised by physical sample
dados/Puro/amostra01/foto1.jpg
dados/Puro/amostra01/foto2.jpg
dados/Puro/amostra02/foto1.jpg
dados/Adulterado/amostra01/foto1.jpg

# "medium" level: flat folder + association CSV at the root
dados/Puro/foto1.jpg
dados/Puro/foto2.jpg
dados/amostras.csv        # arquivo,id_amostra
                           # Puro/foto1.jpg,S1
                           # Puro/foto2.jpg,S1

# "none" level: flat folder, no CSV (direct use, no guarantee)
dados/Puro/foto1.jpg
dados/Puro/foto2.jpg
```

**Two mandatory settings when using `mode="imagem"`:**
1. `pre_processamento` (preprocessing) must be `autoscaling` or `mc`, **never** a
   preset with Savitzky-Golay (`msc_sg_mc`/`snv_sg_mc`), which assumes a
   continuous spectral signal and is meaningless for a short vector of discrete
   colour statistics.
2. `faixa_min_cm`/`faixa_max_cm` must cover the interval `0` to
   `n_features-1` (for example `-1` to `100`): the variable axis here is a
   symbolic index, not a real wavenumber, and the factory defaults
   (4000–10000) would discard all variables.

There is no specific use case tied to it yet (generic prototype): you define
the region of interest with `imagem_recorte` in `config.yaml`
(`[x0, y0, x1, y1]` as fractions of the photo; in the code, `image_crop`)
before extraction.

**`hsi` mode (hyperspectral imaging):** DIFFERENT from the `imagem` mode above:
it works **per pixel** of a hyperspectral cube (ENVI format, `.hdr`+`.bin`
pair, or one `.mat`/`.npy`/`.npz`/`.h5` file per cube; see "MATLAB, NumPy,
HDF5 and Excel files"), not per whole photo. Flow: generic reading
(`hsi_io.load_hsi_folder_dataset`) → quality gate (saturation, SNR, fraction of
valid pixels) → object/background segmentation (PCA+Otsu) → extraction of the
ROI pixels, each marked with the `group_id` of its physical object of origin
(same concept as `mae_id`, never two pixels of the same object on different
sides of a split) → per-pixel PLS-DA (reuses `PLSDAClassifier`) with
aggregation per object (majority class + heterogeneity) → spatial
classification map → validation.

**It accepts your OWN cube**: `hsi_pasta_dataset` (`Config.hsi_dataset_folder`)
points to ANY folder with cubes (ENVI, `.mat`, `.npy`/`.npz`, `.h5`), with one
subfolder per class (same as `dx`/`imagem` modes), with no manifest and no
specific layout. Grouping by physical sample reuses the same 3-level hierarchy
of the `imagem` mode (subfolder per physical sample / association CSV
`amostras.csv` at the root / no source, always declared explicitly, never
assumed). **Offline** operation is verified by a test with the network socket
disabled (`tests/test_hsi_offline_prova.py`): it is not a claim.

**MATLAB, NumPy, HDF5 and Excel files** (`hsi` and `csv` modes). MATLAB `.mat`
v4–v7 is read by scipy (base install); `.mat` v7.3 and `.h5` need the extra
`pip install ".[hdf5]"` (h5py). Without it the message gives the command, or ask
for the file saved with `save('a.mat','cubo','wl','-v7')`. `struct` fields come
in as `s.field`. What is detected automatically:

- **the data**: in `hsi`, the only variable with 3 axes (discarding reference
  names such as `white`/`dark`/`branco`/`escuro`); in `csv`, the only 2D
  matrix. If there is more than one (e.g. `Xcal` and `Xval`), the program stops
  and lists the candidates: choose with `arquivo_variavel_dados` (in Excel the
  same field chooses the worksheet; empty = the first);
- **the spectral axis**: a monotonic vector with the length of one axis of the
  data, preferably with an axis name (`wavelength`, `wl`, `lambda`, `nm`,
  `axis`…), or the `wavelength` attribute of the HDF5 dataset. Choose with
  `arquivo_variavel_eixo`. A descending axis is reversed (with the data);
- **the position of the bands in the cube** (`hsi_eixo_espectral`): from the
  length of the wavelength vector. With no vector, it assumes the last axis
  (rows × columns × bands, the MATLAB convention) and warns; if the shape
  suggests bands × rows × columns, or the vector has the length of more than one
  axis, it stops and asks for `primeiro` (first), `meio` (middle) or `ultimo`
  (last), in the order MATLAB shows in `size(cube)`;
- **in the table**: each vector with one entry per sample (number, logical,
  `char` or `cellstr` text) becomes a column with the variable's name: point
  `coluna_classe`/`coluna_concentracao`/`coluna_grupo` to it. If the axis
  matches the matrix rows, the matrix is transposed (with a warning).

White/dark calibration (`hsi_calibracao: branco_escuro`) also works for these
cubes: the references can be variables `white`/`dark` (`branco`/`escuro`,
`whiteref`/`darkref`) inside the file itself, or files
`WHITEREF_<cube>`/`DARKREF_<cube>` (or the session's `WHITEREF`/`DARKREF`) in
any of the formats: cube, columns × bands matrix or the spectrum only. The same
checks as for ENVI apply (white greater than dark, saturated white, same number
of bands).

Limits: a `.mat` cube is loaded whole into memory; the PLS_Toolbox `DataSet`
object and `.unsb` (Unscrambler) are not read (OMNIC `.spa` has its own mode,
`spa`): export the matrix as a numeric variable.

`run_hsi_pipeline` uses the generic path for any folder of cubes;
cross-explainability by a chemical assignment table and partition by day of
measurement require metadata that a generic folder does not have.

Extras, at the end of screen `[3.6]` (CLI only): `[D]` applicability domain
(calibrated on training objects, evaluates test objects), `[R]` resampling of
minority classes (duplicates objects: balances pixels, does not create new
objects) and `[M]` multiway N-PLS × per-pixel PLS-DA comparison (exploratory;
needs ≥~5 objects per class). HSI has no page in the web application (see
section 9).

Reached through CLI screen **`[3.6]`**. Orchestrated by
`hsi_pipeline.run_hsi_pipeline`, not by `pipeline.executar()`: the shape of the
data (per pixel, aggregated per object) is fundamentally different from the
samples × variables matrix shared by the other modes. That is why `hsi` mode
applies only while screen `[3.6]` is open: on leaving, the previous input mode
returns and `[R]` keeps running the data set in `[2.3]`. Old versions left the
mode recorded, and `[R]` failed after a simple visit to the screen.

With very unbalanced classes, performance on HSI tends to be modest. Running on
your own cube works mechanically; as with any new profile, performance on YOUR
technique is untested until you test it.

**Instrument modes (`opus`/`spc`/`sp`/`rmn`/`hplc`/`gcms`/`eem`):** they
convert the manufacturer's binary or native format into the same flow as
`dx`/`csv`: preprocessing, PLS-DA/PLS-R, DD-SIMCA all work unchanged. Folder
convention: one subfolder per class (as in `dx`), each file
(`opus`/`spc`/`sp`/`gcms`) or sample subfolder (`rmn`: folder containing
`pdata/<N>/`; `hplc`: folder ending in `.D`/`.raw`) is one sample; with no
subfolder everything becomes a single class (name of the root folder). None has
a real `mae_id` (grouping by physical replicate): the same honest situation
already documented for generic `csv`; `grouping_guarantee` is not artificially
raised. `eem` is the structural exception: excitation-emission fluorescence is a
2D MATRIX per sample, flattened into a 1D vector to fit the same pipeline
contract. It works, but loses the explicit 2D spectral structure; real PARAFAC
decomposition is in screen **[3.5] Special techniques** (item 5), on the same
folder (see section 5.7.1, which also covers Rayleigh/Raman scatter). The
reading (not the whole analysis) was tested against REAL manufacturer
files/folders (SPC, `.sp`, Bruker NMR, Agilent HPLC with the 1st UV channel,
Horiba EEM) on the maintainer's machine; the files do not go to the repository
and the outcome is in `docs/qualidade/rodada_local_formatos_reais.json` (only in
the repository copy). That round dates from 2026-11-20 and the readers changed
afterwards.
On 2026-12-27 these were also compared, with no record in the repository: SPC with SpectroChemPy (65 public files: 19 equal, 30 it cannot open, 6 refused by GUARACI, 10 different, among them files with several spectra, of which only the first is read), `.sp` with `specio` (2 equal), Bruker NMR with `nmrglue` (3 equal), the ENVI HSI reader with the `spectral` library (generated cubes) and ANDI-MS with the netCDF content read directly (9 files equal). **EEM has no independent check.**
`opus`, `gcms`, `hplc` (Agilent and Waters) were also checked with real **public** files from other projects (copies outside the repository): 4 FT-IR OPUS files from the spectrochempy data repository, plus a background one and a series one (one absorbance matches the value expected by the spectrochempy suite, 2.72740 at 2303.87 cm⁻¹); 8 GC-MS ANDI-MS files from PyMassSpec (the file's TIC and the sum of intensities of each scan match, and the time × m/z matrix matches an independent loop); and 12 folders from the `rainbow-api` test repository (Agilent `.D` with `.uv` DAD, `.ch`, FID, CAD, ELSD and MS; Waters `.raw`), where GUARACI returns exactly what `rainbow` reads. The binary decoding of Agilent and Waters is done by `rainbow`: it was **not** compared with the manufacturer's software. Not read: OPUS series ("assembled", several spectra in one file) and background-only files, refused with an explicit error (before, the background entered as a sample); high-resolution Agilent MassHunter or ICP-MS folders; and the zipped `.dx` from OpenLab (extract the `.D` folder). The JCAMP-DX reader was checked on 2026-12-27 with 142 public files (official jcamp-dx.org tests and reference spectra): 111 read and 31 refused with a reason (peak table, NTUPLES, compound file); 105 of the 110 that declare `##FIRSTY=`/`##MAXY=`/`##MINY=` match their own header and 98 match point by point with the `jcamp` package (the others, file by file, in `docs/qualidade/leitores_publicos_jcamp.json` (only in the repository copy)). SPC, `.sp` and Bruker NMR were read with public files from other projects, with no versioned record. A two-column text file and `.dx` with a decimal comma are read; when it cannot be told whether the comma is decimal or separator, the file is refused. A `.dx` folder that mixes declared units (`##XUNITS=`, `##YUNITS=`) is refused.
`spa` (Thermo OMNIC) was checked with 85 real FT-IR `.spa` files from the orange-spectroscopy and SpectroChemPy test suites (copies outside the repository): in the 84 spectra, the intensity is identical, value by value, to the SpectroChemPy reader, and the axis differs by less than 0.001 cm⁻¹; the 85th file is an interferogram and is refused. No real `.spa` in nm, Raman, reflectance or %T was found: these cases follow the layout only and were not checked. Record in `docs/qualidade/leitores_publicos_spa.json` (only in the repository copy); to redo it, `scripts/conferir_spa_publicos.py` (only in the repository copy).
Before trusting a format with your instrument, check the reading of a known sample.

### 4.1 How to organise your data (what GUARACI expects, mode by mode)

GUARACI **requires no naming convention in your files**. The table says where the class and the group (the "physical
sample" to which replicates belong) come from in each mode. The group matters: replicates of the same sample must be on the same side,
training or test, or validation comes out optimistic. Without a group GUARACI runs, but warns (`agrupamento` audit, critical) and treats
the numbers as exploratory.

| Mode | Folder or file structure | Class comes from | Group (replicates) comes from |
|---|---|---|---|
| `dx` | `folder/ClassA/*.dx`, `folder/ClassB/*.dx` | subfolder name | `arquivo_grupos` (CSV `arquivo,grupo`) |
| `dx`, folder with no subfolders | `folder/*.dx` | 1st part of the file name, cut at `-` or `_` (`control_01.dx` → `control`; `dx_parte_classe` chooses another part) | `arquivo_grupos` |
| `opus`, `spc`, `sp`, `gcms` | one subfolder per class; each file is a sample | subfolder name (without subfolder everything becomes 1 class, the folder name) | `arquivo_grupos` |
| `rmn` | `folder/ClassA/<sample>/<expno>/pdata/<N>/` | subfolder name | `arquivo_grupos` |
| `hplc` | `folder/ClassA/<sample>.D` (or `.raw`) | subfolder name | `arquivo_grupos` |
| `eem` | `folder/ClassA/*.dat` | subfolder name | `arquivo_grupos` |
| `csv`, `multielementar` | one row per sample; numeric headers = axis (spectrum), named headers = named variables | `coluna_classe` | `coluna_grupo` |
| `imagem`, `hsi` | `folder/Class/Sample/*.jpg` (or ENVI cubes) | class subfolder | sample subfolder, detected automatically (`high` guarantee); or association CSV (`medium`) |

**A CSV without `coluna_grupo` neither classifies nor quantifies.** In `csv` and `multielementar` modes, without `coluna_grupo` (or
`arquivo_grupos`) the pre-flight check gives a **critical** finding (`grupo_nao_declarado`, group not declared) whenever the goal validates a model:
`guaraci run` does not start and `guaraci checar` exits with 1. If each row of the CSV is a different physical sample, point
`coluna_grupo` to the sample ID column. `--sem-preflight` runs anyway, and the result is marked as having no
grouped validation. The `exploratorio` goal (PCA/HCA only, with no train/test split) does not require the group.

In the one-file-per-measurement modes (`opus`, `spc`, `sp`, `spa`, `rmn`, `hplc`, `gcms`, `eem`) the same rule applies
(`grupo_nao_declarado_arquivos`), and the only way to declare the group is `arquivo_grupos` (CSV with the file name without
extension, or of the folder for NMR and HPLC, and the physical sample); `coluna_grupo` does not apply.

**The JCAMP-DX `##TITLE=` is optional.** GUARACI recognises a title convention (`COD-DD-MM-YYYY[_AD-x-N%]_Tn`, with `COD` of 2 to 4
letters) that fills in species, content and replicate (`mae_id`) by itself. The `DD-MM-YYYY` part is used only as a **sample code**:
GUARACI does not interpret it as a date, and it may be the collection date, the supplier's batch or another mark of the laboratory. The
audit calls "session" the set of files with the same code; check in your notebook what the code means. If **no** file follows this convention, which is the normal case for
people with their own data, the log just says so (`[INFO]`) and the class comes from the subfolder or the name. If **only some** follow it,
the others become groups of 1 sample (`orfao_<file>`) and the log says how many there are. Two cautions about file names:
a part `N,NN%` (for example `trat_5%_01.dx`) is read as content (`dx_teor_no_nome`); switch it off if `%` means something else in your name.

**How to give the group without renaming anything.** Create a CSV with two columns, `arquivo` (file name without the extension) and `grupo`
(the same value for replicates of the same sample), and point `arquivo_grupos` to it (field "Groups file" on the Data screen):

In the terminal, the action **Replicate groups** of the Data screen does this without editing YAML: give a file you already have, have it
write a template `grupos.csv` in the data folder with one row per measurement (column `amostra`, empty, for you to fill in) or, with your
confirmation that there are no replicates, one group per measurement.

```csv
arquivo,grupo
amostra_01,A
amostra_02,A
amostra_03,B
```

All this applies to `guaraci run config.yaml`, to the assistant and to the web version. To see the effect before using your data,
`guaraci exemplo classificar` creates an example folder in this format.

---

## 4b Technique profiles and blind mode

### 4b.1 Technique profile: change technique or sample without touching code

Everything that is a property of the **measurement technique** (axis, range, vocabulary), and not of the **method**, lives in a
profile file (`src/guaraci/perfis_matriz/*.yaml`):

| Field | What it defines |
|---|---|
| `unidade_eixo` | `cm-1` or `nm`: appears in the labels and in the model card |
| `eixo_min` / `eixo_max` | spectral range used; applies only if you did not set your own |
| `default_preprocessing` | initial preset suited to the matrix |
| `vocabulario` | how the output names things: `classe` (class), `matriz` (matrix), `alvo` (target), `conforme` (conforming), `nao_conforme` (non-conforming) |
| `faixa_trabalho` | analyte range covered by the calibration; used to mark extrapolation |
| `referencia` | where these values came from (never invent) |

```bash
guaraci perfis                 # lists the built-in profiles
guaraci --perfil=nir_dispersivo_1100_2498nm     # or the path of your own YAML
```

Also editable **inside** the interactive assistant, in `[2] Data` → *Technique profile*: it is not only a launch flag. Old versions did not have
this field in `_CONFIG_SPEC`: it had no menu entry and, more seriously, **`[S] Save Profile` followed by `[L] Load` silently reset to
`generico`**, even if the user had chosen another profile in the session that produced the original `--perfil=` (finding of the
accessibility audit). Fixed: the field now persists in `config.yaml` like any other.

**Deleting a saved configuration.** On screen [1.5] Load configuration, the list numbers the saved configurations
(not to be confused with the *technique profile* above). Type the number to load, or `D` followed by the number (for
example `D2`; `A2` in Portuguese) to delete. The program asks `y/N` before deleting, deletes only files in the program's
profiles folder and cannot undo: copy the file first if in doubt. A number outside the list cancels.
The profiles screen also has its own item **delete saved**, next to "save current config" and "load saved":
it lists the configurations and deletes the one whose number you type, with the same confirmation.

**Related finding.** While checking the extent of the bug above with a property test (Hypothesis), a second path of silent value loss
appeared in the save/load cycle: a text field (`str`) whose content *looks like* something else in YAML (`"010"`
(implicit octal → integer `8`), `"1.50"` (float → loses the zero, becomes `1.5`), `"0x1A"` (implicit hex → `26`)) was written **without quotes**
in `config.yaml` and, on reload, came back as another value. It was not specific to `perfil_matriz`: any `str`/`str_opcional` field
(e.g. column name, path) suffered the same if the user typed something YAML interprets implicitly. Fixed in `_fmt_yaml`
(`config_io.py`): the decision to quote a string now uses `yaml.safe_load` itself as the oracle (`yaml.safe_load(v) != v` → quote),
instead of a fixed list of reserved words, covering any form YAML reinterprets, not just the ones someone remembered to list.

A SECOND path appeared in the same test, in a `list` field (`excluir_classes`): an item containing `?` (`"0?"` did not even *parse* back
(error), `"?0"` silently became a map `{0: None}`), because `?` is dangerous only inside the CONTEXT of a list `[a, b]`, not as a lone scalar
(the oracle above saw no problem in it alone). Fixed by adding `?` to the set of characters that force quotes in a list item.

**Property tests (Hypothesis).** Today, `tests/test_propriedades_hypothesis.py` automatically generates values for every field of
`_CONFIG_SPEC` (not only the ones someone remembered to write by hand) and confirms they survive the save/load cycle: it was this test
that found the bug above. It runs as a development dependency (`pip install -e .[dev]`), never in production.

**Why the vocabulary matters.** Before profiles, the model card of a run could state vocabulary from another technique (for example, an adulterant quantification sentence from one kind of sample about another). No number was wrong; the sentence was. The engine never reads these terms to decide anything; they only appear in text, and this separation is what keeps one profile's vocabulary from contaminating another's results.

**A technique without a profile does not run.** `UnknownProfileError` is raised **before any data is loaded**, with the list of existing profiles and instructions on how to write a new one. Running with the range and vocabulary of another technique would produce numbers that look valid and chemical statements that are not.

**Writing a new profile:** copy `generico.yaml`, fill it in and pass the path. It does not need to enter the package or require a fork.

**`codigos_adulterante` (adulterant codes):** Identification (§5) reads the "second factor" of each sample from the last token of `mae_id`
(`{code}-{date}-{letter}{content}`). The letter came from a GLOBAL fixed map (`dados_io.ADULTERANTE_NOME`, only the letters A/M/S, with neutral names),
so a profile with its own letter convention never formed any combination. Declare `codigos_adulterante` in your profile (e.g.
`{"X": "chitosan", "Y": "starch"}`) to use your own map, without touching the source; empty (default) keeps the usual global map. The STRUCTURE of the token (1 letter + digits in the last segment)
remains fixed; only the letter→name dictionary can be set.

**Spectral range (`faixa_min_cm`, `faixa_max_cm`).** The default (4000 to 10000) is for NIR in wavenumber. If the data axis does not cross that range (for example NIR in nm, or Raman), or is just a point number (1, 2, 3...), the program uses the whole axis and records the adjustment, instead of refusing the analysis. If the axis crosses it only partly, nothing changes, and whoever wants another cut writes the two fields. The whole axis is a way for the analysis to run, not the best range: it includes noisy edges and regions with no information (in Raman, the region near 0 cm⁻¹), and the result usually improves with a range chosen by someone who knows the technique. This applies to spectral modes; element tables and images have their own rules.

### 4b.2 Image acquisition profile + combined profile

Separate from the spectral technique profile (axis, range and vocabulary) there is the **image acquisition** profile (how the photo was taken), used today by the
`imagem` mode (`bancada.yaml`/`celular.yaml`/`scanner.yaml`, each with `unidade_eixo="indice"`, expected resolution, accepted formats and the TYPICAL grouping guarantee level of that workflow: informative only; the real level is always decided by the data, never by the profile, see §4). Loaded with the same `load_profile` as the technique profile.

These 3 are PRE-REGISTERED convenience examples, not a rigid limit: a new technique (drone camera, digital microscope etc.) is recognised automatically as soon as it declares the same fields (expected resolution/accepted formats/typical grouping level), without entering the package or editing `perfil_matriz.py` (the `guaraci perfis` listing filtered by "technique" classifies by the CONTENT of the profile, not by a fixed list of names).

**Combine and save** (inside the interactive assistant, `[2] Data`, after choosing both `Technique profile` and `Image acquisition profile`): merges the two with `perfil_matriz.combine_profiles` (vocabulary/range/axis always from the technique profile; resolution/formats/typical guarantee always from the technique; `default_preprocessing` of the technique when it declares one) and writes the result as a new YAML in `~/.guaraci/perfis_matriz/<name>.yaml`, ready to reuse by typing the path in the `Technique profile` field in a later session, with no need to recombine every time.

**When combining a SPECTRAL technique profile (nm/cm⁻¹) with an image technique, the inherited axis is the technique profile's** (`apply_profile` only overrides `wn_min`/`wn_max` when the profile declares `eixo_min`/`eixo_max`). Using a profile such as `visnir_400_1100nm` (400–1100 nm) directly combined with `celular` would produce a range that discards ALL 18 symbolic colour variables of the `imagem` mode (finding of the adaptability audit). Combine with the `generico` profile (no declared axis) when the matrix has no spectral profile of its own, or adjust `wn_min`/`wn_max` by hand after applying the combined profile.

### 4b.3 Blind mode: the default, and why

Whoever sends an unknown sample to a quantification model **does not know its class**. If the calibration knows it, the measured number describes a scenario the end user will never have.

| Mode | What the per-class calibration uses | When to use |
|---|---|---|
| `cego` (**blind, default**) | the class **predicted** by the classifier | whenever the number goes outside |
| `controle` (control) | the **true** class | only to isolate quantification error from classification error, in development |

```bash
guaraci                     # blind
guaraci --mode=controle     # marked as such in all output
```

In blind mode, a classifier error propagates to quantification, and it is **right** that it does: that is what would happen in production. When there is no fitted classifier, the mode reported is `controle-forcado` (forced control), never `cego`: a control result disguised as blind would be worse than an admitted control result.

### 4b.4 What the software never records

The JCAMP parser reads only the 9 fields it needs. **`##AUDIT TRAIL` (operator, place) and `##$Detector model` are never read**: not luck, a contract, and there is a test that fails if someone adds them to the list "because it might be useful".

`##TITLE` **is** read (class, content and replicate grouping come from it) but not stored: `metadados.csv` goes through `sanitizar_metadados()`, which removes `title_original`, `arquivo`, `cod`, `data`, `mae_id` and `subpasta`, and replaces them with `grupo_replica` (`G000`, `G001`…), anonymous and preserving exactly the grouping that supports *group-aware* validation.

To sanitise the **source files** (useful before depositing spectra in a public repository), use
`python scripts/sanitizar_dx.py <input> <output>`: it writes copies and **never** overwrites the originals.

---

## 5 Scientific features

**Spectral preprocessing** (inside the *scikit-learn* `Pipeline`, with no leakage between cross-validation *folds*): SNV, MSC, Savitzky-Golay (smoothing or derivative), *mean-centering*, *autoscaling*. Ready presets: `msc_sg_mc` (best performance on the reference set), `snv_sg_mc`, `mc`, `autoscaling`, `custom`.

**Cosmic ray removal** (Raman; off by default): `remover_raios_cosmicos: true` marks jumps of 1 to 3 points by the modified *z-score* of the first difference (Whitaker and Hayes, 2018) and replaces each marked point by the mean of the clean neighbours. It runs before any preset and works spectrum by spectrum, with no leakage between *folds*. Settings: `raios_cosmicos_limiar` (default 6, the value of the paper) and `raios_cosmicos_janela` (default 5 points on each side).

**Exploratory analysis:** PCA (*scores* and *loadings*), HCA (Ward dendrogram on principal components).

**Classification and discrimination:** PLS-DA, OPLS-DA (with S-*Plot*), DD-SIMCA (with Cooman's *Plot*).

**Variable selection (Stage 4)**, always run: iPLS (by intervals), VIP ≥ 1, Selectivity Ratio (top 20%), sparse sPLS-DA.
VIP/SR/sPLS-DA use **nested selection (nested CV)**: the variable mask is recomputed at each *fold* using only the training samples of that *fold*, not a VIP/SR precomputed on the whole dataset: this avoids the selection bias (*double dipping*, Ambroise & McLachlan, 2002) that inflated the reported `balanced_accuracy` in earlier versions. iPLS did not need this correction (the partition into intervals does not use labels).
Optional (slower, switch on when you want to compare in more depth):
- **SPA/APS**: Successive Projections Algorithm (Araújo et al., 2001): builds chains of variables with low collinearity.
- **GA**: Genetic Algorithm (GA-PLS, Leardi, 2000): evolves a population of variable subsets by selection, crossover and mutation, using cross-validated balanced accuracy as fitness.

All methods, always on and optional, are evaluated under the **same *group-aware* cross-validation scheme**, allowing direct comparison in one table and figure.

**Statistical validation:** permutation test, Wold's test (R²Y/Q²Y), CV-ANOVA (Eriksson, Trygg and Wold, 2008), BCa *bootstrap* (confidence interval of accuracy), *group-aware* external *holdout*, Monte Carlo CV (95% CI). The permutation test and the BCa interval are computed only in the Classification goal (section 2.2).

**Martens' uncertainty test** (Martens and Martens, 2000), *opt-in* through `teste_martens` (application and CLI, Validation tab/menu): *group-aware* *jackknifing* of the PLS regression coefficients (reuses the same cross-validation as LV selection). It produces a **formal hypothesis test** (*t* statistic + p-value) of significance per variable, more rigorous than VIP/Selectivity Ratio, which are measures of *magnitude* with no p-value. In multiclass models the result per variable is the maximum |*t*| across classes (significant if it discriminates at least one).
It writes `teste_martens.csv` in the tables folder (wavelength, *t*, *p*, significant) and a summary (number of significant variables) in `resumo_modelo.txt`/`model_card.md`.

**DModX / DModY** (standard SIMCA-P/Unscrambler naming, Eriksson et al., 2006), always computed, no *toggle*: they are the **same** T²/Q residual and prediction residual already used in the figures (`fig3_outliers`/`fig7_pls_regression`), only **normalised and named** in the scale that users coming from those commercial tools recognise (DModX ≈ 1 = typical residual; above the critical limit = outside the model). They produce no new figure (it would be redundant); they appear as a summary (critical limit + number of samples outside) in the console, `resumo_modelo.txt` and `model_card.md`. DModX is always reported (classification); DModY appears when there is regression (Quantification).

The critical DModX is the 95 % Q limit written on the DModX scale, so "samples outside DModX" are the same as the Q outliers. SIMCA's F limit is not used: it assumes independent residuals per variable and, on spectra, rejected far more than the nominal 5 %.

**Model comparison (Auto-Benchmark):** PLS-DA vs. RBF SVM vs. *Random Forest* vs. *Gradient Boosting* vs. XGBoost, under the same *group-aware* cross-validation. DET curves and interpretability through **SHAP** (*TreeExplainer*).

> **XGBoost is optional and may be unavailable.** It is the only model in this comparison that depends on an external package with a compiled native library; if the package is absent, **or present but blocked by the system** (real finding: `xgboost.dll` blocked by Windows Application Control/Smart App Control), it is **skipped with a warning in the log** (`[Benchmark] XGBoost indisponivel neste ambiente: ...`, with the probable cause and suggested action): the other techniques (PLS-DA, RBF SVM, Random Forest, Gradient Boosting) keep running and never hang because of it. Use `guaraci.model_registry.tecnicas_indisponiveis(n_opt, cfg)` to query the reason programmatically before running.

**Regression Auto-Benchmark (Quantification):** PLS-R (the model already calibrated by `pls_regression_by_species`, reused without refit) vs. Ridge, Lasso, *Elastic Net*, SVR (RBF) and *Random Forest Regressor*, one model **per species** (same architecture as quantification; separate calibration keeps variation between species from confusing the adulteration signal), with the **same calibration/validation *split*** (deterministic, same seed/`cal_val_split` as PLS-R) and the same preprocessing, for an honest point-by-point comparison. *Opt-in* via `benchmark_regressao` (application and CLI, Advanced category): writes `benchmark_regressao.csv` (aggregate and per-species RMSEP/R²) and `fig_benchmark_regressors.png` (*boxplot* of RMSEP per species, lower is better).

**Prediction on new samples (application and CLI):** applies an already trained model (`modelo_plsda.joblib`, saved automatically at the end of each run) to new spectra, without running the whole pipeline again. **A model saved by a version before the Q-residual limit fix is refused, with the message "Retrain the model"**: its acceptance limit came from the fit to its own training data and is not comparable with that of current models; nothing is predicted with it.
Input: CSV with columns = wavenumber (no class column). Output: predicted class, confidence (%) and **two complementary reliability diagnostics**:
- **Fit to the PLS-DA model** (columns `T2`/`Q`/`aceito`): how far the sample is from what the classification model captured.
- **Applicability domain** (columns `AD_*`, Jaworska, Nikolova-Jeliazkova and Aldenberg, 2005): how atypical the spectrum is compared with the calibration set as a whole, via T²/Q on an exploratory PCA independent of class. Reuses `chemometric_stats.applicability_domain_new_samples`; it appears only if the model was saved by a pipeline version that exports these items (backward compatible: old models still predict, without these extra columns).
- **Reproduction**: with the same data, configuration, seed (`seed`) and library versions, the saved model comes out the same.
- **Few variables**: with as many components as variables (or as the rank of the data) no residual is left: Q is zero and the domain decides by T² alone. A sample with something the model does not know cannot be detected there.
- **Raw signal** (column `sinal_fora_do_treino`): checked before preprocessing, which would remove scale and offset. The spectrum is left out (`aceito = False`, `AD_dentro_dominio = False`, no content) when it is constant, inverted, of intensity below half or above double the training range, or with a mean level farther from it than the training variation itself or the standard deviation of the mean spectrum. It is a GUARACI heuristic for gross errors (unit, file, signal); a small deviation passes. Inversion and scale are checked only when the training spectra share a common shape. Only in models saved from this version on.

**From the command line.** `guaraci prever MODEL.joblib NEW.csv [--saida FILE.csv]` does the same as screen 3.3,
without menus (default output `predicao_resultados.csv`, with `;` and a decimal comma). The same model manifest check
applies; since you type the command yourself, it does not ask "load?": only use a model you built or one from someone
you trust. In the web tab the content also comes out when the model is the full `.joblib`; the portable model
(`.portatil.json`) gives the class only.

**When LOD/LOQ is not given.** If the content model does not hold up in cross-validation (R²cv below 0.5), the
summary, the report and the model package say "not estimable" instead of LOD/LOQ. The 0.5 cut is a choice made by
GUARACI, not by a standard: an R²cv above it does not guarantee a good LOD. When there is a holdout, the test RPD is
shown first and the internal-validation one is marked as optimistic.

**A single material.** Quantification with one class only is PLS-R: the summary has no classification block
(accuracy, PLS-DA R2X/R2Y/Q2, per-class accuracy), and the method notes mention only what ran.

**Names in spreadsheets.** A class, sample or file whose name starts with `=` or `@` (or with `+`/`-` followed by a call) is written with an apostrophe in the CSVs, so the spreadsheet does not run it as a formula. This applies to all tables.

**Content of a new sample.** There are two paths. If the model has adulterant identification (blind flow, below), the content is given only for identified samples with validated coverage; with no validated combination, it is always blocked. In quantification models without that identification, the content comes from the content model of the **predicted class**, which nothing checks: if the class is wrong, so is the content. The CSV has:

| Column | What it is |
|---|---|
| `teor_estimado` | content by the model of the predicted class (`teor_classe_usada`) |
| `classe_errada_no_treino` | in the training cross-validation, how many spectra predicted as this class were of another ("8 of 74") |
| `teor_se_outra_classe` | the content each of the other class models would give |
| `rmsep_da_classe` | validation error of the content model **assuming the right class**; does not include the classification error |
| `teor_alerta` | uncertain class, outside the fit or the domain, content outside the calibrated range |
| `faixa_decisao`, `lod`, `loq`, `intervalo_baixo/alto` | as in the blind flow, when the model has them |

**An empty `teor_alerta` does not mean the class is right**: a spectrum assigned to the wrong class usually looks normal to all diagnostics. A saturated spectrum or one with raw signal outside the training gets no content. A single-class model treats every sample as that class. The error rate per class and the calibrated range exist only in models trained from this version on.

**`.dx` folder.** Instead of the CSV, the screen accepts a folder with one file per sample (subfolders per class also count). If the files (`##TITLE` in the GUARACI pattern, or the subfolder name) or the CSV (class and content columns of the configuration) carry the right answer, the screen shows how many classes came out wrong and the content error separated between right and wrong class.

Available in two places, with the **same scientific logic** (`predicao.py`, shared, no duplication):
- **Web application**: 🔮 *Prediction* tab.
- **CLI**: screen `[3.3]` *Batch prediction*: asks for the path of the model, of the CSV or `.dx` folder of new spectra and of the output CSV (Enter = same name as the input plus `_predicao.csv`), and prints a summary per class plus the two diagnostics above. Useful for automation/scripts and integration with LIMS without the browser.

> **Security: loading a `.joblib` runs code.** A `.joblib` file is a *pickle*: loading it **runs any code it contains**, before any content validation is possible. That is why every model load (CLI and application) goes through `guaraci.predicao.load_model(path, confiar=True)`, a single gate that **refuses to load without explicit confirmation**: in the CLI, a question (y/n); in the application, a mandatory checkbox. Besides, every `modelo_plsda.joblib` exported by the pipeline comes with a **manifest** (`<model>.joblib.manifest.json`, SHA-256 hash + library versions) next to it: if the file is swapped or corrupted after the manifest was generated, loading is **blocked before** the pickle runs (not merely warned afterwards). Full details, including what these protections do **not** solve (there is no automatic "this is safe" check for pickle: the decision to trust is always human), in `guaraci manual seguranca`.
>
> In a public deployment (hosted demo) the operator can also set **`GUARACI_DISABLE_MODEL_UPLOAD=1`** to disable `.joblib` *upload* through the web interface altogether, accepting only a local path controlled by the operator. CSV *upload* of spectra stays allowed (inert data, runs nothing when read).

**Figures:** essential set by default (about 8 to 10 figures, depending on the goal, section 2.2) with an option for additional detailed figures (`figuras_detalhadas`). PNG/PDF/SVG formats, configurable DPI.

### 5.1 Calibration transfer between instruments

A PLS model calibrated with spectra of one instrument typically degrades when applied to spectra of ANOTHER instrument (same sample, different spectrometer): wavelength drift, detector response and optics produce a systematic shift the model never saw in training. `transferencia_calibracao.py` implements two classical methods (Wang, Veltkamp and Kowalski, 1991, *Multivariate instrument standardization*, *Analytical Chemistry* 63(23):2750-2756, DOI `10.1021/ac00023a016`) to correct this from a SMALL set of samples measured on BOTH instruments (*transfer samples*), without recalibrating the model from scratch:

- **`piecewise_direct_standardization`** (PDS): one ridge regression PER CHANNEL of the master instrument, against a local window of neighbouring channels of the slave. It is the primary method: the shift between instruments is predominantly LOCAL (a peak moves a few channels, not the whole spectrum).
- **`direct_standardization`** (DS): a single global ridge regression (all channels at once). Simpler, but the dense `F` (p×p) tends to overfit with few transfer samples; that is why PDS is the primary method.

`apply_standardization(X_new, transform)` applies the learned transformation to new spectra of the slave instrument before they enter the model calibrated on the master.

**Default values:** `janela=5` (window) and `alpha=0.001` are a starting point, not universal, and can be set by option. Always check the RMSEP on the slave instrument with and without the transformation, on your own transfer samples.

**Known limitations** (see section 9 for the full list of the project):
- **How many transfer samples**: with few samples the windowed ridge regression becomes unstable (few samples relative to window width). There is no closed theoretical minimum; 15-20 samples covering the analyte's range of variation is what the original literature recommends.
- **`alpha` (regularisation) and `janela` are sensitive to the pair of instruments**: the default values (window=5, alpha=0.001) are a starting point, not universal. A pair of instruments with larger or smaller shift may need a wider window or a different `alpha`; there is no automatic tuning today.
- **Assumes a predominantly linear and local shift** (which PDS corrects well). It does not correct strong non-linear detector effects, nor replace a calibration of its own on the destination instrument when there are enough samples for that.

### 5.2 Selecting calibration samples: Kennard-Stone, Duplex, SPXY

Besides Kennard-Stone (1969), already used internally by the quantification pipeline, `dados_io.py` also exposes:

- **`duplex_split`** (Snee, 1977, *Validation of Regression Models: Methods and Examples*, *Technometrics* 19(4):415-428, DOI `10.1080/00401706.1977.10489581`): instead of filling the training set first and leaving the rest for validation (as KS does), it grows BOTH sets in parallel, alternating, so both are representative of the space, not only training. `frac_treino=0.5` is the classical Duplex (strict alternation); other values bias the alternation.
- **`spxy_split`** (Galvão et al., 2005, *A method for calibration and validation subset partitioning*, *Talanta* 67(4):736-740, DOI `10.1016/j.talanta.2005.03.025`): the same greedy algorithm as KS, but the distance combines X (spectrum) **and** y (reference/content), normalised: `d = d_x/max(d_x) + d_y/max(d_y)`. It covers the spectral space AND the analyte range at once: pure KS may leave out the extreme of the CONTENT if it is not also a spectral extreme (`test_selecao_amostras.py` has a synthetic case that reproduces exactly this).

All three (`kennard_stone_split`, `duplex_split`, `spxy_split`) have a `*_group_aware` variant (same pattern as `kennard_stone_split_group_aware`): with `mae_id` available (≥4 groups), each group of physical replicates is collapsed into a mean spectrum before running the method, then expanded back: none of the three separates physical replicates between calibration and validation (guaranteed by a Hypothesis property test, `tests/test_propriedades_hypothesis.py`).

The seed of Kennard-Stone and Duplex is the pair of samples farthest apart, exactly as in the papers (computed in blocks, without building the n×n matrix; ties take the pair with the smallest indices). Up to 1.0.0 it was approximated by the point farthest from the centroid, and the chosen set differed from the textbook algorithm in about 1 in 4 datasets (`tests/test_kennard_stone_exato.py`).

**CLI**: screen `[2.8]` *Sample selection* (next to sampling planning): asks for a CSV with the spectra (1 sample per row; separator `,` or `;` detected automatically; `;` implies a decimal comma, as in Excel in Portuguese), optionally a reference/content column (enables SPXY), the **column that identifies the physical sample** (Enter accepts the detected one: `mae_id`, `amostra`, `grupo`, `sample_id`...), the method and the calibration fraction, and writes a copy of the CSV with an extra column marking `calibracao`/`validacao` per sample. It only separates and marks; the original CSV is never changed.

The screen always uses the `*_group_aware` variants: with the physical sample column and at least 4 distinct samples, replicates are never split between calibration and validation. Without that column (or with fewer than 4 groups) the screen **warns** that replicates may be split. Old versions of the screen used the ungrouped variants.

### 5.3 Sampling planning

Before collecting data, two modules help plan **how much** to collect and **how** to distribute the collection without introducing avoidable confounding:

- **`plano_amostral.py`: how much to collect.** Two sources of guarantee, never mixed: (1) the **conformal** gate (Identify/grouped): `n_minimum_conformal(alpha)` reuses `conformal.n_minimum_for_alpha` directly, a real *distribution-free* guarantee; (2) **DD-SIMCA per species**: `ddsimca_sample_size_guidance(target_coverage)` **never promises** a target coverage above the measured plateau (~0.94-0.945, see section 9): above it, it returns `alcancavel=False` (not reachable) and recommends the conformal gate instead of suggesting an `n` that would not solve the problem.
- **`plano_coleta.py`: how to distribute.** `plan_collection(classes, n_por_classe, n_sessoes)` distributes the samples across sessions in a **balanced** way (no session is dominated by a single class: class×session confounding would make any instrumental drift of that session indistinguishable from a class effect) and **randomises the reading order within each session** (avoids reading samples in an order correlated with content or class, which would confound instrumental drift with chemical signal). It raises automatic alerts: a technical replicate (T1/T2/T3) does not count as an extra independent sample; recommendation of interleaved blanks/controls; a strong warning if only 1 session was requested (class cannot be separated from time drift in that case). `plan_from_statistical_target` combines the two modules in one call.
- **Output:** Markdown (primary format) + Excel spreadsheet (`openpyxl`, already a project dependency, no new library), with the full reading order per session and the list of alerts. PDF **optional** (`export_pdf`, `fpdf2`, already a project dependency through `reports.py`, uses native `FPDF.table()`), same content, printable layout to take to the laboratory.
- **CLI**: screen `[2.7]` *Sampling planning*: asks for classes, number of sessions and the statistical target (conformal or DD-SIMCA); always writes Markdown+Excel, and asks whether you also want a PDF (optional, `(y/N)`); shows the summary and alerts on screen.

### 5.4 Design audit

Runs **by default in every execution** (not opt-in), right after data integrity validation. It consolidates checks that used to be spread across several parts of the code:

| Check | What it verifies |
|---|---|
| `agrupamento` | `cfg.grouping_guarantee`: whether validation has real protection against replicate leakage. |
| `confundimento_classe_sessao` | Whether some class is confined to **1 single sample code** ("session": date, batch or other mark; `session_from_mae_id`) while the dataset has several sessions: instrumental drift of that session is then indistinguishable from a class effect. |
| `sinal_suspeito` | Zero or constant spectrum (critical); point very far from all other spectra (warning). Shows the sample's position. |
| `duplicatas` | Reuses `pipeline.validate_input`: exact/approximate duplicates (risk of train/test leakage). |
| `n_insuficiente` | How many independent sessions each class has, against the minimum of the conformal gate (`conformal.n_minimum_for_alpha`). |
| `faixa_validacao_uso` | Content range **observed** in calibration vs. working range **declared** in the matrix profile (`perfil_matriz.outside_working_range`): silent extrapolation. |
| `validacao_externa` | Informative: the engine's defaults are a starting point, not universal, and do not validate your study. |

Each check can be **silenced individually**, but requires a non-empty justification; the silenced check still appears in the report (severity `silenciado` + the attached justification), never disappears without a trace. The result is part of `model_card.md` (section "Design audit").

**CLI**: screen `[2.6]` *Design audit*: runs `run_audit` on its own over the dataset configured in `[2] Data`, without running the whole classification/quantification pipeline (e.g. to audit before deciding whether training is worthwhile). It reuses `load_data`/`validate_input`, the same data path as `executar()` uses before calling `run_audit`, with no duplicated logic. With no data source configured, it reports a friendly error and points to `[2] Data` instead of breaking.

**Out of the scope of this version (recorded, not implemented):** reading order correlated with the target (content/class). The method depends on the acquisition timestamp stored in the JCAMP-DX *audit trail*, which this package's parser deliberately does not read (provenance does not travel with the results); porting it requires a change in the parser, not only *wiring*.

#### 5.4b Pre-interpretation of the results

At the end of each run (terminal, `guaraci run` and web) the program writes `pre_interpretacao.md` in the reports folder: a preliminary reading that says, item by item, what each figure shows in numbers and whether that is **close to what is indicated** (✓), **intermediate** (~, neither good nor bad), **outside what is indicated** (✗) or **cannot be concluded** (?). The terminal shows only a summary, in blocks (conclusion; before citing the numbers; within the criterion; what to do now), and the path of the file with the full interpretation; the web Validation screen shows the full text. A one-page `pre_interpretacao_resumo.md` comes with it (reservations, what passed and what to do); criteria, sources, warnings and terms are only in the full file. When the test error is more than twice the cross-validation error, an RPD that does not come from the test set is no longer marked ✓ and carries that reservation. For an old run: `guaraci checar CONFIG --resultado RUN_FOLDER --interpretar`.

**Language and explanations.** The text follows the language in use: that of the menu or of `GUARACI_IDIOMA` in the terminal and `guaraci run`, and that of the screen selector on the web. The file name (`pre_interpretacao.md`) is the same in both, like the other reports; the folders follow the run (`Relatorios/` or `Reports/`). Each item says **what** the term **is** (holdout, RPD, DModX...) and **why it received that mark**: in the file, on separate lines; on the web, the reason is visible and the explanation opens at the item's `?`; in the terminal, the reason appears for items that are not ✓.

Each item carries four things: the **number** read from the run, the **criterion** checked, the **source** of the criterion and the **figures** where it can be seen. There is no universal good/bad cut in chemometrics: a high R² with ungrouped validation may be worth less than a medium R² well validated. So the criterion says exactly what was checked, and a cut with no published standard is marked as heuristic.

**LOQ and model error.** Guaraci's LOQ is computed only from the noise between replicates. When the test error (RMSEP; without a test, RMSECV) is not smaller than the LOQ itself, the pre-interpretation marks **cannot be concluded** and warns that the LOQ is probably too low. It is a coherence check, not a correction of the LOD/LOQ calculation.

| Item | Criterion | Source |
|---|---|---|
| Test accuracy × chance (classification) | lower limit of the 95 % Wilson interval above 1/number of classes; the interval counts independent units, not readings | Guaraci rule (heuristic); validation principle: Westad & Marini (2015) |
| Accuracy per class | difference best − worst class up to 0.15 (heuristic); worst class above chance | heuristic |
| Test error × cross-validation (quantification) | the same alert as `resumo_modelo.txt`: test RMSEP up to 2× RMSECV and test R² ≥ 0 | Guaraci heuristic cut; test validation principle: Esbensen & Geladi (2010) |
| R² | ≥ 0.5 (heuristic, the same threshold as the result card); < 0 is worse than predicting the mean | heuristic |
| RPD | the same range as `chemometric_stats.interpret_rpd` (< 2 not usable, 2 to 3 screening, ≥ 3 quality control), with the caveat that the cuts have no single source | Williams (2014); criticism: Esbensen, Geladi & Larsen (2014) |
| LOQ × validated range | LOQ below the lowest validated content | Olivieri et al. (2006) |
| Prediction interval | ≥ 19 independent groups for α = 0.05 | Lei et al. (2018) |
| Samples outside T², Q and DModX (classification) | a 95 % limit leaves ~5 % out by chance; excess when the binomial gives P < 0.01; lists the identifiers of `amostras_identificadores.csv` in the tables folder | Guaraci binomial rule; T² and Q charts: Kourti & MacGregor (1995) |
| Class separation in PCA | fraction of samples closer to the centre of their own class in PC1 × PC2: ≥ 90 % separated, 60 to 90 % partial overlap (heuristic; descriptive, not accuracy) | heuristic |

Rules that keep the text consistent with the rest of the program:

- the test RMSEP is only called publishable with at least 10 test samples and R²cv of 0.5 or more (program limits, not a standard); with R²cv down to zero the result card says not to quote it;
- the result findings are the same as the assistant's rules (the terminal's "Reading of the result") and come with their text; the RPD range and the holdout alert are the same functions that write `resumo_modelo.txt`;
- if a main step did not run (the run writes `ETAPAS_COM_FALHA.txt`, for example when contents are missing for quantification), the pre-interpretation and the result card say not to quote the run;
- a **critical** problem in the design audit (§5.4) caps the reading: no item comes out as ✓ and the headline says not to quote the numbers;
- when the interface's result card exists, the headline opens with its verdict, unless there is a ✗ item the card does not look at: then the most severe one prevails;
- Q and DModX come from the same residual of each sample with limits computed in different ways; when one signals excess and the other does not, the item becomes "cannot be concluded" instead of choosing one;
- in the exploratory goal there is no validation: the reading stays on PCA and asks for no grouping guarantee; T², Q and DModX of the summary, which belong to the PLS-DA space, are read only in the classification goal.

The section "What the figures say together" crosses two results: PCA that mixes the classes with PLS-DA that gets high accuracy (common, but calls for the permutation test and the anti-leakage sheet), PCA that separates with PLS-DA that fails (a separation that may come from session or batch), high R² with low RPD, 100 % accuracy with no confidence interval.

What the pre-interpretation does **not** do: it does not look at the images (it reads the numbers they draw), does not use artificial intelligence (the same result always gives the same text) and does not say whether the model serves your use. "Close to what is indicated" means the quoted criterion was met; whether the error serves your method, only your method's criterion says. The PCA numbers come from `pca_resumo.json` in the tables folder, which the run writes next to the score plot; runs made before this version do not have it and the PCA item comes out as "cannot be concluded".

### 5.5 Applicability-domain drift sentinel

A single sample outside the applicability domain may be just sampling noise: the nominal *alpha* itself already foresees a fraction of legitimate rejections. What matters in continuous production is another question: **is the rejection rate rising over time**, a sign that the instrument, matrix or process has drifted since calibration?

`SentinelState` accumulates 1 boolean (`AD_dentro_dominio`, inside the domain) per judged sample, with an optional `janela` (window): `None` = cumulative with no limit, never silently discards data; an integer turns on a sliding window to detect **recent** drift specifically; the *trade-off* is left explicit to the caller, not hidden behind a magic default.
`check_drift` tests **H0: the rejection rate in production equals the rate the calibration ITSELF rejects in cross-validation** against **H1: higher**, through a **two-sample one-sided Fisher exact test** (`scipy.stats.fisher_exact`), test R2. The reference (`ad_cv_rejeitadas`/`ad_cv_n`) is computed in training by `chemometric_stats.ad_rejection_rate_cv` (group-aware by `mae_id`), stored in the model package and reaches the sentinel through the columns `AD_ref_cv_rejeitadas`/`AD_ref_cv_n` of the prediction. **Why not compare with the nominal 5%**: an applicability domain calibrated with finite n, on real spectra, rejects in control a rate different from 5% and different at each calibration (effect of Phase I parameter estimation, Jensen et al. 2006, DOI 10.1080/00224065.2006.11918623); the test against 5% gives false alarms above nominal; R2 reduces them. **Cost of R2**: detecting a change of instrument may take up to 1 batch longer than the test against nominal, which always flags at the 1st. **Models saved before this fix** have no reference: the sentinel falls back to the binomial test against nominal, with the warning `[teste LEGADO …]` in the message and `DriftAlert.teste == "binomial_nominal"`; retraining records the reference. It is not a raw threshold such as "2× nominal", which would have a false alarm rate depending on `n` with no formal justification.

**Justified defaults, not hand-picked:**
- `n_minimo` (below this, no test, no statistical power): by default `conformal.n_minimum_for_alpha(alpha_nominal)`, the SAME practical minimum used throughout the project for the conformal gate to reach that *alpha* (e.g. 0.05 → 19). Reused for consistency, not recomputed.
- `significancia` of the drift test: 0.05 by default, the same nominal *alpha* used across the project for its own gates (DD-SIMCA, AD, conformal).

Checked by simulation (not only "it does not break"): 200 synthetic repetitions with a new calibration each time (false alarm 2.5% with R2 against 25.5% with the old test, on a heavy-tailed process). The default thresholds are a starting point, not universal, and can be set by option.

**Persistence and integration:** `save_state`/`load_state` (JSON) let the sentinel survive between runs: real use (a LIMS calling the pipeline over days or weeks) does not keep a Python process alive all the time. Unified orchestration in `sentinela_deriva.hook_apos_predicao` (load → record → save → check drift), called from BOTH prediction points: CLI (screen `[3.3]` *Batch prediction*) **and the web Prediction tab** (before, only the CLI updated the sentinel), which automatically update the sentinel persisted next to the model (`<model>.joblib.sentinela.json`) at each run, when the package has applicability-domain items, and show the status/alert in the summary. In the web tab, a model loaded from a local path uses that path; an uploaded model uses a stable path PER browser SESSION (the sentinel accumulates across repeated predictions in the same session).

**Dedicated analytical figure of merit (Quantification):**
`figS3_merito_regressao.png`: two panels side by side: LOD/LOQ per species and mean selectivity per species, following Valderrama, Braga and Poppi (2009). Before this feature, these values appeared only as a text table in `resumo_modelo.txt`/`model_card.md`.

**Reports:** PDF, Word (`.docx`), Excel (4 sheets + Benchmark when present), LaTeX and PowerPoint, with a project cover (name, author, institution, goal; the "type of study" is derived automatically from the scientific goal of the run).

**Model Card (`model_card.md`):** a one-page document generated automatically at the end of every run, following *Model Cards for Model Reporting* (Mitchell et al., 2019), the same format used by *ML-ops* platforms (for example Hugging Face Hub) for audit trail and transparency. Sections: model details (version, algorithm, preprocessing), intended use (and out of scope, specific per goal), relevant factors (classes, *group-aware* cross-validation), performance metrics, evaluation/training data (integrity, size), quantitative analyses per class, ethical considerations and methodological caveats (the same as in `resumo_modelo.txt`, a single source). In Quantification it gets an addendum with the regression figures of merit. It appears in the application's **Reports** tab (preview and its own `.md` download) and in the reports folder of every run (CLI and application).

### 5.6 Conformal classification set, portable export and explainability out of training

**Conformal prediction set for classification** (`conformal.conformal_margin_classification`/`conformal_prediction_set`, LAC, Sadinle, Lei & Wasserman 2019): until now classification was a point argmax, with no notion of uncertainty per class, inconsistent with the rigour already applied to Quantification. Now, when the external holdout has enough independent groups (>=19 for *alpha*=0.05), batch prediction (CLI and web tab) also gives the SET of plausible classes for each sample (column `classes_plausiveis` in the CSV), calibrated on the same holdout never seen by the model fit: it may contain more than one class (real ambiguity) or none (when not even the most probable class reaches the requested coverage). Without enough groups the column holds `NAO_VALIDADO` (not validated), never a made-up set.

**Explainability out of training**: when a holdout exists, SHAP (Auto-Benchmark) now explains the HOLDOUT instead of a subsample of the training set itself; the figure states `avaliado em: holdout` (evaluated on holdout) or `avaliado em: treino (subamostra, otimista)` (on training, subsample, optimistic), never omitting which of the two was used.

**Portable model export** (`model_export.py`): next to `<model>.joblib` the run automatically writes `<model>.portatil.json`, pure JSON, WITHOUT pickle, for the supported preprocessing presets (`snv_sg_mc`/`msc_sg_mc`/`mc`/`autoscaling`). Unlike `.joblib` (which runs arbitrary code on load, a risk handled elsewhere in the product, see the Security section), JSON runs nothing when read, and a minimal external consumer (another language, without `scikit-learn`/`joblib`) can reapply the model from the numbers in the file alone. Deliberately smaller scope than the full `.joblib`: it covers only preprocessing + PLS-DA/PLS-R + classes, not DD-SIMCA per species, identification ensemble, applicability domain or conformal set (these remain only in the `.joblib`).

### 5.7 Advanced Techniques (ASCA, EPO/GLSW, MCR-ALS, multiblock fusion)

Four exploratory/diagnostic techniques, **not part of the automatic training pipeline** (run apart, on demand), reached by key **`[3.5]`** in the CLI or by the **Advanced Techniques** page (Analyse group) of the web application. ASCA/EPO-GLSW/MCR-ALS use the dataset already configured in the Data tab/menu; multiblock fusion asks for 2 folders/files on the spot (it is the only one that structurally needs 2 datasets).

- **ASCA** (ANOVA-Simultaneous Component Analysis, Smilde et al. 2005): decomposes the spectra by factors of the design (species always available; any low-cardinality categorical metadata column when the input format provides it, e.g. session, adulterant) and tests the significance of each by permutation, *group-aware* by `mae_id` when available (the test uses the mean of each physical sample). Each factor is adjusted for the others (ASCA+, partial sum of squares; permutation of residuals, Freedman–Lane), so the design may be unbalanced. Main effects only, no interaction. Fully confounded factors come out without a p-value, and a factor that changes between replicates of the same sample is refused.
- **EPO / GLSW** (External Parameter Orthogonalisation / Generalized Least Squares Weighting): removes (EPO) or attenuates (GLSW) the variation of a KNOWN nuisance factor (session, host species, instrument), estimated from difference spectra between samples that share the condition to preserve but differ in the factor to remove. Exploratory diagnostic: it **does not apply** when the nuisance factor is collinear with the scientific target (see section 9).
- **MCR-ALS** (Multivariate Curve Resolution, Alternating Least Squares): resolves the spectral matrix into pure concentration/spectrum profiles. Pure (no reference) or with a **correlation constraint** when content/concentration is known for part of the samples: it anchors a chosen target component to these reference values at each iteration. Interpretive: it **does not replace PLS-R** for quantification with a guarantee (see section 9).
- **Multiblock fusion**: merges ≥2 blocks measured on the SAME physical sample (e.g. FT-NIR + MIR) into a single PLS-R regression, each block preprocessed SEPARATELY before concatenating (never the already concatenated matrix, which would corrupt the spectral boundary between techniques). Fusion **does not always beat** the best block alone: always compare with each block trained separately before adopting it (see section 9).

The real logic (testable without an interface) is in `tecnicas_avancadas.py`, a single source for CLI and web, the same pattern as the design audit.

---

#### 5.7.1 EEM: Rayleigh/Raman scatter and PARAFAC (non-negative by default)

**Scatter.** A raw EEM (excitation-emission matrix) has diagonals of Rayleigh scatter (1st order, em = ex; 2nd order, em = 2·ex) and water Raman (shift of 3400 cm⁻¹, 1st and 2nd order) that are not fluorescence. PARAFAC does not work on the raw EEM (in the synthetic verification data, reconstruction error 0.82 and score × concentration correlation up to 0.51; in PCA, PC1 is the Rayleigh diagonal). The key `eem_espalhamento` handles this at reading:

| value | what it does |
|---|---|
| `nenhum` (default) | does not touch the data (existing results do not change); **warns** if the raw EEM has strong scatter |
| `nan` | the bands and the signal-free region (em below ex) become **missing** data: PARAFAC ignores them (ALS with missing data, by EM); in the classifier (flattened vector) these columns are 0 in every sample and are dropped as constants |
| `zero` | they become 0, as data (PARAFAC fits them as zeros: not recommended) |
| `interp` | the bands are filled by 2D linear interpolation of the valid neighbours (Zepp et al., 2004, *Marine Chemistry* 89:15); PARAFAC still treats the region as missing |

`eem_espalhamento_largura_nm` gives the **total** width (nm) of the band removed per order, in the order Rayleigh 1st, Rayleigh 2nd, Raman 1st, Raman 2nd (empty = 30 nm; one number applies to all; the last width applies to the missing ones). `eem_raman: true` includes water Raman; it is optional because the band crosses the emission of real fluorophores (tyrosine, for example, falls on the 1st-order Raman). Widths narrower than the scatter tails leave residual scatter and make PARAFAC worse: check the reconstruction error and the CORCONDIA. NaNs already present in the files (exporter convention) are treated as missing data in any mode. Remember to apply the **same** configuration when fitting and when predicting new samples.

**Non-negative PARAFAC.** Since v1.0.0 the PARAFAC of screen [3.5] uses a non-negativity constraint (HALS) and reports CORCONDIA (core consistency, Bro & Kiers, 2003). Earlier versions and other programs without constraint (free ALS) may give **different signs and order** of the factors (a whole negative profile, negative score for a fluorophore that is present); profile values may also differ. If you want free ALS set `parafac_nao_negativo: false` (profile signs are then normalised to a positive sum, by convention only). The screen, `parafac_resumo.json`, `parafac_resumo.txt` and the figure record `restricao` (`nao-negativo` or `nenhuma`), the algorithm and the corresponding note, in Portuguese and English. Choose the number of components as the largest value that keeps CORCONDIA high (> ~60–80 %); with missing data CORCONDIA uses the tensor with the missing cells filled by the model.

---

### 5.8 Multi-element profile (ICP-OES / ICP-MS) and ANOVA on the independent unit

> **Badge: UNDER VALIDATION.** Mechanism checked in tests with synthetic data (reading, censoring, QC and ANOVA on the unit). With few independent units per group the power is low.

**What it is.** An input mode (`modo_entrada: multielementar`) for the **sample × element** table exported from ICP-OES or ICP-MS. It is not a spectrum: each column is an element (`Cd 111`, `Cd 228.802`, `Ca`). OES and MS use the same profile.

**What the file needs** (CSV; separator `;` or `,` and decimal detected automatically):

| Configuration field | What it is | Required |
|---|---|---|
| `arquivo_csv` | the CSV exported from the instrument | yes |
| `icp_unidade` | unit of the concentrations (`mg/kg`, `ug/L`, ...; `mista` if the columns have different units or the source does not declare them) | **yes**: without it the file is refused |
| `coluna_classe` | the group to compare (origin, producer, system) | yes |
| `coluna_grupo` | the **independent unit** (physical sample, batch, farm) | **yes**: without it classification and ANOVA are refused |
| `icp_coluna_amostra` | code of each row (never written to disk) | yes (default `Amostra`) |
| `icp_coluna_tipo` | `amostra`, `branco`, `qc`, `crm`, `ld` or `crm_cert` (see below) | no (empty = all are samples) |
| `icp_coluna_sessao` | analytical session/run | no (with QC, measures the session effect) |
| `icp_padrao_interno` | element used as internal standard | no (drift report) |

**From the command line** (`guaraci run config.yaml`; also in the assistant, in the data menu, and in the web interface by uploading the file). Minimal example:

```yaml
modo_entrada: multielementar
arquivo_csv: dados/perfil_icp.csv
coluna_classe: Origem          # the group to compare
coluna_grupo: Lote             # the independent unit (mandatory)
icp_unidade: mg/kg             # or 'mista' (mixed)
icp_coluna_amostra: Amostra
icp_politica_censura: substituir   # substitute, or excluir (exclude)
pre_processamento: autoscaling     # mandatory: the default (MSC/SG) is spectral and is refused
```

**Special rows in the type column** (all outside the model; only the `amostra` rows go in):

| `Tipo` (type) | What it carries | What for |
|---|---|---|
| `branco` | analytical blanks | the report compares the blank mean with the LOD (alert if above) |
| `qc` | quality control/repeated standard | internal standard drift and session effect |
| `crm` | measured reference material (one or more rows) | recovery |
| `ld` | one row with the detection limit of each element | resolves `<LD` with no number and the blank × LOD comparison |
| `crm_cert` | **one** row with the **certified** value of each element of the reference material (same unit as the concentrations) | denominator of the `crm` recovery: recovery = measured mean ÷ certified value |

Without the `crm_cert` row the program **does not invent** recovery: the report shows "CRM recovery: not checked (no certified value)". More than one `crm_cert` row is an error (which one would apply?). The certified value comes from the certificate of your material; the program ships no values for any material.

An ambiguous element name (two columns that become the same element) is an **error**, never a guess. Preprocessing: only `Autoscaling` (recommended) or `Mean-centering`; MSC/SNV/Savitzky-Golay are refused (they are spectral). Fixed order: censoring → optional `log10(1+x)` (`icp_log`) → autoscaling fitted only on the training part of each fold.

**An empty cell is not censoring.** Empty = absence (there is no limit to substitute): the row leaves in both policies and the count appears apart (`linhas_descartadas_por_ausencia`, rows discarded for absence) in the report.

**Censored values** (`<LOD`, `<LOQ`, `ND`, `BDL`, `<0.05`): the censored fraction per element is recorded. An element above `icp_limiar_censura` (default 50%) leaves the model and is listed. Two policies: `substituir` (substitute by LOD/√2; the LOD comes from the token itself, `<0.05`) and `excluir` (the row with a censored value leaves). **The analysis is always redone with both** and the report says whether the conclusion changes; neither is chosen by the result.

**What comes out** (besides the usual PLS-DA classification, with validation grouped by `coluna_grupo`):
- `multielementar_anova_por_elemento.csv` (tables folder): ANOVA per element on the independent unit: F, p, FDR-corrected p across elements, η² and ω² with bootstrap CI over units, Brown-Forsythe (column `levene_p`: Levene with centre = median), warnings;
- `multielementar_comparacoes.csv` (tables folder): all pairwise comparisons by **Welch ANOVA + Games-Howell** (fixed policy: automatic choice Tukey × Games-Howell inflated the family-wise error to ~0.25 in simulation), with simultaneous CI of level 1 − α and adjusted p;
- `multielementar.json` (reports folder): censoring policy, sensitivity, QC (reference material recovery, blanks, internal standard drift), session effect (ANOVA with the QC rows);
- `fig_multielementar_medias.png` (figures folder): group means of the elements with a difference (no grouping letters);
- PDF/DOCX/XLSX/TEX in the reports folder (`guaraci relatorio FOLDER`): for the multi-element run, the section "Multi-element profile" holds the ANOVA table per element (F, p, FDR-corrected p, η² with CI), the method and correction used, the significant pairwise comparisons, the censoring sensitivity and the QC alerts (internal standard drift, blank above the LOD, CRM recovery outside 80–120% or not checked). The report shows no spectral range or SNR (they do not apply);
- the badge "UNDER VALIDATION" in the model card; the exported model (`.portatil.json`) carries unit, elements, censoring policy and transformation.

**ANOVA: when to use it and when not.** Use it to compare the mean of **one scalar response per independent unit** (concentration of an element, content, LV score, metric per session) between groups. The module aggregates replicates per unit **before** the test and **refuses**: ANOVA with no declared unit, replicates, spectra and **cross-validation folds** (folds share training and are not independent; to compare models use the Nadeau-Bengio corrected t test, already used in the Auto-Benchmark). In the `auto` policy, unequal variances (Brown-Forsythe, that is Levene with centre = median) → Welch ANOVA + Games-Howell; otherwise Tukey (balanced) or Tukey-Kramer. With a block the post-test assumes equal variances, and the output warns when the variance ratio exceeds 4 or Brown-Forsythe rejects.

**Why the unit matters: measured.** Simulation under H0 (2000 runs, correlated replicates): treating replicates as independent, 57.0% false positives; aggregating per unit, 4.8% (CI95 3.9–5.8%).

**Limits.** CSV only (no XLSX or proprietary instrument formats); isotope ratios out of scope; low power with fewer than 6 units per group (measured: 0.35 with 6 per group for an effect of 1 standard deviation). With Games-Howell (the default of `guaraci anova`), the family-wise error reached 0.27 in the worst simulated scenario (group with few units and the largest variance; nominal 0.05): the program warns when any group has fewer than 6 units, and pairwise comparisons of those groups should be read as exploratory.

### 5.9 Choice of test: assumption diagnostics, Kruskal-Wallis + Dunn

> **Badge: UNDER VALIDATION.** Checked against SciPy and against naive implementations written in the test; no published example checked at the source.

`guaraci anova` accepts `--metodo` (the default was chosen by simulation: `docs/qualidade/politicas_anova_simulacao.md` (only in the repository copy); **no policy keeps the family-wise error ≤ 0.06 in all scenarios**, and the failure concentrates on high variance in the group with few units, see `guaraci manual limitacoes`, §2):

| `--metodo` (method) | What runs | When |
|---|---|---|
| `games-howell` (**default**; with `--bloco` the default is `auto`) | Welch ANOVA + Games-Howell | current use: it is the policy that least exceeds the family-wise error limit in simulation |
| `auto` | ANOVA; Brown-Forsythe (Levene with centre = median) decides Tukey × Games-Howell **and the result says which one it was** | when you want the two-step rule (inflates the family-wise error when the small group has the largest variance); with `--bloco` it runs ANOVA with block and **warns** if variances look unequal |
| `tukey` | classical ANOVA + Tukey/Tukey-Kramer | only on request: similar variances and equal n |
| `kruskal-dunn` | Kruskal-Wallis + Dunn (`--ajuste holm` default, or `bh`) | bad shape, extreme values, few units; compares distributions, not means |
| `recomendar` (recommend) | shows the diagnostics, the reason in one line and the suggestion, but **runs the default** and says what was suggested | doubt about the assumptions |

**The program never changes the method in silence.** What ran because of an answer is kept in the summary and in `config_efetiva.yaml`; if you asked for one method and the diagnostics suggested another, the output says so and **keeps your request**. The same with `recomendar`: the suggestion appears, the default runs, and to use the suggestion you ask for the method.

**Assumption diagnostics** (per response): residuals, quantile-quantile plot (in the figure `figures/anova_<response>.png`), Shapiro-Wilk, Levene (mean) and Brown-Forsythe (median), ratio between the largest and smallest variance per group, skewness and kurtosis of the standardised residuals per group.
Recommendation rule, in this order (strictly above the limit switches; at the limit, not): |skewness| > 1 or excess kurtosis > 3 → Kruskal-Wallis/Dunn; variance ratio > 4 or Brown-Forsythe p < alpha → Games-Howell; otherwise ANOVA/Tukey. It is a rule of thumb, not a test. The sample kurtosis of heavy tails is unstable (changes a lot with the sample): that is why the text says to **look at the quantile-quantile plot**.

**How much to trust the recommendation (simulation with known truth, 2000 repetitions per scenario, `scripts/simular_recomendacao.py`, only in the repository copy; full tables in `docs/qualidade/anova/recomendacao_simulacao.md`, only in the repository copy).**
Three groups, level 0.05; "hit" is recommending the method the generating mechanism calls for.

| scenario | hit | family-wise type I error of the recommended method (fixed Tukey) |
|---|---|---|
| normal, equal variances, n = 10 | 87% | 0.051 (0.050) |
| normal, equal variances, n = 4 | 49% | 0.055 (0.053) |
| normal, equal variances, unequal n (5/10/25) | 82% | 0.072 (0.053) |
| normal, variance 2:1, n = 10 | 70% | 0.053 (0.052) |
| normal, variances 1:10, n = 10 | 92% | 0.049 (0.065) |
| normal, variances 1:10, unequal n (5/10/25, largest variance in the smallest group) | 88% | 0.089 (0.257) |
| lognormal (skewed), n = 15 | 92% | 0.048 (0.034) |
| t with 3 df (heavy tails), n = 15 | 14% | 0.046 (0.040) |

What this means, without embellishment: (1) where Tukey inflates (very different variances with unequal n) the recommendation lowers the error from 0.257 to 0.089, but **does not bring it to 0.05**; always running Games-Howell would give 0.060 in that scenario, at the cost of less power when the assumptions hold (power 0.58 against 0.73 in the 5/10/25 design with equal variances). (2) With very small n the variance ratio fires by chance: with n = 4 per group the rule recommends Games-Howell 51% of the time even with equal variances (conservative, but loses power). (3) With moderately heavy tails the rule almost never suggests Kruskal-Wallis (14%); in that scenario Tukey kept the error (0.040), and Kruskal-Dunn would have more power (0.99 against 0.94). (4) The family-wise error of the recommended method lies between 0.046 and 0.055 in six of the eight scenarios in the table and reaches 0.072 and 0.089 in the other two (unequal n): choosing the method from the data themselves has a cost. The thresholds (ratio 4, |skewness| 1, kurtosis 3) are a project choice and **were not tuned to this simulation**; the result says how much the rule is worth, not that it is optimal.

**Shapiro is information, not a gatekeeper**: with small n it has little power and with large n it rejects for tiny deviations. Testing normality to then choose the test is not recommended as an automatic rule (Rochon, Gondan & Kieser 2012, two groups, doi:10.1186/1471-2288-12-81). Tukey is reasonably robust to small deviations with equal n; with unequal variances use Games-Howell.

**Kruskal-Wallis + Dunn.** H with tie correction (`scipy.stats.kruskal`); effect size ε²<sub>H</sub> = H/(n−1); Dunn (1964, doi:10.1080/00401706.1964.10490181) with global ranks and tie correction in the variance, z per pair, two-sided p and Holm (default) or Benjamini-Hochberg adjustment; the rule appears in the report. **Kruskal-Wallis compares distributions (stochastic dominance) and is equivalent to "difference of medians" only if the shapes are similar.** The same refusals as for ANOVA apply (unit mandatory; replicates, spectra and CV folds are not units).

**Outputs** (`--saida`): `tables/anova_por_resposta.csv`, `tables/anova_comparacoes.csv`, `report/anova_relatorio.md|html|tex` (table, homogeneous group letters, mandatory sentence, figures by relative path), `figures/*.png` (`--sem-figuras` turns them off) and `config_efetiva.yaml`. In a Portuguese session the folders are `tabelas/`, `relatorio/`, `figuras/`. `--idioma en` translates the messages and the report.

### 5.10 VIP with stability

> **Badge: UNDER VALIDATION.** Checked against a hand-written NIPALS PLS1 (formula of Wold, Sjöström & Eriksson 2001, doi:10.1016/S0169-7439(01)00155-1) and by the property Σ VIP² = number of variables; synthetic data.

    guaraci vip TABLE.csv --classe COL --grupo COL [--componentes 2]
    guaraci vip TABLE.csv --resposta COL --grupo COL

VIP is recomputed in each training fold of a grouped validation (`StableStratifiedGroupKFold`: replicates of the same `--grupo` stay together), repeated with different seeds. For each variable you get the VIP with all data, the mean VIP over folds with a 2.5–97.5% interval, and the **frequency with which VIP > threshold** (default 1): stable above ≥ 80%, stable below ≤ 20%, unstable in between. Without `--grupo` the command runs, but **warns** that replicates leak between training and test and the result is optimistic.

**VIP > 1 is a rule of thumb, not a significance test.** Choosing variables by looking at VIP and then validating the model on the same data used to choose gives an optimistic result; that is why `guaraci vip` **does not select or reduce variables**: nested selection (section 5) is the way to do that.

### 5.11 Screens, keys, help and assistants (CLI)

Menus, `--help`, help, assistants and the config schema come from **one catalogue** (`guaraci.catalogo`): each option says what it does, when to use it and when not. Validation evidence does not appear in the description; it is in the trust assistant.

**Every screen** shows the trail (`Menu › Group › Screen`), what it does, what you will need and the same footer: `? help | G Guaraci | I language | C trust | R run | V back`.
`v`, `0`, `q` and Enter go back (leaving the program is only `q` in the main menu); `c` opens the trust assistant; `g` (or `a`) opens the assistant. `?` **asks first which option** you want to understand: type the number (or part of the name) and only the help of that option appears (in a field: Field, Does, Use when, Do not use, Impact, Default, Range and Examples); a letter (`G`, `I`, `C`, `R`, `V`, `+`, `M`, `Q`) explains the key; Enter shows the panel of the whole screen (Screen, Where, Does, Use when, Next, Needs and the list of options). `?N` opens the detail of option N directly. In the main menu, `?` followed by the group number lists its screens, Enter explains the groups and keys, and `A` opens the index of all fields.
On flow screens (planning, selection, audit, prediction, HSI), `?` works at any question and shows the screen panel without losing the answer in progress.

**Help (`6.2`).** First the categories (the screens where each field is changed), then the fields of the category, and only then the full help. Typing a word searches names and descriptions. Option `0` opens the documents as a summary; the full text appears only if asked, and the path of the file on the computer is shown.

**When editing a field.** The program does not assume you know the terms. Before asking, it shows *What it is*, *Current* (an empty field says what the program does in that case), *How to change*, *When to use*, *Effect* and *Words* (what sample, replicate, batch, session, group and others used there mean). Numbered lists explain each option. In **column name** fields (class, content, group, ICP columns), the program reads the CSV/Excel file already given and lists the columns with examples: type the number or the name. "Batch" or "farm" only exist if your table has those columns; the name is free. The more rows a column joins (a batch joins more than a sample), the harder the test and the result tends to drop. `unidade_agrupamento` is something else: it chooses between the sample and the collection session.

**Choice lists and loose questions.** In any field that shows a numbered list (preprocessing, level, input mode, yes/no...), `?` asks which item to explain: type the number (or part of the name) and what **that value** does appears; Enter shows the whole field with all values explained. Questions that are not lists (number of components, EPO/GLSW method, block name...) also answer `?` with what the question means; those without their own text show the question and the screen panel. In **Preprocessing › Custom** what counts is in *Steps of the custom preprocessing*: choose several steps with numbers separated by commas (e.g. `2,5,6`); the execution order is fixed (AirPLS, SNV, PQN, EMSC, SG, MC, OSC) and the "Active pipeline" panel lists the steps actually used. In **DX coding** (`2.9`) option `5` removes one code of yours (or all) with confirmation. Screen `3.5` follows the same model as the others of the section (numbered table with what each technique needs and does).

The menu is organised **by goal** (the order below is the catalogue's; "advanced" = disappears in Basic Mode, but the key still works):

| Menu group | Screens |
|---|---|
| 1. Start | `1.1` Guided example · `1.2` Ready profiles · `1.3` Guaraci assistant · `1.4` Save configuration · `1.5` Load configuration |
| 2. Plan and prepare data | `2.1` Plan, select and audit · `2.2` Project · `2.3` Data · `2.4` Analytical technique · `2.5` Preprocessing · `2.6` Design audit · `2.7` Sampling planning (advanced) · `2.8` Sample selection (advanced) · `2.9` DX coding (advanced) |
| 3. Explore, classify or quantify | `3.1` Modelling · `3.2` Validation · `3.3` Batch prediction · `3.4` Benchmark and Monte Carlo (advanced) · `3.5` Special techniques (advanced) · `3.6` Hyperspectral imaging (advanced) · `3.7` Quantification by pair (advanced) |
| 4. Compare groups and monitor processes | `4.1` Compare groups (ANOVA) · `4.2` Monitor batches |
| 5. Figures and reports | `5.1` Visualisation · `5.2` Reports of a run |
| 6. Quality, trust and system | `6.1` Trust assistant · `6.2` Help · `6.3` About · `6.4` Hardware (advanced) · `6.5` Check before and after (advanced) |

In the main menu, `R` runs the analysis, `G` (or `A`) opens the assistant, `C` trust, `M` switches Basic/Advanced, `I` the language, `?` help and `Q` quits.

**Ready profiles (`1.2`)**: the first step is the goal. Explore, authenticate, discriminate, quantify and analyse images change the configuration: the second step is the rigour (quick, standard, publication, maximum), and the program shows what will change and the time measured on the synthetic example and asks before applying. Each rigour redefines the same options, so choosing "standard" after "maximum" switches off what maximum had switched on. The image profile changes the input mode to photos; the others do not change it back and warn. Transferring between instruments, quantifying by pair, comparing groups, monitoring batches, hyperspectral image and special techniques have their own screen: the profile only opens the screen, without changing the configuration. Screen `2.1` chains planning the collection → choosing the samples → auditing the design (`2` skips a step).

Basic Mode hides the advanced screens from the menu (the direct path, such as `3.7`, keeps working) and the input mode hides options that do not apply to it (`+` shows all).

**New commands** (`guaraci --help` lists them all, grouped as in the menu):
- `guaraci anova TABLE.csv --resposta COL --grupo COL --unidade COL`: ANOVA on the independent unit (default Welch + Games-Howell; Tukey or Tukey-Kramer on request; FDR across responses; effect size). **Without `--unidade` the command refuses** (code 2).
- `guaraci exemplo [SCENARIO] [FOLDER] [--rodar]`: generates small synthetic data and the `config.yaml` of the scenario (`explorar`, `classificar`, `quantificar`, `multielementar`, `comparar`, `imagem`, `hsi`, `transferir`, `monitorar`); `guaraci run FOLDER/config.yaml` runs end to end (`--rodar` does both).
- `guaraci monitorar --referencia REF.csv --novos NEW.csv --lote COL`: multivariate monitoring (T² and Q with PCA limits calibrated on the reference; judged per batch). An alarm says the process changed, not the cause. Screen `4.2`.
- `guaraci transferir --mestre M.csv --escravo E.csv --novos N.csv [--metodo pds|ds]`: transfers spectra of the slave instrument into the master's space (transfer samples measured on both); shows the error before and after. `--alpha` (ridge regularisation) is chosen by validation, leaving one transfer sample out, when you do not pass it; a fixed value does not serve all scales (in absorbance, `alpha = 1` zeroed the transformation). With few transfer samples (fewer than 3) validation is impossible and the program uses a value with almost no regularisation. The difference shown measures how similar the spectra are, **not** the prediction error: DS with fewer samples than variables may reduce that difference and make prediction much worse. Compare `ds` and `pds` on samples with a reference value before using.
- `guaraci relatorio RUN_FOLDER [--formato pdf,docx,xlsx,tex,pptx | todos]`: report of a run already made (extras `[reports]`). Screen `5.2`.
- `guaraci confianca [METHOD]`: badge (`validado`, `em validação`, `limitado`, `sem validação pública`, `informativo`, that is validated, under validation, limited, no public validation, informative), evidence, limits and how to reproduce; text generated from the record.
- `guaraci manual [TOPIC|SECTION]`: shows, without the repository, the documents that ship with the installed program (`manual`, `seguranca`, `limitacoes`, `suporte`) or a section of the manual by number (e.g. `guaraci manual 5.8`). Every reference to "section N" in program messages is read this way.
- `guaraci ajuda [TOPIC]`, `guaraci buscar TERM`, `guaraci assistente QUESTION`: answers from the catalogue, with no network and no LLM. The assistant is also on key `a` (recommended route, explain, suggest, diagnose, search); it never applies anything by itself.
  **Chemometrics questions:** the assistant answers by rule, in the form *what this means / why it happens / what to do now / where to see it in the CLI*, 12 common questions: low Q2; high R² with low Q2; overfitting; how many latent variables; which preprocessing; high T² or Q; new class; drift alarm; ANOVA or Tukey; values below the limit in ICP; few samples; replicates in training and test. Outside these rules it says **"I cannot answer this safely"**, lists what it covers and points to the `?` help and this manual (sections 5.11 and 9); it does not invent an answer. The rules live in `guaraci/catalogo_duvidas.py`. There is no language model: free answers are left for v1.1+.

**Figures**: `graficos: padrao` (default) produces only the essential figures of the goal (explore 4, classify 4, quantify 3); `graficos: todos` or `--mais-graficos` produces all; a list of ids produces only those (`guaraci buscar grafico` shows each id in brackets). The figures of steps you switch on (benchmark, OPLS-DA, SHAP, Monte Carlo...) come out in any selection. In the web interface the choice is in **Model > Figures > Figures generated** (essential, all, or only those you tick, with the list of figures the goal can produce); in the terminal, in the field `graficos` of screen **[5.1] Visualisation**. Example, only the PCA score plot: `objetivo: exploratorio` and `graficos: pca_scores`. The selection decides the figure **files**; the computation of the run stays that of the goal.

**Automatic adjustment by context** (`ajuste_automatico`, on by default; `--sem-ajuste-automatico` turns it off): compatibility only, with a line `Adjusted: X → Y. Reason: Z. Undo: ...` in the log, in `config_efetiva.yaml` and in `ajustes_automaticos.json` (reports folder). Today: spectral preprocessing on element tables or images becomes autoscaling; the `imagem`, `gcms`, `hplc`, `eem` and `rmn` modes with the default NIR range stop cutting the axis (in other modes the default range 4000–10000 is replaced by the whole data axis only when it does not cross the axis; a range you wrote is never touched); level N1 switches DD-SIMCA off and N2 switches it on; the `auto` classifier becomes PLS-LDA or PLS-DA according to sample size (above); classification steps are switched off in a goal that is not classification. **Parent step of a method you switched on:** switching on SPA, GA, CARS or UVE switches on `selecao_variaveis_etapa4`; switching on SHAP switches on `benchmark`; switching on `monte_carlo_incluir_todos` switches on `monte_carlo`; switching on `comparar_hca` switches on `figuras_detalhadas` (only in classification, where these methods run). Before, the method stayed on and did not run, with no warning. **Never automatic:** alpha, validation, unit of analysis, censoring policy, switching variable selection on without you switching on one of its methods, final method (these become suggestions). A combination with no safe remedy is refused (e.g. level N3 in csv mode without `coluna_concentracao`). The user's `cfg` returns to the chosen values after the run.

**Option without effect.** An option you chose and the run will not use (the step it depends on is off, it applies only to another goal or another input mode) is no longer ignored in silence. It appears: when you change the field in the terminal ("No effect now: …"); on the **Needs** line of the field's `?` help (also on the web); in the pre-flight check and `guaraci checar` (warning "Chosen options this run will not use"); in the run log (`[CONTEXTO] Sem efeito nesta execução: …`) and in `ajustes_automaticos.json`. The configuration review (assistant, option 1) shows everything at once: the steps switched on, the parameters changed from default, what will be switched on at run, what has no effect and how many options do not apply to the current mode and goal.

**Help for each menu item.** On any screen, `?` followed by the item number opens a panel that does not repeat the line's short phrase: **Explains** (what really happens), **Use when**, **Do not use**, **Needs**, **Next** (which screen opens or what is written), **Example** and **Care**, when they apply. The line **In your case** is built from the session's configuration: on the profiles screen, for example, it says what changes if you choose the item ("changes Analysis level N1 -> N3"), the goal that will apply, what has no effect and what is still missing (in CSV, the content column to quantify). In a field's help the same line says whether it is on, whether you changed it or why it will have no effect. After applying a profile or changing a field, the assistant comments on the configuration as it now is ("Guaraci comments: …"), with the same rules as the pre-flight; when there is nothing to say, nothing appears. The **Maximum** rigour switches on the robustness protocol only in quantification, where it runs.

**One model per species × adulterant pair.** In the menu, screen **[3.7] Quantification by pair** (Advanced mode: key `M`; the direct path `3.7` opens it in both modes), which uses the current configuration and has three items, each a form screen (see "Form screens" below): **1 Run the pairs** (data folder, output folder, run again without suspect mixtures, iodine CSVs and adulterant names); **2 Iodine on a finished run** (the `tabela_pares.csv` of a run that already ended plus the two iodine CSVs; fits no model); **3 Compare runs** (a reference table and one or more others). The screen lists the `tabela_pares.csv` files it finds up to two folders below the current folder, so you do not have to type the path from memory. On the command line, `guaraci pares DATA_FOLDER [--saida FOLDER] [--config config.yaml] [--iodo-especies species.csv --iodo-adulterantes adulterants.csv] [--sem-suspeitas] [--nomes-adulterantes names.csv]` finds, in each species subfolder, the mixtures of each adulterant (code `-X-content%` in the name) together with the pure spectra, runs an N3 quantification per pair and writes `tabela_pares.csv` (LOD, LOQ, SEN, R²CV, RMSECV, RMSEP, number of LVs). Each run keeps `regressao_figuras_de_merito.csv` and `regressao_vip_sr.csv` (VIP and selectivity ratio per wavenumber) in its tables folder. Output tree: `OUT/tabela_pares.csv`, `OUT/Graficos/` and `OUT/Tabelas/` with the summary of all pairs, and `OUT/<SPECIES>_<ADULTERANT>/<Run>/` for each pair (without the repetition `par/par/Quantificacao`). Spectra are no longer copied to `_entradas/`: the temporary copy is deleted at the end of the pair and the list of files used is in `arquivos_de_entrada.txt`, inside the run folder. Summary figures (in `OUT/Graficos/`, or `OUT/Figures/`): `fig_pares_r2cv_r2teste` (R²cv against test R², colour and marker per adulterant; test R² appears with its real value down to −3 and below that as a triangle at the limit; with more than 12 pairs only the diverging pairs, |R²cv − R²test| > 0.3 or R²cv < 0.5, get a number, with the list in a box), `fig_pares_rmsecv` (RMSECV per pair with the 95 % interval and the test RMSEP), `fig_pares_sinal_ruido` (RMSECV against signal/noise ratio, log scale, with Spearman's ρ; only with 4 pairs or more), `fig_pares_vip_medio` (mean VIP of the pairs sharing the same spectral axis, with the table `vip_medio_pares.csv`) and, with the iodine tables, `fig_pares_iodo`. `fig_pares_espectros_puros` shows the **raw** mean spectrum of the pure samples of each species over the whole axis of the file, with the part outside the analysis (outside `faixa_min_cm`..`faixa_max_cm` and the `faixas_excluir`) in grey, saturated regions hatched and mean VIP below; the values are in `espectros_medios_puros.csv`. In each pair's folder, `fig_pca_serie` (with `pca_serie.csv`) shows PC1 of a PCA made **only with that series** (pure + mixtures of one adulterant, already preprocessed spectra) against the labelled content, with suspect mixtures highlighted: in a well prepared series the points follow a line; a mixture off it points to a label swap or wrong preparation, and a series that bends points to a non-linear effect. The sign of PC1 is oriented to grow with content. `--nomes-adulterantes` (CSV `letter,name`) replaces the adulterant letter by the name in the legends; no number changes. `--comparar` writes `fig_pares_comparar` in the figures folder of `--saida` (or next to the last table). `--idioma en` also applies to folder names and figures. A pair with no pure spectrum is not attempted, for lack of the zero point. `.dx` reader: with a working range defined, a file that covers less than 95 % of it (for example exported only up to 4000 cm⁻¹) is ignored and listed in the warning; the class code is the dominant one of the subfolder. `divisao_calibracao: spxy` partitions by SPXY (Galvão et al. 2005).

**Figure resolution in pairs.** With less than 6 GB of free RAM, GUARACI writes figures at 300 dpi instead of the 600 requested (smaller files and half the memory peak; no number changes). In `guaraci pares` this decision is taken once, at start, and applies to all pairs; the console warns with the line `[PAR] Figures at 300 dpi for all pairs`. To get everything at 600 dpi, close programs and run again.

**Diagnostic columns of the pair table** (`diagnostico_pares.py`; the terms are explained in the program's help glossary):

- `rpd_cv` = SD(calibration content) / RMSECV. The `rpd` column uses the internal validation, which on a curve of few mixtures has 3 to 5 contents: their SD oscillates and `rpd` may come out inconsistent with R²cv. `rpd_cv` uses all calibration contents and follows R²cv (RPD ≈ 1/√(1 − R²cv)). Prefer `rpd_cv` to compare pairs.
- `sinal_por_1pct`, `ruido_replicas` and `razao_sinal_ruido` (signal per 1%, replicate noise, signal/noise ratio), computed on the already preprocessed spectrum, with all samples of the model (the preprocessor is fitted without using the content). **Signal**: norm of the slope of the regression of the mean spectrum of each content level against content, that is, how much the spectrum changes per 1 % of adulterant. **Noise**: mean distance of each replicate to the mean of its mixture (same `mae_id`). **Ratio**: signal ÷ noise. Without replicates per mixture, noise and ratio are empty. The ratio separates how much of the error comes from chemical sensitivity (signal) and how much from measurement quality (noise).
- `rmsecv_ic_baixo/alto` and `rmsep_holdout_ic_baixo/alto`: 95 % percentile interval of RMSECV and of the **test** RMSEP (`rmsep_holdout`, not the `rmsep` of internal validation) by bootstrap (2,000 resamples, seed of the configuration) that resamples **mixtures**, not spectra, because replicates of a mixture err together; resampling spectra would give a too narrow interval. With fewer than 4 mixtures the interval is empty. With few mixtures it is wide, and that is information, not a defect: do not declare one model better than another when the intervals overlap.
- **Suspect mixtures** (`misturas_suspeitas: true`, screen [3.2] Validation; off by default, but `guaraci pares` switches it on by itself). Leaves one mixture out at a time and marks those the model predicts with a mean error above max(1.0; 3 × 1.4826 × median of absolute errors), in the content unit. Writes `misturas_suspeitas.csv` (all mixtures, worst to best) in the tables folder and `n_misturas_suspeitas` in the table. **It is only an alert**: the program never excludes the mixture. Check the label and preparation before excluding, and declare the exclusion: refitting the model without a mixture chosen by looking at your own data gives an optimistic error by construction. With fewer than 4 mixtures nothing is judged.
- With `--iodo-especies` and `--iodo-adulterantes` the command also correlates (Spearman, p-value adjusted by Holm over the family of columns) LOD, RMSECV, RMSEP, signal, noise and ratio with the difference of iodine value |IV of species − IV of adulterant|, and does the rank regression of RMSECV on ΔIV and noise, with standardised coefficients and the p-value of each (t test with n − 3 degrees of freedom; in ranks, approximate). With fewer than 4 pairs (6 for the regression) nothing is computed and the warning says so.
- `--sem-suspeitas` runs again, **without the suspect mixtures**, each pair that had any (the pair goes to `OUT/sem_suspeitas/`) and writes `tabela_pares_sem_suspeitas.csv` with the full and reduced series side by side (LVs, RMSECV, R²cv, test RMSEP and R², LOD) and the mixtures removed. It says how much of the error comes from those mixtures. **It is a sensitivity analysis, not a final model**: removing mixtures by looking at the error makes the result optimistic; the model you report remains that of the full series, unless the label or preparation of the mixture is proven wrong.
- `guaraci pares --comparar A.csv B.csv [C.csv ...]` compares pair tables (for example spectral ranges), the first as reference and each of the others against it, pair by pair: Wilcoxon signed-rank on RMSECV, RMSEP, R²cv and signal/noise, with the p-value adjusted by Holm over these four columns. Runs no model. With fewer than 6 common pairs it does not compute. The adjusted p is the one to quote: the raw p of a comparison chosen after looking at several overstates. With more than two tables, Holm is redone over **all** comparisons (runs × columns), because comparing several runs with the same reference is a single family; adjusting each run separately would let false positives through. Each comparison writes its own figure (`fig_pares_comparar_1`, `_2`...) and the output says which run against which.
- `guaraci pares --iodo-sobre TABLE --iodo-especies CSV --iodo-adulterantes CSV [--saida FOLDER]` computes the iodine value analysis (correlations with Holm, rank regression and figure) on a `tabela_pares.csv` that **already exists**, without running a model. The iodine CSVs have two columns (name, iodine value); a first header line, such as `especie,iodo`, is ignored.

**Detector saturation (`saturacao: auto | avisar | nenhuma`, auto | warn | none).** In the `dx`, `opus`, `spc`, `sp` and `csv` modes the program looks for absorbance stuck at a ceiling (a plateau of identical values, for example A = 3.0 with a long path-length cell). First the dead spectra leave (50 % or more of all variables at the ceiling: the detector went blind and the "spectrum" is a straight line); then, among the remaining spectra, a variable with 10 % or more of samples at the ceiling (widened by 3 points on each side) and a spectrum with 20 % or more of the remaining variables at the ceiling. `auto` (default) removes all this from the model and records it in `saturacao.json` in the reports folder (with the count per class and, in quantification, the content range before and after), in the terminal warning and on the "Detector saturation" line of the summary; `avisar` only warns and removes nothing; `nenhuma` does not even look. In quantification the saturated spectrum is usually the one with the highest content, so removal **shrinks the calibration range**: the warning states the remaining range, and the model is valid only within it. If fewer than 3 spectra, variables or (in quantification) distinct contents remain, `auto` refuses the analysis with a clear message instead of modelling junk; `avisar` goes on, at your own risk.
The model package keeps the ceiling; at prediction, a new spectrum with 20 % or more of the points (outside the regions the model discarded) at the ceiling comes out with `saturado = True`, `aceito = False` and, in the blind flow, no content (`espectro_saturado`). Packages saved before this key predict as before. The "Detector saturation" line also goes into `model_card.md`. The ceiling is the highest class of repeated values, not the global maximum, and data without a plateau are never touched. The option is independent of `ajuste_automatico`. Changing `auto` to `avisar` or `nenhuma` changes the set of variables and therefore the model's numbers.

### 5.12 NMR and IMS: excluded ranges, per-spectrum normalisation and the PQN+MC preset

**Excluded ranges (`faixas_excluir`).** A list of ranges `"a-b"` in the axis unit (ppm, ms, cm⁻¹...), for example `[4.5-5.0, -0.5-0.5]`. The variables inside them (ends included) leave the computation right after the cut of `faixa_min_cm`/`faixa_max_cm` and **before** any preprocessing. Why: SNV and PQN divide each spectrum by a measure of the spectrum itself, and the residual water of NMR (about 4.7 ppm) varies tens of times between samples, while TSP/TMS (0 ppm) is a constant standard; both dominate the divisor and hide the chemistry. On a synthetic ¹H NMR set (3 classes, residual water 30 to 400 times the signal of the metabolites), cross-validation accuracy with SNV+MC was 0.60 without exclusion and 0.80 with it (simulated data: it measures the mechanism, not performance on real samples).

- **Default.** Empty in the general engine: no existing result changes. Choosing **NMR** on screen [2.4] writes `faixas_excluir: [4.5-5.0, -0.5-0.5]` and says so in the confirmation, checklist and summary; choosing any other technique clears the key. To keep water in the model, leave the list empty in [2.3] Data.
- **Check the tails.** Water from a poorly tuned presaturation has wings beyond 4.5–5.0 ppm. Look at the mean spectrum and widen the range if needed; the program does not guess.
- **Validation.** The format must be `a-b` with `a < b` and a decimal point (`5.0-4.5` is refused); ranges that touch are merged. `guaraci checar CONFIG --dados` refuses a range that does not cross the data axis (probably the wrong unit, such as Hz instead of ppm), warns when the ranges remove more than 50% of the used range and warns when the axis looks like ¹H NMR in ppm and the list is empty (heuristic: the program does not know the unit of a CSV). At run time the same crossing with the axis becomes a clear error.
- **In the exported model.** `.joblib` and `.portatil.json` store `faixas_excluir` and the axis already without them; prediction (CLI, web and portable JSON) reapplies the same exclusion, so very different water in a new sample does not change the answer.
- **Where it does not apply.** Modes with no physical axis (`multielementar`, `imagem`, `hsi`, `eem`) ignore the key, with a warning. There is no binning: group into windows of 0.01 to 0.04 ppm before importing.

**Preset `pqn_mc` (PQN + mean-centering).** Selector *PQN+MC* (at the end of the list, so as not to change the old numbering). Equivalent to `Custom` with `etapas_pre_processamento: [pqn, mc]`: divides each spectrum by the median of the quotients against the median spectrum of the training set (Dieterle et al., *Anal. Chem.* 78:4281, 2006), which corrects dilution without being dominated by a peak that varies. The known dilution factor is recovered in a test. Limit: the quotient uses all variables; in sparse spectra, channels with no signal and the wings of water weigh on the median and the estimated factor stops following the dilution. In the synthetic NMR data of this manual, with water excluded, SNV+MC was equal to or better than PQN+MC in every scenario tested, which is why **the default of the NMR technique remains SNV+MC**; PQN+MC is an option for those with very variable dilution and binned spectra.

**Per-spectrum normalisation (`normalizacao`, `ims_rip_janela`).** Optional, off by default (`nenhuma`, none). It runs on the spectrum already cut and without the excluded ranges, before preprocessing, **with no state** (does not leak between folds) and is reapplied at prediction:

| `normalizacao` | What it does |
|---|---|
| `nenhuma` | Default: nothing changes. |
| `rip` | Divides each spectrum by the **maximum** intensity within `ims_rip_janela` (`"a-b"`, e.g. `7-9` ms), the reactant ion peak (RIP) in IMS. The window must be within the used range and cover the peak despite T and P drift. |
| `area` | Divides by the area of the spectrum (trapezoid rule over the used axis). |

A spectrum with a reference less than or equal to zero is refused with the indices. **What the synthetic IMS data showed** (RIP + products, injection gain varying 20% to 50%, 8 sets):
- **SNV already solves the gain.** `snv_sg_mc` and `snv_mc` gave the same cross-validation R² for content (0.98 with 20% and 50% gain) and accuracy 1.00 on classes; `mc` alone, with no normalisation, fell to 0.72 with 50% gain.
- **By RIP, only when the RIP does not fall with the analyte.** By charge conservation the RIP *decreases* when the analyte rises; dividing by it compresses precisely the response you want to measure. With this effect, `rip`+MC gave R² 0.68 (against 0.98 of SNV); without it (50% gain, constant RIP), 0.99, tied with SNV. `area`+MC was in the middle (0.91 to 0.97).
- **In the full run** with the same data (30 batches, `max_lvs: 10`): Q² 0.97 with SNV+SG+MC (10 latent variables, the ceiling) and with SNV+MC (3), 0.95 with `area`+MC and 0.30 with `rip`+MC.
- **Recommendation.** The default of screen [2.4] for IMS did not change (SNV+SG+MC). For IMS, SNV already normalises the gain; use `normalizacao: area` if you do not want SNV, and `rip` only with a RIP that does not vary with the analyte. The window of the default SG (25 points, 1.25 ms at 20 kHz) is much wider than the peaks (0.16 to 0.26 ms); if the model hits the latent variable ceiling, `SNV+MC` is the alternative without a derivative.

### 5.13 Univariate calibration curve and standard addition

For one **signal per sample** (peak height or area, absorbance at one wavelength) and standards of known
concentration. In the terminal menu it is screen **[3.8]** (advanced mode, key M); on the command line, `guaraci curva`.
The screen shows the requirements and limits before running.

```
guaraci exemplo curva
guaraci curva GUARACI_Exemplo/curva/curva.csv --unidade mg/L
```

Options: `--peso nenhum|1/x|1/x2`, `--alpha 0.05`, `--saida FOLDER`, `--sem-figuras`, `--idioma en`.

The CSV has one row per reading:

```
tipo,concentracao,sinal,amostra
branco,,0.0041,
padrao,1,0.0571,
amostra,,0.1602,agua_A
adicao,0,0.1053,extrato_C
adicao,2,0.1849,extrato_C
```

- `tipo` (type): `padrao` (standard), `branco` (blank), `amostra` (sample) or `adicao` (addition). In `adicao`,
  the concentration is the **added** one, in the measured solution.
- Optional columns: `preparo` (preparation: re-readings of the same solution become one mean) and `diluicao`
  (dilution factor of the sample).
- External curve: 3 or more concentrations (5 or more recommended). To test linearity, 2 or more
  solutions per concentration. Standard addition: 3 or more additions per sample, zero included.

It writes `resumo_curva.txt`, `amostras.csv`, `parametros.json` and the figures of the line with the residuals.
Each sample comes with the confidence interval and a status: `ok`, below the LOD, below the LOQ, outside the
range of the standards or not reliable (line rejected).

In standard addition the interval is **asymmetric** (the value is not in the middle), because the result is an
extrapolation. The program warns when the estimate exceeds 5 times the largest addition, when the result is
negative beyond its error (check the blank) and when the points fall exactly on the line (there is no noise to
estimate). Calculations, checks and limits in `docs/cientifico/metodo_curva.md` (only in the repository copy).

### 5.14 Is the model still right? (`guaraci vies`, screen `[4.3]`)

The drift sentinel (§5.5) and `monitorar` look at the **spectrum**. A small shift in the direction of the analyte
gets past them. Measure a few samples by the reference method too and compare:

```text
guaraci vies conferencias.csv --ref referencia --pred predito --amostra amostra --sep 0.45
```

- **Bias** (predicted minus reference) with a confidence interval and t test. With no alert, the program states the
  smallest bias the test would see with that number of samples: below it, "not detected" means nothing.
- **Slope** of the reference × predicted line, tested against 1 (informative; the alert comes from the lines below).
- **Joint region of intercept and slope (EJCR)**, in both directions: predicted = a + b × reference (the convention
  in the literature) and reference = a + b × predicted. Each tests (a, b) = (0, 1) at once. The program shows the
  range the first ellipse accepts: a wide range means passing proves little.
- **Why both.** The first assumes an error-free reference and fails a model that merely shrinks predictions towards
  the mean, as noisy PLS does. The second fails a noisy model that does not shrink. `[ALERTA]` appears only when
  both reject (or the mean bias is significant); one alone gives `[ATENCAO]`, with the explanation. In a simulation
  with 30 samples and a shrunken unbiased model, the first ellipse alone flagged 63 % of the time and the two-rule
  about 5 %. The price is lower power: a 25 % proportional error was flagged by both in 82 % of runs, against more
  than 99 % by the inverse one alone.
- **EWMA (Roberts) and tabular CUSUM (Page) charts** of the differences, only with `--sep`, the validation error of
  the model. Limits taken from the checks themselves would hide the drift. `--figura cartas.png` saves the plot.
- Use one line per physical sample (`--amostra` averages replicates). Below 20 samples the program warns that power
  is low.
- The command exits with code 1 when there is an alert. The tests are checked against SciPy; there is no validation
  of this routine against a real set with known drift, nor against the text of a standard, so far.

---

### 5.15 How much the method errs at each level (`guaraci validar-metodo`, screen `[4.4]`)

From predictions of samples **outside the calibration** that have a reference value:

```text
guaraci validar-metodo validacao.csv --ref referencia --pred predito --amostra amostra --sessao dia \
    --limite-deteccao 1.0 --aceite-vies 0.5
```

| column | what it is |
|---|---|
| bias | mean of the level's samples minus the level (the unit is the sample, not the reading) |
| rec. % | mean predicted over the level |
| s_r | repeatability: readings of one sample in one session |
| s_ip | intermediate precision: s_r plus between-session variation (one-factor ANOVA per sample, pooled in the level) |
| sessions, CI of s_ip | distinct sessions in the level and 95 % interval of s_ip (chi-square, Satterthwaite degrees of freedom) |
| total error | sqrt(bias² + s_ip²) |
| detected | samples with a prediction above `--limite-deteccao`, with Wilson interval |

**Day and analyst.** `--sessao dia,analista` treats each combination as a session; both effects enter s_ip together,
without separating them. The same session name in two samples is the same session (day crossed with sample): then the
day effect does not vanish with more samples, and both the bias interval and that of s_ip count days, not samples.
Use the date as the label; labels such as 1, 2, 3 repeated on different days are read as the same day and widen the
interval. In simulation (6 days, 5 samples, crossed day) the 95 % bias interval covered the true value 95 % of the
time; counting only samples it covered 44 %. With fewer than 6 sessions the program warns. The acceptance criterion
uses the point value, not the interval.

Without `--aceite-vies` or `--aceite-erro` the program does not judge: the acceptance criterion belongs to the
laboratory and the standard it follows. This is **not** measurement uncertainty in the GUM sense (the uncertainty of
the reference method is missing) nor an accuracy profile with tolerance intervals. In an unbalanced design, s_ip by
the method of moments (used here) differs somewhat from REML.

---

### 5.16 How many samples the model gets right (`guaraci sensibilidade`, screen `[4.5]`)

```text
guaraci sensibilidade teste.csv --real classe --pred classe_predita --amostra amostra
guaraci sensibilidade teste.csv --real classe --pred decisao --amostra amostra --classe autentica
```

The input is a CSV with one line per reading, from samples **outside training**. For each class:

- **sensitivity**: samples of the class assigned to it, over the samples of the class;
- **specificity**: samples of other classes not assigned to it, over the samples of other classes.

The unit is the **physical sample**, not the reading: a sample counts for the class that more than half of its
readings indicate. A tie counts against the model both ways. Each rate has the 95 % Wilson interval (Wilson, 1927),
checked against SciPy and statsmodels. With 3 hits in 3 samples the interval runs from 44 % to 100 %: report the
interval, not the "100 %". `--classe` evaluates one class only (authentication): any other assigned value counts as a
rejection. The program cannot know whether the samples really were outside training, and the interval does not cover
a change of instrument, batch or day.

---

### 5.17 Which material does this spectrum resemble (`guaraci biblioteca`, screen `[3.9]`)

```text
guaraci biblioteca biblioteca.csv amostras.csv --material material
```

The library is a CSV with one line per spectrum (material name, and the axis in the headers). Each spectrum goes
through a Savitzky-Golay first derivative and SNV; similarity is the Pearson correlation, and the score of a material
is that of its most similar spectrum.

The limit comes from the library: each spectrum is left out and compared with the others of the same material, and
the limit is the 0.05 quantile of those scores (`--quantil`). Before the answers the program shows two rates
estimated on the library itself: how many spectra it **recognises** and how many of an **absent material** would
still pass under another name. If the second is high, rejection does not work for that library. A material with a
single spectrum does not contribute to the limit; with no replicate at all, nothing is rejected.

This is screening, not confirmatory identification. It was tested only with synthetic spectra; measure the library
and the samples on the same instrument.

---

### 5.18 Which runs to do and what they say (`guaraci doe`, screen `[3.10]`)

```text
guaraci doe gerar --fatores temperatura:20:60,tempo:5:30 --resposta rendimento --saida plano.csv
guaraci doe analisar plano.csv --fatores temperatura:20:60,tempo:5:30 --resposta rendimento
```

`gerar` writes the runs in random order (`--semente`). The default is the **face-centred** central composite, which
stays inside the range you declared; `--alfa rotacional` goes outside it, and the program warns. `--tipo fatorial`
creates the two-level factorial with centre points.

`analisar` fits by least squares on the coded factors (`--modelo linear|interacoes|quadratico`) and shows each
coefficient with standard error and p, R², adjusted R² and predicted R² (PRESS), the lack-of-fit test when there are
repeated runs and, for the quadratic, the stationary point (maximum, minimum or saddle). With significant lack of fit
or a point outside the region, do not adopt the optimum. The program does not test residuals, and does no fractional
factorial or mixture designs.

### 5.19 PCR, kNN, SIMCA and scalings, compared with PLS (`guaraci basicos`, screen `[4.6]`)

```text
guaraci basicos calibracao.csv --alvo teor --amostra amostra
guaraci basicos calibracao.csv --alvo classe --amostra amostra --escala pareto --snv --teste validacao.csv
```

The input is a CSV with one line per spectrum: the physical-sample column, the target column and the variables, whose
numeric headers are the axis. A numeric target is content (**PLS** and **PCR**); a text target is class (**PLS-DA**,
**kNN** and **SIMCA**).

- **Without `--teste`:** nested cross-validation. Replicates of a sample stay in the same fold, and the number of
  components or neighbours is chosen on the training part of each fold only.
- **With `--teste`:** the number is chosen by cross-validation on the calibration, the model is fitted on all of it
  and applied to the separate CSV. The program warns when a sample name appears in both.
- **`--escala`:** `centrar` (mean), `autoescalar` (mean and standard deviation) or `pareto` (mean and square root of
  the standard deviation; van den Berg et al., 2006). The scaling is computed on the training data only.
- **PCR** (Næs and Martens, 1988): regression on principal components. **kNN** (Cover and Hart, 1967): the most
  frequent class among the nearest neighbours. **Classical SIMCA** (Wold, 1976): one PCA per class; a sample is
  accepted when T² and the Q residual are within the 95 % limits, and may be accepted by several classes or none.
  A class that mixes different materials gives a wide model that accepts almost anything.

PCR, kNN and the scalings were checked against R; SIMCA distances against the mdatools package. The T² limit used
here is that of a new observation, slightly larger than mdatools' (factor (n+1)/n). No model is saved, and this
command does not classify unknown samples: it compares methods. It needs at least 10 physical samples and, for
classification, 3 per class.

---

## 6 Typical flow in the web interface

Navigation is a **side bar** (old versions had 8 horizontal tabs). It has two fixed screens at the top and four numbered groups that follow the order of the work:

- **◆ Home**: status panel (section 6.1).
- **🔎 Explore samples**: PCA with linked scores, T² × Q, spectra and loadings (section 6.1c).
- **🎨 Visualisation**: figure colours and the way to change the light/dark theme (section 6.2).
- **① Prepare**: Project · Data · Preprocessing
- **② Run**: Model
- **③ Analyse**: Validation · Prediction · Advanced Techniques · Reports
- **④ Reference**: About

The group containing the open screen is expanded; on the fixed screens group ① is open. Next to an item a **badge** appears when there is something real behind it: the number of spectra in *Data* (only after loading the preview), `cego` (blind) in *Prediction* (when there is a prediction in the session) and `✓` in *Reports* (when there is a run). No badge is shown without data, the same rule as the panel numbers.

Above the screen there is a bar with the title and subtitle of the current screen and two shortcuts: **Export report** and **Go to Model →**. The light/dark theme is changed in the ⋮ menu → *Settings* → *Theme* (Streamlit does not let code change it); this instruction is on the Visualisation screen, no longer at the top of every screen. In local mode (`guaraci web`) the *Deploy* button and Streamlit's developer menu do not appear.

**Language.** The web opens in the same language as the menu and reports: `GUARACI_IDIOMA`, else the one chosen with `[I]` in the menu, else Portuguese if the system is in Portuguese, else English. Changing the language in the side bar also changes the engine's language: summary, model card, folder names and messages come out in the screen language. In server mode the variable belongs to the process, so two sessions with different languages running at the same time may swap the report language of one another.

Order of work:

1. **Project**: fill in name, author, institution and goal (descriptive fields, go to the report cover).
2. **Data**: choose the **input mode** first; the screen shows only the fields that apply to it (the same filter as the CLI; one line says how many were hidden), in blocks: *File* → *Classes, groups and content* → *Axis, range and technique*. The mode's own options (HSI, ICP, EEM, chromatography) and the output ones are collapsed. *Upload* a CSV or point to the `.dx` spectra folder (one subfolder per class). Without a group column or a groups file, the screen warns that validation will not be grouped.
3. **Preprocessing**: choose the preset and check the before/after view.
4. **Model**: choose the analysis level and, if needed, the explicit scientific goal (section 2.2), adjust the parameters (latent variables, *holdout*, validation, extra modules, figures) and click **▶️ Run pipeline**.
5. **Validation / Prediction / Reports**: Validation opens with the **result card** (section 6.1d); below are the full summary (collapsed), the metrics per class and the figures. Download the reports and the results ZIP in Reports.
6. **About**: identity of the project, version with the running commit, comparison with commercial software, licence (GPL-3.0-or-later) and how to cite (APA/ABNT/BibTeX).

### 6.1 Home screen: status panel

The **◆ Home** screen summarises the real state of the session. It opens with a **suggested next action** band (with the button that takes you to the right screen) and four cards: *Loaded data*, *Mean spectra per class*, *Prediction result* and *Decision range · estimated content*.

A rule for all of them: **evidence or silence**. Where there is no real number, the card shows `—` and explains what is missing; never zero pretending to be a result.

- **With nothing loaded**: each card says where to start; the band suggests loading the spectra.
- **With a data preview loaded** (button *Load spectra preview* on the Data screen): count of spectra and classes of the preview; "physical samples" and "spectral variables" stay `—`, because those numbers exist only after running.
- **With a finished run**: counts read from that run's `resumo_modelo.txt` (samples, variables, classes and number of `mae_id` groups, which is the count of *physical samples*), matrix/technique of the active profile, and the result of that run's **design audit** (section 5.4): how many critical findings and warnings and the detail per check. A critical finding becomes the suggested next action, with the real text of the finding.

When the run is too old to have the audit record on disk, the panel says *"audit unavailable"*, never "no problem found", which would be a statement with no backing.

The **Decision range** card draws the three-zone bar (not detected · grey zone · reliable) with the marker at the position of the estimated content, and draws it only when LOD and LOQ actually exist in that result (section 5, figures of merit). Without finite LOD/LOQ it says so, instead of drawing a range with no scale.

### 6.1c Explore samples screen

Exploratory PCA of **all** spectra (calibration and test together), read with the same reader as the pipeline and with the spectral range, excluded ranges, excluded classes and preprocessing of the current configuration. It serves to find strange samples **before** modelling. It is neither the model nor the validation: no number on this screen counts as performance, and the screen says so at the top.

Four plots linked by a single selection:

- **Scores** (choose the components of each axis; colour by class or group);
- **T² × Q** (influence), with the 95 % limits (T² from the F distribution, Q from the g·χ²(h) moment-matching fit (Box, 1954; Nomikos and MacGregor, 1995) with fallback to the empirical percentile; the same functions as the pipeline). A spectrum with a narrow anomalous peak may not appear in PC1 × PC2 and only stand out in Q: that is why the two plots are side by side;
- **Spectra** (preprocessed or raw), with the marked ones highlighted;
- **Loadings** of the chosen component.

Mark points with **lasso** or **box** in Scores or T² × Q: the same samples are highlighted in the other plots and appear in a table (ID, file, class, group, T², Q). With nothing marked, the table shows those beyond the limits. The **ID** is the position in reading order (`#1`, `#2`, ...). The file name appears only on screen (and not in server mode): it does not go to the model card, which travels with the results.

**Excluding samples.** With samples marked and a written **reason** (mandatory), *Exclude N marked* writes to the session configuration the keys `excluir_amostras`, `excluir_amostras_motivo` and `excluir_amostras_total` (how many spectra there were). Each item of `excluir_amostras` is `#position@print`, for example `#70@872b45e65526`: the print is the first 12 characters of the SHA-256 of the spectrum as read. It identifies the sample without carrying the file name into the model card. Nothing is deleted from the data file. In the next run, the pipeline removes these samples **right after reading the data, before any partition**, and records the exclusion:

- in the **model card**, in a box "Samples excluded by hand" with the IDs, the total and the reason;
- in the **anti-leakage sheet**, as an item of attention (excluding after seeing the result is a risk of selection bias);
- in the log, as `[AVISO] excluir_amostras`.

The run **refuses** the list without a reason, with an ID out of range, with an item without a print, when the total read now differs from `excluir_amostras_total` or when the spectrum at the quoted position does not have the same print. This last case catches a change of order with the same total (files renamed, folder copied in another order): the position alone would point to another sample without warning. The message says to which position the sample went, if it is still in the data. In a hand-written `config.yaml`, an item with only the position (`#70`) is refused, and the message gives the complete item of that position for you to check and copy. *Re-include all* empties the list. If there is already a result in the session, the screen warns of the bias risk before excluding. The same keys work in `config.yaml` (`guaraci run`).

### 6.1d Result card

At the top of Validation (and, summarised, on Home) is the headline of the last run, read from what the pipeline already writes (`resumo_modelo.txt` and `auditoria_delineamento.json`; the card computes nothing):

- **the test (holdout) metric**: balanced accuracy in classification, RMSEP (with R² and bias) in quantification. Without a holdout, that of cross-validation, marked as optimistic;
- **the 95 % BCa interval**, or "CI not estimable" with the reason;
- **a one-line verdict**, from worst to best: *Do not quote these metrics* (critical in the audit), *Exploratory only* (validation without group), *Usable with caveats* (permutation at chance, perfect accuracy with fewer than 30 independent units, interval with few groups, declared groups the program does not verify, R² < 0.5, no holdout) or *No critical caveat* (which still asks for external validation before publishing).

The rules are deliberately conservative: in doubt the card downgrades, never promotes. The critical problems of the audit are listed on the card, and the anti-leakage sheet opens in a box just below.

### 6.1b Form screens

The screens that ask for paths and values (sampling planning 2.7, sample selection 2.8, audit 2.6, batch prediction 3.3, the ten special techniques of 3.5 (ASCA, EPO/GLSW, MCR-ALS, multiblock fusion, PARAFAC, COW, correction test, single model × per species, VIP and transfer), hyperspectral imaging 3.6, the three items of 3.7, compare groups 4.1, monitor batches 4.2, reports 5.2, check 6.5 and the figure style of 5.1) all have the same design: a table with the **numbered fields**, the current value and an example, and, after the fields, the numbered **actions**.

- Type the **field number** to edit it: text, number, folder, file or list (comma separated). A yes/no field toggles at once; a choice field shows the options, and the number or the name is accepted. Enter keeps the value and `-` clears an optional field. An invalid value (folder that does not exist, number out of range) is refused with the message, and the field stays as it was.
- A field marked with `*` is mandatory and shows `missing` in red while empty. The action does not run with a mandatory field missing; `Enter` runs the first action or, if something is missing, goes straight to the first missing field.
- Some actions do not require the fields (for example "Run with the example"). Fields that depend on others appear only when they apply (the alpha of the conformal gate and the coverage of DD-SIMCA in planning, for example).
- `?` explains each field and action; `0` goes back. Answers are kept during the session: when you reopen the screen, the fields are still filled.
- In special techniques (3.5) the list of techniques remains the entry; each technique opens its own form. Those that depend on the data of [2.3] (ASCA, EPO/GLSW, MCR-ALS) load the data first and offer only the factors that exist in it; options that make sense only in some cases (content constraint in MCR-ALS, class and content in the CSV mode of fusion, window in PDS) appear when they apply.
- Batch prediction still asks, **after** the action, for explicit confirmation of loading the `.joblib` (the format runs code on load) and of overwriting an existing file.

### 6.2 Visualisation screen: figure colours

The **🎨 Visualisation** screen concentrates colour customisation (it used to be inside the Model → 🖼️ Figures tab).

On the left, three schemes: **Guaraci default**, **colour-blind safe** (Wong 2011/Okabe-Ito) and **high contrast**, each with a sample of the real colours and a description. Below, **colour per class**, to change the colour of each class individually; classes come from the loaded preview, so this control only appears when there is data.

On the right, the **live preview**: it is the real mean-spectra figure, drawn by the same function the pipeline uses (`spectra_preview.plot_mean_spectra` → `paleta_cores.map_class_colors`), not a decorative sample. With no spectra loaded the screen says so and shows only the colour samples.

The choice is saved in the SAME preferences file the CLI uses (`~/.guaraci/visual_config.json`), so it applies to both interfaces.

In the terminal menu, the saved preferences (palette, font size, grid, point transparency) apply to **every** route that draws figures (`guaraci pares`, `--comparar`, `--iodo-sobre`, monitoring, ANOVA, reports...), not only the main run. Only the preferences you saved count: whoever never touched the screen gets the usual figures, and the Python API (`import guaraci`) never reads any preference from the computer.

Key `E` of screen **[5.1] Visualisation** opens **Figure style**: the same 16 settings as the `estilo:` section of `config.yaml` (6.3), as form fields, validated as you type. The actions are **Apply**, **Apply and generate a test figure** (writes `previa_estilo.png` in the figures folder with 4 classes, without running an analysis) and **Return to the program default**. The style goes with the configuration when it is saved (1.4).

Two important rules:

- The palette applies to the figures of the **next run**: figures already on disk are not recoloured (that would require running the pipeline again).
- A palette with **fewer colours than the number of classes** is refused at drawing time (it would give the same colour to two species): the pipeline falls back to the maximum-distinctness palette and records the reason in the log.

> Note: old versions only changed, when choosing the palette, matplotlib's `rcParams["axes.prop_cycle"]`, and **no** figure of the pipeline uses that cycle (all pass the colour explicitly). The menu confirmed the change and the figures came out identical.

Light/dark theme: ⋮ menu → *Settings* → *Theme* (follows the operating system preference by default). The side bar gradient is built from the tokens of the **active** theme (`design_tokens`, read from `st.context.theme`), so it redraws on theme change instead of being stuck with the palette of one theme.

Brand: the logo and the version are at the top of the side bar. The logo is a transparent PNG shown over a fixed light-background frame; measured: the darkest ink of the brand has a contrast of 1.40:1 against the background of the dark theme, which would make it invisible without that frame. When the app runs **without** a local `config.yaml` (the case of the public deployment at `guaraci.streamlit.app`, which has no access to the real research data), a **demonstration mode** notice appears explaining that the spectra are synthetic.

### 6.3 Figure style in `config.yaml` (colours, symbols, names, titles, font, lines, grid)

To change the look of **all** figures at once, add the optional `estilo:` section to `config.yaml`.
**Without the section, nothing changes:** the figures come out byte for byte equal to those of the program with no style (`tests/test_estilo_figuras.py` checks it). Figures already used in a text remain reproducible.

```yaml
estilo:
  paleta: ["#000000", "#E69F00", "#56B4E9", "#009E73", "#D55E00", "#CC79A7"]  # class colours, in order
  marcadores: [o, s, ^, D, v, P]           # class symbols, in order
  trocar_cores: {"#2c6e9b": "#000000"}     # replaces a fixed program colour by another
  fonte: DejaVu Serif                      # must be installed
  escala_fonte: 1.2                        # 1 = current size (0.5 to 3)
  escala_linhas: 1.5                       # width of data lines (0.2 to 5)
  escala_marcadores: 1.3                   # symbol size (0.2 to 5)
  opacidade_pontos: 0.8                    # 1 = opaque (0.05 to 1)
  grade: true                              # switches the grid on or off
  grade_estilo: ":"                        # - -- : -.
  grade_opacidade: 0.4                     # 0.05 to 1
  estilos_linha: ["-", "--", ":"]          # line stroke of each class, in order (- -- : -.)
  cores_classes: {ESA: "#1b9e77", ESB: black}   # colour of a class by name; the others follow the palette
  nomes_classes: {ESA: "Species A", ESB: "Species B", S: "Adulterant S"}   # code -> full name in the figures
  titulos: {fig1_pca_scores: "PCA of the samples", fig0_espectros_medios_classe: ""}   # "" removes the title
  sem_titulos: false                       # true removes the title of all figures
```

All keys are optional; use only those you want to change. An unknown key or a value out of range is an **error** when reading the config, with the suggested key (same rule as the rest of the file): a wrong style applied in silence would give a figure different from the one asked for.

How it applies to all figures:

- `paleta` and `marcadores` come in where the program chooses the colour and symbol of each class, species or adulterant (`paleta_cores`), and override the palette chosen on the Visualisation screen. A palette with fewer colours than classes is refused at drawing time, as in section 6.2.
- The rest is applied when each figure is written (`figuras.save` and the few direct `savefig` of VIP with stability, ANOVA and ICP).

Fixed program colours that `trocar_cores` (replace colours) accepts (besides greys, such as `"0.5"`): `#2c6e9b` (blue of the single-series pair figures), `#c0392b` (red of the test in pairs), `#4C72B0`, `#DD8452`, `#BBBBBB`, `#333333` and `#C44E52` (VIP with stability), `#4C72B0` and `#999999` (ANOVA). The default palette colours are in `paleta_cores.PALETA`.

**Full names and titles** (`nomes_classes`, `titulos`, `sem_titulos`) change only the figure text, last (after translation and decimal comma, so the name comes out as you wrote it):

- `nomes_classes` replaces the code of the class, species or adulterant (folder name or class column value) by the name in **legends, titles, text boxes and category labels** (axis of a confusion matrix, for example). It does **not** replace in axis labels (`PC1 (74.7 %)`), where a short code is usually something else. A code of 2 or more characters replaces as a whole word (`ESA (n=8)` becomes `Species A (n=8)`; `ESAB` and `ESA_2` stay); a **1-character** code (the adulterant letter) replaces only when it is the whole text, so as not to touch `S-plot` or `PC1 (S)`. In a category label, a name longer than 24 characters wraps, so as not to squeeze the plot. The `.csv` tables, reports and file names keep the code. For the pairs, `--nomes-adulterantes` still works and does the same in their figures.
- `titulos` uses the **file name** of the figure, without extension (`fig1_pca_scores`; pasting `fig1_pca_scores.png` also works). The title applies to all pages the figure produces (`name_01`, `name_02`). In a multi-panel figure the new title becomes the overall title and the panel titles are removed. `""` removes the title of that figure.
- `sem_titulos: true` removes all titles: that is the format of an article or thesis figure, where the caption goes in the text.
- On the style screen (key `E` in 5.1) pairs are written as `ESA=Species A, ESB=Species B`; a name or title with a comma only through `config.yaml`.

`cores_classes` fixes the colour of a class by **name**, and the same class comes out with the same colour in every run, even when another class enters or leaves (the `paleta` follows alphabetical order, so a class's colour changes when the list changes). Unlisted classes follow the palette, skipping colours already used. `estilos_linha` changes the stroke of each class's lines (mean spectra, ROC, pairs), useful for black-and-white printing.

What the style does **not** change: continuous colour maps (heat maps, images, colour bars), data and numbers, and figures written earlier; you have to run again for a figure to change. The commands `guaraci vip` and `guaraci anova` without `--config` read no style.

---

## 7 Module map (for developers)

The pipeline engine is modularised by responsibility. `pipeline.py` works as a **facade**: it re-exports all public symbols of the modules below, so `import pipeline as pq; pq.X` keeps working unchanged, no matter in which file `X` is actually implemented.

| Module | Responsibility |
|---|---|
| `pipeline.py` | Orchestrator `executar()`, legacy terminal menu and **re-export facade** of all modules |
| `modos_analise.py` | **Scientific goal** (Exploratory/Classification/Quantification, section 2.2): single source deciding which figures/reports each run produces (`resolve_objective`, `should_generate`, `describe_plan`). `describe_plan` filters both by goal and by the opt-in modules switched on (DD-SIMCA, OPLS-DA, Benchmark...); it feeds the live terminal panel **and** the "What will be generated" preview of the web app's Model tab, which updates in real time as the toggles change |
| `config_io.py` | **Single source of configuration**: `_CONFIG_SPEC` (friendly field ↔ attribute), read/write/validate/coerce (`load_config`, `save_config`, `_coagir_valor`, `_validar_semantico`) |
| `pre_interpretacao.py` | Pre-interpretation of the run (§5.4b): reads what the run wrote and writes `Relatorios/pre_interpretacao.md`; computes no new model metric (outside the frozen core) |
| `resultados_io.py` | Writing of a run's artefacts: `resumo_modelo.txt`, `model_card.md`, identifier CSVs, methodological notes, PLS metrics |
| `config.py` | `Config` *dataclass*, single source of `__version__`/`_NIVEL_NOME` and of the folder name constants (`NOME_GRAFICOS`/`NOME_TABELAS`/`NOME_RELATORIOS`/`NOME_MODELOS`, section 3) |
| `chemometric_stats.py` | VIP, Selectivity Ratio, Martens' uncertainty test, Hotelling T², Q residuals, explained variance, figures of merit (LOD/LOQ/SEN/SEL), applicability domain |
| `paleta_cores.py` | Palette and markers of maximum distinctness per class |
| `dados_io.py` | JCAMP-DX/ASDF, CSV and synthetic mode *parsing*; `TITLE` metadata; Kennard-Stone, Duplex and SPXY sample selection (with *group-aware* variants); dispatches reading through `io_registry.py` |
| `io_registry.py` | *Registry* of data readers: maps `cfg.mode` (`dx`, `csv`, `imagem`, `sintetico` and, via `leitores_avancados.py`, `opus`/`spc`/`sp`/`rmn`/`hplc`/`gcms`/`eem`) to the corresponding reader |
| `dados_imagem.py` | Digital colorimetry (`mode="imagem"`, prototype): extraction of RGB/HSV/Lab *features* and optional texture |
| `agrupamento_pastas.py` | 3-level hierarchy of grouping guarantee (subfolder/CSV/none), extracted from `dados_imagem.py` to be reused by `hsi_io.py` without duplication |
| `arquivo_matrizes.py` | Lists and loads numeric variables from `.mat` (v5 and v7.3), `.npy`/`.npz` and `.h5` without guessing their meaning |
| `hsi_arquivo.py` | HSI cube in `.mat`/`.npy`/`.npz`/`.h5`: detection of the cube, spectral axis and band position |
| `tabela_arquivo.py` | Table of `csv` mode from Excel and from `.mat`/`.npz`/`.h5` |
| `hsi_io.py` | Generic ENVI (`.hdr`+`.bin`) reader; `load_hsi_folder_dataset` (the user's own folder) + (`mode="hsi"`) |
| `hsi_quality.py` | HSI cube quality gate: saturation, SNR (Immerkaer 1996), fraction of valid pixels |
| `hsi_segmentation.py` | Object/background segmentation by PCA(PC1)+Otsu, background inferred from the scene border |
| `hsi_pixels.py` | Extraction of pixel spectra of the ROI + physical object `group_id` (basis of the group-aware split) |
| `hsi_classification.py` | Per-pixel PLS-DA (reuses `PLSDAClassifier`), LV selection by Wold, per-object aggregation |
| `hsi_chemistry.py` | Cross-explainability: VIP × chemical assignment table (band↔known compound), requires the assignment table |
| `hsi_validation.py` | External validation by native day/batch partition (requires that metadata); `run_internal_validation_group_aware`: internal only, with no partition by day (generic dataset) |
| `hsi_figures.py` | Spatial classification map per pixel (reuses `figuras.save` and the mascot palette) |
| `hsi_pipeline.py` | End-to-end orchestration of `mode="hsi"` (does not use `pipeline.executar()`: different data shape); dispatches by data mode (`modo_dataset`) |
| `preprocessamento.py` | SNV/SavGol/MSC *transformers* and `build_preprocessor` |
| `classificadores.py` | DD-SIMCA, OPLS-DA |
| `figuras.py` | Plotting layer (all pipeline figures, including `fig_regression_merit`) |
| `validacao_estatistica.py` | BCa, CV-ANOVA, permutation, Wold's test, manual cross-validation |
| `anova_grupos.py` | One-way/blocked ANOVA + Tukey, Tukey-Kramer or Games-Howell on the independent unit; FDR across responses (section 5.8) |
| `icp_multielementar.py` | Multi-element profile (ICP-OES/ICP-MS): reading, censoring with sensitivity, QC, `multielementar` reader and report (section 5.8) |
| `hardware.py` | RAM/CPU/disk detection, automatic adjustment of `Config`, RAM guard |
| `selecao_variaveis.py` | Full Stage 4: iPLS, sPLS-DA, SPA/APS, GA and the stage figures |
| `avaliacao_modelos.py` | PLS-DA, Auto-Benchmark, Monte Carlo CV, DET curves, SHAP; comparison models come from `model_registry.py` |
| `model_registry.py` | *Registry* of benchmark models: single source of the list PLS-DA/SVM/RF/GBM/XGBoost |
| `predicao.py` | Prediction on new samples from a saved `.joblib`, shared between application and CLI |
| `reports.py` | Report generation of the web application (PDF/Word/Excel/LaTeX/PowerPoint) |
| `app_logic.py` | Pure logic of the web interface (progress, formatting, configuration collection, artefact reading, log capture `LogThreadSafe`), testable without *Streamlit* |
| `cli_logic.py` | Pure logic of the terminal CLI (truncation, range validation, file counting), testable without *Rich* |
| `resumo_parse.py` | Pure *parsing* of `resumo_modelo.txt`: `parse_model_metrics` and `parse_accuracy_by_class` |
| `spectra_preview.py` | Loading/plotting of a sample of spectra for preview (Data and Preprocessing tabs) |
| `app_tabs/` | One module per screen of the web application (`inicio`, `visualizacao`, `projeto`, `dados`, `preprocessamento`, `modelo`, `validacao`, `predicao`, `tecnicas`, `relatorios`, `sobre`) |
| `tecnicas_avancadas.py` | Testable orchestration (without Rich/Streamlit) of ASCA/EPO-GLSW/MCR-ALS/multiblock fusion, a single source for CLI (`[3.5]`) and web (`app_tabs/tecnicas.py`) |
| `leitores_avancados.py` | Registers in `io_registry` the instrument format readers (`opus`/`spc`/`sp`/`rmn`/`hplc`/`gcms`/`eem`) |
| `pre_interpretacao.py`, `pre_interpretacao_guia.py`, `coleta_avisos.py` | Pre-interpretation of the run, its texts and terms, and the record of the warnings emitted |

The modules above live in the package `src/guaraci/`. User interfaces: `app_quimiometria.py` (web; it stays at the **root**, it is the *Streamlit* entry point) and `guaraci/guaraci.py` (terminal assistant, the **only** interactive entry point). Shared visual theme: `guaraci_theme.py`, `design_tokens.py`.

**Unified CLI:** `guaraci/cli_assistente.py` was a complete and independent hierarchical assistant; today it is only a module of **shared data** (palettes, fonts, references) and of views derived from the catalogue (`HELP_DB`, `MENU_FIELDS`, `TECNICAS`...) that `guaraci.py` consumes; it has no `main()` or menus of its own and must not be run directly.

---

## 8 Development

```bash
pytest tests/                 # full suite (includes the "slow" end-to-end test)
pytest tests/ -m "not slow"   # fast tests only
ruff check .                  # static lint
```

- **Tests:** `test_pipeline_smoke.py` and `test_pipeline_core.py` (unit), `test_modos_analise.py` (scientific goal), `test_figuras_regressao.py` (figure regression and no-leakage-between-modes contract), `test_fachada_reexport.py` (protects the facade re-export contract against future regressions).
- **Continuous integration (GitHub Actions):** *lint* (`ruff`) and tests with coverage at each *push* or *pull request*. *Dependabot* opens weekly dependency update *pull requests*.

---

## 9 Known limitations

This section exists because declaring limits **increases** trust in the software, the opposite of hiding weak points. Each item below was verified in the code of this revision (or is explicitly marked when the number comes from an earlier round against the real dataset, not re-run in this session).

- **Multi-element profile (ICP) under validation.** Mechanism verified in tests with synthetic data; few independent units per group reduce power; declare the unit of the concentrations (without it the label is `mista`). CSV only. See section 5.8.

- **Scenarios and screens (CLI).** The matrix `scripts/matriz_cenarios.py` (only in the repository copy) runs the scenarios through the CLI. Of the 27 screens, 18 exist only in the CLI (the web has no hyperspectral imaging, monitoring or group comparison, for example). **Active sampling prioritisation** (screen `2.7`, "refine") has something to prioritise only with a model trained on `mae_id` in the format that encodes session and adulterant (`dx` mode: species code, collection date and content token, e.g. `ABC-03-01-2099-A1.05`); with other data the program answers "nothing to prioritise". Badge `limitado` (limited): proven through the CLI with synthetic `mae_id` in this format (`tests/test_amostragem_ativa_cli.py`). The assistants are deterministic and answer only what is in the catalogue; there is no LLM.

- **Stateful preprocessing fitted on the whole training set in part of the internal validations (m-06).** MSC, autoscaling and centring store training statistics. In LV selection, nested CV, permutation and, since 2026-09-26, in the **LOGO of DD-SIMCA**, preprocessing is refitted within each fold (measured before the fix: sensitivity ~0.02 optimistic with 10 groups under MSC/autoscaling; zero with SNV or 30 groups). In Stage 4 and in the applicability domain it still comes from the full training set. Also, Stage 4 chooses the method by the same cross-validation that reports it (*winner's curse*): the number of the chosen method is optimistic. Only the holdout is free of this. The fix (preprocessing inside each fold) is in the backlog.
- **The independent unit must be declared.** When the design has sessions or batches besides replicates (`mae_id`), grouping only by `mae_id` may leave leakage by session and produce optimistic numbers. The default is `unidade_agrupamento: auto`: GUARACI validates by session when each session has a single class and it is possible (at least 3 sessions and every class in 2 or more); if some class has a single session, it stays on `mae_id` and the log says what is missing to collect. The report says which unit was used (`unidade_agrupamento`); compare with `unidade_agrupamento: sessao` before quoting a number. The Audit screen also shows, per class, how many independent sessions are missing for an honest result (5) and for the conformal guarantee (19).
- **Coverages measured by independent blind review (2026-09-26, hierarchical synthetic data).** DD-SIMCA calibrated by `mae_id` accepted 0.82–0.83 of new pure samples (nominal 0.95); **fixed** (calibration on the group mean inflated the degrees of freedom): now 0.93 with 30 groups and 0.95 with 100. With 10 groups still ~0.77. BCa CI by groups undercovers with few groups (G=6: 0.73; G=10: 0.86; G=40: 0.95). The applicability domain accepts ~0.91–0.93 of new normal samples. Species×adulterant identification requires in practice ~20 groups (not 19). A group declared by you that is finer than the session, with ids the software cannot interpret, lets validation leak in silence (balanced accuracy 0.72 CV / 0.82 holdout under H0, chance 0.33): group by the truly independent level. LOD/LOQ below RMSEP is unrealistic (the log warns).
- **CV-ANOVA is conservative and the Wilcoxon test between models is weak (S-1/S-2).** Under simulated H0, CV-ANOVA rejected only 0.25% of the time (nominal 5%): it almost never gives a false positive, but loses power. Wilcoxon over 5 folds has a minimum p of 0.0625 and is **never** significant at 5%. Treat both as indicative; the permutation test (Y-randomization) is the main one. The Nadeau-Bengio corrected t was added to the benchmark (own column, 2026-09-26); Wilcoxon remains only for compatibility.
- **LOD/LOQ are model estimates (m-02).** They follow Allegrini & Olivieri (2014); without the error of the reference method (`erro_referencia`) they use the calibration error. See `docs/cientifico/metodo_lod.md` (only in the repository copy).
- **DD-SIMCA sensitivity (N2) depends on the number of pure replicate groups.** It is estimated by *leave-one-group-out* (LOGO) by `mae_id` (see section 2.1). With a single group of pure samples per species (physical replicates of the **same** sample, not independent samples), sensitivity **cannot be validated** and the field shows `n/a (not validated)`, never an inflated number. To have a defensible sensitivity you need ≥2 **physically independent** pure samples per species. Specificity (rejection of adulterated samples) does not have this limitation: it is measured on samples that never entered training.

- **DD-SIMCA does not converge to nominal coverage just with more calibration samples: there is an asymptotic plateau (measured by simulation on 2026-08-26).** Simulation with a controlled Gaussian DGP (well-specified model, the most favourable scenario possible for the method): empirical coverage rises fast until n≈150 and then **stalls** at a plateau of ~0.94-0.945, including at n=1200, with no sign of approaching the nominal 0.95 (α=0.05).

  | n | coverage | deviation | shortfall (1−coverage) |
  |---|---|---|---|
  | 5 | 0.8450 | 0.1510 | 0.1550 |
  | 10 | 0.8957 | 0.0697 | 0.1043 |
  | 20 | 0.9038 | 0.0666 | 0.0962 |
  | 40 | 0.9230 | 0.0346 | 0.0770 |
  | 80 | 0.9306 | 0.0218 | 0.0694 |
  | 150 | 0.9428 | 0.0201 | 0.0572 |
  | 300 | 0.9425 | 0.0122 | 0.0575 |
  | 600 | 0.9448 | 0.0103 | 0.0552 |
  | 1200 | 0.9411 | 0.0070 | 0.0589 |

  No simple functional form (C/n, C/√n, exponential) fits this whole curve (C/n had R²=−1.49, worse than a horizontal line), because the real shape is "fast convergence + persistent plateau", not a smooth curve to zero. **Practical consequence:** there is no finite `n` that guarantees a target coverage above the plateau (~0.94-0.945 in this setup) through DD-SIMCA (parametric χ²-moments method); for a more demanding target coverage only the conformal gate (`identificacao.py`/`conformal.py`, `ConformalOneClass`) has a formal *distribution-free* guarantee, without this asymptotic floor. This finding motivated the reformulation of sampling planning (screen `[2.7]`): the sample size guidance for DD-SIMCA does not promise to reach any coverage by increasing `n`.

  **Retraction:** an earlier instruction of that session quoted 3 specific points (0.840@n=80 / 0.921@n=300 / 0.943@n=1200) as "already measured and validated"; a search of the whole repository (code, docs, measurement scripts, local follow-up file) found no artefact supporting them. The real measurement above matches none of the three (differences of +0.09, +0.02 and −0.002, with no consistent error pattern): the quoted numbers did not come from real measurement.

- **~~`Q2` changes with the scikit-learn version~~: SOLVED on 2026-08-05.** Recorded here because it affects comparison with earlier results. *The problem:* scikit-learn's `StratifiedGroupKFold` changes the partition between versions **even with a fixed `random_state`**: measured with identical data, **42% of samples fell into a different fold** between 1.7.2 and 1.9.0 (10 of 24 replicate groups switching sides). This made `Q2`, `RMSECV`, accuracy, F1, kappa and even the number of optimal LVs depend on the installed version. *The fix:* Guaraci now uses its own partition (`StableStratifiedGroupKFold`), with ordering fixed by deterministic hash: the same partition in any version of scikit-learn, numpy or Python, on any operating system (verified: identical partition hash in 1.7.2 and 1.9.0).
  **Take care when comparing with old runs:** cross-validation numbers generated before this version are not directly comparable with current ones: the partition changed (once, on purpose). Re-run before quoting. It remains good practice to report the environment (`requirements-lock.txt`) with any published number.

- **Content regression pooling species does not work (R²≈0).** Spectral variation between species (~90% of total variance) completely dominates the adulteration signal: the model "learns to predict the mean" instead of quantifying. The correct granularity is **per species** (Guaraci's default, `pls_regression_by_species`) or, finer still, **per species × adulterant** (the heat map of section 2.1): not every species/adulterant pair is quantifiable, and the heat map marks explicitly which fail instead of hiding them in an average.

- **Adulterant identification is not pooled across species.** The spectral signature of an adulterant depends on the host matrix; pooling different combinations in one class would violate the exchangeability that conformal calibration requires. So the identifier is calibrated per species×adulterant combination, and coverage comes out as **not validatable** when a combination has fewer than two independent collection sessions (`session_from_mae_id`: the raw `mae_id` encodes content level, not session, and counting it inflates `n`). The "not validated" caveat propagates to the final result of any prediction on a new sample; it does not stay only in the internal audit report.
  The measurement supporting the decision can be redone with your own data: it computes how much of the deviation from the mean of the pure species is explained by species and by adulterant (PERMANOVA-like R², Anderson 2001).

  **Retraction (2026-08-26):** the table and the phrase "6 to 13×" published before this correction NEVER had a reproducible script: an evidence sweep (review of that session) found no measurement artefact, not even in the private audit scripts, that produced them. Worse: the arithmetic of the published text itself did not add up: of the 4 possible ratios in the old table (0.1866/0.0034=54.9× · 0.1034/0.0034=30.4× · 0.2182/0.0140=15.6× · 0.1147/0.0140=8.2×), none was genuinely between 6 and 13×. Remeasured from scratch with the methodology above: the R² per adulterant matched the quoted one almost exactly (0.0032 vs. 0.0034 and 0.0153 vs. 0.0140, a strong sign that the reconstructed methodology is aligned with the original), but the R² per species came out ~3× larger than quoted (0.55-0.59 vs. 0.19-0.22): the exact cause of this specific difference was not determined (the exact method used to generate the old numbers is not documented in code anywhere). The qualitative conclusion (species dominates, valid design decision) does not change in either case, and gets stronger with the corrected numbers, not weaker.

- **Blind flow (implemented and verified on 2026-08-25): full flow Detect → Identify → Quantify on a new sample, in blind mode.**
  `identificacao.py` calibrates a conformal ensemble (`ConformalOneClass`, see `conformal.py`) per species×adulterant combination, reusing the same PCA space as the applicability domain, without fitting a new space per combination, since most have few spectra from 1-2 sessions. The count of independent sessions uses `dados_io.session_from_mae_id` (**not** the raw `mae_id`: an adulterated sample has one `mae_id` per CONTENT LEVEL, not per collection session, and counting raw inflates `n` from 1 real session to up to 15). Combinations with a single session get `alpha_alcançável` (achievable alpha) `n/a`.
  `Identify` never forces a class: it fills a result only when exactly ONE combination is accepted under statistically validated coverage. `Quantify` is blocked by `Identify` (it never raises an exception; it returns a structured reason: `identificacao_desconhecida` or `identificacao_ambigua`). The caveat appears in the 3 agreed places (run log, the addendum "Species×adulterant identification" in `model_card.md`, and `<model>.joblib.manifest.json` → `identification_coverage`), the same pattern already used for `grouping_guarantee`. Batch prediction (CLI, "Batch prediction" menu) gets the columns `classe_identificada`, `identificacao_cobertura`, `identificacao_alpha_alcancavel`, `identificacao_candidatos`, `teor_estimado`, `quantificacao_motivo_bloqueio` and `alpha_total` (union/Bonferroni bound on the alphas of Detect+Identify, Vovk, Gammerman & Shafer 2005; Angelopoulos & Bates 2022) whenever the loaded model has the ensemble; models exported before the blind flow keep working without these columns (backward compatible).

  **Detect has TWO complementary signals, not one.** Review with the user (same day): the applicability domain (AD) is fitted on the whole sampling, pure **and** adulterated together, and answers "is this similar to something we saw in training"; an adulterated sample passes the AD easily, because it is part of the AD's own training. That is not what "Detect" should check in an authentication flow. DD-SIMCA per species (`predicao.detect_purity`, new) is fitted only on pure samples and answers "is this pure for the species predicted by the N1 classification"; until this fix, this model existed only inside an isolated N2 run and was never stored in `.joblib` to apply later to a new sample. Dedicated counter-proof (`test_ad_e_ddsimca_nao_sao_redundantes`): a synthetic adulterated sample passes the AD and is correctly rejected by the purity DD-SIMCA: the two signals do not collapse into the same result. Same honest treatment of coverage as the rest of the blind flow: without evidence that alpha holds (LOGO sensitivity ≥ 0.90 with 5 or more groups, or 19 or more groups; the common case is 1 pure sample per session), the false rejection rate of new pure samples is unknown and may be high. This does not stop DD-SIMCA from deciding accept/reject (parametric χ² method, it does not refuse like the conformal one), but the declared alpha stays out of the Bonferroni sum: without numeric backing it does not count. The caveat is also in the 3 places (`purity_coverage` in the manifest, its own addendum in `model_card.md`, run log).

- **Image mode (digital colorimetry): a prototype only when there is no source of grouping by physical sample.** Since 2026-08-25 the loader (`dados_imagem.py`) detects 3 levels of grouping guarantee automatically: `high` (subfolder per sample) and `medium` (association CSV) have the SAME anti-leakage protection as dx/synthetic; only `none` (neither structure nor CSV) falls to `StratifiedKFold` without protection and stamps "PROTOTYPE OUTPUT" on the reports. `conc` is always `None` (no quantification in this prototype, at any level), and the returned "variable" axis does not correspond to a physical wavelength. Do not use level `none` for a publishable result without further validation; `high`/`medium` have the same group-aware guarantee as the other input modes.

- **Validated mostly on FT-NIR.** The preprocessing and modelling engine is agnostic to the type of spectrum (the JCAMP-DX parser accepts FT-NIR, NIR, MIR and Raman, and the interface offers preprocessing presets for MIR), but **no run with real MIR or Raman data was validated in this project**; the default values were designed for NIR. Reports of use with other techniques are welcome, but treat them as untested until proven otherwise.

- **Loading a `.joblib` model runs arbitrary code.** This is a limitation of the pickle format, not of Guaraci: see `guaraci manual seguranca` for the full policy and the protections implemented (mandatory explicit confirmation + integrity manifest).

- **A malformed `mae_id` becomes an "orphan" (group of 1 sample), losing the anti-leakage protection only for that sample.** When **some** `.dx` files match the optional `##TITLE=` convention (section 4.1) and others do not, the parser does not stop loading: it assigns a unique `mae_id` (`orfao_<file>`) to each one that does not match, so as not to disable `GroupKFold` for the whole dataset because of one badly named file. (If **none** matches there is no `mae_id` at all: use `arquivo_grupos`.) The `[INFO]` printed in the console/log shows how many files became orphans; **always check this number**: many orphans indicate a systematic naming problem, not isolated noise.

- **Auto-Benchmark and Monte Carlo CV use hyperparameters from literature heuristics, without *tuning* by internal cross-validation** (same standard for all classifiers/regressors compared: SVM, Random Forest, XGBoost, Ridge, Lasso, Elastic Net, SVR). It is a fair comparison between *out of the box* models, not the best possible version of each; do not use these tables to claim one algorithm is *inherently* better than another without optimising the hyperparameters of both.

- **Default values are a starting point.** The engine's default values (preprocessing, PLS regression, thresholds) follow the cited literature and are not universal; they can be changed by option. This does not validate your study: confirm the conclusions with your own external validation.

- **Classes with few samples or spectrally close have lower recall**: always report the **complete confusion matrix**, never only the aggregated accuracy, which may hide a poorly classified minority class. Chemically very close classes, for example two species of the same botanical family or two varieties of the same product, may overlap in the spectrum: it is a **chemical** limitation of the technique, not of the code, and no preprocessing removes it. *(Recall per class and number of spectra discarded for incompatible range vary by dataset; check `resumo_modelo.txt` and the confusion matrix of your own run.)*

- **ASCA has main effects only.** There is no interaction term: a real interaction goes to the residual and, in an unbalanced design, may appear partly in the factors. Imbalance is handled by the general linear model (ASCA+, Thiel, Féraud & Govaerts 2017). Up to v1.0.0 the decomposition used the marginal mean and **a factor with no effect could come out significant in an unbalanced design**: whoever used ASCA with groups of different sizes should redo it.

- **EPO/GLSW do not apply when the nuisance factor is collinear with the scientific target:** removing those directions would remove the very signal you want to quantify (reading order collinear with content is an example). Exploratory tool, not part of the automatic training pipeline.

- **MCR-ALS is interpretive:** the solution is not unique (rotational ambiguity) and nothing guarantees that a recovered component corresponds to the analyte; it does not replace PLS-R for quantification with a guarantee.

- **Multiblock fusion (level 1, concatenation) may not beat the best block alone**: the block with more variables dominates the PLS decomposition by column count, not by informative content. Always compare with each block trained separately before adopting fusion.

- **HSI is CLI only** (screen `[3.6]`): the web application has no HSI page (only the folder field in the Data tab). The HSI extras (applicability domain, resampling, multiway) inherit this; identification per object and camera is not exposed.

- **The newer instrument readers (`opus`/`spc`/`sp`/`rmn`/`hplc`/`gcms`/`eem`) have no real `mae_id`** (no notion of physical replicate known from file name or structure): the same honest situation already documented for generic `csv`; `grouping_guarantee` is not artificially raised. `opus` and `gcms` have no real test file available in this environment (tested with a controlled double, the same limitation already documented for the low-level parser).

---

## 10 Frequently asked questions and common problems

**The program opened in English.** Whoever opens it for the first time sees the interface in English. Key `I` in the menu switches to Portuguese, and the choice is saved in `~/.guaraci`.

**The analysis stopped with "Cross-validation impossible".** Some class has a single independent unit. The program offers to remove it (`excluir_classes`) and run again; see section 1.1. It does not happen in the Exploratory goal.

**The panel stopped changing.** Wait for the final message: the analysis may spend a few minutes on one long step. If nothing changes for 120 s, the file `~/.guaraci/travamento_*.txt` records where it was; attach it to the error report (section 13).

**PowerShell says running scripts is disabled when activating the environment.** Allow it only for that window with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and repeat `.venv\Scripts\Activate.ps1`. Another way out is not to activate anything and call `.venv\Scripts\python.exe -m guaraci` directly. The full step by step is in `docs/usuario/instalacao.md` (only in the repository copy; on the project page: <https://github.com/ErleySC/guaraci>).

**On Linux, `python3 -m venv` fails with "ensurepip is not available".** On Debian and Ubuntu the `venv` module comes in a separate package (`python3.12-venv`, or the one for your version). Install it and create the environment again. Tk is **not** needed: figures go to file, no window opens.

**`guaraci doctor` shows `[ausente]` (absent) on something.** On an optional feature (for example `streamlit`) this is not an error: it only means that extra was not installed. For the browser install `".[web]"`; for PDF/Word/Excel reports, `".[reports]"`; for everything, `".[all]"`. Keep the quotes: in `zsh`, without them the shell interprets the brackets.

**The terminal is unreadable on a white background.** The palette assumes a dark background. Set `GUARACI_TERMINAL=claro` before running (PowerShell: `$env:GUARACI_TERMINAL = "claro"`; Linux: `export GUARACI_TERMINAL=claro`).

**Windows blocked `guaraci.exe` (Application Control).** `guaraci.exe` is the shortcut `pip` creates at each installation, without a digital signature; retrying does not help and the block returns at each reinstall. Use `python -m guaraci` (or `py -m guaraci`), which runs through the signed Python. A desktop shortcut must point to `python.exe -m guaraci`, never to `guaraci.exe`.

**Windows blocked a file (Application Control).** Run the same command again: Windows usually releases the library after the first check. If it persists, the Python in use is probably not the official installer's; recreate the environment with the official one. Avoid installing in a cloud-synced folder (sync services): synchronisation can lock files and corrupt the environment.

**I opened the CSV and get a reading error.** Check the column separator and the decimal separator. If the decimal is a comma, the column separator has to be something else (for example `;`); the program's message explains the case. Tables of hundreds of MB use a lot of memory just to open (see section 12).

**A warning says replicates may be leaking between training and test.** It means the program does not know which rows are replicates of the same physical sample, so cross-validation may split replicates of one sample and give an optimistic number. Give the identifier of the physical sample (the column `mae_id`, see the glossary) or use the folder organisation that encodes it (section 4).

**The model looks too good, or unstable.** With few samples per class or few independent groups, the metrics are unstable. See `guaraci manual limitacoes` and `guaraci buscar "poucas amostras"`. A good number with validation without groups, or with variable selection done outside validation, does not count as evidence.

**A run stopped halfway.** If the run folder has the file `EXECUCAO_INCOMPLETA.txt` (incomplete run), it did not finish: the files there may be partial. Run again.

**`guaraci web` opens but the browser cannot reach the address (WSL).** Use the address `http://localhost:...` that Streamlit prints in the terminal and work in a folder inside Linux (`~/guaraci`), not in `/mnt/c/...`.

**I want a quick answer about a term or option.** `guaraci buscar TERM` searches the catalogue, `guaraci ajuda` shows the map, and the assistant (`guaraci assistente QUESTION`, or key `a`) answers by rule, with no network and no language model. If nothing solves it, see section 13.

---

## 11 Glossary

- **Physical sample:** the real object measured (a bottle, a leaf). Several readings of it are **replicates**. It is the independent unit that validation must respect.
- **`mae_id`:** column (or code derived from the folders) saying which physical sample each row belongs to. It lets validation never split replicates of the same sample between training and test.
- **Independent unit:** what really counts as "one observation" statistically (the physical sample, not the replicate nor the spectrum). Tests and intervals that use replicates as units produce optimistic numbers.
- **LV (latent variable):** each component of PLS. Too few LVs underfit, too many overfit; the program chooses by cross-validation.
- **PLS-DA / PLS-R:** PLS to classify (discrimination) / to predict a quantity (regression).
- **RMSEC, RMSECV, RMSEP:** root mean square error of calibration (on the training data), of cross-validation and of prediction (on samples the model never saw). RMSEP is the closest to real performance.
- **R², Q²:** fraction of variance explained in the fit / in cross-validation. High R² with low Q² indicates overfitting.
- **Cross-validation (CV):** repeat training and test on different parts of the data. **LOGO** leaves a whole group (one physical sample) out at each round.
- **Nested selection:** choose variables or parameters **inside** each training fold, so the choice does not "peek" at test data.
- **VIP:** importance of each variable in PLS; those with VIP above 1 are usually highlighted.
- **DD-SIMCA:** one-class model (authentication): accepts or rejects the sample as "of the class". It does not say which other class it is.
- **T² and Q (and DModX):** distances of the sample to the model (inside the model space and outside it). High values suggest a sample different from those of calibration.
- **Applicability domain:** region where the model was calibrated and where its predictions hold.
- **Conformal set:** instead of one class, returns the set of classes compatible with a chosen confidence level.
- **LOD / LOQ:** smallest amount the method detects / quantifies with confidence. Here they are approximations (see section 9).
- **SNV, MSC, Savitzky-Golay, centring, autoscaling:** spectral preprocessing (section 5).
- **Technique profile:** set of settings of an analytical technique (NIR, Raman, UV-Vis...); lives in a file, not in the code (section 4b).
- **Blind mode:** the program does not look at the true label of new samples when predicting (section 4b.3).
- **Scientific goal:** Exploratory, Classification or Quantification (section 2.2); decides which figures and reports come out.

---

## 12 Minimum requirements

- **Python:** 3.11 to 3.13 tested in CI, and 3.14 on Windows; on 3.14 there is no reader for HPLC/GC `.D` folders. Systems: Windows, Linux and WSL; on macOS the test suite passes in CI, with no real use verified.
- **Memory and processor:** 4 GB of RAM and 2 cores are enough for the typical scenario (tens of samples and hundreds of variables), as measured by the author on synthetic data. CSV tables of hundreds of MB need much more memory just to open; with little RAM, prefer smaller tables or a bigger machine.
- **Installation:** a few minutes with a good connection (`pip` downloads the scientific libraries); the extra `".[all]"` downloads and takes much more than the core. Leave disk room for results: each run writes a few MB, with figures and tables.
- **Connection:** only to install. Afterwards the program works offline.
- Check on your computer: `guaraci doctor` (Python, memory, processor and libraries).

---

## 13 How to report an error

GUARACI is maintained by one person, in spare time: the goal is to answer within 7 business days, with no guarantee of time or solution. The full text is in `guaraci manual suporte`.

| Subject | Channel |
|---|---|
| Usage question | GitHub Discussions of the repository; first, this manual and `guaraci buscar` |
| Error (bug) | GitHub Issues, with the error form |
| Suggestion | GitHub Issues, with the suggestion form |
| Security vulnerability | **Never in a public issue**: follow `guaraci manual seguranca` |

### Which version is running on this machine

The version (`1.0.0`) alone does not say which code is installed: the tag `v1.0.0` has been moved and several commits have that number. That is why the **About** screen (`[6.3]`, the About tab of the web interface) and `guaraci --version` show the commit next to the version, for example `1.0.0 · commit 0d3ac33 (2026-11-21)`. Compare the seven characters with the latest commit on the repository page: if they differ, your copy is another one (older or newer).

Where the program takes the commit from, according to how it was installed:

| Installation | Where the commit comes from |
|---|---|
| Running from a clone (`py -m guaraci` in the folder, or `pip install -e .`) | from git, on the spot; if there is an uncommitted changed file, `+ alteracoes locais nao commitadas` (local uncommitted changes) appears |
| `pip install .` from a clone | recorded at installation (`guaraci/_commit_build.txt`); git must be installed |
| GitHub ZIP (Code > Download ZIP), installed with `pip install .` | the ZIP itself carries the commit (GitHub writes it in `_commit_arquivo.txt`) |
| package built with `python -m build` (the route of a PyPI publication) | the sdist carries the commit in `_commit_arquivo.txt`, and the wheel built from it records it in `_commit_build.txt` |

If none of these answers (copy made by hand, git absent at installation), the screen says `commit desconhecido` (unknown commit): the program does not invent a hash. When updating, reinstall: the recorded commit is that of the last installation.

When reporting an error, include: version and commit (`guaraci --version`), operating system, the command or screen used and the **complete message**, copied as it appeared. If the analysis ran, attach only what can be public: **do not attach data you cannot make public**, nor third-party samples.

---

## REFERENCES

ARAÚJO, M. C. U. et al. The successive projections algorithm for variable
selection in spectroscopic multicomponent analysis. **Chemometrics and
Intelligent Laboratory Systems**, v. 57, n. 2, p. 65-73, 2001.

BOX, G. E. P. Some theorems on quadratic forms applied in the study of
analysis of variance problems, I. **The Annals of Mathematical
Statistics**, v. 25, n. 2, p. 290-302, 1954.

ERIKSSON, L.; TRYGG, J.; WOLD, S. CV-ANOVA for significance testing of PLS
and OPLS models. **Journal of Chemometrics**, v. 22, n. 11-12, p. 594-600,
2008.

ERIKSSON, L. et al. **Multi- and megavariate data analysis**: principles
and applications. Umeå: Umetrics AB, 2006.

JAWORSKA, J.; NIKOLOVA-JELIAZKOVA, N.; ALDENBERG, T. QSAR applicability
domain estimation by projection of the training set in descriptor space: a
review. **SAR and QSAR in Environmental Research**, v. 16, n. 5, p. 445-466,
2005.

KENNARD, R. W.; STONE, L. A. Computer aided design of experiments.
**Technometrics**, v. 11, n. 1, p. 137-148, 1969.

LEARDI, R. Application of genetic algorithm-PLS for feature selection in
spectral data sets. **Journal of Chemometrics**, v. 14, n. 5-6, p. 643-655,
2000.

MARTENS, H.; MARTENS, M. Modified jack-knife estimation of parameter
uncertainty in bilinear modelling by partial least squares regression
(PLSR). **Food Quality and Preference**, v. 11, n. 1-2, p. 5-16, 2000.

MITCHELL, M. et al. Model cards for model reporting. In: CONFERENCE ON
FAIRNESS, ACCOUNTABILITY, AND TRANSPARENCY (FAT*), 2019, Atlanta.
**Proceedings [...]**. New York: ACM, 2019. p. 220-229.

NOMIKOS, P.; MACGREGOR, J. F. Multivariate SPC charts for monitoring batch
processes. **Technometrics**, v. 37, n. 1, p. 41-59, 1995.

VALDERRAMA, P.; BRAGA, J. W. B.; POPPI, R. J. Estado da arte de figuras de
mérito em calibração multivariada. **Química Nova**, v. 32, n. 5,
p. 1278-1287, 2009.

WOLD, S. Cross-validatory estimation of the number of components in factor
and principal components models. **Technometrics**, v. 20, n. 4,
p. 397-405, 1978.

ANGELOPOULOS, A. N.; BATES, S. A gentle introduction to conformal
prediction and distribution-free uncertainty quantification. **arXiv**,
2107.07511, 2022.

VOVK, V.; GAMMERMAN, A.; SHAFER, G. **Algorithmic learning in a random
world**. New York: Springer, 2005.

---

*What changed from one version to another is in `CHANGELOG.md`, on the project page.*
