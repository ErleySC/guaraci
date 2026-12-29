"""
validacao_estatistica.py — Testes de significancia e intervalos de confianca
do pipeline: cross_val_predict manual, IC BCa (Efron), CV-ANOVA (Eriksson),
teste de permutacao e teste de Wold (com paralelismo opcional via joblib).

Extraido de pipeline.py como parte da modularizacao (Fase H). Sem acoplamento a
Config — funcoes puras sobre X/Y/cv/pipeline_factory. pipeline.py reexporta os
nomes, entao pipeline.permutation_test(...), pipeline._cv_predict_manual(...)
etc. seguem inalterados (usados por compare_pipelines, etapa4 e executar).
Coberto por tests/test_pipeline_smoke.py e tests/test_pipeline_core.py.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import f as f_dist, norm as _norm_dist
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import Pipeline

log = logging.getLogger(__name__)

__all__ = [
    "StableStratifiedGroupKFold",
    "bootstrap_bca_ci",
    "cv_anova_eriksson",
    "wold_test",
    "permutation_test",
]


class StableStratifiedGroupKFold:
    """`StratifiedGroupKFold` com partição ESTÁVEL entre versões de biblioteca.

    Por que existe
    --------------
    O `StratifiedGroupKFold` do scikit-learn **muda a partição entre versões,
    mesmo com `random_state` fixo**. Medido em 2026-08-05 com dados idênticos
    (72 amostras, 3 classes, 24 grupos de réplica, `random_state=42`):
    **42% das amostras caem num fold diferente** entre sklearn 1.7.2 e 1.9.0
    (10 dos 24 grupos trocam de lado).

    Consequência: toda métrica derivada de CV — Q², RMSECV, acurácia, F1,
    kappa e até o número de LVs ótimas — passa a depender da versão do
    scikit-learn instalada. Para um software cujo argumento central é
    *validação group-aware reprodutível*, isso é uma contradição direta: os
    números de uma monografia mudariam ao reinstalar o ambiente.

    Esta classe congela o algoritmo dentro do Guaraci. A garantia é: **mesmo
    `(y, groups, n_splits, seed)` ⇒ mesma partição**, em qualquer versão de
    scikit-learn, numpy ou Python, em qualquer sistema operacional.

    Como funciona
    -------------
    Mesma ideia gulosa que o scikit-learn documenta, mas com a ordenação
    fixada por nós:

    1. Conta a distribuição de classes de cada grupo (réplicas de um mesmo
       `mae_id` são indivisíveis por construção — é o ponto do método).
    2. Ordena os grupos por (nº de amostras decrescente, desempate por hash
       determinístico do id do grupo + seed). O hash é `blake2b` sobre o texto
       do id: estável entre versões de Python e plataformas, ao contrário de
       `hash()` embutido (randomizado por processo) e de geradores de números
       aleatórios, cujo fluxo de bits as bibliotecas não garantem entre
       versões.
    3. Cada grupo vai, na ordem, ao fold que menos piora o desvio-padrão da
       distribuição de classes entre folds — a heurística usual de
       estratificação com grupos.

    O `seed` muda a partição (útil para repetições), mas de forma
    reprodutível: o mesmo seed sempre dá a mesma partição.

    Interface compatível com scikit-learn (`split`/`get_n_splits`), então
    funciona em `cross_val_predict`, `cross_validate` etc. sem adaptação.
    """

    def __init__(self, n_splits: int = 5, seed: int = 42):
        if n_splits < 2:
            raise ValueError(f"n_splits deve ser >= 2, recebido {n_splits}")
        self.n_splits = int(n_splits)
        self.seed = int(seed)

    # A assinatura espelha a do scikit-learn (X/y/groups ignorados quando não
    # usados) para poder substituir o splitter dele sem mudar os chamadores.
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    @staticmethod
    def _chave_ordem(gid, seed: int) -> str:
        """Desempate determinístico: hash estável do id do grupo + seed.

        `blake2b` sobre o texto do id em UTF-8. Não usa `hash()` (randomizado
        por processo via PYTHONHASHSEED) nem RNG (fluxo de bits não garantido
        entre versões de numpy) — os dois quebrariam a reprodutibilidade que
        esta classe existe para dar.
        """
        from hashlib import blake2b
        return blake2b(f"{seed}:{gid}".encode("utf-8"), digest_size=8).hexdigest()

    def split(self, X, y, groups=None):
        """Gera `(indices_treino, indices_validacao)` por fold.

        `groups` é obrigatório — sem ele não há como manter réplicas juntas,
        que é a razão de existir desta classe. Falhar explicitamente é melhor
        que cair num split que vaza réplicas em silêncio.
        """
        if groups is None:
            raise ValueError(
                "StableStratifiedGroupKFold exige `groups` (ex.: mae_id). "
                "Sem grupos as replicas vazam entre treino e teste.")
        y = np.asarray(y)
        groups = np.asarray(groups)
        if len(y) != len(groups):
            raise ValueError(f"y ({len(y)}) e groups ({len(groups)}) diferem em tamanho")

        classes, y_idx = np.unique(y, return_inverse=True)
        n_classes = len(classes)
        grupos_unicos = np.unique(groups)
        if len(grupos_unicos) < self.n_splits:
            raise ValueError(
                f"n_splits={self.n_splits} > numero de grupos ({len(grupos_unicos)}). "
                "Cada fold precisa de ao menos um grupo.")

        # Distribuicao de classes por grupo.
        cont_por_grupo = {}
        for g in grupos_unicos:
            mask = groups == g
            cont_por_grupo[g] = np.bincount(y_idx[mask], minlength=n_classes)

        ordem = sorted(
            grupos_unicos,
            key=lambda g: (-int(cont_por_grupo[g].sum()), self._chave_ordem(g, self.seed)))

        cont_por_fold = np.zeros((self.n_splits, n_classes), dtype=float)
        fold_do_grupo = {}
        for g in ordem:
            # Escolhe o fold que minimiza o desvio-padrao medio por classe
            # apos a insercao (heuristica padrao de estratificacao com grupos).
            melhor_f, melhor_custo = 0, np.inf
            for f in range(self.n_splits):
                cont_por_fold[f] += cont_por_grupo[g]
                custo = float(np.std(cont_por_fold, axis=0).mean())
                cont_por_fold[f] -= cont_por_grupo[g]
                # `<` estrito: em caso de empate fica o fold de menor indice,
                # mantendo o resultado determinístico.
                if custo < melhor_custo:
                    melhor_f, melhor_custo = f, custo
            cont_por_fold[melhor_f] += cont_por_grupo[g]
            fold_do_grupo[g] = melhor_f

        fold_da_amostra = np.array([fold_do_grupo[g] for g in groups])
        indices = np.arange(len(y))
        for f in range(self.n_splits):
            val = fold_da_amostra == f
            yield indices[~val], indices[val]


def _cv_predict_manual(pipeline_factory, X, Y_bin, cv_indices):
    """Manual cross_val_predict, compatible with multilabel Y + stratified CV."""
    y_hat = np.zeros_like(Y_bin, dtype=float)
    contador = np.zeros(len(Y_bin), dtype=int)
    for tr, va in cv_indices:
        pipe = pipeline_factory()
        pipe.fit(X[tr], Y_bin[tr])
        y_hat[va] += pipe.predict(X[va])
        contador[va] += 1
    contador[contador == 0] = 1
    return y_hat / contador[:, None]


def _gerar_permutacoes_rotulo(y_int: np.ndarray, groups: Optional[np.ndarray],
                               n_perm: int, rng: np.random.Generator
                               ) -> List[np.ndarray]:
    """Gera `n_perm` vetores de rotulos permutados para os testes de
    Y-randomization (`permutation_test`, `wold_test`).

    Com `groups` (ex.: `mae_id`), permuta a ATRIBUICAO de rotulo por GRUPO,
    nao por amostra — preserva a coerencia de cada grupo (todas as replicas
    fisicas de uma amostra devem ficar com o MESMO rotulo em cada
    permutacao, exatamente como no dado real). Permutar por amostra quebra
    essa coerencia: gera conjuntos que nao podem existir sob H0 (um mesmo
    `mae_id` com rotulos diferentes) e por isso mais dificeis de classificar
    que o nulo verdadeiro, o que estreita a distribuicao nula
    artificialmente. Medido (simulacao do mantenedor, script nao versionado,
    H0 verdadeiro, 12 grupos de 3 replicas, 3 classes): taxa de falso
    positivo de 15,0% com permutacao por amostra vs. 4,2% com permutacao
    por grupo (nominal: 5%).

    Ref.: Winkler A.M. et al. (2015), "Multi-level block permutation",
    NeuroImage 123:253-268 — unidade de troca (exchangeable unit) sob H0
    e' o GRUPO em dado com estrutura hierarquica, nao a observacao
    individual.

    Sem `groups`, cai para permutacao por amostra (nao ha estrutura de
    grupo a preservar).
    """
    y_int = np.asarray(y_int)
    if groups is None:
        return [y_int[rng.permutation(len(y_int))] for _ in range(n_perm)]
    groups = np.asarray(groups)
    gid_unicos, inv = np.unique(groups, return_inverse=True)
    rot_por_grupo = np.array([y_int[groups == g][0] for g in gid_unicos])
    n_grupos = len(gid_unicos)
    return [rot_por_grupo[rng.permutation(n_grupos)][inv] for _ in range(n_perm)]


def bootstrap_bca_ci(y_true: np.ndarray, y_pred: np.ndarray,
                      metric_fn: Callable, n_boot: int = 500,
                      alpha: float = 0.05, seed: int = 42,
                      groups: "Optional[np.ndarray]" = None
                      ) -> Tuple[float, float, float]:
    """BCa confidence interval (bias-corrected & accelerated, Efron 1987)
    for a classification metric via stratified bootstrap.

    GROUP-AWARE quando `groups` (ex.: `mae_id`) e' passado (achado da rodada
    multiagente de 2026-09-10, problema #13): sem grupos, o bootstrap
    reamostra ESPECTROS individuais, e replicas fisicas (T1/T2/T3) do mesmo
    ponto de medida podem cair em lados diferentes da reamostragem --
    inflando a unidade de "n" efetivo e deixando o IC mais estreito do que
    a independencia real dos dados sustenta. Com `groups`, tanto o bootstrap
    quanto o jackknife da aceleracao reamostram GRUPOS inteiros (mesmo
    padrao de `pipeline.bootstrap_vip_stratified`) -- todas as amostras de
    um grupo entram ou saem juntas. Retrocompativel: sem `groups`, o
    comportamento e' EXATAMENTE o de antes (reamostra por amostra).

    Returns (low, high, observed_value).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)

    observed = float(metric_fn(y_true, y_pred))

    classes = np.unique(y_true)
    idx_por_classe = {c: np.where(y_true == c)[0] for c in classes}

    grupos_por_classe: "Optional[Dict[Any, np.ndarray]]" = None
    if groups is not None:
        groups = np.asarray(groups)
        grupos_por_classe = {
            c: np.unique(groups[idx_por_classe[c]]) for c in classes
        }

    boot_vals: List[float] = []
    for _ in range(n_boot):
        partes = []
        if grupos_por_classe is not None:
            # Group-aware: reamostra GRUPOS por classe, inclui todas as
            # amostras de cada grupo sorteado -- nunca separa T1/T2/T3.
            for c in classes:
                grps = grupos_por_classe[c]
                grps_boot = rng.choice(grps, size=len(grps), replace=True)
                for g in grps_boot:
                    mask = (y_true == c) & (groups == g)
                    partes.append(np.where(mask)[0])
        else:
            for c in classes:
                ic = idx_por_classe[c]
                partes.append(rng.choice(ic, size=len(ic), replace=True))
        idx = np.concatenate(partes)
        try:
            boot_vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
        except (ValueError, ZeroDivisionError):
            # Reamostragem degenerada (ex.: classe minoritaria ausente apos
            # bootstrap) -- descartada; downstream cai p/ NaN se restarem <20.
            continue
    boot_stats = np.asarray(boot_vals)

    if len(boot_stats) < 20:
        return float("nan"), float("nan"), observed

    # M-05(c) do parecer de 2026-09-25: sem NENHUMA variacao entre as
    # reamostragens (ex.: um unico grupo por classe -- toda reamostra sorteia o
    # mesmo grupo), o percentil devolve um intervalo de largura ZERO
    # ("0,750 [0,750; 0,750]") que parece precisao e e' ausencia de informacao.
    # A incerteza NAO e' estimavel: NaN, nunca um intervalo fabricado.
    if float(np.ptp(boot_stats)) == 0.0:
        return float("nan"), float("nan"), observed

    # Bias-correction z0
    prop_less = float(np.mean(boot_stats < observed))
    if prop_less <= 0 or prop_less >= 1:
        return (float(np.percentile(boot_stats, 100 * alpha / 2)),
                float(np.percentile(boot_stats, 100 * (1 - alpha / 2))),
                observed)
    z0 = _norm_dist.ppf(prop_less)

    # Acceleration via jackknife -- por GRUPO quando `groups` e' passado
    # (leave-one-group-out), por AMOSTRA senao (comportamento antigo).
    if groups is not None:
        gid_unicos = np.unique(groups)
        jack = np.empty(len(gid_unicos))
        for i, g in enumerate(gid_unicos):
            mask = groups != g
            try:
                jack[i] = float(metric_fn(y_true[mask], y_pred[mask]))
            except (ValueError, ZeroDivisionError):
                jack[i] = observed
    else:
        jack = np.empty(n)
        for i in range(n):
            mask = np.ones(n, dtype=bool); mask[i] = False
            try:
                jack[i] = float(metric_fn(y_true[mask], y_pred[mask]))
            except (ValueError, ZeroDivisionError):
                # Remover a i-esima amostra deixou uma classe sem exemplos --
                # aproxima a influencia dessa amostra pelo valor observado (nao
                # crasha o jackknife inteiro por 1 amostra degenerada).
                jack[i] = observed
    mean_jack = jack.mean()
    diffs = mean_jack - jack
    num = float(np.sum(diffs ** 3))
    den = 6.0 * (float(np.sum(diffs ** 2))) ** 1.5
    a = num / den if den > 0 else 0.0

    z_a_lo = _norm_dist.ppf(alpha / 2)
    z_a_hi = _norm_dist.ppf(1 - alpha / 2)
    denom_lo = 1 - a * (z0 + z_a_lo)
    denom_hi = 1 - a * (z0 + z_a_hi)
    if denom_lo == 0 or denom_hi == 0:
        return (float(np.percentile(boot_stats, 100 * alpha / 2)),
                float(np.percentile(boot_stats, 100 * (1 - alpha / 2))),
                observed)
    alpha_lo = _norm_dist.cdf(z0 + (z0 + z_a_lo) / denom_lo)
    alpha_hi = _norm_dist.cdf(z0 + (z0 + z_a_hi) / denom_hi)

    low  = float(np.percentile(boot_stats, 100 * alpha_lo))
    high = float(np.percentile(boot_stats, 100 * alpha_hi))
    return low, high, observed


def cv_anova_eriksson(Y: np.ndarray, Y_cv: np.ndarray, n_components: int
                       ) -> Dict[str, float]:
    """CV-ANOVA of Eriksson, Trygg & Wold (J. Chemometrics 22:594-600, 2008).

    Tests whether PRESS (CV residual) is significantly smaller than SS_total
    (variance around the mean of Y). H0: model does not improve prediction.

    F = ((SS_total - PRESS) / df_model) / (PRESS / df_residual), com
    df_model = 2*A e df_residual = n - 1 - 2*A (A = numero de variaveis latentes),
    como no artigo. Ate a versao 1.0.1 usava A e n - A, o que dava p otimista.
    """
    Y = np.asarray(Y, dtype=float)
    Y_cv = np.asarray(Y_cv, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
        Y_cv = Y_cv.reshape(-1, 1)
    n, m = Y.shape

    ss_total = float(np.sum((Y - Y.mean(axis=0)) ** 2))
    press    = float(np.sum((Y - Y_cv) ** 2))

    if ss_total <= 0:
        return {"F": float("nan"), "p_value": 1.0, "Q2": 0.0,
                "df_model": 0, "df_resid": 0}
    if press >= ss_total:
        return {"F": 0.0, "p_value": 1.0,
                "Q2": 1.0 - press / ss_total,
                "df_model": 2 * n_components, "df_resid": max(n - 1 - 2 * n_components, 0)}

    # Eriksson et al. (2008) derivation assumes scalar Y (m=1).
    # With one-hot Y_bin (m=K classes), columns are NOT independent (row-sums = 1),
    # so treating m as effective observations inflates df by K-fold and produces
    # an artificially small p-value. Correction: use m_eff=1 for df calculation,
    # equivalent to reporting the test on the pooled univariate residual.
    m_eff    = 1
    df_model = 2 * n_components * m_eff
    df_resid = n * m_eff - 1 - df_model
    if df_resid <= 0:
        return {"F": float("nan"), "p_value": 1.0,
                "Q2": 1.0 - press / ss_total,
                "df_model": df_model, "df_resid": df_resid}

    if press <= 0:
        # Predicao perfeita (PRESS=0): o modelo explica tudo. F -> infinito e
        # p -> 0. Sem esta guarda, `press` no denominador causava
        # ZeroDivisionError (achado pela rede de seguranca / test_validacao_estatistica).
        return {"F": float("inf"), "p_value": 0.0, "Q2": 1.0,
                "df_model": int(df_model), "df_resid": int(df_resid)}

    F = ((ss_total - press) / df_model) / (press / df_resid)
    p = float(1.0 - f_dist.cdf(F, df_model, df_resid))
    return {"F":        float(F),
             "p_value":  p,
             "Q2":       1.0 - press / ss_total,
             "df_model": int(df_model),
             "df_resid": int(df_resid)}


def _iter_wold(pipeline_factory, X, Y_perm, y_perm_int, y_int, cv, groups):
    """Uma iteracao (pura, sem estado global) do teste de Wold. Usada tanto
    sequencialmente quanto via joblib.Parallel — o resultado depende so dos
    argumentos, entao rodar em paralelo nao muda o valor calculado, so a
    ordem de execucao (a ordem dos resultados e sempre preservada pelo
    chamador). Replica exatamente a logica de wold_test pre-paralelizacao.
    Retorna ("ok", sim, r2, q2) | ("skip", ...) | ("fail", ...).
    """
    try:
        sim = float(np.mean(y_perm_int == y_int))
        cv_perm_idx = list(cv.split(X, y_perm_int, groups=groups))
        pipe = pipeline_factory(); pipe.fit(X, Y_perm)
        Y_tr_p = pipe.predict(X)
        Y_cv_p = _cv_predict_manual(pipeline_factory, X, Y_perm, cv_perm_idx)
        ss_tot_p = float(np.sum((Y_perm - Y_perm.mean(axis=0)) ** 2))
        if ss_tot_p < 1e-12:
            return ("skip", None, None, None)
        ss_res_r2 = float(np.sum((Y_perm - Y_tr_p) ** 2))
        ss_res_q2 = float(np.sum((Y_perm - Y_cv_p) ** 2))
        if not (np.isfinite(ss_res_r2) and np.isfinite(ss_res_q2)):
            return ("fail", None, None, None)
        r2 = max(-1.0, 1.0 - ss_res_r2 / ss_tot_p)
        q2 = max(-1.0, 1.0 - ss_res_q2 / ss_tot_p)
        return ("ok", sim, r2, q2)
    except (ValueError, np.linalg.LinAlgError):
        # Y permutado degenerado p/ este fold (ex.: classe some do treino
        # apos a permutacao) -- contado como falha em wold_test (n_falhos),
        # nao mascarado. Excecoes de outro tipo (bug real) propagam.
        return ("fail", None, None, None)


def _no_trabalhador(fn, *args):
    """Roda `fn(*args)` num processo do loky SEM escrever no terminal.

    Os processos do loky herdam o stdout/stderr do SISTEMA, nao o `redirect_stdout` do CLI: um aviso do
    sklearn/numpy numa permutacao (ex.: "y residual is constant") ia direto para a tela, uma vez por
    processo. No CLI isso rasgava o painel ao vivo do Rich, que se redesenhava abaixo da linha intrusa:
    o usuario via o painel duplicado (ate' uma copia por nucleo). Aqui os avisos e o que for impresso
    sao capturados e voltam junto do resultado, para o processo principal registrar no log."""
    import contextlib
    import io
    import warnings
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as avisos, contextlib.redirect_stdout(buf), \
            contextlib.redirect_stderr(buf):
        warnings.simplefilter("always")
        res = fn(*args)
    msgs = [f"{type(a.message).__name__ if isinstance(a.message, Warning) else a.category.__name__}: "
            f"{a.message}" for a in avisos]
    texto = buf.getvalue().strip()
    if texto:
        msgs.append(texto)
    return res, msgs


def _registrar_avisos_trabalhadores(nome: str, contagem: Dict[str, int]) -> None:
    """Uma linha por aviso distinto vindo dos processos paralelos, com quantas vezes apareceu."""
    for msg, n in sorted(contagem.items(), key=lambda kv: -kv[1])[:10]:
        log.info("    [AVISO] %s (processos paralelos, %dx): %s", nome, n, msg[:300])


def _log_progresso_perm(nome: str, feitas: int, total: int, validas: int,
                        falhas: int, t0: float) -> None:
    import time as _time
    elapsed = _time.time() - t0
    eta_s = (total - feitas) * elapsed / max(feitas, 1)
    log.info("    %s %4d/%d  (%5.1f%%)  valid=%d failed=%d  "
             "elapsed=%5.1fs  ETA=%5.1fs", nome, feitas, total,
             feitas / total * 100, validas, falhas, elapsed, eta_s)


def wold_test(pipeline_factory: Callable[[], Pipeline],
                X: np.ndarray, Y_bin: np.ndarray, y_int: np.ndarray,
                cv, n_perm: int, seed: int,
                groups: Optional[np.ndarray] = None,
                n_jobs: int = 1) -> Dict[str, object]:
    """Permutation test in the style of Westerhuis et al. (2008), Metabolomics
    4(1):81-89 (doi:10.1007/s11306-007-0099-6):
    tracks R2Y and Q2Y for each permutation as a function of the similarity
    of the permuted Y with the original. Fits a line and reports intercepts.

    "Similarity" here is the fraction of samples that keep their label. The
    usual plot (SIMCA/Eriksson) uses the correlation between original and
    permuted y instead; in simulations the intercepts differed by up to 0.03.

    Classic model validity criteria (one-hot Y):
        R2Y intercept < 0.4
        Q2Y intercept < 0.05
    """
    rng = np.random.default_rng(seed)
    cv_indices = list(cv.split(X, y_int, groups=groups))

    # --- Observed ---------------------------------------------------------
    pipe = pipeline_factory(); pipe.fit(X, Y_bin)
    Y_train_obs = pipe.predict(X)
    Y_cv_obs    = _cv_predict_manual(pipeline_factory, X, Y_bin, cv_indices)
    ss_total    = float(np.sum((Y_bin - Y_bin.mean(axis=0)) ** 2))
    r2_obs = 1.0 - float(np.sum((Y_bin - Y_train_obs) ** 2)) / ss_total \
                if ss_total > 0 else 0.0
    q2_obs = 1.0 - float(np.sum((Y_bin - Y_cv_obs)    ** 2)) / ss_total \
                if ss_total > 0 else 0.0

    sims: List[float] = []
    r2s:  List[float] = []
    q2s:  List[float] = []
    n_validos = 0
    n_falhos  = 0

    import time as _time
    t0 = _time.time()
    progress_every = max(1, n_perm // 20)   # ~20 updates

    # Permutacoes geradas SEMPRE na mesma ordem/sequencia do rng, independente
    # de n_jobs — garante que o resultado (para um dado seed) e identico seja
    # a execucao sequencial ou paralela; so o tempo de parede muda.
    # Group-aware: permuta a ATRIBUICAO de rotulo por grupo (mae_id), nao por
    # amostra — ver docstring de _gerar_permutacoes_rotulo (achado A1 da
    # auditoria de 2026-08-07: permutacao por amostra inflava o falso
    # positivo de 5% nominal para 15%).
    K = Y_bin.shape[1]
    permutacoes = _gerar_permutacoes_rotulo(y_int, groups, n_perm, rng)

    if n_jobs <= 1:
        for i, y_perm_int in enumerate(permutacoes):
            Y_perm = np.eye(K)[y_perm_int]
            status, sim, r2, q2 = _iter_wold(
                pipeline_factory, X, Y_perm, y_perm_int, y_int, cv, groups)
            if status == "ok":
                sims.append(sim); r2s.append(r2); q2s.append(q2)
                n_validos += 1
            elif status == "fail":
                n_falhos += 1
            # "skip": ss_tot_p degenerada — ignorado silenciosamente (igual antes)

            if (i + 1) % progress_every == 0 or (i + 1) == n_perm:
                elapsed = _time.time() - t0
                taxa    = (i + 1) / max(elapsed, 1e-6)
                eta_s   = (n_perm - i - 1) / max(taxa, 1e-6)
                pct = (i + 1) / n_perm * 100
                log.info("    Wold %4d/%d  (%5.1f%%)  valid=%d failed=%d  "
                         "elapsed=%5.1fs  ETA=%5.1fs",
                         i + 1, n_perm, pct, n_validos, n_falhos, elapsed, eta_s)
    else:
        from joblib import Parallel, delayed
        import threadpoolctl
        log.info("    Wold: %d permutacoes em paralelo (n_jobs=%d)...",
                 n_perm, n_jobs)
        # backend="loky" (processos, nao threads): medido que threading NAO
        # acelera aqui — grande parte do tempo e overhead Python do sklearn
        # (validacao/roteamento de metadados), que segura o GIL e nao roda em
        # paralelo entre threads. Processos separados (loky) contornam o GIL.
        # threadpool_limits(1) evita que o BLAS interno (ex.: OpenBLAS com 16
        # threads nesta maquina) sobrecarregue os nucleos por cima do
        # paralelismo externo (oversubscription), o que também prejudicava o
        # ganho medido.
        # return_as="generator": os resultados chegam conforme ficam prontos
        # (na ordem), e o log de progresso continua andando -- antes a etapa
        # inteira ficava sem nenhuma linha ate' a ultima permutacao.
        with threadpoolctl.threadpool_limits(1):
            resultados = Parallel(n_jobs=n_jobs, backend="loky",
                                  return_as="generator")(
                delayed(_no_trabalhador)(
                    _iter_wold, pipeline_factory, X, np.eye(K)[y_perm_int], y_perm_int,
                    y_int, cv, groups)
                for y_perm_int in permutacoes)
            _avisos_w: Dict[str, int] = {}
            for i, ((status, sim, r2, q2), _msgs) in enumerate(resultados):
                for _m in _msgs:
                    _avisos_w[_m] = _avisos_w.get(_m, 0) + 1
                if status == "ok":
                    sims.append(sim); r2s.append(r2); q2s.append(q2)
                    n_validos += 1
                elif status == "fail":
                    n_falhos += 1
                if (i + 1) % progress_every == 0 or (i + 1) == n_perm:
                    _log_progresso_perm("Wold", i + 1, n_perm, n_validos,
                                        n_falhos, t0)
            _registrar_avisos_trabalhadores("Wold", _avisos_w)
        log.info("    Wold: concluido em %.1fs  (valid=%d failed=%d)",
                 _time.time() - t0, n_validos, n_falhos)

    sims_arr = np.asarray(sims); r2s_arr = np.asarray(r2s); q2s_arr = np.asarray(q2s)
    # Add observed point (sim=1)
    sims_all = np.append(sims_arr, 1.0)
    r2_all   = np.append(r2s_arr, r2_obs)
    q2_all   = np.append(q2s_arr, q2_obs)

    # Filter non-finite values (numerical blow-up in degenerate permutations)
    fin_mask = np.isfinite(sims_all) & np.isfinite(r2_all) & np.isfinite(q2_all)
    sims_f = sims_all[fin_mask]; r2_f = r2_all[fin_mask]; q2_f = q2_all[fin_mask]

    if len(sims_f) >= 2 and (sims_f.max() - sims_f.min()) > 1e-8:
        slope_r2, int_r2 = np.polyfit(sims_f, r2_f, 1)
        slope_q2, int_q2 = np.polyfit(sims_f, q2_f, 1)
    else:
        slope_r2 = int_r2 = slope_q2 = int_q2 = float("nan")

    return {
        "sims":         sims_arr,
        "r2s":          r2s_arr,
        "q2s":          q2s_arr,
        "r2_obs":       float(r2_obs),
        "q2_obs":       float(q2_obs),
        "intercept_r2": float(int_r2),
        "intercept_q2": float(int_q2),
        "slope_r2":     float(slope_r2),
        "slope_q2":     float(slope_q2),
        "valid_r2":     bool(int_r2 < 0.40) if np.isfinite(int_r2) else False,
        "valid_q2":     bool(int_q2 < 0.05) if np.isfinite(int_q2) else False,
        "n_validos":    n_validos,
        "n_falhos":     n_falhos,
    }


def _iter_permutacao(pipeline_factory, X, Y_perm, y_perm_int, cv, groups):
    """Uma iteracao (pura, sem estado global) do teste de permutacao. Mesma
    logica de permutation_test pre-paralelizacao — usada sequencialmente ou
    via joblib.Parallel. Retorna ("ok", acc) | ("fail", None)."""
    try:
        cv_perm_idx = list(cv.split(X, y_perm_int, groups=groups))
        y_hat = _cv_predict_manual(pipeline_factory, X, Y_perm, cv_perm_idx)
        acc = float(balanced_accuracy_score(y_perm_int, np.argmax(y_hat, axis=1)))
        return ("ok", acc)
    except (ValueError, np.linalg.LinAlgError):
        # Mesma logica de _iter_wold: falha contada em permutation_test
        # (n_falhos), nao mascarada.
        return ("fail", None)


def permutation_test(pipeline_factory: Callable[[], Pipeline],
                      X: np.ndarray, Y_bin: np.ndarray, y_int: np.ndarray,
                      cv, n_perm: int, seed: int,
                      groups: Optional[np.ndarray] = None,
                      n_jobs: int = 1
                      ) -> Dict[str, object]:
    """Robust Y-randomization. Iterations that fail (e.g., stratification
    impossible after shuffle) are recorded and excluded from the p-value.

    Returns dict with:
        acc_observada      - balanced_accuracy_score with true Y (consistent with
                             the main metric; unbiased for class imbalance)
        accs_permutadas    - array of H0 balanced accuracies (valid iterations only)
        p_value            - (sum(accs >= obs) + 1) / (n_validos + 1)
        n_validos          - iterations completed successfully
        n_falhos           - iterations aborted due to error
        failure_rate       - n_falhos / n_perm
    """
    rng = np.random.default_rng(seed)

    cv_indices = list(cv.split(X, y_int, groups=groups))
    y_hat = _cv_predict_manual(pipeline_factory, X, Y_bin, cv_indices)
    acc_obs = balanced_accuracy_score(y_int, np.argmax(y_hat, axis=1))

    accs: List[float] = []
    n_falhos = 0
    import time as _time
    t0 = _time.time()
    progress_every = max(1, n_perm // 20)

    # Mesma sequencia de permutacoes independente de n_jobs (reprodutibilidade
    # do seed identica, sequencial ou paralelo — so o tempo de parede muda).
    # Group-aware: ver docstring de _gerar_permutacoes_rotulo (achado A1 da
    # auditoria de 2026-08-07: permutacao por amostra inflava o falso
    # positivo de 5% nominal para 15%).
    K = Y_bin.shape[1]
    permutacoes = _gerar_permutacoes_rotulo(y_int, groups, n_perm, rng)

    if n_jobs <= 1:
        for i, y_perm_int in enumerate(permutacoes):
            Y_perm = np.eye(K)[y_perm_int]
            status, acc = _iter_permutacao(pipeline_factory, X, Y_perm,
                                            y_perm_int, cv, groups)
            if status == "ok":
                accs.append(acc)
            else:
                n_falhos += 1

            # Progress with ETA
            if (i + 1) % progress_every == 0 or (i + 1) == n_perm:
                elapsed = _time.time() - t0
                taxa    = (i + 1) / max(elapsed, 1e-6)
                eta_s   = (n_perm - i - 1) / max(taxa, 1e-6)
                pct = (i + 1) / n_perm * 100
                log.info("    Perm %4d/%d  (%5.1f%%)  valid=%d failed=%d  "
                         "elapsed=%5.1fs  ETA=%5.1fs",
                         i + 1, n_perm, pct, len(accs), n_falhos, elapsed, eta_s)
    else:
        from joblib import Parallel, delayed
        import threadpoolctl
        log.info("    Perm: %d permutacoes em paralelo (n_jobs=%d)...",
                 n_perm, n_jobs)
        # Ver comentario equivalente em wold_test: threading nao acelera
        # (overhead Python do sklearn segura o GIL) — loky (processos) sim;
        # threadpool_limits(1) evita oversubscription do BLAS interno.
        with threadpoolctl.threadpool_limits(1):
            resultados = Parallel(n_jobs=n_jobs, backend="loky",
                                  return_as="generator")(
                delayed(_no_trabalhador)(
                    _iter_permutacao, pipeline_factory, X, np.eye(K)[y_perm_int], y_perm_int,
                    cv, groups)
                for y_perm_int in permutacoes)
            _avisos_p: Dict[str, int] = {}
            for i, ((status, acc), _msgs) in enumerate(resultados):
                for _m in _msgs:
                    _avisos_p[_m] = _avisos_p.get(_m, 0) + 1
                if status == "ok":
                    accs.append(acc)
                else:
                    n_falhos += 1
                if (i + 1) % progress_every == 0 or (i + 1) == n_perm:
                    _log_progresso_perm("Perm", i + 1, n_perm, len(accs),
                                        n_falhos, t0)
            _registrar_avisos_trabalhadores("Perm", _avisos_p)
        log.info("    Perm: concluido em %.1fs  (valid=%d failed=%d)",
                 _time.time() - t0, len(accs), n_falhos)

    n_validos = len(accs)
    failure_rate = n_falhos / n_perm if n_perm > 0 else 0.0
    accs_arr = np.asarray(accs, dtype=float)

    if failure_rate > 0.30:
        log.warning("Permutation test: failure rate = %.1f%% (%d/%d). "
                    "Result may be unreliable (classes too imbalanced for "
                    "stratified CV after shuffle).",
                    failure_rate * 100, n_falhos, n_perm)

    if n_validos == 0:
        log.error("Permutation test: 0 valid iterations. p_value returned "
                  "as 1.0 (non-informative).")
        p_val = 1.0
    else:
        p_val = float((np.sum(accs_arr >= acc_obs) + 1) / (n_validos + 1))

    return {
        "acc_observada":   float(acc_obs),
        "accs_permutadas": accs_arr,
        "p_value":         p_val,
        "n_validos":       n_validos,
        "n_falhos":        n_falhos,
        "failure_rate":    failure_rate,
    }
