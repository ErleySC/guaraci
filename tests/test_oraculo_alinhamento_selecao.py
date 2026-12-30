"""COW, iPLS e teste de Wold contra uma conta de força bruta escrita aqui; UVE, CARS e
algoritmo genético (sem referência executável: são sorteios) por propriedade em dado com a
resposta conhecida."""
from itertools import product

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import StratifiedKFold

from guaraci import selecao_variaveis as sv
from guaraci import selecao_variaveis_regressao as svr
from guaraci.alinhamento_retencao import cow
from guaraci.validacao_estatistica import wold_test


def _cromatograma(centros, n=25):
    t = np.arange(n, dtype=float)
    return sum(np.exp(-0.5 * ((t - c) / 1.5) ** 2) for c in centros)


@pytest.mark.parametrize("centros", [(8, 17), (4, 20), (10, 14)])
def test_cow_acha_o_mesmo_otimo_que_a_forca_bruta(centros):
    ref, am = _cromatograma((6, 18)), _cromatograma(centros)
    ns, folga = 3, 3
    nos_ref = np.round(np.linspace(0, len(ref) - 1, ns + 1)).astype(int)
    janelas = [range(k - folga, k + folga + 1) for k in nos_ref[1:-1]]

    def soma(miolo):
        nos = [0, *miolo, len(am) - 1]
        if any(b <= a for a, b in zip(nos, nos[1:])):
            return -np.inf
        total = 0.0
        for i in range(ns):
            alvo = ref[nos_ref[i]:nos_ref[i + 1] + 1]
            trecho = am[nos[i]:nos[i + 1] + 1]
            esticado = np.interp(np.linspace(0, 1, len(alvo)), np.linspace(0, 1, len(trecho)), trecho)
            if esticado.std() > 0 and alvo.std() > 0:
                total += np.corrcoef(esticado, alvo)[0, 1]
        return total

    melhor = max(soma(m) for m in product(*janelas))
    r = cow(ref, am, ns, folga)
    assert soma(r.nos_amostra[1:-1]) == pytest.approx(melhor, abs=1e-10)


def test_ipls_de_regressao_escolhe_o_intervalo_que_tem_o_sinal():
    rng = np.random.default_rng(3)
    y = rng.uniform(0, 10, 60)
    X = rng.normal(0, 0.5, (60, 40))
    X[:, 20:30] += y[:, None]
    m = svr._mascara_ipls(X, y, None, 3, 4, 5, 0)
    assert np.flatnonzero(m).tolist() == list(range(20, 30))


def _duas_classes(seed):
    rng = np.random.default_rng(seed)
    y = np.arange(60) % 2
    X = rng.normal(size=(60, 40))
    X[:, :5] += 2.0 * y[:, None]
    cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    return X, np.eye(2)[y], y, cv


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_uve_mantem_o_sinal_e_descarta_o_ruido(seed):
    X, Y, _, _ = _duas_classes(seed)
    _, m = sv.uve_selecao(X, Y, 2, 200, 0.8, seed)
    # O corte (maior |c| entre as variáveis de ruído) é conservador: pode deixar de fora parte do sinal.
    assert m[:5].sum() >= 3 and m[5:].sum() <= 2


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cars_e_ag_acham_o_sinal_e_repetem_com_a_mesma_semente(seed):
    X, Y, y, cv = _duas_classes(seed)
    for rodar in (lambda: sv.cars_selecao(X, Y, y, cv, 2, 30, 0.8, seed),
                  lambda: sv.ga_selection(X, Y, y, cv, 2, 20, 15, 0.02, 0.5, seed)):
        hist, m = rodar()
        assert m[:5].sum() >= 2
        assert sv._avaliar_subset_cv(X[:, m], Y, y, cv, 2)["balanced_accuracy"] >= 0.9
        hist2, m2 = rodar()
        assert np.array_equal(m, m2) and hist == hist2


def test_wold_intercepto_e_a_reta_dos_pontos_que_ele_devolve():
    X, Y, y, _ = _duas_classes(0)
    r = wold_test(lambda: PLSRegression(2), X, Y, y, StratifiedKFold(5, shuffle=True, random_state=0), 50, 1)
    A = np.column_stack([np.append(r["sims"], 1.0), np.ones(len(r["sims"]) + 1)])
    for chave, obs in (("r2", r["r2_obs"]), ("q2", r["q2_obs"])):
        _, intercepto = np.linalg.lstsq(A, np.append(r[chave + "s"], obs), rcond=None)[0]
        assert r["intercept_" + chave] == pytest.approx(intercepto, abs=1e-10)
