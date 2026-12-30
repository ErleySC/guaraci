"""SNV, MSC, Savitzky-Golay, EMSC e PARAFAC contra pacotes R independentes (prospectr, EMSC, multiway).

O JSON e' gerado fora da CI por `tests/oraculos_r/gen_oraculo_preproc_multiway.R`.
"""
import json
import os

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from guaraci.preprocessamento import EMSC, MSC, SNV, SavGol

AQUI = os.path.dirname(__file__)
with open(os.path.join(AQUI, "oraculos_r", "oraculo_preproc_multiway.json"), encoding="utf-8") as f:
    REF = json.load(f)
X = np.array(REF["X"])


def test_snv_igual_ao_prospectr():
    # prospectr usa desvio amostral (n-1); o Guaraci, populacional (n): diferem so' por uma constante.
    p = X.shape[1]
    np.testing.assert_allclose(SNV().fit_transform(X) * np.sqrt((p - 1) / p), np.array(REF["snv"]), atol=1e-12)


def test_msc_igual_ao_prospectr():
    np.testing.assert_allclose(MSC().fit_transform(X), np.array(REF["msc"]), atol=1e-10)


@pytest.mark.parametrize("ordem", [2, 3])
def test_emsc_igual_ao_pacote_emsc(ordem):
    obtido = EMSC(ordem_polinomial=ordem).fit_transform(X)
    np.testing.assert_allclose(obtido, np.array(REF[f"emsc{ordem}"]), atol=1e-9)


@pytest.mark.parametrize("deriv,polyorder,janela", [(0, 2, 7), (1, 2, 11), (2, 3, 9)])
def test_savitzky_golay_igual_ao_prospectr_no_miolo(deriv, polyorder, janela):
    # o prospectr descarta meia janela em cada borda; o Guaraci mantem o tamanho.
    meia = janela // 2
    obtido = SavGol(window_length=janela, polyorder=polyorder, deriv=deriv).fit_transform(X)
    np.testing.assert_allclose(obtido[:, meia:-meia], np.array(REF[f"sg_{deriv}_{polyorder}_{janela}"]), atol=1e-10)


def test_parafac_recupera_os_mesmos_fatores_que_o_multiway():
    pytest.importorskip("tensorly")
    from guaraci.eem_multiway import parafac_eem
    res = parafac_eem(np.array(REF["tensor"]), 3, max_iter=2000)
    cc = np.corrcoef(res.fator_amostra.T, np.array(REF["parafac_A"]).T)[:3, 3:]
    i, j = linear_sum_assignment(-cc)
    for nosso, chave in ((res.fator_amostra, "parafac_A"), (res.fator_excitacao, "parafac_B"),
                         (res.fator_emissao, "parafac_C")):
        ref = np.array(REF[chave])[:, j]
        np.testing.assert_allclose(nosso[:, i], ref, atol=0.01 * np.abs(ref).max())
    assert res.erro_reconstrucao_relativo == pytest.approx(REF["parafac_erro"], rel=1e-3)
