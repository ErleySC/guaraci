"""GLSW contra as equações 4 a 7 publicadas na documentação da Eigenvector
("Advanced Preprocessing: Multivariate Filtering"):

    C = Xd' Xd  ;  C = V S² V'  ;  D = sqrt(S²/alpha + 1)  ;  G = V D⁻¹ V'

O Guaraci usa C dividida pelo número de linhas, então o `alpha` da referência
é `n * alpha`.
"""
import numpy as np
import pytest

from guaraci.epo_glsw import GLSW


def _referencia(Xd, alpha):
    V, s2, _ = np.linalg.svd(Xd.T @ Xd)
    D = np.sqrt(s2 / alpha + 1.0)
    return V @ np.diag(1.0 / D) @ V.T


@pytest.mark.parametrize("linhas,colunas", [(4, 30), (25, 10)])
@pytest.mark.parametrize("alpha", [1.0, 1e-2, 1e-4])
def test_glsw_bate_com_as_equacoes_publicadas(linhas, colunas, alpha):
    Xd = np.random.default_rng(7).normal(size=(linhas, colunas))
    G = GLSW(alpha=alpha).fit(Xd).matriz_peso_
    np.testing.assert_allclose(G, _referencia(Xd, linhas * alpha), atol=1e-9)
