"""airPLS contra o codigo dos autores do metodo (JSON de `oraculos_python/gen_oraculo_airpls.py`)."""
import json
import os

import numpy as np
import pytest

from guaraci.preprocessamento import AirPLS

with open(os.path.join(os.path.dirname(__file__), "oraculos_python", "oraculo_airpls.json"), encoding="utf-8") as f:
    REF = json.load(f)


@pytest.mark.parametrize("caso", REF["casos"], ids=lambda c: f"lam{c['lam']:g}-ordem{c['porder']}")
def test_airpls_igual_ao_dos_autores(caso):
    X = np.array(REF["X"])
    obtido = X - AirPLS(lam=caso["lam"], porder=caso["porder"]).fit_transform(X)
    np.testing.assert_allclose(obtido, np.array(caso["linha_de_base"]), atol=1e-9)
