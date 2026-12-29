"""O ruído do LOD vem só de réplicas do mesmo grupo E do mesmo teor."""
import numpy as np

from guaraci.pipeline import _agrupar_replicas_processadas


def test_lod_usa_so_replicas_de_mesmo_teor():
    class Identidade:
        def transform(self, X):
            return X

    X = np.arange(12.0).reshape(6, 2)
    grupos = np.array(["a", "a", "a", "a", "b", "b"])
    teor = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0])
    blocos = _agrupar_replicas_processadas(X, grupos, Identidade(), teor)
    assert [b.tolist() for b in blocos] == [X[[0, 1]].tolist(), X[[2, 3]].tolist()]
