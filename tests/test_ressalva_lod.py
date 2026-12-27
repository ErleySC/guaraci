"""LOD menor que o erro de predicao nunca sai sem ressalva (caso visto: LOD 0,11 com RMSECV 2,8)."""
import pytest

from guaraci import resultados_io as rio


def test_caso_lod_011_com_rmsecv_28_tem_ressalva():
    assert "0.11" in rio.ressalva_lod(0.11, 2.8, 0.05, lang="PT")
    assert "do not cite" in rio.ressalva_lod(0.11, 2.8, lang="EN")


@pytest.mark.parametrize("lod,erros", [(3.0, (2.8,)), (float("nan"), (2.8,)), (0.1, (None, float("nan")))])
def test_sem_caso_sem_ressalva(lod, erros):
    assert rio.ressalva_lod(lod, *erros) is None


def test_ressalva_vai_para_o_resumo(tmp_path, monkeypatch):
    linhas = []
    monkeypatch.setattr(rio, "_anexar_ao_resumo", lambda pasta, ls, nome: linhas.extend(ls))
    monkeypatch.setattr(rio, "_gravar_figuras_de_merito_csv", lambda *a: None)
    rio.append_regression_summary(
        str(tmp_path), pooled={"rmsecv": 2.8, "rmsep": 2.5},
        tabela_especie=[{"especie": "A", "n_lv": 2, "lod": 0.11, "rmsecv": 2.8, "rmsep": 2.5}],
        fom_pooled={"lod": 0.11})
    assert sum(ln.strip().startswith("[!] LOD 0.11") for ln in linhas) == 2
