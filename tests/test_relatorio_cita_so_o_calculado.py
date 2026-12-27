"""O relatorio nao pode citar nem afirmar metodo que a execucao nao rodou."""
import pytest

from guaraci import reports

RESUMO = """  Metodo                                  : PLS-DA
  VLs otimas                              : 2
  Pre-processamento                       : SNV
  Permutacoes validas                     : 200
"""


def _tex(tmp_path, resumo):
    (tmp_path / "Relatorios").mkdir()
    (tmp_path / "Relatorios" / "resumo_modelo.txt").write_text(resumo, encoding="utf-8")
    return reports.generate_latex_template(str(tmp_path), {}).decode("utf-8")


def test_latex_sem_opls_nem_ddsimca_nao_os_afirma(tmp_path):
    tex = _tex(tmp_path, RESUMO)
    for proibido in ("OPLS-DA", "DD-SIMCA", "bylesjo2006", "pomerantsev", "satisfa", "significant discriminatory",
                     "poder discriminante", "pipeline comparison", "comparacao de pipelines", "chong2005",
                     "BCa Bootstrap", "CV-ANOVA}"):
        assert proibido not in tex, proibido


def test_latex_com_opls_o_cita_no_resumo(tmp_path):
    assert "OPLS-DA" in _tex(tmp_path, RESUMO + "  OPLS-DA n_ortho : 1\n")


def test_toda_citacao_tem_bibitem_e_todo_bibitem_e_citado(tmp_path):
    import re
    tex = _tex(tmp_path, RESUMO + "  F do CV-ANOVA : 3\n  IC BCa da acuracia : 1\n")
    citadas = {c.strip() for m in re.findall(r"\\cite[tp]?\{([^}]*)\}", tex) for c in m.split(",")}
    assert citadas == set(re.findall(r"\\bibitem\{([^}]*)\}", tex))


@pytest.mark.parametrize("marca,autor", [("OPLS-DA n_ortho : 1", "Bylesjo"), ("DD-SIMCA n_components : 2", "Pomerantsev")])
def test_lista_de_referencias_segue_a_execucao(tmp_path, marca, autor):
    refs = ["Bylesjo, M. x", "Pomerantsev, A. y", "Rinnan, A. z"]
    assert reports._filtrar_refs(refs, RESUMO, str(tmp_path)) == ["Rinnan, A. z"]
    assert any(r.startswith(autor) for r in reports._filtrar_refs(refs, RESUMO + marca, str(tmp_path)))
