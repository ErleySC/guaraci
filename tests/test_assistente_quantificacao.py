"""O assistente nao pode dizer "nenhum problema" a uma quantificacao pior que a media.

O resumo abaixo copia o formato do texto canonico (resumo_modelo.json); o parser e' o do cartao de resultado."""
import pytest

from guaraci import assistente_regras as ar

RESUMO = """  Nivel : N3
  PLS Regression — Analytical Figures of Merit

  Pooled metrics:
    R2cv ......: {r2cv}
    RMSECV ....: 1.200
    RMSEP (holdout) : 3.400   n=12  R2={r2}  bias=0.200
"""


def _achados(r2_teste, r2cv="0.80", lang="PT"):
    texto = RESUMO.format(r2=r2_teste, r2cv=r2cv)
    resultado = ar.resultado_de_resumo(texto)
    reg = resultado["_regressao"]
    assert reg["holdout"]["r2"] == float(r2_teste), reg      # o parser leu o que o teste escreveu
    return {a.id: a for a in ar.avaliar(resultado=resultado, lang=lang)}


def test_r2_negativo_e_critico():
    a = _achados("-0.35", lang="EN")["regressao_sem_poder"]
    assert a.severidade == "critico" and "-0.35" in a.mensagem


@pytest.mark.parametrize("r2,esperado", [("0.20", {"regressao_fraca"}), ("0.90", set())])
def test_fraco_avisa_e_bom_nao_acusa(r2, esperado):
    assert set(_achados(r2)) & {"regressao_fraca", "regressao_sem_poder"} == esperado


def test_validacao_cruzada_negativa_tambem_e_critica():
    assert "regressao_sem_poder" in _achados("0.90", r2cv="-0.10")
