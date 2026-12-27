"""O objetivo exploratorio roda SO' PCA: nada do que ele grava leva nome, metrica ou arquivo de PLS-DA."""
import re

import numpy as np
import pandas as pd
import pytest

import guaraci.pipeline as pq
from guaraci import assistente_vazamento, reports


def csv_exploratorio(base):
    """Tres classes, a ultima com uma so' amostra (nao pode parar uma PCA)."""
    rng = np.random.default_rng(0)
    classes = ["A"] * 10 + ["B"] * 10 + ["C"]
    eixo = np.linspace(4000, 7000, 40)
    x = rng.normal(0, 0.02, (len(classes), 40)) + np.outer([{"A": 1, "B": 2, "C": 3}[c] for c in classes],
                                                          np.sin(eixo / 300) + 2)
    df = pd.DataFrame(x, columns=[f"{w:.1f}" for w in eixo])
    df.insert(0, "classe", classes)
    df.to_csv(base / "d.csv", index=False)
    return str(base / "d.csv")


@pytest.fixture(scope="module")
def execucao(tmp_path_factory):
    base = tmp_path_factory.mktemp("pca")
    cfg = pq.Config(mode="csv", csv_file=csv_exploratorio(base), class_column="classe", show_plots=False,
                    output_root_folder=str(base / "o"), wn_min=4000, wn_max=7000, level="N1",
                    objective="exploratorio", figure_selection="todos")
    pq.executar(cfg)
    return next((base / "o").rglob("Relatorios")).parent, cfg


def _textos(pasta):
    return {p.name: p.read_text(encoding="utf-8") for p in pasta.rglob("*")
            if p.suffix in (".txt", ".md", ".csv", ".json")}


def test_nao_ha_modelo_nem_metrica_supervisionada(execucao):
    pasta, _ = execucao
    assert not list(pasta.rglob("*.joblib")) and not (pasta / "Modelos").exists()
    for nome, texto in _textos(pasta).items():
        assert not re.search(r"PLS[- ]?DA|classe_predita|Accuracy \(CV\)|Optimal LVs|Holdout accuracy", texto), nome
    resumo = (pasta / "Relatorios" / "resumo_modelo.txt").read_text(encoding="utf-8")
    assert "Resumo da PCA" in resumo and "Variancia PC1" in resumo
    cab = (pasta / "Tabelas" / "amostras_identificadores.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "PC1" in cab and "LV1" not in cab


def test_auditoria_nao_julga_validacao_que_nao_houve(execucao):
    pasta, _ = execucao
    texto = (pasta / "Relatorios" / "auditoria_delineamento.json").read_text(encoding="utf-8")
    assert not any(n in texto for n in pq._CHECAGENS_DE_VALIDACAO)


def test_ficha_anti_vazamento_diz_que_nao_se_aplica(execucao):
    _, cfg = execucao
    assert assistente_vazamento.itens(cfg) == []
    assert "Nao se aplica" in assistente_vazamento.ficha(cfg)
    assert "Not applicable" in assistente_vazamento.ficha(None, resultado={"Method": "PCA"}, lang="EN")


@pytest.mark.parametrize("gerar", [
    lambda p, pr: reports.generate_pdf_report(p, pr), lambda p, pr: reports.generate_word_report(p, pr),
    lambda p, pr: reports.generate_excel_report(p), lambda p, pr: reports.generate_latex_template(p, pr),
    lambda p, pr: reports.generate_pptx_report(p, pr)], ids=["pdf", "docx", "xlsx", "tex", "pptx"])
def test_relatorios_usam_o_modelo_de_pca(execucao, gerar, monkeypatch):
    pasta, _ = execucao
    chamado = []
    real = reports._blocos_pca
    monkeypatch.setattr(reports, "_blocos_pca", lambda *a, **k: chamado.append(1) or real(*a, **k))
    saida = gerar(str(pasta), {"nome": "Estudo"})
    assert chamado and len(saida if isinstance(saida, bytes) else saida.getvalue()) > 500
