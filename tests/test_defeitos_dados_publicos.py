"""Defeitos achados rodando conjuntos publicos (2026-12-27)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from guaraci import chemometric_stats
from guaraci.chemometric_stats import q_residuals_loo
from guaraci.pipeline import _eixo_e_indice
from guaraci.pre_interpretacao import Leitura, _manchete
from guaraci.preprocessamento import segmentos_do_eixo
from guaraci.saturacao import detectar_saturacao
from guaraci.transferir_cli import _aviso_alcance


@pytest.mark.parametrize("passo,casas", [(1.25, 0), (2.4, 0), (1.93, 1), (0.482, 2), (1.02, 0)])
def test_eixo_arredondado_nao_vira_uma_fileira_de_buracos(passo, casas):
    eixo = np.round(428 + passo * np.arange(500), casas)
    assert segmentos_do_eixo(eixo) is None


def test_buraco_de_verdade_continua_detectado():
    eixo = np.round(428 + 1.25 * np.arange(500))
    assert segmentos_do_eixo(np.r_[eixo[:200], eixo[220:]]) == (200, 280)
    exato = np.arange(4000.0, 6000.0, 8.0)
    assert segmentos_do_eixo(np.delete(exato, 100)) == (100, 149)


def test_picos_altos_nao_fazem_a_linha_de_base_virar_saturacao():
    rng = np.random.default_rng(0)
    X = rng.normal(0, 0.01, (40, 600))
    X[:, 100] += 50 * rng.random(40)
    d = detectar_saturacao(X, np.arange(600.0))
    assert not d["inutilizavel"] and d["espectros_removidos"] == 0


def test_mir_que_so_encosta_em_4000_usa_o_eixo_inteiro(pq):
    cfg = pq.Config()
    pq._abrir_faixa_padrao_se_fora_do_eixo(cfg, (600.0, 4000.0))
    assert (cfg.wn_min, cfg.wn_max) == (600.0, 4000.0)
    nir = pq.Config()
    pq._abrir_faixa_padrao_se_fora_do_eixo(nir, (3800.0, 12000.0))
    assert (nir.wn_min, nir.wn_max) == (4000.0, 10000.0)


@pytest.mark.parametrize("n,r2cv,pode", [(3, -0.4, False), (30, 0.3, False), (5, 0.9, False), (12, 0.9, True)])
def test_holdout_so_e_publicavel_com_teste_e_cv_que_sustentam(n, r2cv, pode):
    from guaraci.resultados_io import motivo_teste_nao_publicavel
    assert (motivo_teste_nao_publicavel({"n": n, "r2": 0.96}, r2cv, "PT") == "") is pode


@pytest.mark.parametrize("n,p", [(60, 40), (60, 120)])
def test_q_em_blocos_e_a_pca_sem_o_bloco(n, p, monkeypatch):
    """Acima de `_Q_MAX_EXATOS` o Q sai por blocos: cada amostra contra a PCA que nao viu o bloco dela."""
    X = np.random.default_rng(0).normal(size=(n, p)) @ np.diag(np.linspace(3, 0.1, p))
    monkeypatch.setattr(chemometric_stats, "_Q_MAX_EXATOS", 10)
    monkeypatch.setattr(chemometric_stats, "_Q_N_BLOCOS", 5)
    q = q_residuals_loo(X, 3)
    ref = np.empty(n)
    for b in range(5):
        fora = np.arange(n) % 5 == b
        pca = PCA(3, svd_solver="full").fit(X[~fora])
        ref[fora] = ((X[fora] - pca.inverse_transform(pca.transform(X[fora]))) ** 2).sum(axis=1)
    np.testing.assert_allclose(q, ref, rtol=1e-8)


@pytest.mark.parametrize("eixo,indice", [(np.arange(1, 5001), True), (np.arange(0, 6000), True),
                                         (np.linspace(0, 15800, 8193), False), (np.arange(3800, 12501), False),
                                         (np.arange(1, 5001) / 100, False)])
def test_indice_de_pontos_nao_e_numero_de_onda(eixo, indice):
    assert _eixo_e_indice(eixo) is indice


def _rodar(tmp_path, tabela, extra=""):
    tabela.to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "c.yaml").write_text(
        "modo_entrada: csv\narquivo_csv: d.csv\ncoluna_classe: classe\ncoluna_grupo: amostra\n"
        "pre_processamento: Mean-centering\nn_permutacoes: 200\npasta_saida: saida\n" + extra, encoding="utf-8")
    env = dict(os.environ, MPLBACKEND="Agg", GUARACI_IDIOMA="pt")
    r = subprocess.run([sys.executable, "-m", "guaraci", "run", "c.yaml"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def test_classe_com_duas_amostras_fica_no_treino_e_a_execucao_termina(tmp_path):
    rng = np.random.default_rng(0)
    classes = ["a"] * 16 + ["b"] * 16 + ["rara"] * 2
    base = {"a": 0.0, "b": 1.0, "rara": 2.0}
    X = np.array([base[c] * np.linspace(0, 1, 30) for c in classes]) + rng.normal(0, 0.05, (len(classes), 30))
    t = pd.DataFrame(X, columns=[str(4000 + 10 * i) for i in range(30)])
    t.insert(0, "classe", classes)
    t.insert(0, "amostra", [f"s{i}" for i in range(len(classes))])
    saida = _rodar(tmp_path, t, "nivel: N1\n")
    assert "Classe 'rara' tem so' 2" in saida


@pytest.mark.parametrize("metodo,avisa", [("ds", True), ("pds", False)])
def test_transferir_diz_o_que_a_diferenca_nao_mede(metodo, avisa):
    txt = _aviso_alcance(metodo, 40, 650, "pt")
    assert "NAO o erro de predicao" in txt
    assert ("PIORAR" in txt) is avisa
    assert "WORSE" in _aviso_alcance("ds", 40, 650, "en")


@pytest.mark.parametrize("pt,trecho", [(True, "Rodada exploratória"), (False, "Exploratory run")])
def test_manchete_exploratoria_nao_diz_que_faltam_numeros(pt, trecho):
    leitura = Leitura("pca_variancia", "exploracao", "info", "t", "n", "c", "", "x", [])
    frase, _ = _manchete("resumo", [], [leitura], pt, "exploratorio")
    assert frase.startswith(trecho)


@pytest.mark.parametrize("titulos,esperado", [(("minha", "minha"), "grupo_nao_declarado_dx"),
                                             (("AND-01-02-2099_T1", "minha"), "grupo_parcial_dx"),
                                             (("AND-01-02-2099_T1", "AND-03-02-2099_T1"), None)])
def test_dx_sem_amostra_no_titulo_exige_grupo(tmp_path, pq, titulos, esperado):
    from guaraci import assistente_regras as r
    (tmp_path / "A").mkdir()
    for i, t in enumerate(titulos):
        (tmp_path / "A" / f"s{i}.dx").write_text(
            f"##TITLE={t}\n##FIRSTX=4000\n##LASTX=10000\n##NPOINTS=3\n##XYDATA=(X++(Y..Y))\n4000 1 2 3\n##END=\n",
            encoding="utf-8")
    cfg = pq.Config()
    cfg.mode, cfg.input_folder, cfg.group_file = "dx", str(tmp_path), ""
    ids = {x.id for x in r.REGRAS if x.id.endswith("_dx") and x.quando(r.Caso(cfg=cfg))}
    assert ids == ({esperado} if esperado else set())


def test_modelo_de_grupos_sai_vazio_e_requisito_aparece(tmp_path, pq):
    from guaraci import dados_io, requisitos as rq
    (tmp_path / "A").mkdir()
    for nome in ("s1.spa", "s2.spa"):
        (tmp_path / "A" / nome).write_bytes(b"x")
    cfg = pq.Config()
    cfg.mode, cfg.input_folder, cfg.group_file = "spa", str(tmp_path), ""
    assert any(e is False for e, _ in rq.requisitos(cfg, "PT"))
    destino = str(tmp_path / "grupos.csv")
    assert rq.gravar_modelo_de_grupos(cfg, destino) == 2
    with pytest.raises(ValueError):          # coluna amostra vazia: recusado ate' preencher
        dados_io.carregar_mapa_grupos(destino)
    with pytest.raises(FileExistsError):     # nunca apaga o que o usuario preencheu
        rq.gravar_modelo_de_grupos(cfg, destino)
    cfg.group_file = destino
    assert all(e is not False for e, _ in rq.requisitos(cfg, "EN"))


def test_web_roda_uma_analise_por_vez():
    import threading
    pytest.importorskip("streamlit")
    from guaraci.app_logic import LogThreadSafe
    from guaraci.app_tabs import modelo
    solta, chamadas = threading.Event(), []

    class Pq:
        def executar(self, cfg):
            solta.wait(20)

    def args():
        return (Pq(), object(), LogThreadSafe(), {"fim": False}, "EN")

    primeiro = modelo._iniciar_com_trava(lambda: chamadas.append(1), args())
    assert primeiro is not None
    assert modelo._iniciar_com_trava(lambda: chamadas.append(2), args()) is None and chamadas == [1]
    solta.set()
    primeiro.join(20)
    segundo = modelo._iniciar_com_trava(lambda: None, args())
    assert segundo is not None
    segundo.join(20)


def test_nome_repetido_entre_classes_nao_vira_o_mesmo_grupo(tmp_path, pq):
    from guaraci import requisitos as rq
    for classe in ("A", "B"):
        (tmp_path / classe).mkdir()
        (tmp_path / classe / "s1.spa").write_bytes(b"x")
    cfg = pq.Config()
    cfg.mode, cfg.input_folder = "spa", str(tmp_path)
    with pytest.raises(ValueError, match="repetidos"):
        rq.gravar_modelo_de_grupos(cfg, str(tmp_path / "grupos.csv"), sem_replicas=True)
