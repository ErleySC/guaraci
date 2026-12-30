"""Impressao dos arquivos de entrada (procedencia.py).

Referencia independente: o vetor de teste do SHA-256 publicado no FIPS 180-4 ("abc")."""
import json
from types import SimpleNamespace

from guaraci import procedencia as pr

SHA_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def _cfg(tmp_path, **kw):
    base = dict(mode="csv", csv_file="", input_folder="", hsi_dataset_folder="", group_file=None,
                output_folder="", output_root_folder="")
    base.update(kw)
    return SimpleNamespace(**base)


def test_vetor_publicado(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    assert pr.tirar_impressao(_cfg(tmp_path, csv_file=str(f)))["arquivos"][0]["sha256"] == SHA_ABC


def test_pasta_inclui_subpastas_grupos_e_ignora_a_saida(tmp_path):
    dados = tmp_path / "dados"
    (dados / "A").mkdir(parents=True)
    (dados / "resultados").mkdir()
    (dados / "A" / "1.dx").write_bytes(b"abc")
    (dados / "resultados" / "velho.txt").write_bytes(b"x")
    (dados / ".oculto").write_bytes(b"x")
    grupos = tmp_path / "grupos.csv"
    grupos.write_bytes(b"arquivo,amostra\n")
    r = pr.tirar_impressao(_cfg(tmp_path, mode="dx", input_folder=str(dados), group_file=str(grupos),
                                output_root_folder=str(dados / "resultados")))
    assert [(a["papel"], a["nome"]) for a in r["arquivos"]] == [("dados", "A/1.dx"), ("grupos", "grupos.csv")]
    assert str(tmp_path) not in json.dumps(r)          # nenhum caminho da maquina vai para o registro


def test_um_byte_muda_a_impressao_do_conjunto(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    cfg = _cfg(tmp_path, csv_file=str(f))
    antes = pr.tirar_impressao(cfg)["conjunto_sha256"]
    f.write_bytes(b"abd")
    assert pr.tirar_impressao(cfg)["conjunto_sha256"] != antes


def test_grava_na_saida_e_no_model_card_e_acusa_dado_trocado(tmp_path):
    f = tmp_path / "a.csv"
    f.write_bytes(b"abc")
    saida = tmp_path / "res"
    (saida / "Logs").mkdir(parents=True)
    (saida / "Logs" / "model_card.md").write_text("# card\n", encoding="utf-8")
    cfg = _cfg(tmp_path, csv_file=str(f))

    def executar(c):
        c.output_folder = str(saida)
        f.write_bytes(b"trocado")
        return "ok"

    assert pr.executar_registrando(executar, cfg) == "ok"
    reg = json.loads((saida / pr.NOME_REGISTRO).read_text(encoding="utf-8"))
    assert reg["arquivos"][0]["sha256"] == SHA_ABC     # a impressao e' a de ANTES
    assert reg["mudou_durante_a_execucao"] is True
    card = (saida / "Logs" / "model_card.md").read_text(encoding="utf-8")
    assert reg["conjunto_sha256"] in card and "CHANGED during the run" in card


def test_sintetico_nao_tem_arquivo(tmp_path):
    assert pr.tirar_impressao(_cfg(tmp_path, mode="sintetico"))["conjunto_sha256"] is None
