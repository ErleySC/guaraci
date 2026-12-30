"""Pacote reprodutivel .eln (pacote.py).

Referencia independente para o formato: a biblioteca `rocrate` (ro-crate-py) abriu um pacote gerado e os
SHA-256 bateram (conferido fora da suite; ela nao e' dependencia). Aqui se testa a estrutura que a
especificacao do ELN Consortium exige e que qualquer alteracao e' apontada."""
import json
import zipfile

import pytest

from guaraci import pacote, procedencia


def _execucao(tmp_path):
    dados = tmp_path / "meus dados"
    dados.mkdir()
    (dados / "a b.dx").write_bytes(b"abc")
    run = tmp_path / "run 1"
    (run / "Reports").mkdir(parents=True)
    (run / "Reports" / "model_card.md").write_text("# card\n", encoding="utf-8")
    (run / procedencia.NOME_REGISTRO).write_text(json.dumps({
        "conjunto_sha256": "0" * 64,
        "arquivos": [{"papel": "dados", "nome": "a b.dx", "bytes": 3,
                      "sha256": procedencia.sha256_de_arquivo(dados / "a b.dx")}]}), encoding="utf-8")
    return run, dados


def _reescrever(arquivo, trocar=None, extra=None, tirar=None):
    with zipfile.ZipFile(arquivo) as z:
        itens = {n: z.read(n) for n in z.namelist()}
    for n in list(itens):
        if tirar and n.endswith(tirar):
            del itens[n]
        elif trocar and n.endswith(trocar):
            itens[n] += b"!"
    if extra:
        itens[extra] = b"x"
    with zipfile.ZipFile(arquivo, "w") as z:
        for n, b in itens.items():
            z.writestr(n, b)


def test_estrutura_do_eln_e_conferencia(tmp_path):
    run, dados = _execucao(tmp_path)
    eln = pacote.criar_pacote(str(run), dados=str(dados))
    with zipfile.ZipFile(eln) as z:
        assert {n.split("/")[0] for n in z.namelist()} == {"run 1"}
        grafo = json.loads(z.read("run 1/ro-crate-metadata.json"))["@graph"]
    ids = {n["@id"]: n for n in grafo}
    assert ids["ro-crate-metadata.json"]["conformsTo"]["@id"] == "https://w3id.org/ro/crate/1.2"
    arquivos = {i["@id"] for i in ids["./"]["hasPart"]}
    assert "./dados_de_entrada/a%20b.dx" in arquivos and "./Reports/model_card.md" in arquivos
    assert all(ids[a]["contentSize"].isdigit() and len(ids[a]["sha256"]) == 64 for a in arquivos)
    res = pacote.conferir_pacote(eln)
    assert len(res["iguais"]) == 3 and not any(res[k] for k in ("diferentes", "ausentes", "sobrando", "sem_impressao"))
    assert pacote.executar(["--conferir", eln]) == 0


@pytest.mark.parametrize("mudanca,chave", [({"trocar": "model_card.md"}, "diferentes"),
                                           ({"tirar": "model_card.md"}, "ausentes"),
                                           ({"extra": "run 1/novo.txt"}, "sobrando")])
def test_alteracao_e_apontada(tmp_path, mudanca, chave):
    run, _ = _execucao(tmp_path)
    eln = pacote.criar_pacote(str(run))
    _reescrever(eln, **mudanca)
    assert pacote.conferir_pacote(eln)[chave]
    assert pacote.executar(["--conferir", eln]) == 1


def test_dados_trocados_sao_recusados_e_nada_e_sobrescrito(tmp_path):
    run, dados = _execucao(tmp_path)
    (dados / "a b.dx").write_bytes(b"abd")
    with pytest.raises(pacote.ErroPacote, match="nao bate"):
        pacote.criar_pacote(str(run), dados=str(dados))
    assert not list(tmp_path.glob("*.eln*"))
    pacote.criar_pacote(str(run))
    with pytest.raises(pacote.ErroPacote, match="ja' existe"):
        pacote.criar_pacote(str(run))


def test_zip_qualquer_nao_e_eln(tmp_path):
    z = tmp_path / "x.eln"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("a.txt", "a")
    assert pacote.executar(["--conferir", str(z)]) == 2
