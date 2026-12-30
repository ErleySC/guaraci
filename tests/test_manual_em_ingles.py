"""O manual em ingles acompanha a estrutura do portugues: se uma secao, tabela ou bloco de comando entrar em um e nao no
outro, o teste aponta. Nao confere o sentido do texto."""
import re
from pathlib import Path

from guaraci import docs_pacote as dp

RAIZ = Path(__file__).resolve().parents[1]
PT = (RAIZ / "MANUAL.md").read_text(encoding="utf-8")
EN = (RAIZ / "docs/usuario/en/manual.md").read_text(encoding="utf-8")
_BLOCO = re.compile(r"^[ \t]*```.*?^[ \t]*```[ \t]*$", re.M | re.S)


def _secoes(texto):
    return [(len(a), b) for a, b in re.findall(r"^(#{2,4}) (\d[\d.a-z]*)", _BLOCO.sub("", texto), re.M)]


def test_mesmas_secoes_numeradas_na_mesma_ordem():
    assert _secoes(EN) == _secoes(PT)


def test_mesmas_tabelas_e_blocos_de_codigo():
    linhas = [sum(ln.startswith("|") and ln.rstrip().endswith("|") for ln in _BLOCO.sub("", t).splitlines()) for t in (PT, EN)]
    assert linhas[0] == linhas[1]
    assert len(_BLOCO.findall(EN)) == len(_BLOCO.findall(PT))


def test_comandos_dos_blocos_sao_os_mesmos():
    def comandos(t):
        return [ln.split("#")[0].rstrip() for b in _BLOCO.findall(t) if b.lstrip().startswith("```bash") for ln in b.splitlines()]
    assert comandos(EN) == comandos(PT)


def test_interface_em_ingles_recebe_o_manual_em_ingles():
    assert dp.ler("manual", "EN").startswith("# GUARACI MANUAL")
    assert dp.secao_do_manual("5.8", "EN").startswith("### 5.8 Multi-element")


def test_campo_opcional_vazio_relido_nao_conta_como_escolhido(tmp_path):
    from guaraci import config_io, contexto
    from guaraci.config import Config
    cfg = Config()
    cfg.mode = "csv"
    config_io.save_config(cfg, str(tmp_path / "c.yaml"))
    lido = config_io.load_config(str(tmp_path / "c.yaml"))
    lido = lido[0] if isinstance(lido, tuple) else lido
    assert [e["chave"] for e in contexto.sem_efeito(lido)] == []


def test_erro_do_proprio_programa_nao_vira_erro_desconhecido():
    from guaraci.assistente_erros import diagnosticar_excecao
    from guaraci.csv_robusto import CsvCabecalhoRepetidoError
    assert diagnosticar_excecao(CsvCabecalhoRepetidoError("cabecalho repetido")).endswith("cabecalho repetido")
    assert "sem codigo conhecido" in diagnosticar_excecao(RuntimeError("algo estranho"))


def test_pre_interpretacao_no_terminal_diz_quantos_itens_ficaram_de_fora():
    from guaraci import pre_interpretacao as pi

    itens = [pi.Leitura(f"x{i}", "quantificacao", "ok", f"item {i}", "", "", "", "", []) for i in range(10)]
    obj = pi.PreInterpretacao("pasta", "quantificacao", "manchete", "ok", itens, [], [])
    assert "e mais 2 no arquivo" in pi.formatar_terminal(obj)
    assert "e mais" not in pi.formatar_terminal(obj, maximo=10)


def test_rpd_da_validacao_cruzada_nao_sai_bom_quando_o_teste_erra_muito_mais(monkeypatch):
    from guaraci import pre_interpretacao as pi
    from guaraci import resultados_io, resumo_parse

    monkeypatch.setattr(resumo_parse, "parse_regressao", lambda _r: {
        "pooled": {"rmsecv": 0.4}, "holdout": {"rmsep": 0.9, "r2": 0.97, "n": 12}})
    monkeypatch.setattr(resultados_io, "alerta_holdout_regressao", lambda *a: "alerta")
    csv = [{"modelo": "especie_A", "rpd_cv": "10.0"}]
    rpd = next(x for x in pi._leituras_quantificacao("", csv, [], True) if x.id == "rpd_otimista")
    assert rpd.nivel == "medio" and "não o cite" in rpd.porque
