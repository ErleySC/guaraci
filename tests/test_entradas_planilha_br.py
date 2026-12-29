"""Os comandos novos com planilha em pt-BR (`;` e virgula decimal) e com arquivo vazio."""
import numpy as np
import pytest

from guaraci import biblioteca_espectral, comparacao_basica, controle_resultados, desempenho_classes, planejamento_experimentos, validacao_metodo


def test_biblioteca_le_virgula_decimal(tmp_path, capsys):
    rng = np.random.default_rng(0)
    linhas = ["material;" + ";".join(str(1000 + i) for i in range(40))]
    for nome, escala in (("A", 3.0), ("B", 7.0)):
        for _ in range(5):
            x = np.sin(np.arange(40) / escala) + rng.normal(0, 0.01, 40)
            linhas.append(nome + ";" + ";".join(f"{v:.4f}".replace(".", ",") for v in x))
    lib = tmp_path / "lib.csv"
    lib.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    rc = biblioteca_espectral.executar([str(lib), str(lib), "--material", "material"])
    assert rc in (0, 1), capsys.readouterr()


@pytest.mark.parametrize("chamar", [
    lambda v: controle_resultados.executar([v, "--ref", "r", "--pred", "p"]),
    lambda v: validacao_metodo.executar([v, "--ref", "r", "--pred", "p", "--amostra", "a"]),
    lambda v: comparacao_basica.executar([v, "--alvo", "r", "--amostra", "a"]),
    lambda v: desempenho_classes.executar([v, "--real", "r", "--pred", "p", "--amostra", "a"]),
    lambda v: biblioteca_espectral.executar([v, v, "--material", "m"]),
    lambda v: planejamento_experimentos.executar(["analisar", v, "--fatores", "a:1:2", "--resposta", "y"]),
])
def test_arquivo_vazio_sai_com_mensagem(tmp_path, chamar):
    vazio = tmp_path / "vazio.csv"
    vazio.write_text("", encoding="utf-8")
    assert chamar(str(vazio)) == 2
