"""Sinal bruto: espectro invertido, fora de escala ou deslocado nao e' aceito; espectro morto e' apontado."""
import numpy as np

from guaraci.auditoria_delineamento import check_sinal
from guaraci.faixa_bruta import (espectros_constantes, motivos_fora_da_faixa, picos_absurdos,
                                 referencia_do_treino, eixo_embaralhado)


def _espectros(n, semente=0, p=200):
    r = np.random.default_rng(semente)
    x = np.linspace(0.0, 1.0, p)
    base = 0.2 + np.exp(-((x - 0.3) / 0.08) ** 2) + 0.6 * np.exp(-((x - 0.7) / 0.1) ** 2)
    return (base * r.normal(1.0, 0.03, (n, 1)) + r.normal(0.0, 0.01, (n, 1))
            + r.normal(0.0, 0.002, (n, p)))


def test_erros_grosseiros_ficam_fora():
    info = referencia_do_treino(_espectros(30))
    novos = _espectros(5, semente=1)
    for ruim in (-novos, novos * 1000, novos * 100, novos * 0.01, novos + 5, np.zeros_like(novos),
                 np.full_like(novos, 0.5), 10.0 ** (-novos)):
        assert all(motivos_fora_da_faixa(info, ruim))


def test_variacao_legitima_continua_dentro():
    treino = _espectros(30)
    info = referencia_do_treino(treino)
    novos = _espectros(50, semente=2)
    rampa = np.linspace(-1.0, 1.0, novos.shape[1])
    desvio = treino.std(axis=1).mean()
    # outro lote, outro caminho optico, deslocamento e inclinacao de linha de base
    for ok in (novos, novos * 0.8, novos * 1.25, novos + 0.3 * desvio, novos + 0.3 * desvio * rampa):
        assert not any(motivos_fora_da_faixa(info, ok))


def test_um_espectro_estranho_no_treino_nao_desliga_a_conferencia():
    treino = _espectros(200)
    treino[0] = treino[0][::-1]
    assert all(motivos_fora_da_faixa(referencia_do_treino(treino), -_espectros(3, semente=1)))


def test_pacote_antigo_nao_ganha_conferencia():
    assert motivos_fora_da_faixa(None, _espectros(2)) is None


def test_espectro_morto_e_critico_e_pico_e_aviso():
    X = _espectros(20)
    assert check_sinal(X).severidade == "ok"
    morto = X.copy()
    morto[3] = 0.0
    assert list(espectros_constantes(morto)) == [3]
    achado = check_sinal(morto, np.array([f"g{i}" for i in range(20)]))
    assert achado.severidade == "critico" and "4 (g3)" in achado.mensagem
    pico = X.copy()
    pico[5, 50] = 9999.0
    assert list(picos_absurdos(pico)) == [5]
    assert check_sinal(pico).severidade == "aviso"


def test_eixo_embaralhado_so_quando_troca_de_sentido_o_tempo_todo():
    eixo = np.linspace(4000.0, 10000.0, 200)
    assert not eixo_embaralhado(eixo) and not eixo_embaralhado(eixo[::-1])
    assert not eixo_embaralhado(np.concatenate([eixo, eixo]))            # dois blocos concatenados
    assert not eixo_embaralhado(np.arange(5.0))
    assert eixo_embaralhado(np.random.default_rng(0).permutation(eixo))
