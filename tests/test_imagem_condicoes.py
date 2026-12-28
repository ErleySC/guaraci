"""Colorimetria por foto em condicoes ruins: cartao fora das estatisticas, memoria por
bloco, predicao de fotos novas (docs/qualidade/imagem_condicoes.md)."""
import numpy as np
import pytest
from PIL import Image

from guaraci import dados_imagem as di


def _cena(cor=(180, 120, 60)):
    img = np.full((300, 400, 3), 230, dtype=np.uint8)
    img[10:80, 10:80] = 150                      # cartao cinza
    img[100:220, 150:260] = cor                  # objeto
    return img


@pytest.mark.parametrize("metodo", ["otsu", "distancia_fundo"])
@pytest.mark.parametrize("caixa", [(0.05, 0.05, 0.18, 0.24), (0.08, 0.1, 0.1, 0.14)])
def test_cartao_nao_entra_na_cor_do_objeto(metodo, caixa):
    """A caixa do usuario fica DENTRO do cartao: o cartao inteiro tem que sair da mascara."""
    feats, info = di.extrair_features_foto(_cena(), referencia=caixa, segmentacao=metodo)
    assert info["segmentacao"]["fracao_objeto"] == pytest.approx(120 * 110 / (300 * 400), rel=0.03)
    assert feats["B_dp"] < 5 and feats["R_dp"] < 5


def test_cor_por_blocos_igual_a_conta_direta(monkeypatch):
    img = np.random.default_rng(0).integers(0, 255, (60, 70, 3), dtype=np.uint8)
    inteiro = di.extract_color_features(img)
    monkeypatch.setattr(di, "_PIXELS_POR_BLOCO", 97)
    blocos = di.extract_color_features(img)
    assert blocos == pytest.approx(inteiro, abs=1e-8)
    assert inteiro["R_media"] == pytest.approx(img[..., 0].mean())
    assert inteiro["G_dp"] == pytest.approx(img[..., 1].std())


def _modelo(tmp_path):
    return {"imagem": {"recorte": [0, 0, 1, 1], "referencia": [0.05, 0.05, 0.18, 0.24],
                       "segmentacao": "otsu", "incluir_textura": False}}


def test_fotos_novas_de_pasta_e_arquivo(tmp_path):
    from guaraci import predicao
    (tmp_path / "lote").mkdir()
    Image.fromarray(_cena()).save(tmp_path / "a.png")
    Image.fromarray(np.full((300, 400, 3), 200, np.uint8)).save(tmp_path / "lote" / "b.png")
    X, eixo, meta = predicao.load_prediction_photos(_modelo(tmp_path), str(tmp_path))
    assert X.shape == (2, 18) and list(eixo) == list(range(18))
    assert meta["arquivo"].tolist()[0] == "a.png"
    assert meta["aviso_foto"][0] == "" and "foto inteira" in meta["aviso_foto"][1]
    X1, _, meta1 = predicao.load_prediction_photos(_modelo(tmp_path), str(tmp_path / "a.png"), ingles=True)
    assert np.allclose(X1[0], X[0]) and list(meta1.columns) == ["file", "photo_warning"]


def test_fotos_novas_recusa_foto_quebrada_e_modelo_de_espectros(tmp_path):
    from guaraci import predicao
    (tmp_path / "ruim.jpg").write_bytes(b"nao e imagem")
    with pytest.raises(ValueError, match="ruim.jpg"):
        predicao.load_prediction_photos(_modelo(tmp_path), str(tmp_path))
    with pytest.raises(ValueError, match="CSV"):
        predicao.load_prediction_photos({}, str(tmp_path))
    with pytest.raises(ValueError, match="Nenhuma foto"):
        predicao.load_prediction_photos(_modelo(tmp_path), str(tmp_path / "nao_existe"))


def test_nota_de_captura_nos_dois_idiomas():
    assert "aceito" in di.nota_de_captura() and "accepted" in di.nota_de_captura(True)
    assert "sombra" in di.nota_de_captura(com_cartao=True)


def test_foto_heic_nao_fica_de_fora_em_silencio(tmp_path, capsys):
    from guaraci import predicao
    for classe, cor in (("a", (180, 120, 60)), ("b", (60, 120, 180))):
        (tmp_path / classe).mkdir()
        Image.fromarray(_cena(cor)).save(tmp_path / classe / "1.png")
    (tmp_path / "a" / "IMG_1.HEIC").write_bytes(b"x")
    meta = di.load_images(str(tmp_path))[5]
    assert any("formato nao lido" in a for a in meta.attrs["avisos"])
    with pytest.raises(ValueError, match="IMG_1.HEIC"):
        predicao.load_prediction_photos(_modelo(tmp_path), str(tmp_path))
