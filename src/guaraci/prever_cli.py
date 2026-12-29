"""`guaraci prever MODELO.joblib NOVAS.csv`: a tela de predicao sem menu (para script e para quem so' tem o modelo)."""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from guaraci import planilha_segura as _ps

__all__ = ["executar"]


def executar(argv: Sequence[str]) -> int:
    """0 = resultado gravado; 1 = nao deu para prever (motivo no stderr); 2 = uso incorreto."""
    from guaraci.erros_entrada import idioma
    en = idioma() == "en"
    t = lambda pt, ing: ing if en else pt   # noqa: E731
    p = argparse.ArgumentParser(
        prog="guaraci prever",
        description=t("Aplica um modelo salvo a espectros novos: classe, alertas e, se o modelo quantifica, o teor.",
                      "Applies a saved model to new spectra: class, warnings and, if the model quantifies, the content."),
        epilog=t("So' carregue modelos que voce treinou ou em que confia (ver `guaraci manual seguranca`).",
                 "Only load models you trained or trust (see `guaraci manual seguranca`)."))
    p.add_argument("modelo", help="modelo_plsda.joblib")
    p.add_argument("csv", help=t("espectros novos (colunas = eixo)", "new spectra (columns = axis)"))
    p.add_argument("--saida", default="predicao_resultados.csv")
    try:
        a = p.parse_args(list(argv))
    except SystemExit as e:
        return int(e.code or 0)
    from guaraci import predicao as P
    try:
        pkg = P.load_model(a.modelo, confiar=True)   # o manifesto assinado desta instalacao continua obrigatorio
        P.validate_model_package(pkg)
        X, wn, meta = P.load_prediction_csv(a.csv)
        df = P.prever_tudo(pkg, X, wn)
        if len(meta.columns) and len(meta) == len(df):
            df = P.anexar_metadados(meta, df)
        _ps.tabela(df).to_csv(a.saida, index=False, sep=";", decimal=",")
    except Exception as e:  # noqa: BLE001 -- modelo, CSV ou escrita: a causa vai para quem chamou
        from guaraci.idioma_mensagens import traduzir
        print(t("Erro: ", "Error: ") + (traduzir(str(e)) if en else str(e)), file=sys.stderr)
        return 1
    ok = int(df["aceito"].sum()) if "aceito" in df.columns else len(df)
    print(t(f"{len(df)} amostra(s); {ok} dentro do ajuste do modelo. Resultado em {a.saida}",
            f"{len(df)} sample(s); {ok} within the model fit. Result in {a.saida}"))
    if "teor_estimado" in df.columns:
        sem = int(df["teor_estimado"].isna().sum())
        alerta = int((df.get("teor_alerta", "").astype(str) != "").sum())
        print(t(f"Teor estimado em {len(df) - sem} amostra(s); {alerta} com alerta (coluna teor_alerta) e {sem} sem teor.",
                f"Content estimated for {len(df) - sem} sample(s); {alerta} with a warning (column teor_alerta) and {sem} without content."))
    elif not pkg.get("regressao_por_especie"):
        print(t("Este modelo so' classifica: nao ha' modelo de teor salvo nele.",
                "This model only classifies: it has no content model saved."))
    return 0
