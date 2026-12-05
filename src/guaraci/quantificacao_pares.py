"""quantificacao_pares.py -- um modelo de quantificacao (N3) por par ESPECIE x ADULTERANTE.

A regressao por especie do pipeline junta os adulterantes de uma mesma especie num modelo so'; quem
precisa da figura de merito DE CADA PAR (ex.: LOD da especie A com o adulterante S contra a mesma especie com M) roda uma analise por
par. Este modulo faz isso sem mudar o motor: para cada subpasta de `pasta_dados` (uma por especie/classe)
e cada adulterante achado nos nomes dos arquivos (`..._AD-<letra>-<teor>%_T<n>.dx`) monta uma pasta de
entrada com os arquivos desse par MAIS os puros da especie e roda `pipeline.executar` com nivel N3. Cada
corrida guarda o seu proprio `config_efetiva.yaml` e `Tables/regressao_figuras_de_merito.csv`.

Saida: `<saida>/tabela_pares.csv` (uma linha por par; par que falhou fica com `erro`, nunca some) e,
se pedido, a correlacao de Spearman entre o LOD e a diferenca de indice de iodo.

Uso: `guaraci pares PASTA_DADOS [--saida PASTA] [--config config.yaml] [--iodo-especies CSV --iodo-adulterantes CSV]`.
"""
from __future__ import annotations

import csv
import os
import re
import shutil
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["achar_pares", "rodar_pares", "correlacao_lod_iodo", "correlacoes_iodo", "regressao_por_postos", "holm",
           "COLUNAS_CORRELACAO", "comparar_rodadas", "COLUNAS_COMPARACAO", "executar", "USO"]

_RE_AD = re.compile(r"AD[-_]([A-Za-z])[-_]")


def _adulterante_do_nome(nome: str) -> Optional[str]:
    m = _RE_AD.search(nome)
    return m.group(1).upper() if m else None


def achar_pares(pasta_dados: str) -> Dict[Tuple[str, str], Dict[str, List[str]]]:
    """{(especie, adulterante): {"misturas": [arquivos], "puros": [arquivos]}} a partir das subpastas.

    Especie = nome da subpasta; adulterante = letra do token `AD-<letra>-` no nome do arquivo; sem token = puro.
    So' entram pares com mistura e com ao menos um puro (sem o ponto 0 nao ha' curva)."""
    pares: Dict[Tuple[str, str], Dict[str, List[str]]] = {}
    for esp in sorted(os.listdir(pasta_dados)):
        d = os.path.join(pasta_dados, esp)
        if not os.path.isdir(d):
            continue
        arqs = sorted(f for f in os.listdir(d) if f.lower().endswith(".dx"))
        puros = [os.path.join(d, f) for f in arqs if _adulterante_do_nome(f) is None]
        por_ad: Dict[str, List[str]] = {}
        for f in arqs:
            ad = _adulterante_do_nome(f)
            if ad is not None:
                por_ad.setdefault(ad, []).append(os.path.join(d, f))
        for ad, misturas in sorted(por_ad.items()):
            if misturas and puros:
                pares[(esp, ad)] = {"misturas": misturas, "puros": puros}
    return pares


def _montar_entrada(destino: str, arquivos: Sequence[str]) -> None:
    os.makedirs(destino, exist_ok=True)
    for a in arquivos:
        alvo = os.path.join(destino, os.path.basename(a))
        try:
            os.symlink(os.path.abspath(a), alvo)
        except (OSError, NotImplementedError):      # Windows sem privilegio de link: copia
            shutil.copy2(a, alvo)


def _registrar_e_limpar_entrada(entrada: str, arquivos: Sequence[str], pasta_run: str) -> None:
    """Grava a lista dos arquivos usados no par (`arquivos_de_entrada.txt`, na pasta da execucao) e apaga a pasta de
    entrada temporaria: no Windows ela e' uma COPIA de todos os espectros do par, e so' existia para o pipeline ler.
    Os arquivos originais continuam onde estavam; a lista diz quais foram usados."""
    if pasta_run and os.path.isdir(pasta_run):
        try:
            with open(os.path.join(pasta_run, "arquivos_de_entrada.txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(os.path.abspath(a) for a in arquivos) + "\n")
        except OSError:
            return                                       # sem a lista, a pasta de entrada fica como registro
    shutil.rmtree(entrada, ignore_errors=True)


def _dpi_da_rodada(cfg_base: Optional[Any], campos: Dict[str, Any]) -> int:
    """Resolucao das figuras decidida UMA vez para todos os pares: a pedida, ou 300 se a RAM livre na
    partida ja' esta' abaixo de 6 GB (a mesma regra de hardware.py, que antes valia par a par)."""
    from guaraci.config import Config
    from guaraci.hardware import hardware_probe
    dpi = int(campos.get("save_dpi") or getattr(cfg_base if cfg_base is not None else Config(), "save_dpi", 600) or 600)
    try:
        ram = hardware_probe().get("ram_livre_gb")
    except Exception:  # noqa: BLE001 -- sem medida, fica o pedido
        ram = None
    if ram is not None and float(ram) < 6.0 and dpi > 300:
        from guaraci.idioma_relatorio import t     # o idioma da sessao (--idioma, ambiente ou o do programa)
        print(t(f"[PAR] Figuras em 300 dpi em todos os pares (pedido {dpi}): RAM livre {float(ram):.1f} GB < 6 GB "
                f"na partida. Feche programas e rode de novo para {dpi} dpi.",
                f"[PAR] Figures at 300 dpi in every pair (asked {dpi}): free RAM {float(ram):.1f} GB < 6 GB at start. "
                f"Close programs and run again for {dpi} dpi."))
        return 300
    return dpi


def rodar_pares(pasta_dados: str, saida: str, cfg_base: Optional[Any] = None, figuras: bool = True,
                **campos: Any) -> List[Dict[str, Any]]:
    """Roda um N3 por par e grava `tabela_pares.csv`. `campos` sobrescrevem a Config (ex.: wn_min=4540.0).

    Com `figuras` (padrao), grava tambem as figuras de resumo de todos os pares (`figuras_pares.py`) em
    `<saida>/Graficos/`.

    `cfg_base` (opcional) e' uma Config ja' pronta (ex.: `load_config`); cada par recebe uma copia dela com
    `input_folder`, `output_root_folder`, nivel N3 e objetivo quantificacao."""
    import copy

    from guaraci import pipeline as pl
    from guaraci.config import NOME_TABELAS, Config, pasta_execucao
    from guaraci.resultados_io import COLUNAS_MERITO

    os.makedirs(saida, exist_ok=True)
    pares = achar_pares(pasta_dados)
    if not pares:
        raise ValueError(f"Nenhum par especie x adulterante em {pasta_dados}: espere subpastas por especie com "
                         f"arquivos .dx nomeados '..._AD-<letra>-<teor>%_T<n>.dx' e os puros sem o token AD.")
    linhas: List[Dict[str, Any]] = []
    dpi_rodada = _dpi_da_rodada(cfg_base, campos)
    for (esp, ad), g in pares.items():
        nome = f"{esp}_{ad}".replace(" ", "_")
        entrada = os.path.join(saida, "_entradas", nome)
        _montar_entrada(entrada, g["misturas"] + g["puros"])
        cfg = copy.deepcopy(cfg_base) if cfg_base is not None else Config()
        # nos pares a coluna n_misturas_suspeitas existe para ser lida: o alerta liga sempre (so' avisa, nao exclui;
        # desligue com misturas_suspeitas=False em `campos`). Fora dos pares o padrao continua desligado.
        for k, v in dict(mode="dx", level="N3", objective="quantificacao", extract_conc_from_filename=True,
                         input_folder=entrada, output_root_folder=os.path.join(saida, nome),
                         **{"misturas_suspeitas": True, **campos}).items():
            setattr(cfg, k, v)
        # <saida>/<par>/<execucao>: sem repetir o par nem o nivel "Quantificacao" (antes: <par>/<par>/Quantificacao/)
        setattr(cfg, "_pasta_pai_execucao", os.path.join(saida, nome))
        cfg.save_dpi = dpi_rodada
        setattr(cfg, "_dpi_fixado", True)      # todos os pares com a mesma resolucao de figura
        linha: Dict[str, Any] = {"especie": esp, "adulterante": ad, "n_misturas": len(g["misturas"]),
                                 "n_puros": len(g["puros"]), "pasta": "", "erro": ""}
        try:
            pl.executar(cfg)
            pasta_run = str(getattr(cfg, "output_folder", "") or "")
            linha["pasta"] = os.path.relpath(pasta_run, saida) if pasta_run else ""
            csv_m = os.path.join(pasta_execucao(pasta_run, NOME_TABELAS), "regressao_figuras_de_merito.csv")
            if not os.path.isfile(csv_m):
                linha["erro"] = "a corrida terminou sem regressao_figuras_de_merito.csv (regressao nao rodou)"
            else:
                with open(csv_m, encoding="utf-8", newline="") as fh:
                    linhas_m = list(csv.DictReader(fh))
                ref = next((r for r in linhas_m if r["modelo"] == "pooled"), linhas_m[0])
                linha.update({k: ref.get(k, "") for k in COLUNAS_MERITO if k != "modelo"})
        except Exception as e:  # noqa: BLE001 -- um par que falha nao derruba os outros; o erro vai na tabela
            linha["erro"] = f"{type(e).__name__}: {str(e)[:300]}"
        _registrar_e_limpar_entrada(entrada, g["misturas"] + g["puros"],
                                    str(getattr(cfg, "output_folder", "") or ""))
        linhas.append(linha)
        print(f"[PAR] {esp} x {ad}: " + (linha["erro"] or f"LV={linha.get('n_lv')} RMSECV={linha.get('rmsecv')} "
                                                        f"R2cv={linha.get('r2cv')} LOD={linha.get('lod')}"))
    try:
        os.rmdir(os.path.join(saida, "_entradas"))       # so' some se ficou vazia
    except OSError:
        pass
    colunas = ["especie", "adulterante", "n_misturas", "n_puros", *[c for c in COLUNAS_MERITO if c != "modelo"],
               "pasta", "erro"]
    with open(os.path.join(saida, "tabela_pares.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)
    if figuras:
        from guaraci.figuras_pares import gerar_figuras_pares
        gerar_figuras_pares(linhas, saida, cfg_base)
    return linhas


def correlacao_lod_iodo(linhas: Sequence[Dict[str, Any]], iodo_especie: Dict[str, float],
                        iodo_adulterante: Dict[str, float]) -> Dict[str, Any]:
    """Spearman entre o LOD de cada par e |iodo da especie - iodo do adulterante|.

    Pares sem LOD numerico, ou sem indice de iodo conhecido, ficam de fora e sao contados."""
    from scipy.stats import spearmanr
    xs: List[float] = []
    ys: List[float] = []
    fora = 0
    for r in linhas:
        try:
            lod = float(r.get("lod", ""))
            d = abs(float(iodo_especie[str(r["especie"])]) - float(iodo_adulterante[str(r["adulterante"])]))
        except (TypeError, ValueError, KeyError):
            fora += 1
            continue
        if lod == lod:
            xs.append(d)
            ys.append(lod)
        else:
            fora += 1
    if len(xs) < 4:
        return {"n": len(xs), "fora": fora, "rho": float("nan"), "p": float("nan"),
                "aviso": "menos de 4 pares com LOD e iodo: correlacao nao calculada"}
    rho, p = spearmanr(xs, ys)
    return {"n": len(xs), "fora": fora, "rho": float(rho), "p": float(p), "aviso": ""}


#: Colunas da tabela de pares que `--iodo-*` correlaciona com o contraste de iodo (erros, LOD e a decomposicao sinal/ruido).
COLUNAS_CORRELACAO = ("lod", "rmsecv", "rmsep", "sinal_por_1pct", "ruido_replicas", "razao_sinal_ruido")


def holm(p: Sequence[float]) -> List[float]:
    """Valores-p ajustados por Holm-Bonferroni (controla o erro de falsa descoberta na familia); NaN fica NaN."""
    import numpy as np
    p_arr = np.asarray(list(p), dtype=float)
    ajust = np.full(p_arr.shape, np.nan)
    ok = np.where(np.isfinite(p_arr))[0]
    if ok.size == 0:
        return ajust.tolist()
    ordem = ok[np.argsort(p_arr[ok])]
    m = ok.size
    corrente = 0.0
    for rank, i in enumerate(ordem):
        corrente = max(corrente, (m - rank) * p_arr[i])
        ajust[i] = min(1.0, corrente)
    return ajust.tolist()


def correlacoes_iodo(linhas: Sequence[Dict[str, Any]], iodo_especie: Dict[str, float],
                     iodo_adulterante: Dict[str, float],
                     colunas: Sequence[str] = COLUNAS_CORRELACAO) -> List[Dict[str, Any]]:
    """Spearman de CADA coluna de `colunas` com |iodo da especie - iodo do adulterante|, com o valor-p ajustado por
    Holm sobre a familia das colunas pedidas (varios testes sobre os mesmos pares: o p cru engana).

    Cada item: `coluna`, `n`, `fora`, `rho`, `p`, `p_holm`, `aviso`. Pares sem a coluna numerica ou sem iodo ficam de
    fora e sao contados (`fora`)."""
    from scipy.stats import spearmanr
    saida: List[Dict[str, Any]] = []
    for col in colunas:
        xs: List[float] = []
        ys: List[float] = []
        fora = 0
        for r in linhas:
            try:
                y = float(r.get(col, ""))
                d = abs(float(iodo_especie[str(r["especie"])]) - float(iodo_adulterante[str(r["adulterante"])]))
            except (TypeError, ValueError, KeyError):
                fora += 1
                continue
            if y == y:
                xs.append(d)
                ys.append(y)
            else:
                fora += 1
        item: Dict[str, Any] = {"coluna": col, "n": len(xs), "fora": fora, "rho": float("nan"),
                                "p": float("nan"), "p_holm": float("nan"), "aviso": ""}
        if len(xs) < 4:
            item["aviso"] = f"menos de 4 pares com {col} e iodo: correlacao nao calculada"
        else:
            rho, p = spearmanr(xs, ys)
            item["rho"], item["p"] = float(rho), float(p)
        saida.append(item)
    for item, ph in zip(saida, holm([i["p"] for i in saida])):
        item["p_holm"] = ph
    return saida


def regressao_por_postos(linhas: Sequence[Dict[str, Any]], iodo_especie: Dict[str, float],
                         iodo_adulterante: Dict[str, float], resposta: str = "rmsecv",
                         ruido: str = "ruido_replicas") -> Dict[str, Any]:
    """Regressao linear dos POSTOS de `resposta` (ex.: RMSECV) sobre os postos de ΔII e do ruido entre replicas.

    Mostra se o erro acompanha a diferenca de insaturacao (quimica) ou o ruido (qualidade da medida): os
    coeficientes sao padronizados e comparaveis entre si. Com menos de 6 pares completos, nao calcula."""
    import numpy as np
    from scipy.stats import rankdata
    d: List[float] = []
    n_: List[float] = []
    y: List[float] = []
    for r in linhas:
        try:
            di = abs(float(iodo_especie[str(r["especie"])]) - float(iodo_adulterante[str(r["adulterante"])]))
            ni, yi = float(r.get(ruido, "")), float(r.get(resposta, ""))
        except (TypeError, ValueError, KeyError):
            continue
        if di == di and ni == ni and yi == yi:
            d.append(di)
            n_.append(ni)
            y.append(yi)
    out: Dict[str, Any] = {"n": len(y), "resposta": resposta, "coef_delta_iodo": float("nan"),
                           "coef_ruido": float("nan"), "r2": float("nan"), "aviso": ""}
    if len(y) < 6:
        out["aviso"] = "menos de 6 pares completos: regressao por postos nao calculada"
        return out
    def z(v: Sequence[float]) -> Any:
        rk = rankdata(v).astype(float)
        sd = rk.std()
        return (rk - rk.mean()) / sd if sd > 0 else rk * 0.0
    A = np.column_stack([z(d), z(n_)])
    yz = z(y)
    coef, *_ = np.linalg.lstsq(A, yz, rcond=None)
    resid = yz - A @ coef
    out["coef_delta_iodo"], out["coef_ruido"] = float(coef[0]), float(coef[1])
    out["r2"] = float(1.0 - float(resid @ resid) / float(yz @ yz)) if float(yz @ yz) > 0 else float("nan")
    return out


#: Colunas comparadas por `comparar_rodadas` (erro menor e' melhor em todas, menos `r2cv`).
COLUNAS_COMPARACAO = ("rmsecv", "rmsep", "r2cv", "razao_sinal_ruido")


def comparar_rodadas(linhas_a: Sequence[Dict[str, Any]], linhas_b: Sequence[Dict[str, Any]],
                     colunas: Sequence[str] = COLUNAS_COMPARACAO) -> List[Dict[str, Any]]:
    """Compara duas rodadas de `guaraci pares` (ex.: duas faixas espectrais) par a par: Wilcoxon de postos sinalizados
    sobre a diferenca B - A de cada coluna, nos pares presentes e numericos nas duas, com o valor-p ajustado por Holm
    sobre a familia de colunas.

    Cada item: `coluna`, `n`, `mediana_a`, `mediana_b`, `mediana_dif`, `p`, `p_holm`, `aviso`. Com menos de 6 pares o
    Wilcoxon nao tem poder para rejeitar nada: o item sai com `aviso` e sem p. Pares com diferenca zero em todos os
    casos tambem ficam sem p."""
    from scipy.stats import wilcoxon

    def _tab(linhas: Sequence[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        return {(str(r.get("especie", "")), str(r.get("adulterante", ""))): r for r in linhas if not r.get("erro")}

    ta, tb = _tab(linhas_a), _tab(linhas_b)
    comuns = sorted(set(ta) & set(tb))
    saida: List[Dict[str, Any]] = []
    for col in colunas:
        a: List[float] = []
        b: List[float] = []
        for k in comuns:
            try:
                va, vb = float(ta[k].get(col, "")), float(tb[k].get(col, ""))
            except (TypeError, ValueError):
                continue
            if va == va and vb == vb:
                a.append(va)
                b.append(vb)
        item: Dict[str, Any] = {"coluna": col, "n": len(a), "mediana_a": float("nan"), "mediana_b": float("nan"),
                                "mediana_dif": float("nan"), "p": float("nan"), "p_holm": float("nan"), "aviso": ""}
        if a:
            import numpy as np
            item["mediana_a"], item["mediana_b"] = float(np.median(a)), float(np.median(b))
            item["mediana_dif"] = float(np.median(np.asarray(b) - np.asarray(a)))
        if len(a) < 6:
            item["aviso"] = f"menos de 6 pares com {col} nas duas rodadas: Wilcoxon nao calculado"
        elif all(x == y for x, y in zip(a, b)):
            item["aviso"] = f"as rodadas sao identicas em {col}"
        else:
            item["p"] = float(wilcoxon(a, b).pvalue)
        saida.append(item)
    for item, ph in zip(saida, holm([i["p"] for i in saida])):
        item["p_holm"] = ph
    return saida


def _ler_tabela(caminho: str) -> List[Dict[str, Any]]:
    with open(caminho, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _ler_mapa(caminho: str) -> Dict[str, float]:
    with open(caminho, encoding="utf-8", newline="") as fh:
        return {r[0].strip(): float(r[1].replace(",", ".")) for r in csv.reader(fh)
                if len(r) >= 2 and r[0].strip() and r[0].strip().lower() not in ("especie", "adulterante")}


USO = (
    "Uso: guaraci pares PASTA_DADOS [--saida PASTA] [--config CONFIG.yaml]\n"
    "                   [--iodo-especies CSV --iodo-adulterantes CSV] [--idioma pt|en]\n"
    "  PASTA_DADOS         pasta com uma subpasta por especie; nos .dx, o teor vem do nome (`..._AD-<letra>-<teor>%_T<n>.dx`)\n"
    "                      e o espectro puro e' o arquivo sem `AD-`\n"
    "  --saida             pasta dos resultados (padrao: resultados_pares); grava tabela_pares.csv e uma pasta por par\n"
    "  --config            config.yaml base (faixa, pre-processamento, validacao...); sem ele, os padroes do programa\n"
    "  --iodo-especies     CSV especie,iodo: correlaciona (Spearman, com p ajustado por Holm) o LOD, RMSECV, RMSEP, sinal,\n"
    "                      ruido e sinal/ruido com o contraste de iodo, e faz a regressao por postos do RMSECV\n"
    "  --iodo-adulterantes CSV letra,iodo dos adulterantes (ex.: S,130)\n"
    "  --comparar A B      compara duas tabela_pares.csv (ex.: duas faixas) par a par: Wilcoxon com p ajustado por Holm\n"
    "                      sobre RMSECV, RMSEP, R2cv e sinal/ruido, e grava fig_comparar_rmsecv em Graficos/ (de --saida,\n"
    "                      ou da pasta da tabela B); nao roda modelo (PASTA_DADOS nao e' usada)\n"
    "  Figuras: cada rodada grava em <saida>/Graficos/ o resumo dos pares (R2cv x R2 do teste, erro por par com IC,\n"
    "           erro x sinal/ruido, VIP medio; com --iodo-*, iodo x sinal e ruido). Formato e dpi: os do --config.\n"
    "  --idioma            pt ou en (padrao: o idioma do programa)\n")

_USO_EN = (
    "Usage: guaraci pares DATA_FOLDER [--saida FOLDER] [--config CONFIG.yaml]\n"
    "                    [--iodo-especies CSV --iodo-adulterantes CSV] [--idioma pt|en]\n"
    "  DATA_FOLDER         folder with one subfolder per species; in .dx files the content comes from the name\n"
    "                      (`..._AD-<letter>-<content>%_T<n>.dx`) and the pure spectrum is the file without `AD-`\n"
    "  --saida             results folder (default: pair_results); writes tabela_pares.csv and one folder per pair\n"
    "  --config            base config.yaml (range, preprocessing, validation...); without it, the program defaults\n"
    "  --iodo-especies     CSV species,iodine: correlates (Spearman, Holm-adjusted p) LOD, RMSECV, RMSEP, signal, noise\n"
    "                      and signal-to-noise with the iodine contrast, and fits the rank regression of the RMSECV\n"
    "  --iodo-adulterantes CSV letter,iodine of the adulterants (e.g. S,130)\n"
    "  --comparar A B      compares two tabela_pares.csv (e.g. two ranges) pair by pair: Wilcoxon with Holm-adjusted p\n"
    "                      over RMSECV, RMSEP, R2cv and signal-to-noise, and writes fig_comparar_rmsecv in Figures/ (of\n"
    "                      --saida, or of table B's folder); fits no model (DATA_FOLDER is not used)\n"
    "  Figures: each run writes the pair summary in <saida>/Figures/ (R2cv x test R2, error per pair with CI,\n"
    "           error x signal-to-noise, mean VIP; with --iodo-*, iodine x signal and noise). Format and dpi: --config.\n"
    "  --idioma            pt or en (default: the program language)\n")


def executar(argv: Optional[Sequence[str]] = None) -> int:
    """Roda `guaraci pares`. Devolve o codigo de saida (0 ok, 1 algum par falhou, 2 uso/entrada ruim)."""
    import argparse
    import sys

    from guaraci import erros_entrada as _erros
    from guaraci.config import nome_pasta
    args_l = list(sys.argv[1:] if argv is None else argv)
    lang = _erros.idioma(args_l)
    ap = argparse.ArgumentParser(prog="guaraci pares", add_help=False, exit_on_error=False)
    ap.add_argument("pasta_dados", nargs="?")
    ap.add_argument("--saida", default=None)
    ap.add_argument("--config")
    ap.add_argument("--iodo-especies", dest="iodo_especies")
    ap.add_argument("--iodo-adulterantes", dest="iodo_adulterantes")
    ap.add_argument("--idioma", default=None)
    ap.add_argument("--comparar", nargs=2, metavar=("TABELA_A", "TABELA_B"))
    ap.add_argument("--ajuda", "--help", "-h", action="store_true", dest="ajuda")
    uso = _USO_EN if lang == "en" else USO
    erro = "Error" if lang == "en" else "Erro"
    try:
        a = ap.parse_args(args_l)
    except (argparse.ArgumentError, SystemExit) as e:
        print(f"{erro}: {e}\n\n{uso}", file=sys.stderr)
        return 2
    if a.ajuda:
        print(uso)
        return 0
    if a.idioma:
        # o pipeline (pastas, figuras, relatorios) le o idioma do ambiente; --idioma vale para a rodada toda
        os.environ["GUARACI_IDIOMA"] = "en" if lang == "en" else "pt"
    if a.comparar:
        try:
            tab_a, tab_b = _ler_tabela(a.comparar[0]), _ler_tabela(a.comparar[1])
            comp = comparar_rodadas(tab_a, tab_b)
        except (OSError, csv.Error) as e:
            print(f"{erro}: {e}", file=sys.stderr)
            return 2
        try:
            from guaraci.figuras_pares import figura_comparar
            rot = tuple(os.path.basename(os.path.dirname(os.path.abspath(c))) or c for c in a.comparar)
            fig = figura_comparar(tab_a, tab_b, a.saida or os.path.dirname(os.path.abspath(a.comparar[1])),
                                  (str(rot[0]), str(rot[1])))
            if fig:
                print(("Figure: " if lang == "en" else "Figura: ") + fig)
        except Exception as e:  # noqa: BLE001 -- a figura nao derruba a comparacao
            print(f"[AVISO] figura da comparacao nao gerada: {e}", file=sys.stderr)
        for c in comp:
            print(f"[COMPARAR] {c['coluna']}: mediana A={c['mediana_a']:.4g} B={c['mediana_b']:.4g} "
                  f"dif(B-A)={c['mediana_dif']:.4g} Wilcoxon p={c['p']:.4f} p(Holm)={c['p_holm']:.4f} n={c['n']} {c['aviso']}")
        return 0
    if not a.pasta_dados:
        print(f"{erro}: " + ("inform the data folder." if lang == "en" else "informe a pasta de dados.") + f"\n\n{uso}", file=sys.stderr)
        return 2
    if not os.path.isdir(a.pasta_dados):
        print(f"{erro}: " + _erros.pasta_de_dados_ausente(a.pasta_dados, lang), file=sys.stderr)
        return 2
    if bool(a.iodo_especies) != bool(a.iodo_adulterantes):
        print(f"{erro}: " + ("use --iodo-especies and --iodo-adulterantes together." if lang == "en"
                             else "use --iodo-especies e --iodo-adulterantes juntos."), file=sys.stderr)
        return 2
    base = None
    try:
        if a.config:
            from guaraci.config_io import load_config
            base = load_config(a.config)
        saida = a.saida or nome_pasta("resultados_pares", lang)
        linhas = rodar_pares(a.pasta_dados, saida, base)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"{erro}: {e}", file=sys.stderr)
        return 2
    for r in linhas:
        resto = (f"erro: {r['erro']}" if r.get("erro")
                 else f"LOD={r.get('lod') or '-'}  RMSECV={r.get('rmsecv') or '-'}  LVs={r.get('n_lv') or '-'}")
        print(f"  {r['especie']} + {r['adulterante']}: {resto}")
    print(("Table: " if lang == "en" else "Tabela: ") + os.path.join(saida, "tabela_pares.csv"))
    if a.iodo_especies and a.iodo_adulterantes:
        try:
            c = correlacao_lod_iodo(linhas, _ler_mapa(a.iodo_especies), _ler_mapa(a.iodo_adulterantes))
        except (ValueError, OSError, KeyError) as e:
            print(f"{erro}: {e}", file=sys.stderr)
            return 2
        print(f"[IODO] Spearman LOD x |delta iodo|: rho={c['rho']:.3f} p={c['p']:.4f} n={c['n']} "
              f"(fora: {c['fora']}) {c['aviso']}")
        try:
            mi, ma = _ler_mapa(a.iodo_especies), _ler_mapa(a.iodo_adulterantes)
            for c2 in correlacoes_iodo(linhas, mi, ma):
                print(f"[IODO] Spearman {c2['coluna']} x |delta iodo|: rho={c2['rho']:.3f} p={c2['p']:.4f} "
                      f"p(Holm)={c2['p_holm']:.4f} n={c2['n']} {c2['aviso']}")
            from guaraci.figuras_pares import fig_iodo
            fig_iodo(linhas, mi, ma, saida, base)
            rp = regressao_por_postos(linhas, mi, ma)
            print(f"[IODO] Regressao por postos do RMSECV: coef(delta iodo)={rp['coef_delta_iodo']:.3f} "
                  f"coef(ruido)={rp['coef_ruido']:.3f} R2={rp['r2']:.3f} n={rp['n']} {rp['aviso']}")
        except (ValueError, OSError, KeyError) as e:
            print(f"{erro}: {e}", file=sys.stderr)
            return 2
    return 1 if any(r["erro"] for r in linhas) else 0


main = executar


if __name__ == "__main__":
    raise SystemExit(executar())
