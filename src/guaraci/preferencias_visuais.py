"""preferencias_visuais.py — Preferencias visuais persistentes do usuario
(paleta/fonte/grid/alpha), compartilhadas entre a CLI e o app web.

Extraido de `guaraci.py` (`_carregar_visual_cfg`/`_salvar_visual_cfg`) para
que as DUAS interfaces leiam e gravem o MESMO arquivo, em vez de a web ter um
estado de cor proprio em paralelo: a paleta escolhida na CLI aparece
selecionada no app e vice-versa.

Sem dependencia de `rich` nem de `streamlit` — o app Streamlit importa isto
sem arrastar a CLI inteira (guaraci.py tem ~5 mil linhas e depende de rich).
Falha de escrita LANCA `OSError`: quem chama decide como avisar (a CLI
imprime no console, a web usa `st.warning`) — nunca um "salvo" silencioso que
nao aconteceu, que foi exatamente o bug corrigido em 2026-08-16.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

__all__ = ["USER_DIR", "VISUAL_PATH", "load_visual_config", "save_visual_config", "ATIVAS", "aplicar_explicitas"]

USER_DIR = Path.home() / ".guaraci"
VISUAL_PATH = USER_DIR / "visual_config.json"


def load_visual_config(caminho: Optional[Path] = None) -> Dict[str, Any]:
    """Preferencias visuais gravadas, ou {} se o arquivo nao existe/esta
    corrompido — configuracao cosmetica nunca impede uma analise de rodar.

    `caminho` (default `VISUAL_PATH`) existe para o chamador poder apontar
    para outro arquivo em teste, sem tocar no estado real do usuario.
    """
    alvo = caminho if caminho is not None else VISUAL_PATH
    try:
        return (json.loads(alvo.read_text(encoding="utf-8"))
                if alvo.exists() else {})
    except (OSError, json.JSONDecodeError):
        return {}


def save_visual_config(d: Dict[str, Any],
                       caminho: Optional[Path] = None) -> None:
    """Grava as preferencias. Propaga `OSError` para o chamador avisar."""
    alvo = caminho if caminho is not None else VISUAL_PATH
    alvo.parent.mkdir(parents=True, exist_ok=True)
    alvo.write_text(json.dumps(d, ensure_ascii=False, indent=2),
                    encoding="utf-8")


#: Ligada pela CLI (`guaraci.main`): so' a linha de comando e o menu leem `~/.guaraci`; a API (`import guaraci`) e os
#: testes nao dependem de preferencia nenhuma do computador de quem roda.
ATIVAS = False


def aplicar_explicitas(vcfg: Optional[Dict[str, Any]] = None) -> None:
    """Aplica as preferencias que o usuario GRAVOU na tela Visualizacao (paleta, tamanho da fonte, grade,
    transparencia dos pontos), e so' elas: uma chave ausente nao mexe em nada, entao quem nunca mexeu na tela tem
    as figuras de sempre. Vale para toda rota que desenha figura (pares, monitorar, ANOVA, VIP...), nao so' para a
    rodada principal. Chamada depois do padrao das figuras (`figuras.setup_matplotlib`), senao este o desfaz.
    Preferencia cosmetica nunca derruba uma analise: qualquer erro aqui e' ignorado."""
    if not ATIVAS:
        return
    try:
        v = load_visual_config() if vcfg is None else vcfg
        if not v:
            return
        import matplotlib.pyplot as plt

        from guaraci.cli_assistente import FONT_PRESETS, apply_palette
        if "paleta" in v:
            apply_palette(str(v["paleta"]))
        if v.get("tamanho_fonte") in FONT_PRESETS:
            for k, x in FONT_PRESETS[v["tamanho_fonte"]].items():
                plt.rcParams[k] = x  # type: ignore[index]  # chaves de FONT_PRESETS sao rcParams validos
        if "grid_major" in v:
            plt.rcParams["axes.grid"] = bool(v["grid_major"])
            if v["grid_major"]:
                plt.rcParams["grid.linestyle"] = v.get("grid_style", "dotted")
                try:
                    a = float(v.get("grid_alpha", 0.4))
                except (TypeError, ValueError):
                    a = 0.4
                plt.rcParams["grid.alpha"] = a if 0.0 < a <= 1.0 else 0.4
        if "alpha_pontos" in v:
            from guaraci.paleta_cores import ALPHA_PONTOS_PRESETS, set_point_alpha
            set_point_alpha(ALPHA_PONTOS_PRESETS.get(str(v["alpha_pontos"]), None))
    except Exception:  # noqa: BLE001 -- cosmetico: nunca impede a analise
        return
