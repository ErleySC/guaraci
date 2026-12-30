"""Cria, a partir de `guaraci exemplo quantificar`, dois conjuntos em que o GUARACI NAO deve entregar LOD/LOQ.

    python cenarios_sem_numero.py GUARACI_Exemplo/quantificar

Grava na pasta `cenarios/`: ruido.yaml (espectro sem relacao com o teor) e sem_replicas.yaml (cada leitura vira
uma amostra). Rode cada um com `guaraci run`. Os dados sao sinteticos."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

origem = Path(sys.argv[1] if len(sys.argv) > 1 else "GUARACI_Exemplo/quantificar").resolve()
saida = Path("cenarios").resolve()
saida.mkdir(exist_ok=True)
dados = pd.read_csv(origem / "dados.csv")
cfg = yaml.safe_load((origem / "config.yaml").read_text(encoding="utf-8"))
eixo = dados.columns[3:]

ruido = dados.copy()
ruido[eixo] = dados[eixo].mean().values + np.random.default_rng(1).normal(0, 0.01, (len(dados), len(eixo)))
sem_replicas = dados.copy()
sem_replicas["lote"] = [f"a{i}" for i in range(len(dados))]

for nome, tabela in (("ruido", ruido), ("sem_replicas", sem_replicas)):
    tabela.to_csv(saida / f"{nome}.csv", index=False)
    cfg.update(arquivo_csv=str(saida / f"{nome}.csv"), pasta_saida=str(saida / f"resultados_{nome}"))
    (saida / f"{nome}.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    print(f"criado: cenarios/{nome}.yaml")
