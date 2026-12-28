# -*- coding: utf-8 -*-
"""Predicao em amostras desconhecidas a partir de um modelo salvo (.joblib).

Modulo PURO (numpy/pandas apenas) extraido de app_quimiometria.py para que
o app web e o CLI (guaraci.py) usem exatamente a mesma logica cientifica --
mesmo padrao de extracao da Fase H (chemometric_stats.py, dados_io.py etc.):
mover codigo coeso + reexportar por nome, nunca duplicar.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from guaraci.faixa_bruta import motivos_fora_da_faixa
from guaraci.chemometric_stats import (
    applicability_domain_new_samples,
    combined_distance,
    sem_ruido_numerico,
    faixa_decisao as _faixa_decisao,
)
from guaraci.classificadores import ddsimca_alpha_sustentado
from guaraci.conformal import conformal_prediction_set
from guaraci.config import __version__ as _guaraci_version
from guaraci.eixo_espectral import (COBERTURA_EIXO_MINIMA,
                                    EixoForaDoModeloError,
                                    exigir_cobertura_do_eixo)
from guaraci.identificacao import (
    CoverageStatus,
    IdentificationResult,
    combine_alpha_bonferroni,
    identify_sample,
)

log = logging.getLogger(__name__)

_CHAVES_PACOTE_REQUERIDAS = {
    "preprocessador", "pls_final", "label_binarizer", "wavenumbers"}
# Chaves OPCIONAIS do Dominio de Aplicabilidade (AD, PCA exploratorio) --
# pacotes salvos por versoes antigas do pipeline nao tem essas chaves, e a
# predicao continua funcionando normalmente (so' sem as colunas AD_*).
_CHAVES_AD = {"pca", "ad_var_t", "ad_h0", "ad_q0", "ad_Nh", "ad_Nq", "ad_f_crit"}

__all__ = [
    "NOTA_CONFIANCA_RELATIVA",
    "NOTA_CONFIANCA_RELATIVA_EN",
    "SecurityError",
    "ModeloNaoAssinadoError",
    "EixoForaDoModeloError",
    "generate_manifest",
    "save_manifest",
    "assinar_modelo",
    "load_model",
    "validate_model_package",
    "load_prediction_csv",
    "predict_samples",
    "anexar_metadados",
    "QuantificationResult",
    "PurityResult",
    "detect_purity",
    "BlindPredictionResult",
    "quantify_sample",
    "predict_blind",
    "anexar_colunas_fluxo_cego",
    "carregar_pasta_predicao",
    "quantificar_por_classe",
    "resumir_erro_herdado",
]


class SecurityError(Exception):
    """Operacao bloqueada por falta de confirmacao explicita de confianca,
    ou por falha de integridade detectada (arquivo alterado apos o manifesto
    ter sido gerado). Ver SECURITY.md."""


class ModeloNaoAssinadoError(SecurityError):
    """O modelo nao traz manifesto assinado por ESTA instalacao (ausente,
    ilegivel, sem sha256/assinatura, ou assinatura de outra chave). O
    usuario pode liberar com `assinar_modelo` se conferiu a origem --
    diferente de falha de integridade (hash divergente), que nunca e'
    oferecida para assinatura."""


# =========================================================================
#  Assinatura local do manifesto
# =========================================================================
# O manifesto SHA-256 sozinho e' so' verificacao de INTEGRIDADE: quem
# adultera o .joblib pode adulterar tambem o manifesto (mesmo diretorio).
# Para AUTENTICAR a origem, o manifesto carrega um HMAC-SHA256 do hash com
# uma chave secreta LOCAL (nunca sai da maquina). Um modelo so' carrega se
# foi assinado por esta instalacao -- ou se o usuario, depois de conferir a
# origem, o assina de forma explicita com `assinar_modelo`.
_CAMPO_ASSINATURA = "assinatura_hmac_sha256"


def _caminho_chave_local() -> Path:
    env = os.environ.get("GUARACI_MODEL_KEY_FILE", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".guaraci" / "model_signing.key"


def _chave_local(*, criar: bool) -> Optional[bytes]:
    """Chave secreta local de assinatura. `criar=False` nunca cria (usada
    na verificacao: sem chave = nenhum modelo foi assinado aqui)."""
    caminho = _caminho_chave_local()
    try:
        if caminho.is_file():
            return bytes.fromhex(caminho.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    if not criar:
        return None
    try:
        caminho.parent.mkdir(parents=True, exist_ok=True)
        chave = secrets.token_bytes(32)
        # A1-07: o arquivo NASCE com 0o600 (nunca existe legivel por outros,
        # nem por um instante, como no antigo write_text + chmod); O_EXCL
        # recusa sobrescrever uma chave criada no meio do caminho. No Windows
        # o modo so' controla "somente leitura" e a pasta do usuario ja'
        # restringe o acesso.
        fd = os.open(caminho, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(chave.hex())
        return chave
    except OSError:
        return None


def _assinar_hash(sha256_hex: str, chave: bytes) -> str:
    return hmac.new(chave, sha256_hex.encode("ascii"), hashlib.sha256).hexdigest()


# =========================================================================
#  Manifesto de proveniencia/integridade
# =========================================================================
def generate_manifest(caminho_joblib: str, pkg: Dict[str, Any]) -> Dict[str, Any]:
    """Monta o manifesto de proveniencia de um pacote de modelo ja salvo em
    disco. Resolve seguranca (hash p/ detectar arquivo trocado/corrompido)
    E reprodutibilidade (versoes exatas de biblioteca) na mesma estrutura.
    """
    import sklearn
    sha256 = hashlib.sha256(Path(caminho_joblib).read_bytes()).hexdigest()
    return {
        "guaraci_version": _guaraci_version,
        "sklearn_version": sklearn.__version__,
        "numpy_version":   np.__version__,
        "python_version":  sys.version.split()[0],
        "sha256":          sha256,
        "gerado_em":       datetime.now(timezone.utc).isoformat(),
        "classes":         [str(c) for c in pkg.get("classes", [])],
        "n_variaveis":     int(len(pkg["wavenumbers"]))
                           if "wavenumbers" in pkg else None,
        # Bloco 8 (2026-08-25): ausente em pacotes de versoes anteriores --
        # tratar ausencia como "high" seria uma afirmacao nao verificavel
        # sobre um modelo antigo, entao o default aqui e' explicitamente
        # "unknown", nao "high".
        "grouping_guarantee": pkg.get("grouping_guarantee", "unknown"),
        # M-03: os parametros que definem o numero reportado, como foram
        # USADOS (inclui os extras que a RAM desligou). Ausente em pacotes
        # anteriores a esta versao.
        "parametros_efetivos": pkg.get("parametros_efetivos"),
        # Passo 57: sem esta marca, uma execucao sintetica (metricas quase
        # sempre perfeitas por construcao) vira template de referencia
        # indistinguivel de dado real. Ausente (False) em pacotes sem a
        # chave -- pacotes anteriores a este passo eram, em sua maioria,
        # de dado real (o proprio motivo de nao terem sido marcados antes).
        "dados_sinteticos": bool(pkg.get("dados_sinteticos", False)),
        # Bloco 9b: resumo de cobertura do ensemble de Identificacao (D5 --
        # a ressalva de nao-validacao tem que aparecer AQUI tambem, nao so'
        # no log/model card). Ausente (None) em pacotes sem o ensemble
        # (versoes anteriores ao Bloco 9b, ou dataset sem adulterante).
        "identification_coverage": _summarize_identification_coverage(pkg),
        # Bloco 9b (fechamento do gap do Detectar): resumo do DD-SIMCA de
        # pureza por especie -- terceiro lugar da MESMA ressalva (D5),
        # agora tambem para o portao de pureza, nao so' o de identificacao.
        "purity_coverage": _summarize_purity_coverage(pkg),
    }


def _summarize_purity_coverage(pkg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resumo do DD-SIMCA de pureza por especie (`detect_purity`) -- `None`
    se o pacote nao tem esses modelos persistidos (versoes anteriores a
    este fechamento do gap do Detectar)."""
    modelos = pkg.get("ddsimca_por_especie")
    if not modelos:
        return None
    n_confiavel = sum(1 for m in modelos.values()
                       if ddsimca_alpha_sustentado(
                           int(m.get("n_grupos_calibracao", 0)),
                           m.get("sens_logo")))
    return {
        "n_especies": len(modelos),
        "n_confiavel": n_confiavel,
        "n_grupos_calibracao_por_especie": {
            esp: int(m.get("n_grupos_calibracao", 0))
            for esp, m in modelos.items()},
    }


def _summarize_identification_coverage(pkg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resumo, por status de cobertura, do ensemble de Identificacao
    (Bloco 9b) -- usado pelo manifesto e pelo model card. `None` se o
    pacote nao tem ensemble (versoes anteriores, ou dataset sem
    adulterante nomeavel).

    CORRIGIDO (achado na revisao com o usuario): a versao anterior tinha
    um UNICO booleano `quantificacao_disponivel` calculado so' de
    `bool(pkg.get("regressao_por_especie"))` -- "existe ALGUM pipeline de
    regressao no pacote", INDEPENDENTE de qualquer combinacao ter
    cobertura validada. Com 0/N combinacoes validadas (o caso comum),
    `quantify_sample` NUNCA roda de fato (gated por `identify_sample`,
    D4) -- mas o manifesto dizia `true`, escondendo exatamente a
    granularidade que o addendum do model card ja expõe por extenso. Quem
    le' o manifesto programaticamente (esse e' o proposito dele) leria
    `true` e trataria como garantido.

    Dois campos agora, nunca um booleano ambiguo so':
      quantificacao_disponivel_com_garantia -- True so' se PELO MENOS UMA
        combinacao validada tiver, para a MESMA especie, um pipeline de
        regressao persistido (a combinacao real que `predict_blind`
        conseguiria de fato quantificar sem bloquear).
      quantificacao_possivel_sem_garantia -- True se existe ALGUM
        pipeline de regressao no pacote, mesmo sem nenhuma combinacao
        validada (o caso "candidato informacional" que o model card ja
        descreve -- a maquinaria existe, so' nao tem garantia estatistica
        por tras da escolha de especie).
    """
    ensemble = pkg.get("identification_ensemble")
    if not ensemble:
        return None
    contagem = {s.value: 0 for s in CoverageStatus}
    for info in ensemble.values():
        status = info.get("cobertura_status")
        chave = status.value if hasattr(status, "value") else str(status)
        contagem[chave] = contagem.get(chave, 0) + 1

    regressao_especies = set(pkg.get("regressao_por_especie") or {})
    especies_validadas = {
        esp for (esp, _adult), info in ensemble.items()
        if info.get("cobertura_status") == CoverageStatus.VALIDATED}
    return {
        "n_combinacoes": len(ensemble),
        "por_status": contagem,
        "quantificacao_disponivel_com_garantia": bool(
            especies_validadas & regressao_especies),
        "quantificacao_possivel_sem_garantia": bool(regressao_especies),
    }


def save_manifest(caminho_joblib: str, pkg: Dict[str, Any]) -> str:
    """Gera e grava `<caminho_joblib>.manifest.json` ao lado do modelo.
    Chamado por pipeline.executar() logo apos joblib.dump(). Retorna o
    caminho do manifesto escrito."""
    manifesto = generate_manifest(caminho_joblib, pkg)
    _assinar_no_manifesto(manifesto)
    caminho_manifesto = caminho_joblib + ".manifest.json"
    with open(caminho_manifesto, "w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2)
    return caminho_manifesto


def _assinar_no_manifesto(manifesto: Dict[str, Any]) -> bool:
    """Acrescenta a assinatura HMAC local ao manifesto. `False` (com aviso)
    se nao ha' chave gravavel -- o modelo ainda salva, mas so' carregara
    depois de `assinar_modelo`."""
    chave = _chave_local(criar=True)
    if chave is None:
        import logging
        logging.getLogger(__name__).warning(
            "Nao foi possivel gravar a chave local de assinatura (%s): o "
            "modelo sera salvo SEM assinatura e load_model o recusara ate "
            "que assinar_modelo() seja executado.", _caminho_chave_local())
        return False
    manifesto[_CAMPO_ASSINATURA] = _assinar_hash(manifesto["sha256"], chave)
    return True


def assinar_modelo(caminho: str) -> str:
    """Assina um `.joblib` de origem externa com a chave local -- decisao
    HUMANA explicita ("conferi a origem deste arquivo"). Reescreve o
    manifesto ao lado com o hash ATUAL do arquivo e a assinatura local.
    Retorna o caminho do manifesto."""
    if not os.path.isfile(caminho):
        raise FileNotFoundError(f"Modelo nao encontrado: {caminho}")
    caminho_manifesto = str(caminho) + ".manifest.json"
    manifesto: Dict[str, Any] = {}
    if os.path.isfile(caminho_manifesto):
        try:
            with open(caminho_manifesto, encoding="utf-8") as f:
                lido = json.load(f)
            if isinstance(lido, dict):
                manifesto = lido
        except (OSError, json.JSONDecodeError):
            manifesto = {}
    manifesto["sha256"] = hashlib.sha256(Path(caminho).read_bytes()).hexdigest()
    manifesto.setdefault("gerado_em", datetime.now(timezone.utc).isoformat())
    manifesto["assinado_manualmente"] = True
    if not _assinar_no_manifesto(manifesto):
        raise OSError(
            f"Nao foi possivel criar a chave local de assinatura em "
            f"{_caminho_chave_local()}.")
    with open(caminho_manifesto, "w", encoding="utf-8") as f:
        json.dump(manifesto, f, ensure_ascii=False, indent=2)
    return caminho_manifesto


def _verificar_manifesto(caminho: str) -> bytes:
    """Fail-closed: levanta SecurityError a menos que o manifesto exista, seja
    legivel, traga `sha256` igual ao do arquivo E uma assinatura HMAC valida
    com a chave local. Roda ANTES de qualquer joblib.load e devolve os BYTES
    conferidos -- quem carrega usa esses bytes, nunca reabre o arquivo (A1-06:
    sem janela para trocar o arquivo entre a conferencia e a carga)."""
    caminho_manifesto = str(caminho) + ".manifest.json"
    como_assinar = (
        " Se voce mesmo treinou ou conferiu a origem deste arquivo, assine-o "
        "com `guaraci.predicao.assinar_modelo(caminho)`; caso contrario nao "
        "o carregue (use o modelo portatil .portatil.json, que nao executa "
        "codigo).")
    if not os.path.isfile(caminho_manifesto):
        raise ModeloNaoAssinadoError(
            f"'{caminho}' nao tem manifesto de integridade "
            f"('{caminho_manifesto}'): carregamento BLOQUEADO antes de "
            "executar o pickle." + como_assinar)
    try:
        with open(caminho_manifesto, encoding="utf-8") as f:
            manifesto = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ModeloNaoAssinadoError(
            f"Manifesto '{caminho_manifesto}' ilegivel ({type(e).__name__}): "
            "carregamento BLOQUEADO." + como_assinar) from e
    if not isinstance(manifesto, dict) or not manifesto.get("sha256"):
        raise ModeloNaoAssinadoError(
            f"Manifesto '{caminho_manifesto}' sem o campo sha256: "
            "carregamento BLOQUEADO." + como_assinar)
    dados = Path(caminho).read_bytes()
    sha_atual = hashlib.sha256(dados).hexdigest()
    if not hmac.compare_digest(str(manifesto["sha256"]), sha_atual):
        raise SecurityError(
            f"Integridade falhou: '{caminho}' nao bate com o hash SHA-256 "
            f"registrado em '{caminho_manifesto}' -- o arquivo foi alterado "
            "desde que o manifesto foi gerado (ou pertence a outro modelo). "
            "Carregamento BLOQUEADO antes de executar o pickle.")
    assinatura = manifesto.get(_CAMPO_ASSINATURA)
    chave = _chave_local(criar=False)
    if not assinatura or chave is None:
        raise ModeloNaoAssinadoError(
            f"'{caminho}' nao foi assinado por esta instalacao (manifesto "
            "sem assinatura local, ou chave local ausente): o hash sozinho "
            "prova integridade, nao origem. Carregamento BLOQUEADO."
            + como_assinar)
    if not hmac.compare_digest(str(assinatura), _assinar_hash(sha_atual, chave)):
        raise ModeloNaoAssinadoError(
            f"Assinatura do manifesto de '{caminho}' invalida para a chave "
            "local: manifesto forjado ou gerado em outra maquina. "
            "Carregamento BLOQUEADO." + como_assinar)
    return dados


def load_model(caminho: str, *, confiar: bool = False) -> Dict[str, Any]:
    """Carrega um pacote de modelo `.joblib` treinado pelo Guaraci.

    AVISO DE SEGURANCA: `.joblib` usa pickle, que EXECUTA CODIGO ARBITRARIO
    contido no arquivo NO MOMENTO DO CARREGAMENTO -- antes de qualquer
    validacao de conteudo ser sequer possivel (`validate_model_package` so'
    roda DEPOIS, tarde demais para impedir a execucao). Carregue apenas
    modelos que voce mesmo treinou ou de origem CONHECIDA e CONFIAVEL.
    Ver SECURITY.md.

    Duas barreiras, ambas antes de `joblib.load`:

    1. `confiar=True` -- confirmacao EXPLICITA da origem (nao existe
       verificacao automatica de "isto e' seguro" para pickle).
    2. Manifesto assinado (fail-closed): `<caminho>.manifest.json` precisa
       existir, ser legivel, trazer `sha256` igual ao do arquivo e uma
       assinatura HMAC valida com a chave LOCAL desta instalacao. Sem isso
       o modelo nao carrega. O hash detecta arquivo trocado/corrompido; a
       assinatura autentica que foi ESTA instalacao (ou o usuario, via
       `assinar_modelo`) quem liberou o arquivo.
    """
    if not confiar:
        raise SecurityError(
            f"Carregar '{caminho}' executa qualquer codigo contido no "
            "arquivo (formato pickle) -- inclusive antes de qualquer "
            "validacao de conteudo. Passe confiar=True somente se voce "
            "confia na origem deste arquivo (voce mesmo treinou, ou fonte "
            "conhecida e verificada). Ver `guaraci manual seguranca`.")

    dados = _verificar_manifesto(str(caminho))

    import io

    import joblib
    try:
        return joblib.load(io.BytesIO(dados))
    except Exception as e:  # noqa: BLE001 -- pickle corrompido/truncado/de
        # formato errado lanca varias classes diferentes (ModuleNotFoundError,
        # UnpicklingError, EOFError, ValueError...) dependendo de COMO esta
        # quebrado -- todas viram a mesma mensagem acionavel aqui, em vez de
        # vazar o erro cru do pickle pro usuario.
        raise ValueError(
            f"'{caminho}' nao pode ser carregado como modelo .joblib -- "
            f"arquivo corrompido, truncado, ou nao e' um .joblib de verdade "
            f"(detalhe tecnico: {type(e).__name__}: {e}). Confirme o caminho "
            "e re-exporte o modelo se necessario.") from e


def validate_model_package(pkg: Dict) -> None:
    """Validacao minima de estrutura do pacote .joblib carregado.

    Nao valida CONTEUDO (nao ha como, com pickle) -- so' confirma que as
    chaves esperadas existem, para dar um erro claro em vez de deixar um
    AttributeError/KeyError confuso estourar mais adiante. Evita tambem
    tentar "usar" um pickle qualquer como se fosse um pacote de modelo.
    """
    if not _CHAVES_PACOTE_REQUERIDAS.issubset(pkg.keys()):
        raise ValueError(
            f"Modelo invalido: esperado as chaves {_CHAVES_PACOTE_REQUERIDAS}, "
            f"encontrado {set(pkg.keys())}")


def load_prediction_csv(caminho_ou_buffer) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Le um CSV de espectros novos (colunas=numeros de onda, sem coluna de
    classe) e separa as colunas numericas (espectro) das colunas de
    metadados (ex.: nome da amostra), se houver.

    Retorna (X, wavenumbers, metadados_df). `metadados_df` pode ter 0
    colunas (nenhuma coluna nao-numerica encontrada).
    """
    import csv as _csv_mod

    from guaraci import tabela_arquivo as _ta
    try:
        from guaraci.csv_robusto import ler_csv
        if isinstance(caminho_ou_buffer, (str, os.PathLike)) and _ta.e_tabela_arquivo(str(caminho_ou_buffer)):
            # Excel ou .mat/.npz/.h5: deteccao automatica da matriz e do eixo (sem Config aqui)
            df = _ta.ler_tabela_arquivo(str(caminho_ou_buffer))
        else:
            df = ler_csv(caminho_ou_buffer)
    except (pd.errors.EmptyDataError, _csv_mod.Error) as e:
        # csv.Error ("Could not determine delimiter") e' o que o sniffer
        # (sep=None, engine="python") de fato lanca pra' um arquivo VAZIO --
        # EmptyDataError so' cobre outros casos de "sem coluna pra' ler".
        raise ValueError(
            "O arquivo CSV esta vazio -- nao ha' nenhuma linha (nem "
            "cabecalho) pra' ler. Confirme que o caminho/upload aponta pro "
            "arquivo certo.") from e
    except pd.errors.ParserError as e:
        raise ValueError(
            f"Nao foi possivel interpretar o arquivo como CSV (detalhe "
            f"tecnico: {e}). Confirme que e' mesmo um CSV de texto (nao "
            "um Excel/binario renomeado) e que as linhas tem o mesmo "
            "numero de colunas.") from e
    if df.empty or len(df.columns) == 0:
        raise ValueError(
            "O CSV nao tem nenhuma coluna de dado -- so' cabecalho, ou "
            "arquivo vazio. Confirme o conteudo do arquivo.")

    # Cabecalho com virgula decimal ("4000,50"): normaliza para ponto (R2-04).
    def _norm(c):
        try:
            float(str(c).strip().replace(",", "."))
            return str(c).strip().replace(",", ".")
        except ValueError:
            return str(c).lstrip("﻿").strip()
    df.columns = [_norm(c) for c in df.columns]

    def _colunas_numericas(frame: pd.DataFrame) -> list:
        cols = []
        for c in frame.columns:
            try:
                float(c)
                cols.append(c)
            except ValueError:
                pass
        return cols

    num_cols = _colunas_numericas(df)
    if not num_cols:
        raise ValueError(
            "Nenhuma coluna com nome numerico (numero de onda) encontrada. "
            "Garanta que os cabecalhos das colunas espectrais sejam numeros "
            "de onda (ex.: 4000.5, 4001.0...).")
    wn = np.array([float(c) for c in num_cols])
    try:
        X = df[num_cols].values.astype(float)
    except ValueError:
        # Valores com decimal "," (padrao BR/Excel PT-BR) -- o proprio CSV
        # de SAIDA do Guaraci usa sep=";", decimal="," (ver _menu_prediction
        # em guaraci.py), entao rejeitar esse formato na ENTRADA seria o
        # pipeline nao aceitar o proprio formato que ele produz (achado de
        # auditoria, 2026-09-01). Cabecalho (numero de onda) ja' e' numerico
        # dos dois jeitos -- so' os VALORES precisam reparse com decimal=",".
        try:
            df_virgula = ler_csv(caminho_ou_buffer, decimal=",")
            df_virgula.columns = [_norm(c) for c in df_virgula.columns]
            X = df_virgula[num_cols].values.astype(float)
            df = df_virgula
        except (pd.errors.EmptyDataError, pd.errors.ParserError,
                _csv_mod.Error, KeyError, ValueError) as e:
            raise ValueError(
                "Nao foi possivel converter os valores espectrais para "
                "numero, nem com ponto nem com virgula decimal (padrao "
                "BR/Excel). Confirme o formato numerico do arquivo.") from e
    # R2-11: NaN/Inf na predicao dava "array must not contain infs or NaNs" sem
    # dizer qual amostra.
    ruins = ~np.isfinite(X).all(axis=1)
    if ruins.any():
        linhas = ", ".join(str(int(i) + 2) for i in np.where(ruins)[0][:8])
        raise ValueError(
            f"{int(ruins.sum())} amostra(s) com valor vazio ou infinito no espectro "
            f"(linhas {linhas}{' ...' if ruins.sum() > 8 else ''} do arquivo). "
            "Complete ou remova essas linhas.")
    meta_df = df.drop(columns=num_cols, errors="ignore")
    return X, wn, meta_df


_EXTENSOES_FOTO = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def load_prediction_photos(pkg: Dict, caminho: str, *, ingles: bool = False
                           ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Fotos novas (um arquivo ou uma pasta, com subpastas) para um modelo do modo imagem.

    Aplica o MESMO recorte, cartao de referencia e segmentacao gravados no modelo e devolve
    (X, eixo, metadados), como `load_prediction_csv`. Foto ilegivel interrompe com o nome dela
    (nunca e' pulada em silencio); problema de cartao ou segmentacao vai na coluna de aviso."""
    from guaraci.dados_imagem import _NOMES_FEATURES_COR, _NOMES_FEATURES_TEXTURA, extrair_features_foto, load_image_file
    from guaraci.dados_imagem import fotos_em_formato_nao_lido

    def t(pt: str, en: str) -> str:
        return en if ingles else pt

    params = pkg.get("imagem")
    if not params:
        raise ValueError(t("Este modelo nao foi treinado com fotos: informe um CSV de espectros.",
                           "This model was not trained on photos: give a spectra CSV."))
    if os.path.isdir(caminho):
        arquivos = sorted(os.path.join(d, a) for d, _s, nomes in os.walk(caminho) for a in nomes
                          if a.lower().endswith(_EXTENSOES_FOTO))
        fora = fotos_em_formato_nao_lido(caminho)
        if fora:
            raise ValueError(t(f"{len(fora)} foto(s) em formato nao lido (ex.: {fora[0]}): converta para JPG ou PNG.",
                               f"{len(fora)} photo(s) in an unsupported format (e.g. {fora[0]}): convert to JPG or PNG."))
    else:
        arquivos = [caminho] if os.path.isfile(caminho) else []
    if not arquivos:
        raise ValueError(t(f"Nenhuma foto ({', '.join(_EXTENSOES_FOTO)}) em '{caminho}'.",
                           f"No photo ({', '.join(_EXTENSOES_FOTO)}) in '{caminho}'."))
    nomes_features = list(_NOMES_FEATURES_COR)
    if params.get("incluir_textura"):
        nomes_features += list(_NOMES_FEATURES_TEXTURA)
    linhas, avisos = [], []
    for arq in arquivos:
        try:
            feats, info = extrair_features_foto(load_image_file(arq), **params)
            linhas.append([feats[n] for n in nomes_features])
        except KeyError as e:
            raise ValueError(t("O modelo usa textura: instale scikit-image.",
                               "The model uses texture: install scikit-image.")) from e
        except (OSError, ValueError) as e:
            raise ValueError(f"{os.path.basename(arq)}: {e}") from e
        av = []
        if "motivo" in info.get("segmentacao", {}):
            av.append(t("objeto nao separado do fundo: foto inteira usada",
                        "object not separated from background: whole photo used"))
        ref = info.get("referencia", {})
        if ref.get("saturado"):
            av.append(t("cartao estourado: luz nao corrigida", "reference card clipped: light not corrected"))
        if ref.get("cv", 0.0) > 0.15:
            av.append(t("cartao nao uniforme (sombra, reflexo ou fora do lugar)",
                        "reference card not uniform (shadow, glare or out of place)"))
        avisos.append("; ".join(av))
    X = np.array(linhas, dtype=float)
    meta = pd.DataFrame({t("arquivo", "file"): [os.path.relpath(a, caminho) if os.path.isdir(caminho)
                                                else os.path.basename(a) for a in arquivos],
                         t("aviso_foto", "photo_warning"): avisos})
    return X, np.arange(X.shape[1], dtype=float), meta


def anexar_metadados(meta_df: pd.DataFrame, df_res: pd.DataFrame) -> pd.DataFrame:
    """Coloca as colunas nao espectrais do CSV do usuario (ex.: `amostra`) na
    frente do resultado. Coluna do usuario com o MESMO nome de uma coluna do
    resultado ganha o sufixo `_arquivo` (R2-01: duas colunas `amostra` faziam a
    tela de resultados estourar KeyError)."""
    meta = meta_df.reset_index(drop=True).copy()
    usados = set(map(str, df_res.columns))
    meta.columns = [f"{c}_arquivo" if str(c) in usados else c for c in meta.columns]
    return pd.concat([meta, df_res.reset_index(drop=True)], axis=1)


def _interpolate_to_reference(pkg: Dict, X_new_raw: np.ndarray,
                              wn_new: np.ndarray) -> np.ndarray:
    """Interpola espectros novos para o eixo de numero de onda do TREINO
    (faixa `wn_min`/`wn_max` usada na calibracao). Extraida de
    `predict_samples` (Bloco 9b) para ser reaproveitada tambem por
    `predict_blind` -- a quantificacao por especie precisa do espectro
    interpolado em RAW (antes do preprocessador de classificacao), nao do
    `X_proc` que `predict_samples` calcula para o modelo PLS-DA.
    """
    wn_train = np.asarray(pkg["wavenumbers"], dtype=float)
    wn_min   = float(pkg.get("wn_min", wn_train.min()))
    wn_max   = float(pkg.get("wn_max", wn_train.max()))
    mask_ref = (wn_train >= wn_min) & (wn_train <= wn_max)
    wn_ref   = wn_train[mask_ref]

    # M-06: recusa extrapolacao silenciosa (np.interp repete a borda).
    exigir_cobertura_do_eixo(
        wn_ref, wn_new, float(pkg.get("cobertura_eixo_minima",
                                      COBERTURA_EIXO_MINIMA)))

    X_interp = np.zeros((X_new_raw.shape[0], len(wn_ref)))
    wn_new_f = np.asarray(wn_new, dtype=float)
    # np.interp exige eixo CRESCENTE e nao ordena sozinho. Um .dx de terceiro
    # gravado em ordem decrescente (convencao comum em FTIR) produziria aqui
    # um espectro reamostrado errado -- e, como nada estoura, a PREDICAO sairia
    # errada em silencio. Este e' o caminho "aplicar modelo a amostra nova":
    # e' exatamente onde um resultado errado sem aviso e' mais grave.
    ordem = np.argsort(wn_new_f)
    wn_new_f = wn_new_f[ordem]
    for i in range(X_new_raw.shape[0]):
        X_interp[i] = np.interp(wn_ref, wn_new_f,
                                X_new_raw[i].astype(float)[ordem])
    # Mesma exclusao de faixas e normalizacao por espectro do treino (pacotes antigos nao tem as chaves).
    from guaraci.preprocessamento import aplicar_no_eixo_do_modelo
    X_interp, _ = aplicar_no_eixo_do_modelo(
        X_interp, wn_ref, pkg.get("faixas_excluir") or [],
        pkg.get("normalizacao", "nenhuma"), pkg.get("ims_rip_janela"))
    return X_interp


def _saturacao_nova_do_lote(pkg: Dict, X_new_raw: np.ndarray, wn_new: Optional[np.ndarray]):
    """(fracao, saturado?) do lote novo; None quando o pacote nao traz o teto."""
    from guaraci.saturacao import sinalizar_saturacao_nova
    return sinalizar_saturacao_nova(pkg, np.asarray(X_new_raw, dtype=float), np.asarray(wn_new, dtype=float))


def predict_samples(pkg: Dict, X_new_raw: np.ndarray,
                       wn_new: Optional[np.ndarray]) -> pd.DataFrame:
    """Aplica o pacote de modelo salvo a espectros novos.

    Interpola para o eixo de referencia do treino, aplica o pre-processador
    ajustado, calcula classe predita (scores PLS softmax-normalizados),
    e dois diagnosticos complementares de "esta amostra e' confiavel?":

    - T2/Q no espaco PLS (colunas T2/Q/aceito): mede o quanto a amostra se
      afasta do que o MODELO DE CLASSIFICACAO capturou -- ja existia.
    - Dominio de Aplicabilidade no espaco PCA (colunas AD_*, Jaworska et
      al. 2005): mede o quanto a amostra e' um espectro atipico frente ao
      dataset de calibracao em geral, INDEPENDENTE da classe -- reaproveita
      `chemometric_stats.applicability_domain_new_samples` com os
      artefatos leves salvos no pacote (`pca`, `ad_var_t`, `ad_h0`, `ad_q0`,
      `ad_Nh`, `ad_Nq`, `ad_f_crit` -- distancia combinada do DD-SIMCA desde
      a correcao do achado A3, auditoria 2026-08-07). So' aparece se o
      pacote foi salvo por uma versao do pipeline que exporta esses campos
      (opcional, retrocompativel).

    Retorna um DataFrame com o diagnostico por amostra.
    """
    preproc = pkg["preprocessador"]
    pls     = pkg["pls_final"]
    lb      = pkg["label_binarizer"]
    if wn_new is None:
        raise ValueError("wn_new nao pode ser None")
    # R2-13: eixo com tamanho diferente do numero de colunas era aceito em
    # silencio (interpolacao desalinhada).
    if np.asarray(X_new_raw).ndim != 2 or np.asarray(X_new_raw).shape[1] != len(np.asarray(wn_new)):
        raise ValueError(
            f"O eixo espectral tem {len(np.asarray(wn_new))} valores, mas os espectros "
            f"tem {np.asarray(X_new_raw).shape[-1]} colunas: cada coluna precisa do seu "
            f"numero de onda.")

    if not pkg.get("pls_q_centrado"):
        raise ValueError(
            "Pacote de modelo salvo por uma versao anterior a' correcao do limite de Q-residuos "
            "(sem a marca 'pls_q_centrado'): o limite de aceitacao dele vem do ajuste sobre os "
            "proprios dados de treino e nao e' comparavel com o dos modelos atuais. "
            "Retreine o modelo com a versao atual do programa; nada foi predito.")

    # Mesma conversao de sinal bruto do treino (T/R/Kubelka-Munk/feixe simples); pacote antigo: nada muda.
    from guaraci.conversao_sinal import converter_pelo_pacote
    X_new_raw = converter_pelo_pacote(pkg, X_new_raw, wn_new)
    X_interp = _interpolate_to_reference(pkg, X_new_raw, wn_new)

    # Aplica o pre-processamento do treino
    X_proc = preproc.transform(X_interp)

    # Scores PLS (aplica a centragem interna do modelo)
    T_new  = np.asarray(pls.transform(X_proc), dtype=float)
    P      = np.asarray(pls.x_loadings_, dtype=float)   # (p, k)
    P_T    = P.T                                          # (k, p)

    # Hotelling T2 -- mesma formula do pipeline (escalado pela variancia de treino)
    T_train = np.asarray(pls.x_scores_, dtype=float)
    var_t   = T_train.var(axis=0, ddof=1)
    var_t[var_t == 0] = 1.0
    T2_new  = np.sum((T_new ** 2) / var_t, axis=1)

    # Q-residuos -- mesma convencao do pipeline: o Q de treino foi calibrado com
    # X centrado pela media do PLS (marca `pls_q_centrado`, exigida no inicio),
    # entao a amostra nova e' centrada igual.
    X_rec  = T_new @ P_T                                  # (n_new, p)
    if hasattr(pls, "_x_mean"):
        X_q = X_proc - np.asarray(pls._x_mean, dtype=float)  # noqa: SLF001
    else:
        X_q = X_proc
    Q_new  = sem_ruido_numerico(np.sum((X_q - X_rec) ** 2, axis=1), X_q)

    # Treino de UMA unica classe: o PLS-DA e' degenerado (T2 sempre zero); o pipeline calibrou T2/Q na PCA.
    espaco = pkg.get("t2q_pca")
    if espaco is not None:
        media = np.asarray(espaco["media"], dtype=float)
        cargas = np.asarray(espaco["cargas"], dtype=float)
        var_t = np.asarray(espaco["var_t"], dtype=float)
        T_pc = (X_proc - media) @ cargas.T
        T2_new = np.sum((T_pc ** 2) / var_t, axis=1)
        Q_new = sem_ruido_numerico(np.sum((X_proc - media - T_pc @ cargas) ** 2, axis=1), X_proc - media)

    # UCL do pacote (gerado pelo pipeline v25+). O T2 tem fallback legitimo
    # -- e' derivavel dos scores de TREINO, que viajam dentro do modelo.
    t2_ucl = float(pkg.get("t2_ucl", np.percentile(
        np.sum((T_train ** 2) / var_t, axis=1), 95)))
    # O Q, nao: o fallback anterior era `percentile(Q_new, 99) * 1.5`, isto
    # e', o limite de aceitacao calculado a partir das PROPRIAS amostras que
    # estavam sendo julgadas. Um lote inteiro fora do dominio elevava o
    # limite junto e era aceito -- circular, e sem nenhum aviso. Nao ha'
    # substituto honesto para um limite que precisa vir do treino: se o
    # pacote nao traz `q_ucl`, o certo e' recusar, nao inventar.
    if "q_ucl" not in pkg:
        raise ValueError(
            "Pacote de modelo sem 'q_ucl' (limite de Q-residuos derivado do "
            "conjunto de TREINO). Modelos exportados por versoes anteriores "
            "a v25 nao o incluem. Retreine o modelo com a versao atual do "
            "pipeline -- estimar esse limite a partir das amostras que estao "
            "sendo julgadas daria um criterio circular.")
    q_ucl = float(pkg["q_ucl"])

    # Classe predita via scores PLS softmax-normalizados
    Y_soft  = np.asarray(pls.predict(X_proc), dtype=float)
    Y_clip  = np.clip(Y_soft, 0.0, 1.0)
    totais  = Y_clip.sum(axis=1, keepdims=True)
    totais[totais < 1e-12] = 1.0
    Y_norm  = Y_clip / totais

    classes    = list(lb.classes_)
    idx_pred   = Y_norm.argmax(axis=1)
    classe_pred = [classes[i] if i < len(classes) else "?" for i in idx_pred]
    confianca  = Y_norm.max(axis=1)

    n = X_new_raw.shape[0]
    resultado = pd.DataFrame({
        "amostra":    [f"S{i+1:03d}" for i in range(n)],
        "classe_pred": classe_pred,
        "confianca_%": np.round(confianca * 100, 1),
        "confianca_nota": NOTA_CONFIANCA_RELATIVA,
        "T2":          np.round(T2_new, 3),
        "T2_ucl":      round(t2_ucl, 3),
        "Q":           np.round(Q_new, 6),
        "Q_ucl":       round(q_ucl, 6),
        "T2_ok":       T2_new <= t2_ucl,
        "Q_ok":        Q_new  <= q_ucl,
    })

    # Decisao de aceitacao: distancia combinada f=(T2/h0)*Nh+(Q/q0)*Nq <=
    # chi2(1-alpha, Nh+Nq) -- Eq. 3-4 de Kucheryavskiy, Rodionova &
    # Pomerantsev (2024), J. Chemometrics 38(7):e3556.
    #
    # A versao anterior usava a regra RETANGULAR (T2_ok E Q_ok), com alpha
    # independente em cada eixo: alpha conjunto efetivo ~0,0975 em vez de
    # 0,05. E' a mesma regra ja corrigida no DD-SIMCA (2026-08-08) e no
    # dominio de aplicabilidade (achado A3, 2026-08-07) -- ficou aqui porque
    # esta e' uma quarta copia da mesma decisao, em outro modulo. As colunas
    # T2_ok/Q_ok seguem expostas como DIAGNOSTICO por eixo (util para saber
    # QUAL das duas distancias disparou), nunca como criterio.
    #
    # Pacotes salvos antes de 2026-08-17 nao trazem pls_h0/q0/Nh/Nq: nesse
    # caso cai na regra por eixo e diz isso na coluna `criterio`, em vez de
    # aplicar em silencio um alpha diferente do declarado.
    _chaves_comb = {"pls_h0", "pls_q0", "pls_Nh", "pls_Nq", "pls_f_crit"}
    if _chaves_comb.issubset(pkg.keys()):
        f_new = combined_distance(T2_new, Q_new, float(pkg["pls_h0"]),
                                    float(pkg["pls_q0"]), float(pkg["pls_Nh"]),
                                    float(pkg["pls_Nq"]))
        f_crit = float(pkg["pls_f_crit"])
        resultado["f"] = np.round(f_new, 3)
        resultado["f_crit"] = round(f_crit, 3)
        resultado["aceito"] = f_new <= f_crit
        resultado["criterio"] = "distancia combinada (alpha=0.05)"
    else:
        resultado["aceito"] = (T2_new <= t2_ucl) & (Q_new <= q_ucl)
        resultado["criterio"] = (
            "regra por eixo (pacote antigo; alpha conjunto ~0.0975)")

    # Sinal bruto fora da faixa do treino: o pre-processamento esconderia isso dos testes acima.
    # Pacotes antigos nao guardam a referencia e nao ganham a coluna.
    _fora = motivos_fora_da_faixa(pkg.get("faixa_bruta"), X_interp)
    if _fora is not None:
        ruim = np.array([bool(m) for m in _fora])
        resultado["sinal_fora_do_treino"] = _fora
        if ruim.any():
            resultado["aceito"] = resultado["aceito"] & ~ruim
            resultado["criterio"] = np.where(ruim, "sinal bruto fora da faixa do treino", resultado["criterio"])
            log.warning(f"[AVISO] {int(ruim.sum())} de {n} espectro(s) novo(s) com sinal bruto fora da faixa do "
                        f"treino ({'; '.join(sorted(set(filter(None, _fora))))}): NAO aceitos e sem quantificacao. "
                        f"Confira unidade do sinal, arquivo e instrumento.")

    # Saturacao do detector em espectro NOVO (so' se o pacote guarda o teto do treino; pacotes
    # antigos nao ganham as colunas). Espectro no teto nao e' julgavel: nao pode ser "aceito".
    _sat_nova = _saturacao_nova_do_lote(pkg, X_new_raw, wn_new)
    if _sat_nova is not None:
        resultado["saturacao_frac_%"] = np.round(_sat_nova[0] * 100, 1)
        resultado["saturado"] = _sat_nova[1]
        if _sat_nova[1].any():
            resultado["aceito"] = resultado["aceito"] & ~_sat_nova[1]
            resultado["criterio"] = np.where(_sat_nova[1], "espectro saturado (no teto do detector)",
                                             resultado["criterio"])
            log.warning(f"[AVISO] {int(_sat_nova[1].sum())} de {n} espectro(s) novo(s) no teto do detector "
                        f"({float(pkg['saturacao']['teto']):.3g}): NAO aceitos e sem quantificacao. "
                        f"Refaca a medida com menos caminho optico ou diluicao.")

    _ad_disponivel = _CHAVES_AD.issubset(pkg.keys())
    # Dominio de Aplicabilidade (opcional -- so' se o pacote tiver os
    # artefatos leves do PCA exploratorio; retrocompativel com pacotes
    # antigos, que simplesmente nao ganham essas colunas).
    if _ad_disponivel:
        ad = applicability_domain_new_samples(
            pkg["pca"], X_proc, pkg["ad_var_t"],
            pkg["ad_h0"], pkg["ad_q0"], pkg["ad_Nh"], pkg["ad_Nq"],
            pkg["ad_f_crit"])
        resultado["AD_T2"] = np.round(ad["t2"], 3)
        resultado["AD_Q"] = np.round(ad["q"], 6)
        resultado["AD_f"] = np.round(ad["f"], 3)
        resultado["AD_f_crit"] = round(float(ad["f_crit"]), 3)
        resultado["AD_dentro_dominio"] = ad["dentro_dominio"]
        # Referencia de CV da calibracao (Passo 220): constante por linha,
        # mesmo padrao de AD_f_crit; so' em pacotes salvos a partir do
        # Passo 220 -- o sentinela de deriva testa contra ela.
        if "ad_cv_rejeitadas" in pkg and "ad_cv_n" in pkg:
            resultado["AD_ref_cv_rejeitadas"] = int(pkg["ad_cv_rejeitadas"])
            resultado["AD_ref_cv_n"] = int(pkg["ad_cv_n"])

    if _fora is not None and "AD_dentro_dominio" in resultado:
        resultado["AD_dentro_dominio"] = resultado["AD_dentro_dominio"] & ~np.array([bool(m) for m in _fora])

    # Conjunto de predicao conforme p/ classificacao (Grupo 2, analogo
    # classificatorio do T1 de regressao -- ver conformal.conformal_margin_
    # classification): so' aparece se o pacote foi salvo por uma versao do
    # pipeline que calibrou no holdout (retrocompativel, mesmo padrao das
    # colunas AD_* acima). "NAO_VALIDADO" (nunca um conjunto fabricado)
    # quando o holdout nao tinha grupos suficientes p/ alpha=0.05 -- mesma
    # disciplina de `resultados_io.py` p/ o intervalo de regressao.
    _conf_cls = pkg.get("conformal_classificacao")
    if _conf_cls is not None:
        if _conf_cls.get("alcancavel"):
            conjuntos = conformal_prediction_set(
                Y_norm, np.asarray(classes), _conf_cls["limiar"])
            resultado["classes_plausiveis"] = ["|".join(c) for c in conjuntos]
            resultado["conjunto_cobertura_nominal"] = round(
                1.0 - float(_conf_cls["alpha_nominal"]), 4)
        else:
            resultado["classes_plausiveis"] = "NAO_VALIDADO"
            resultado["conjunto_cobertura_nominal"] = None

    return resultado


# =========================================================================
#  Bloco 9b -- fluxo completo do mode cego: Detectar -> Identificar ->
#  Quantificar (D6: estende a predicao existente em vez de um comando novo).
# =========================================================================

@dataclass
class QuantificationResult:
    """Resultado estruturado de `quantify_sample` (D4, Bloco 9b). Nunca
    lanca excecao quando bloqueado -- `teor_estimado` fica `None` e
    `motivo_bloqueio` diz por que.

    `faixa_decisao` (Bloco 24): categoriza `teor_estimado` contra o
    LOD/LOQ do modelo por especie usado (MESMOS limiares ja validados no
    Bloco 12, `chemometric_stats.faixa_decisao` -- nunca recalculados
    aqui) -- `"nao_detectavel"` (< LOD), `"zona_cinzenta"` (entre LOD e
    LOQ, deteccao possivel mas quantificacao nao confiavel),
    `"quantificado_com_confianca"` (>= LOQ). `None` quando o modelo da
    especie nao tem LOD/LOQ persistido (pacote antigo, salvo antes do
    Bloco 24) ou nao computavel (sem replicas fisicas suficientes) --
    NUNCA "nao_detectavel" por omissao, que fabricaria uma alegacao sem
    lastro."""

    teor_estimado: Optional[float] = None
    especie_usada: Optional[str] = None
    motivo_bloqueio: Optional[str] = None
    faixa_decisao: Optional[str] = None
    lod: Optional[float] = None
    loq: Optional[float] = None
    # T1 (rodada multiagente 2026-09-10): intervalo de predicao conforme
    # (split-conformal, Lei et al. 2018) em torno de `teor_estimado`.
    # `intervalo_alcancavel=False` quando a especie tem menos de 19 grupos
    # de validacao (achievable_alpha) -- os limites ficam `None`, NUNCA um
    # intervalo fabricado sem garantia estatistica (mesma disciplina de
    # `ConformalOneClass`/`IdentificationResult`).
    intervalo_baixo: Optional[float] = None
    intervalo_alto: Optional[float] = None
    intervalo_alcancavel: Optional[bool] = None
    intervalo_alpha_nominal: Optional[float] = None


#: Ressalva da coluna `confianca_%` (A4-04): e' o maior escore PLS-DA
#: normalizado (soma 1), NAO uma probabilidade calibrada -- medido, subestima
#: ou superestima a taxa de acerto conforme a separacao das classes. A coluna
#: mantem o nome por compatibilidade (renomear fica para a v1.1).
NOTA_CONFIANCA_RELATIVA = (
    "escore relativo (PLS-DA normalizado), nao e' probabilidade calibrada")
NOTA_CONFIANCA_RELATIVA_EN = (
    "relative score (normalized PLS-DA), not a calibrated probability")


@dataclass
class PurityResult:
    """Resultado de `detect_purity` -- segundo sinal de Detectar (Bloco 9b),
    complementar ao dominio de aplicabilidade (AD).

    AD e' ajustado em TODA a amostragem (pura + adulterada): responde "isto
    e' parecido com algo que vimos no treino", nao "isto e' puro". Uma
    amostra adulterada passa tranquilamente pelo AD -- ela FAZ parte do
    treino do AD. `detect_purity` usa o DD-SIMCA ajustado SO' nos puros da
    especie predita, que e' quem responde a pergunta de pureza de fato.

    `aceito=None` quando a especie predita nao tem modelo DD-SIMCA
    persistido (pacote antigo, ou especie sem amostra pura suficiente) --
    nunca um `True`/`False` fabricado. `alpha_nominal` so' vem preenchido
    (0.05) quando `confiavel`, isto e', quando ha' evidencia de que o alpha
    se sustenta: sensibilidade LOGO medida compativel com 1-alpha, ou n de
    grupos >= `conformal.n_minimum_for_alpha` (ver `classificadores.
    ddsimca_alpha_sustentado`; antes bastavam 3 grupos, o que a vistoria de
    2026-10-10 mostrou ser insuficiente). Sem essa evidencia (o caso comum:
    1 a poucas amostras puras por especie) a taxa de falsa rejeicao e'
    desconhecida e pode ser alta; o metodo AINDA decide aceitar/rejeitar
    (chi2 parametrico, nao conformal -- nao se recusa como
    `ConformalOneClass`), mas o alpha declarado fica de fora da soma de
    Bonferroni em vez de inflar `alpha_total` com um numero sem lastro.
    """

    aceito: Optional[bool]
    f: Optional[float]
    f_crit: Optional[float]
    n_grupos_calibracao: Optional[int]
    confiavel: bool
    alpha_nominal: Optional[float]


def detect_purity(pkg: Dict[str, Any], especie: Optional[str],
                   X_proc_amostra: np.ndarray) -> PurityResult:
    """Aplica o DD-SIMCA da `especie` (persistido em `pkg["ddsimca_por_
    especie"]`, ver `pipeline.executar()`) a UMA amostra ja pre-processada
    (mesmo preprocessador da classificacao). `especie` tipicamente vem de
    `classe_pred` (predicao N1) -- e' a especie que o classificador disse
    que a amostra e', e o que se testa aqui e' "essa amostra e' pura PARA
    essa especie", nao uma alegacao de identidade nova.
    """
    modelos = pkg.get("ddsimca_por_especie") or {}
    m = modelos.get(especie) if especie is not None else None
    if m is None:
        return PurityResult(aceito=None, f=None, f_crit=None,
                             n_grupos_calibracao=None, confiavel=False,
                             alpha_nominal=None)

    X = np.asarray(X_proc_amostra, dtype=float).reshape(1, -1)
    pca = m["pca"]
    T = np.asarray(pca.transform(X), dtype=float)
    X_rec = np.asarray(pca.inverse_transform(T), dtype=float)
    Q = sem_ruido_numerico(np.sum((X - X_rec) ** 2, axis=1), X)
    var_t = np.asarray(m["var_t"], dtype=float)
    T2 = np.sum((T ** 2) / var_t, axis=1)
    f = float(combined_distance(T2, Q, m["h0"], m["q0"], m["Nh"], m["Nq"])[0])
    f_crit = float(m["f_crit"])
    n_grupos = int(m["n_grupos_calibracao"])
    confiavel = ddsimca_alpha_sustentado(n_grupos, m.get("sens_logo"))
    return PurityResult(
        aceito=bool(f <= f_crit), f=f, f_crit=f_crit,
        n_grupos_calibracao=n_grupos, confiavel=confiavel,
        alpha_nominal=(0.05 if confiavel else None))


@dataclass
class BlindPredictionResult:
    """Resultado de UMA amostra no fluxo completo Detectar -> Identificar
    -> Quantificar (D6). Detectar tem DOIS sinais complementares (AD +
    pureza DD-SIMCA por especie) -- ver docstring de `PurityResult`."""

    detectado_no_dominio: Optional[bool]
    pureza: PurityResult
    identificacao: IdentificationResult
    quantificacao: QuantificationResult
    alpha_total: Optional[float]


def quantify_sample(pkg: Dict[str, Any], X_interp_amostra: np.ndarray,
                     identificacao: IdentificationResult
                     ) -> QuantificationResult:
    """Quantifica o teor de adulterante de UMA amostra -- gated pelo
    resultado de Identificar (D4). `X_interp_amostra` e' o espectro
    interpolado para o eixo de referencia (RAW, ANTES do preprocessador de
    classificacao -- os pipelines de regressao por especie tem o proprio
    preprocessador interno, ajustado separadamente em
    `pipeline.pls_regression_by_species`).

    NUNCA lanca excecao e NUNCA forca uma especie: sem identificacao com
    cobertura validada, devolve um resultado estruturado com o motivo
    (`identificacao_desconhecida` ou `identificacao_ambigua`), nunca um
    numero (D4).
    """
    if identificacao.classe_identificada is None:
        if (identificacao.cobertura_status == CoverageStatus.VALIDATED
                and len(identificacao.candidatos_ambiguos) >= 2):
            motivo = "identificacao_ambigua"
        else:
            motivo = "identificacao_desconhecida"
        return QuantificationResult(motivo_bloqueio=motivo)

    especie, _adulterante = identificacao.classe_identificada.split("|", 1)
    modelos = pkg.get("regressao_por_especie") or {}
    info = modelos.get(especie)
    if info is None:
        return QuantificationResult(
            especie_usada=especie,
            motivo_bloqueio="sem_modelo_de_regressao_para_especie")

    return _aplicar_modelo_da_classe(info, especie, X_interp_amostra)


def _aplicar_modelo_da_classe(info: Dict[str, Any], especie: str, X_interp_amostra: np.ndarray) -> QuantificationResult:
    """Teor de UMA amostra pelo modelo de regressao de `especie`, com faixa LOD/LOQ e intervalo conforme quando o pacote os traz."""
    X = np.asarray(X_interp_amostra, dtype=float).reshape(1, -1)
    pred = np.asarray(info["pipeline"].predict(X)).flatten()
    teor = float(pred[0])

    # Bloco 24: faixa de decisao contra o LOD/LOQ persistido junto com o
    # pipeline desta especie (ver pipeline.pls_regression_by_species) --
    # `.get` porque pacotes salvos ANTES do Bloco 24 nao tem essas chaves.
    lod, loq = info.get("lod"), info.get("loq")
    # "Nao detectavel" so' abaixo do LOD minimo: entre o minimo e o maximo o artigo (Allegrini &
    # Olivieri 2014, "Decision Rules") nao decide. Pacotes antigos nao tem lod_min.
    lod_min = info.get("lod_min")
    limiar = lod_min if lod_min is not None and np.isfinite(lod_min) else lod
    faixa = (_faixa_decisao(teor, limiar, loq)
             if lod is not None and loq is not None else None)

    # T1: intervalo de predicao conforme, persistido por especie em
    # pipeline.pls_regression_by_species. Sem base solida (`alcancavel`
    # False), os limites ficam None -- nunca um intervalo sem garantia.
    intervalo_baixo = intervalo_alto = None
    intervalo_alpha = None
    conf = info.get("conformal")
    intervalo_alcancavel = bool(conf["alcancavel"]) if conf is not None else None
    if conf is not None and conf["alcancavel"]:
        margem = float(conf["limiar"])
        intervalo_baixo = max(0.0, teor - margem)   # teor de adulterante nao e' negativo
        intervalo_alto = teor + margem
        intervalo_alpha = conf["alpha_nominal"]

    return QuantificationResult(
        teor_estimado=teor, especie_usada=especie,
        faixa_decisao=faixa, lod=lod, loq=loq,
        intervalo_baixo=intervalo_baixo, intervalo_alto=intervalo_alto,
        intervalo_alcancavel=intervalo_alcancavel,
        intervalo_alpha_nominal=intervalo_alpha)


def predict_blind(pkg: Dict[str, Any], X_new_raw: np.ndarray,
                   wn_new: np.ndarray) -> Tuple[pd.DataFrame,
                                                 List[BlindPredictionResult]]:
    """Fluxo completo do mode cego (D6): Detectar -> Identificar ->
    Quantificar, para um lote de espectros novos.

    - Detectar: DOIS sinais complementares -- `predict_samples` (Dominio de
      Aplicabilidade global, coluna `AD_dentro_dominio`, D do Bloco 9a, NAO
      alterado) + `detect_purity` (DD-SIMCA da especie predita por N1, novo
      -- ver docstring de `PurityResult` para por que os dois nao sao
      redundantes: AD responde "parecido com o treino", DD-SIMCA responde
      "puro para a especie predita").
    - Identificar: `identificacao.identify_sample` contra
      `pkg["identification_ensemble"]` (Bloco 9b) -- so' preenche uma
      classe quando a cobertura e' VALIDADA.
    - Quantificar: `quantify_sample`, gated pelo resultado de Identificar
      (D4) -- nunca forca especie/numero.
    - `alpha_total`: limite de uniao (Bonferroni) sobre os alpha NOMINAIS
      declarados de cada portao com base solida -- AD (0,05, quando
      disponivel), DD-SIMCA de pureza (0,05, so' quando `confiavel`),
      `alpha_alcancavel` do Identificar e, DESDE a rodada multiagente de
      2026-09-10 (T1), `intervalo_alpha_nominal` da Quantificacao (so'
      quando `intervalo_alcancavel` -- especie com >=19 grupos de
      validacao). Um portao sem alpha confiavel (`None`) faz a soma
      inteira virar `None` (`combine_alpha_bonferroni`) -- nunca um numero
      inflado por um portao sem lastro estatistico. DECISAO ANTERIOR
      REVERTIDA: ate' o Passo 202, a Quantificacao nao tinha intervalo de
      predicao proprio e por isso nao entrava na soma -- ver
      `conformal.conformal_margin_regression` para o mecanismo novo.

    Retorna (DataFrame de `predict_samples` com as colunas ja existentes,
    lista de `BlindPredictionResult` -- uma por amostra, na mesma ordem).
    """
    df = predict_samples(pkg, X_new_raw, wn_new)      # converte o sinal por dentro
    from guaraci.conversao_sinal import converter_pelo_pacote
    X_interp = _interpolate_to_reference(pkg, converter_pelo_pacote(pkg, X_new_raw, wn_new), wn_new)

    ensemble = pkg.get("identification_ensemble") or {}
    tem_ad = _CHAVES_AD.issubset(pkg.keys())
    tem_pca_identificacao = "pca" in pkg and "ad_var_t" in pkg

    resultados: List[BlindPredictionResult] = []
    for i in range(X_interp.shape[0]):
        detectado = (bool(df.loc[i, "AD_dentro_dominio"])
                     if tem_ad else None)
        alpha_detectar = 0.05 if tem_ad else None

        X_proc_i = pkg["preprocessador"].transform(X_interp[i:i + 1])

        especie_pred = (str(df.loc[i, "classe_pred"])
                         if "classe_pred" in df.columns else None)
        pureza = detect_purity(pkg, especie_pred, X_proc_i[0])
        alpha_pureza = pureza.alpha_nominal

        if ensemble and tem_pca_identificacao:
            ident = identify_sample(
                ensemble, pkg["pca"], pkg["ad_var_t"], X_proc_i[0])
        else:
            ident = IdentificationResult(
                classe_identificada=None, candidatos_ambiguos=[],
                cobertura_status=None, alpha_alcancavel=None, escores={})

        if "saturado" in df.columns and bool(df.loc[i, "saturado"]):
            # Nunca um teor para espectro no teto do detector (a absorbancia travou).
            quant = QuantificationResult(motivo_bloqueio="espectro_saturado")
        elif "sinal_fora_do_treino" in df.columns and df.loc[i, "sinal_fora_do_treino"]:
            quant = QuantificationResult(motivo_bloqueio="sinal_fora_do_treino")
        else:
            quant = quantify_sample(pkg, X_interp[i], ident)
        alpha_total = combine_alpha_bonferroni(
            alpha_detectar, alpha_pureza, ident.alpha_alcancavel,
            quant.intervalo_alpha_nominal)

        resultados.append(BlindPredictionResult(
            detectado_no_dominio=detectado, pureza=pureza,
            identificacao=ident, quantificacao=quant,
            alpha_total=alpha_total))

    return df, resultados


def anexar_colunas_fluxo_cego(df_res: pd.DataFrame,
                               resultados_cego: List[BlindPredictionResult]
                               ) -> pd.DataFrame:
    """Anexa a `df_res` (saida de `predict_blind`) as colunas do fluxo cego
    Detectar->Identificar->Quantificar. FONTE UNICA para o menu do CLI
    (`guaraci.py`) e a aba web (`app_tabs/predicao.py`): antes cada
    superficie montava as MESMAS 12 colunas por conta propria (a varredura
    de duplicacao de 2026-09-19 achou ~30 linhas identicas) -- a paridade
    CLI/web dependia de duas copias ficarem iguais para sempre. Devolve o
    proprio `df_res` (modificado in place) por conveniencia."""
    df_res["detectado_puro_especie"] = [
        r.pureza.aceito for r in resultados_cego]
    df_res["pureza_confiavel"] = [
        r.pureza.confiavel for r in resultados_cego]
    df_res["classe_identificada"] = [
        r.identificacao.classe_identificada for r in resultados_cego]
    df_res["identificacao_cobertura"] = [
        (r.identificacao.cobertura_status.value
         if r.identificacao.cobertura_status else None)
        for r in resultados_cego]
    df_res["identificacao_alpha_alcancavel"] = [
        r.identificacao.alpha_alcancavel for r in resultados_cego]
    df_res["identificacao_candidatos"] = [
        ", ".join(r.identificacao.candidatos_ambiguos)
        for r in resultados_cego]
    df_res["teor_estimado"] = [
        r.quantificacao.teor_estimado for r in resultados_cego]
    # Bloco 24: faixa de decisao (LOD/LOQ, Bloco 12) ao lado do numero --
    # nunca so' o teor cru.
    df_res["faixa_decisao"] = [
        r.quantificacao.faixa_decisao for r in resultados_cego]
    df_res["lod"] = [r.quantificacao.lod for r in resultados_cego]
    df_res["loq"] = [r.quantificacao.loq for r in resultados_cego]
    df_res["quantificacao_motivo_bloqueio"] = [
        r.quantificacao.motivo_bloqueio for r in resultados_cego]
    df_res["alpha_total"] = [r.alpha_total for r in resultados_cego]
    return df_res


# =========================================================================
#  Teor de amostra nova em modelo SEM ensemble de identificacao: a classe
#  prevista pelo PLS-DA escolhe o modelo de teor, e o erro dela vai junto.
# =========================================================================

def carregar_pasta_predicao(pasta: str) -> Tuple[List[Tuple[np.ndarray, np.ndarray, pd.DataFrame]], List[Tuple[str, str]]]:
    """Le os espectros de uma PASTA (.dx; na falta, .spectrum/.txt/.csv) para predicao. Devolve (lotes, ignorados).

    Cada lote e' `(X, wavenumbers, metadados)` de arquivos com o MESMO eixo: nada e' reamostrado aqui, a conferencia de
    cobertura do eixo fica com `predict_samples`. `metadados` traz a coluna `arquivo` e, quando houver referencia,
    `classe_referencia` (##TITLE no padrao do Guaraci, senao o nome da subpasta) e `teor_referencia` (so' do ##TITLE).
    Arquivo ilegivel entra em `ignorados` com o motivo, nunca some em silencio."""
    from guaraci import dados_io as _dio
    subpastas = _dio._detectar_subpastas_classe(pasta)  # noqa: SLF001 -- mesma regra de pastas do treino
    arquivos = [(a, "") for a in _dio._listar_arquivos_espectro(pasta)[0]]  # noqa: SLF001
    for sp in subpastas:
        arquivos += [(a, os.path.basename(sp)) for a in _dio._listar_arquivos_espectro(sp)[0]]  # noqa: SLF001
    if not arquivos:
        raise ValueError(f"Nenhum espectro (.dx, .spectrum, .txt, .csv) na pasta: {pasta}")

    _dio._conferir_unidades_dx([a for a, _ in arquivos if a.lower().endswith(".dx")])  # noqa: SLF001 -- como no treino
    grupos: Dict[bytes, List[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]] = {}
    ignorados: List[Tuple[str, str]] = []
    for caminho, subpasta in arquivos:
        nome = os.path.relpath(caminho, pasta)
        e_dx = caminho.lower().endswith(".dx")
        try:
            x, y = (_dio.parse_dx if e_dx else _dio.parse_spectrum)(caminho)
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            if x.size < 2 or x.size != y.size:
                raise ValueError("nenhum ponto de dados lido")
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                raise ValueError("valor vazio ou infinito no espectro")
        except Exception as e:  # noqa: BLE001 -- arquivo externo: um ruim nao derruba a pasta; vai para `ignorados`
            ignorados.append((nome, str(e)))
            continue
        meta: Dict[str, Any] = {"arquivo": nome, "classe_referencia": subpasta or None, "teor_referencia": None}
        titulo = _dio.extract_dx_title(caminho) if e_dx else None
        lido = _dio.parse_title(titulo) if titulo else None
        if lido is not None:
            meta["classe_referencia"] = lido["especie"]
            meta["teor_referencia"] = 0.0 if lido["puro"] else lido["teor"]
        grupos.setdefault(x.tobytes(), []).append((x, y, meta))
    if not grupos:
        raise ValueError(f"Nenhum arquivo da pasta pode ser lido ({len(ignorados)} com erro; primeiro: "
                         f"{ignorados[0][0]}: {ignorados[0][1]})")
    lotes = [(np.vstack([y for _, y, _ in g]), g[0][0], pd.DataFrame([m for _, _, m in g])) for g in grupos.values()]
    return lotes, ignorados


def quantificar_por_classe(pkg: Dict[str, Any], X_new_raw: np.ndarray, wn_new: np.ndarray,
                           df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta o teor estimado ao resultado de `predict_samples`, pelo modelo de teor da classe PREVISTA.

    A classe nao e' verificada: se ela estiver errada, o teor sai do modelo errado. Por isso cada linha leva tambem
    `classe_errada_no_treino` (quantas vezes a validacao cruzada errou ao dizer essa classe), `teor_se_outra_classe`
    (o que os outros modelos de teor diriam) e `teor_alerta`, que NAO detecta por si a classe errada. `rmsep_da_classe` e' o erro
    medido na validacao do treino SUPONDO a classe certa; ele nao inclui o erro de classificacao. Espectro saturado ou
    com sinal bruto fora do treino nao recebe teor. Sem `regressao_por_especie` no pacote, ou com ensemble de
    identificacao (fluxo cego), `df` volta igual."""
    modelos = pkg.get("regressao_por_especie") or {}
    if not modelos or pkg.get("identification_ensemble"):
        return df   # com ensemble vale o portao do fluxo cego (D4), validado ou nao: nada e' preenchido por fora
    from guaraci.conversao_sinal import converter_pelo_pacote
    X = _interpolate_to_reference(pkg, converter_pelo_pacote(pkg, X_new_raw, wn_new), wn_new)
    n_classes = len(pkg["label_binarizer"].classes_)
    linhas: List[Dict[str, Any]] = []
    for i in range(X.shape[0]):
        linha = df.iloc[i]
        especie = str(linha["classe_pred"])
        info = modelos.get(especie)
        bloqueio = None
        if bool(linha.get("saturado", False)):
            bloqueio = "espectro_saturado"
        elif linha.get("sinal_fora_do_treino", ""):
            bloqueio = "sinal_fora_do_treino"
        elif info is None:
            bloqueio = "sem_modelo_de_regressao_para_especie"
        q = (QuantificationResult(especie_usada=especie, motivo_bloqueio=bloqueio) if bloqueio
             else _aplicar_modelo_da_classe(info, especie, X[i]))

        alertas: List[str] = []
        outras = ""
        if q.teor_estimado is not None:
            conjunto = str(linha.get("classes_plausiveis", "NAO_VALIDADO"))
            if n_classes > 1 and conjunto != "NAO_VALIDADO" and conjunto != especie:
                alertas.append(f"classe_incerta (plausiveis: {conjunto or 'nenhuma'})")
            if not bool(linha.get("aceito", True)):
                alertas.append("fora_do_ajuste_do_classificador")
            if not bool(linha.get("AD_dentro_dominio", True)):
                alertas.append("fora_do_dominio_de_aplicabilidade")
            tmin, tmax, folga = info.get("teor_min"), info.get("teor_max"), info.get("rmsep")
            if tmin is not None and tmax is not None:
                folga = float(folga) if folga is not None and np.isfinite(folga) else 0.0
                if not tmin - folga <= q.teor_estimado <= tmax + folga:
                    alertas.append(f"teor_fora_da_faixa_calibrada ({tmin:.3g} a {tmax:.3g})".replace(".", ","))
            outras = "; ".join(
                f"{c}: {np.asarray(m['pipeline'].predict(X[i:i + 1])).ravel()[0]:.3g}".replace(".", ",")
                for c, m in sorted(modelos.items()) if c != especie)
        linhas.append({
            "teor_estimado": q.teor_estimado,
            "teor_classe_usada": especie,
            "classe_errada_no_treino": _texto_erro_de_classe(pkg, especie) if n_classes > 1 else "",
            "teor_alerta": " | ".join(alertas),
            "teor_se_outra_classe": outras,
            "rmsep_da_classe": None if q.teor_estimado is None else info.get("rmsep"),
            "faixa_decisao": q.faixa_decisao,
            "lod": q.lod,
            "loq": q.loq,
            "intervalo_baixo": q.intervalo_baixo,
            "intervalo_alto": q.intervalo_alto,
            "quantificacao_motivo_bloqueio": q.motivo_bloqueio,
        })
    novas = pd.DataFrame(linhas, index=df.index)
    for col in ("teor_estimado", "rmsep_da_classe", "lod", "loq", "intervalo_baixo", "intervalo_alto"):
        novas[col] = pd.to_numeric(novas[col])
    return pd.concat([df, novas], axis=1)


def _texto_erro_de_classe(pkg: Dict[str, Any], especie: str) -> str:
    """"3 de 80" = dos espectros que o treino (validacao cruzada) pos em `especie`, quantos eram de outra classe."""
    e = (pkg.get("erro_de_classe_no_treino") or {}).get(especie)
    return f"{e['n_errada']} de {e['n']}" if e and e["n"] else ""


def resumir_erro_herdado(df: pd.DataFrame, classe_referencia=None, teor_referencia=None) -> Optional[Dict[str, Any]]:
    """Quando os arquivos novos trazem a resposta certa: quanto a classe errou e o que isso fez com o teor.

    Devolve contagens de classe (`n_classe`, `n_classe_errada`) e o RMSE do teor no total e separado por classe certa
    x errada (`rmse`, `rmse_classe_certa`, `rmse_classe_errada`, com os `n_` de cada). None sem nenhuma referencia."""
    if "classe_pred" not in df.columns:
        return None
    n = len(df)
    vazio = pd.Series([None] * n, index=df.index, dtype=object)
    classe = vazio if classe_referencia is None else pd.Series(list(classe_referencia), index=df.index, dtype=object)
    teor = pd.to_numeric(vazio if teor_referencia is None else
                         pd.Series(list(teor_referencia), index=df.index).map(
                             lambda v: str(v).strip().replace(",", ".") if isinstance(v, str) else v), errors="coerce")
    tem_classe = classe.notna() & (classe.astype(str).str.strip() != "")
    certa = classe.astype(str).str.strip() == df["classe_pred"].astype(str)
    estimado = df["teor_estimado"] if "teor_estimado" in df.columns else pd.Series(np.nan, index=df.index)
    tem_teor = teor.notna() & estimado.notna()
    if not tem_classe.any() and not tem_teor.any():
        return None

    def _rmse(m: pd.Series) -> Tuple[int, Optional[float]]:
        k = int(m.sum())
        return k, (float(np.sqrt(np.mean((estimado[m].astype(float) - teor[m]) ** 2))) if k else None)

    out: Dict[str, Any] = {"n_classe": int(tem_classe.sum()), "n_classe_errada": int((tem_classe & ~certa).sum())}
    for chave, mascara in (("", tem_teor), ("_classe_certa", tem_teor & tem_classe & certa),
                           ("_classe_errada", tem_teor & tem_classe & ~certa)):
        out["n_teor" + chave], out["rmse" + chave] = _rmse(mascara)
    return out


