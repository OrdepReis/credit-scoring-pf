"""Aquisição, limpeza e engenharia de variáveis da base de crédito PF.

Base: *Default of Credit Card Clients* (UCI, id 350) — 30.000 contratos de
cartão de crédito de pessoa física em Taiwan, com seis ciclos observados de
situação de pagamento (abr/2005 a set/2005) e a flag de inadimplência no ciclo
seguinte (out/2005).
"""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import requests

from . import config

# PAY_0 é o ciclo mais recente (set/2005); PAY_6, o mais antigo (abr/2005).
CICLOS_ATRASO = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
CICLOS_FATURA = [f"BILL_AMT{i}" for i in range(1, 7)]
CICLOS_PAGAMENTO = [f"PAY_AMT{i}" for i in range(1, 7)]

MAPA_ESCOLARIDADE = {
    1: "pos_graduacao",
    2: "graduacao",
    3: "ensino_medio",
    4: "outros",
    5: "outros",
    6: "outros",
    0: "outros",
}


def baixar_base(forcar: bool = False) -> "pd.DataFrame":
    """Baixa a base do UCI (com cache local) e devolve o DataFrame cru."""
    config.DIR_DADOS.mkdir(parents=True, exist_ok=True)
    destino = config.DIR_DADOS / "uci_default_credit.parquet"

    if destino.exists() and not forcar:
        return pd.read_parquet(destino)

    resposta = requests.get(config.URL_BASE, timeout=180)
    resposta.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resposta.content)) as z:
        with z.open(config.ARQUIVO_XLS) as f:
            bruto = pd.read_excel(f, header=1)

    bruto.to_parquet(destino, index=False)
    return bruto


def preparar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Limpa a base e cria as variáveis derivadas de comportamento.

    A engenharia de variáveis reproduz o que uma área de crédito observa de
    fato na esteira: severidade e persistência do atraso, uso do limite,
    capacidade de pagamento e tendência de endividamento.
    """
    df = bruto.rename(columns={"default payment next month": config.ALVO}).copy()
    df = df.drop(columns=["ID"], errors="ignore")

    df["escolaridade"] = df["EDUCATION"].map(MAPA_ESCOLARIDADE).fillna("outros")

    atrasos = df[CICLOS_ATRASO]
    df["atraso_max_6m"] = atrasos.max(axis=1)
    df["atraso_atual"] = df["PAY_0"]
    df["meses_em_atraso_6m"] = (atrasos >= 1).sum(axis=1)
    df["meses_atraso_grave_6m"] = (atrasos >= 2).sum(axis=1)
    # Piora recente: atraso do último ciclo menos o do ciclo mais antigo.
    df["tendencia_atraso"] = df["PAY_0"] - df["PAY_6"]

    limite = df["LIMIT_BAL"].replace(0, np.nan)
    df["utilizacao_atual"] = (df["BILL_AMT1"] / limite).clip(-1, 5)
    df["utilizacao_media_6m"] = (
        df[CICLOS_FATURA].mean(axis=1) / limite
    ).clip(-1, 5)
    df["tendencia_saldo"] = (
        (df["BILL_AMT1"] - df["BILL_AMT6"]) / limite
    ).clip(-5, 5)

    # Razão de pagamento: quanto o cliente pagou no ciclo t sobre o que devia
    # no fechamento do ciclo t-1. Faturas nulas ou negativas viram NaN para não
    # gerar razão sem significado econômico.
    faturas_anteriores = df[CICLOS_FATURA[1:]].where(lambda x: x > 0)
    razoes = pd.DataFrame(
        {
            f"r{i}": df[f"PAY_AMT{i}"] / faturas_anteriores[f"BILL_AMT{i + 1}"]
            for i in range(1, 6)
        }
    ).clip(0, 3)
    df["razao_pagamento_atual"] = razoes["r1"]
    df["razao_pagamento_media_6m"] = razoes.mean(axis=1)
    df["meses_pagamento_minimo"] = (razoes < 0.1).sum(axis=1)

    df["valor_pago_6m"] = df[CICLOS_PAGAMENTO].sum(axis=1)
    df["cobertura_divida_6m"] = (
        df["valor_pago_6m"] / df[CICLOS_FATURA].sum(axis=1).replace(0, np.nan)
    ).clip(0, 3)

    df["faixa_limite"] = pd.cut(
        df["LIMIT_BAL"],
        bins=[0, 50_000, 100_000, 200_000, 350_000, np.inf],
        labels=["ate_50k", "50k_100k", "100k_200k", "200k_350k", "acima_350k"],
    ).astype(str)

    df["faixa_idade"] = pd.cut(
        df["AGE"],
        bins=[0, 25, 30, 40, 50, np.inf],
        labels=["ate_25", "26_30", "31_40", "41_50", "acima_50"],
    ).astype(str)

    return df


def variaveis_candidatas(df: pd.DataFrame) -> list[str]:
    """Lista as variáveis elegíveis à modelagem, excluindo atributos vedados."""
    excluir = set(
        config.VARIAVEIS_VEDADAS
        + [config.ALVO, "EDUCATION", "valor_pago_6m"]
        + CICLOS_FATURA
        + CICLOS_PAGAMENTO
    )
    return [c for c in df.columns if c not in excluir]


def carregar(forcar_download: bool = False) -> pd.DataFrame:
    """Atalho: baixa e prepara a base em uma chamada."""
    return preparar(baixar_base(forcar=forcar_download))
