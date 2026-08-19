"""Tradução do score em política: ponto de corte e teste de equidade."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def curva_corte(
    y_verdadeiro: np.ndarray, escore: np.ndarray, passo: int = 5
) -> pd.DataFrame:
    """Simula o efeito de cada ponto de corte sobre a carteira aprovada.

    Cada linha responde à pergunta que o comitê de crédito realmente faz:
    se eu aprovar a partir deste score, quanto da demanda eu atendo, com que
    inadimplência e com que resultado.
    """
    y = np.asarray(y_verdadeiro)
    s = np.asarray(escore, dtype=float)

    cortes = np.arange(
        int(np.floor(np.percentile(s, 1))), int(np.ceil(np.percentile(s, 99))), passo
    )

    linhas = []
    for corte in cortes:
        aprovado = s >= corte
        n_aprovado = int(aprovado.sum())
        if n_aprovado == 0:
            continue
        maus = int(y[aprovado].sum())
        bons = n_aprovado - maus
        resultado = (
            bons * config.MARGEM_POR_ADIMPLENTE - maus * config.PERDA_POR_INADIMPLENTE
        )
        linhas.append(
            {
                "corte": int(corte),
                "taxa_aprovacao": n_aprovado / len(y),
                "contratos_aprovados": n_aprovado,
                "taxa_inadimplencia_aprovados": maus / n_aprovado,
                "inadimplentes_evitados": int(y.sum() - maus),
                "resultado_relativo": resultado / len(y),
            }
        )
    return pd.DataFrame(linhas)


def corte_otimo(curva: pd.DataFrame) -> dict:
    linha = curva.loc[curva["resultado_relativo"].idxmax()]
    return {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in linha.items()}


def corte_por_apetite(curva: pd.DataFrame, teto_inadimplencia: float) -> dict | None:
    """Menor corte que respeita um teto de inadimplência — apetite de risco.

    Na prática é assim que a política nasce: a diretoria fixa o teto de perda,
    e o corte é a consequência aritmética, não uma escolha do analista.
    """
    viaveis = curva[curva["taxa_inadimplencia_aprovados"] <= teto_inadimplencia]
    if viaveis.empty:
        return None
    linha = viaveis.loc[viaveis["taxa_aprovacao"].idxmax()]
    return {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in linha.items()}


def teste_equidade(
    df: pd.DataFrame, escore: np.ndarray, corte: float, atributo: str
) -> pd.DataFrame:
    """Compara aprovação e inadimplência entre grupos de um atributo protegido.

    O atributo não entra no modelo, mas precisa ser monitorado: variável
    aparentemente neutra pode reproduzir o efeito por correlação. A razão de
    impacto adverso abaixo de 0,80 é o gatilho clássico de investigação.
    """
    base = pd.DataFrame(
        {
            "grupo": df[atributo].astype(str).to_numpy(),
            "alvo": df[config.ALVO].to_numpy(),
            "aprovado": (np.asarray(escore) >= corte).astype(int),
            "score": np.asarray(escore),
        }
    )
    agrupado = base.groupby("grupo", observed=True)
    tab = pd.DataFrame(
        {
            "contratos": agrupado.size(),
            "taxa_aprovacao": agrupado["aprovado"].mean(),
            "score_medio": agrupado["score"].mean(),
            "taxa_inadimplencia_real": agrupado["alvo"].mean(),
        }
    ).reset_index()

    # Grupos pequenos demais não sustentam conclusão e também não podem servir
    # de referência: a taxa máxima é calculada apenas sobre grupos relevantes.
    relevante = tab["contratos"] >= config.MINIMO_GRUPO_EQUIDADE
    referencia = tab.loc[relevante, "taxa_aprovacao"].max()

    tab["razao_impacto_adverso"] = tab["taxa_aprovacao"] / referencia
    tab["alerta"] = np.where(
        ~relevante,
        "amostra insuficiente",
        np.where(tab["razao_impacto_adverso"] < 0.80, "INVESTIGAR", "ok"),
    )
    return tab
