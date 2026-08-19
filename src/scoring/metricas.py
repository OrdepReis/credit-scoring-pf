"""Métricas de discriminação, calibração e estabilidade de modelos de crédito."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ks(y_verdadeiro: np.ndarray, escore: np.ndarray) -> float:
    """Estatística KS: máxima distância entre as acumuladas de bons e maus.

    É a métrica que a área de crédito cobra primeiro. Acima de 0,30 o modelo
    separa aceitavelmente; abaixo disso não sustenta política sozinho.
    """
    y = np.asarray(y_verdadeiro)
    s = np.asarray(escore, dtype=float)
    ordem = np.argsort(s)
    y = y[ordem]

    maus = np.cumsum(y) / max(y.sum(), 1)
    bons = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(maus - bons)))


def auc(y_verdadeiro: np.ndarray, escore: np.ndarray) -> float:
    """AUC pela estatística de Mann-Whitney, com tratamento de empates.

    O escore deve estar orientado ao evento: valor alto = maior chance de
    inadimplência. Para o score do scorecard, que é orientado à adimplência
    (alto = bom), passe a probabilidade estimada ou o score com sinal trocado,
    sob pena de obter AUC abaixo de 0,5 e Gini negativo.
    """
    y = np.asarray(y_verdadeiro)
    s = np.asarray(escore, dtype=float)
    postos = pd.Series(s).rank().to_numpy()

    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((postos[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def gini(y_verdadeiro: np.ndarray, escore: np.ndarray) -> float:
    return 2 * auc(y_verdadeiro, escore) - 1


def psi(
    referencia: np.ndarray, atual: np.ndarray, n_faixas: int = 10
) -> tuple[float, pd.DataFrame]:
    """Population Stability Index entre a base de referência e a atual.

    Convenção de mercado: < 0,10 estável; 0,10–0,25 atenção; > 0,25 exige
    revisão do modelo. Devolve também o detalhe por faixa, que é o que permite
    dizer *onde* a população mudou — a informação útil para o comitê.
    """
    referencia = np.asarray(referencia, dtype=float)
    atual = np.asarray(atual, dtype=float)

    cortes = np.unique(np.quantile(referencia, np.linspace(0, 1, n_faixas + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf

    # pd.cut sobre ndarray devolve Categorical, que não aceita normalize;
    # o Series preserva a ordem das faixas e permite a normalização direta.
    ref = pd.Series(pd.cut(referencia, bins=cortes)).value_counts(
        normalize=True, sort=False
    )
    atu = pd.Series(pd.cut(atual, bins=cortes)).value_counts(
        normalize=True, sort=False
    )

    # Piso evita divisão por zero em faixa vazia na base atual.
    ref_aj = ref.clip(lower=1e-6)
    atu_aj = atu.clip(lower=1e-6)
    contribuicao = (atu_aj - ref_aj) * np.log(atu_aj / ref_aj)

    detalhe = pd.DataFrame(
        {
            "faixa": ref.index.astype(str),
            "pct_referencia": ref.to_numpy(),
            "pct_atual": atu.to_numpy(),
            "contribuicao_psi": contribuicao.to_numpy(),
        }
    )
    return float(contribuicao.sum()), detalhe


def tabela_por_faixa(
    y_verdadeiro: np.ndarray, escore: np.ndarray, faixas: pd.Series
) -> pd.DataFrame:
    """Taxa de inadimplência observada por faixa de score.

    É a evidência de monotonicidade: se a taxa de maus não cai à medida que o
    score sobe, o scorecard não pode virar política.
    """
    base = pd.DataFrame(
        {"faixa": faixas.to_numpy(), "alvo": np.asarray(y_verdadeiro), "score": escore}
    )
    agrupado = base.groupby("faixa", observed=True)
    tab = pd.DataFrame(
        {
            "contratos": agrupado.size(),
            "inadimplentes": agrupado["alvo"].sum(),
            "score_medio": agrupado["score"].mean(),
        }
    ).reset_index()
    tab["taxa_inadimplencia"] = tab["inadimplentes"] / tab["contratos"]
    tab["participacao"] = tab["contratos"] / tab["contratos"].sum()
    return tab


def monotonica(taxas: pd.Series) -> bool:
    """Verifica se a taxa de inadimplência é não crescente ao longo das faixas."""
    valores = taxas.to_numpy()
    return bool(np.all(np.diff(valores) <= 1e-9))
