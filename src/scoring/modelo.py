"""Regressão logística sobre WOE e conversão em scorecard de pontos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import config, woe


@dataclass
class Scorecard:
    modelo: LogisticRegression
    binagens: dict[str, woe.Binagem]
    colunas: list[str]
    fator: float
    deslocamento: float
    cortes_faixa: list[float] = None  # aprendidos na base de treino

    def probabilidade(self, df: pd.DataFrame) -> np.ndarray:
        X = woe.transformar(df, self.binagens)[self.colunas]
        return self.modelo.predict_proba(X)[:, 1]

    def pontuar(self, df: pd.DataFrame) -> np.ndarray:
        """Converte a probabilidade de inadimplência em pontos.

        score = deslocamento + fator * ln(odds de adimplência).
        Score alto significa risco baixo, como na convenção de bureau.
        """
        p = np.clip(self.probabilidade(df), 1e-6, 1 - 1e-6)
        log_odds_bom = np.log((1 - p) / p)
        return self.deslocamento + self.fator * log_odds_bom

    def faixas(self, escore: np.ndarray) -> pd.Series:
        """Classifica o score nas faixas de política aprendidas no treino."""
        return pd.Series(
            pd.cut(escore, bins=self.cortes_faixa, labels=config.ROTULOS_FAIXA)
        ).astype(str)

    def tabela_pontos(self) -> pd.DataFrame:
        """Scorecard em formato de tabela de pontos por faixa.

        É este artefato — não o objeto do modelo — que a área de crédito
        homologa, o motor implementa e a auditoria confere.
        """
        coef = dict(zip(self.colunas, self.modelo.coef_[0]))
        n = len(self.colunas)
        intercepto = float(self.modelo.intercept_[0])

        linhas = []
        for coluna in self.colunas:
            variavel = coluna.removeprefix("woe_")
            b = self.binagens[variavel]
            for _, linha in b.tabela.iterrows():
                # Distribui o intercepto igualmente entre as variáveis, como na
                # formulação clássica de scorecard.
                pontos = -(coef[coluna] * linha["woe"] + intercepto / n)
                pontos = pontos * self.fator + self.deslocamento / n
                linhas.append(
                    {
                        "variavel": variavel,
                        "faixa": linha["faixa"],
                        "participacao": linha["participacao"],
                        "taxa_inadimplencia": linha["taxa_maus"],
                        "woe": linha["woe"],
                        "pontos": round(float(pontos), 1),
                    }
                )
        return pd.DataFrame(linhas)


def selecionar(
    binagens: dict[str, woe.Binagem],
    matriz_woe: pd.DataFrame,
) -> list[str]:
    """Seleciona variáveis por IV, revisão de vazamento e correlação."""
    resumo = woe.resumo_iv(binagens)
    aprovadas = set(config.VARIAVEIS_COMPORTAMENTAIS_APROVADAS)
    elegiveis = [
        v
        for v, iv in zip(resumo["variavel"], resumo["iv"])
        if iv >= config.IV_MINIMO and (iv <= config.IV_REVISAO or v in aprovadas)
    ]

    colunas = [f"woe_{v}" for v in elegiveis]
    if len(colunas) < 2:
        return colunas

    correlacao = matriz_woe[colunas].corr(method="spearman").abs()
    mantidas: list[str] = []
    for coluna in colunas:  # já em ordem decrescente de IV
        if all(correlacao.loc[coluna, m] < config.CORRELACAO_MAXIMA for m in mantidas):
            mantidas.append(coluna)
    return mantidas


def treinar(df_treino: pd.DataFrame, variaveis: list[str]) -> Scorecard:
    binagens = woe.ajustar(df_treino, variaveis, config.ALVO)
    matriz = woe.transformar(df_treino, binagens)
    colunas = selecionar(binagens, matriz)

    # Regularização L2 é o padrão do estimador; declarar `penalty` explicitamente
    # está depreciado a partir do scikit-learn 1.8.
    modelo = LogisticRegression(C=1.0, max_iter=1000, random_state=config.SEMENTE)
    modelo.fit(matriz[colunas], df_treino[config.ALVO])

    fator = config.PDO / np.log(2)
    deslocamento = config.PONTOS_BASE - fator * np.log(config.ODDS_BASE)

    card = Scorecard(
        modelo=modelo,
        binagens=binagens,
        colunas=colunas,
        fator=float(fator),
        deslocamento=float(deslocamento),
    )

    # As faixas de política saem da distribuição de treino e ficam congeladas:
    # recalibrá-las na base de teste mascararia justamente o deslocamento de
    # população que o PSI existe para detectar.
    escore_treino = card.pontuar(df_treino)
    cortes = list(np.quantile(escore_treino, config.QUANTIS_FAIXA))
    cortes[0], cortes[-1] = -np.inf, np.inf
    card.cortes_faixa = cortes
    return card
