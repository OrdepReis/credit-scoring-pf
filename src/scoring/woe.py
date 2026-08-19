"""Binagem, Weight of Evidence e Information Value.

WOE é a transformação padrão de scorecard: substitui o valor da variável pelo
logaritmo da razão entre a distribuição de adimplentes e a de inadimplentes na
faixa. Isso lineariza a relação com o log-odds, trata ausentes como categoria
própria e torna cada ponto do modelo explicável para auditoria e regulador.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

AJUSTE = 0.5  # correção de Laplace para faixas sem evento


@dataclass
class Binagem:
    """Regra de binagem aprendida no treino e reaplicável em qualquer base."""

    variavel: str
    tipo: str  # "numerica" ou "categorica"
    cortes: list[float] = field(default_factory=list)
    grupos: dict[str, str] = field(default_factory=dict)
    tabela: pd.DataFrame | None = None
    iv: float = 0.0

    def aplicar_faixa(self, serie: pd.Series) -> pd.Series:
        if self.tipo == "numerica":
            faixa = pd.cut(serie, bins=self.cortes, include_lowest=True)
            return faixa.astype(str).where(serie.notna(), "AUSENTE")
        return serie.astype(str).map(self.grupos).fillna("OUTROS")

    def aplicar_woe(self, serie: pd.Series) -> pd.Series:
        faixas = self.aplicar_faixa(serie)
        mapa = dict(zip(self.tabela["faixa"], self.tabela["woe"]))
        return faixas.map(mapa).fillna(0.0).astype(float)


def _tabela_woe(faixas: pd.Series, alvo: pd.Series, variavel: str) -> pd.DataFrame:
    agrupado = pd.DataFrame({"faixa": faixas, "alvo": alvo}).groupby(
        "faixa", observed=True
    )["alvo"]
    tab = pd.DataFrame(
        {"total": agrupado.size(), "maus": agrupado.sum()}
    ).reset_index()
    tab["bons"] = tab["total"] - tab["maus"]

    total_maus = max(tab["maus"].sum(), 1)
    total_bons = max(tab["bons"].sum(), 1)

    tab["dist_maus"] = (tab["maus"] + AJUSTE) / (total_maus + AJUSTE * len(tab))
    tab["dist_bons"] = (tab["bons"] + AJUSTE) / (total_bons + AJUSTE * len(tab))
    tab["woe"] = np.log(tab["dist_bons"] / tab["dist_maus"])
    tab["iv_parcial"] = (tab["dist_bons"] - tab["dist_maus"]) * tab["woe"]
    tab["taxa_maus"] = tab["maus"] / tab["total"]
    tab["participacao"] = tab["total"] / tab["total"].sum()
    tab.insert(0, "variavel", variavel)
    return tab


def _cortes_por_quantil(serie: pd.Series, n_faixas: int, minimo: float) -> list[float]:
    """Cortes por quantil, colapsando faixas com massa insuficiente."""
    validos = serie.dropna()
    if validos.nunique() <= 1:
        return []

    quantis = np.linspace(0, 1, n_faixas + 1)
    cortes = sorted(set(np.quantile(validos, quantis)))
    if len(cortes) < 3:
        return []

    cortes[0], cortes[-1] = -np.inf, np.inf

    # Remove cortes que gerariam faixa abaixo da massa mínima exigida.
    while len(cortes) > 3:
        contagem = pd.cut(validos, bins=cortes, include_lowest=True).value_counts(
            normalize=True, sort=False
        )
        menor = contagem.min()
        if menor >= minimo:
            break
        indice = int(contagem.to_numpy().argmin())
        # Descarta a borda interna adjacente à faixa mais rala.
        alvo_corte = indice if indice > 0 else 1
        cortes.pop(min(alvo_corte, len(cortes) - 2))

    return cortes


def ajustar(
    df: pd.DataFrame,
    variaveis: list[str],
    alvo: str,
    n_faixas: int = 6,
    massa_minima: float = 0.05,
) -> dict[str, Binagem]:
    """Aprende a binagem e o WOE de cada variável sobre a base de treino."""
    binagens: dict[str, Binagem] = {}
    y = df[alvo]

    for var in variaveis:
        serie = df[var]
        if pd.api.types.is_numeric_dtype(serie) and serie.nunique() > 8:
            cortes = _cortes_por_quantil(serie, n_faixas, massa_minima)
            if not cortes:
                continue
            b = Binagem(variavel=var, tipo="numerica", cortes=cortes)
        else:
            # Categorias com menos de 2% da base viram OUTROS: faixa rala produz
            # WOE instável, que se degrada assim que a base muda.
            freq = serie.astype(str).value_counts(normalize=True)
            grupos = {
                k: (k if v >= 0.02 else "OUTROS") for k, v in freq.items()
            }
            b = Binagem(variavel=var, tipo="categorica", grupos=grupos)

        faixas = b.aplicar_faixa(serie)
        b.tabela = _tabela_woe(faixas, y, var)
        b.iv = float(b.tabela["iv_parcial"].sum())
        binagens[var] = b

    return binagens


def transformar(df: pd.DataFrame, binagens: dict[str, Binagem]) -> pd.DataFrame:
    """Aplica o WOE aprendido, devolvendo a matriz de modelagem."""
    return pd.DataFrame(
        {f"woe_{v}": b.aplicar_woe(df[v]) for v, b in binagens.items()},
        index=df.index,
    )


def resumo_iv(binagens: dict[str, Binagem]) -> pd.DataFrame:
    dados = [{"variavel": v, "iv": b.iv} for v, b in binagens.items()]
    resumo = pd.DataFrame(dados).sort_values("iv", ascending=False)
    resumo["forca"] = pd.cut(
        resumo["iv"],
        bins=[-np.inf, 0.02, 0.10, 0.30, 0.50, np.inf],
        labels=["irrelevante", "fraca", "media", "forte", "suspeita"],
    ).astype(str)
    return resumo.reset_index(drop=True)


def tabelas_completas(binagens: dict[str, Binagem]) -> pd.DataFrame:
    return pd.concat([b.tabela for b in binagens.values()], ignore_index=True)
