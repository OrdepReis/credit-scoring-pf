"""Figuras do relatório, no mesmo sistema visual do portfólio."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

PAPEL = "#FAF9F5"
TINTA = "#191917"
GRAFITE = "#57534E"
ACENTO = "#C15F3C"
APOIO = "#7C8B7A"
LINHA = "#E4E0D6"


def _base(figsize=(7.2, 4.0)):
    fig, ax = plt.subplots(figsize=figsize, dpi=160)
    fig.patch.set_facecolor(PAPEL)
    ax.set_facecolor(PAPEL)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(LINHA)
    ax.tick_params(colors=GRAFITE, labelsize=8)
    ax.grid(axis="y", color=LINHA, linewidth=0.7)
    ax.set_axisbelow(True)
    return fig, ax


def _salvar(fig, nome: str) -> str:
    config.DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    caminho = config.DIR_FIGURAS / nome
    fig.tight_layout()
    fig.savefig(caminho, facecolor=PAPEL)
    plt.close(fig)
    return str(caminho.relative_to(config.RAIZ)).replace("\\", "/")


def curva_ks(y: np.ndarray, escore: np.ndarray, valor_ks: float) -> str:
    ordem = np.argsort(escore)
    y_ord = np.asarray(y)[ordem]
    maus = np.cumsum(y_ord) / max(y_ord.sum(), 1)
    bons = np.cumsum(1 - y_ord) / max((1 - y_ord).sum(), 1)
    eixo = np.linspace(0, 1, len(y_ord))

    fig, ax = _base()
    ax.plot(eixo, maus, color=ACENTO, lw=1.8, label="Inadimplentes")
    ax.plot(eixo, bons, color=TINTA, lw=1.8, label="Adimplentes")

    i = int(np.argmax(np.abs(maus - bons)))
    ax.vlines(eixo[i], bons[i], maus[i], color=GRAFITE, ls="--", lw=1.2)
    ax.annotate(
        f"KS = {valor_ks:.3f}",
        xy=(eixo[i], (maus[i] + bons[i]) / 2),
        xytext=(8, 0),
        textcoords="offset points",
        fontsize=9,
        color=TINTA,
        weight="bold",
    )
    ax.set_xlabel("População ordenada por score (pior → melhor)", fontsize=8.5)
    ax.set_ylabel("Distribuição acumulada", fontsize=8.5)
    ax.set_title("Separação entre adimplentes e inadimplentes", color=TINTA, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=GRAFITE)
    return _salvar(fig, "ks.png")


def inadimplencia_por_faixa(tabela: pd.DataFrame) -> str:
    fig, ax = _base()
    ax.bar(tabela["faixa"], tabela["taxa_inadimplencia"] * 100, color=ACENTO, width=0.6)
    for x, y in zip(tabela["faixa"], tabela["taxa_inadimplencia"] * 100):
        ax.text(x, y + 0.6, f"{y:.1f}%", ha="center", fontsize=8, color=TINTA)
    ax.set_ylabel("Inadimplência observada (%)", fontsize=8.5)
    ax.set_title("Taxa de inadimplência por faixa de score", color=TINTA, fontsize=10.5, loc="left")
    return _salvar(fig, "inadimplencia_faixa.png")


def curva_corte(curva: pd.DataFrame, corte_escolhido: float) -> str:
    fig, ax = _base()
    ax.plot(
        curva["corte"],
        curva["taxa_aprovacao"] * 100,
        color=TINTA,
        lw=1.8,
        label="Taxa de aprovação (%)",
    )
    ax.plot(
        curva["corte"],
        curva["taxa_inadimplencia_aprovados"] * 100,
        color=ACENTO,
        lw=1.8,
        label="Inadimplência da carteira aprovada (%)",
    )
    ax.axvline(corte_escolhido, color=GRAFITE, ls="--", lw=1.2)
    ax.annotate(
        f"corte {corte_escolhido:.0f}",
        xy=(corte_escolhido, ax.get_ylim()[1] * 0.92),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        color=TINTA,
        weight="bold",
    )
    ax.set_xlabel("Ponto de corte do score", fontsize=8.5)
    ax.set_title("Trade-off de política: volume contra risco", color=TINTA, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=GRAFITE)
    return _salvar(fig, "curva_corte.png")


def estabilidade(detalhe_psi: pd.DataFrame, valor_psi: float) -> str:
    fig, ax = _base()
    x = np.arange(len(detalhe_psi))
    ax.bar(x - 0.19, detalhe_psi["pct_referencia"] * 100, width=0.38, color=TINTA, label="Treino")
    ax.bar(x + 0.19, detalhe_psi["pct_atual"] * 100, width=0.38, color=ACENTO, label="Teste")
    ax.set_xticks(x)
    ax.set_xticklabels([f"D{i + 1}" for i in x], fontsize=8)
    ax.set_ylabel("Participação (%)", fontsize=8.5)
    ax.set_title(
        f"Estabilidade da distribuição de score — PSI = {valor_psi:.4f}",
        color=TINTA,
        fontsize=10.5,
        loc="left",
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=GRAFITE)
    return _salvar(fig, "psi.png")


def poder_preditivo(resumo_iv: pd.DataFrame, topo: int = 12) -> str:
    dados = resumo_iv.head(topo).iloc[::-1]
    fig, ax = _base(figsize=(7.2, 4.6))
    cores = [ACENTO if v >= 0.10 else APOIO for v in dados["iv"]]
    ax.barh(dados["variavel"], dados["iv"], color=cores, height=0.62)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=LINHA, linewidth=0.7)
    ax.set_xlabel("Information Value", fontsize=8.5)
    ax.set_title("Poder preditivo por variável", color=TINTA, fontsize=10.5, loc="left")
    return _salvar(fig, "iv.png")
