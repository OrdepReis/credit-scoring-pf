"""Pipeline completo: base bruta -> scorecard -> política de corte -> relatório.

Uso:
    uv run pipeline.py                 # execução padrão
    uv run pipeline.py --apetite 0.15  # fixa teto de inadimplência da carteira
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, "src")

from scoring import config, dados, graficos, metricas, modelo, politica, woe  # noqa: E402


def executar(apetite: float | None) -> dict:
    print("[1/7] Baixando e preparando a base...")
    df = dados.carregar()
    print(f"      {len(df):,} contratos | inadimplência global "
          f"{df[config.ALVO].mean():.2%}".replace(",", "."))

    treino, teste = train_test_split(
        df,
        test_size=config.PROPORCAO_TESTE,
        random_state=config.SEMENTE,
        stratify=df[config.ALVO],
    )
    print(f"[2/7] Partição: {len(treino):,} treino / {len(teste):,} teste".replace(",", "."))

    print("[3/7] Binagem, WOE e seleção de variáveis...")
    variaveis = dados.variaveis_candidatas(treino)
    card = modelo.treinar(treino, variaveis)
    resumo = woe.resumo_iv(card.binagens)
    selecionadas = [c.removeprefix("woe_") for c in card.colunas]
    print(f"      {len(variaveis)} candidatas -> {len(selecionadas)} selecionadas")
    print(f"      variáveis vedadas fora do modelo: {', '.join(config.VARIAVEIS_VEDADAS)}")

    print("[4/7] Avaliando discriminação e estabilidade...")
    score_treino = card.pontuar(treino)
    score_teste = card.pontuar(teste)
    y_treino = treino[config.ALVO].to_numpy()
    y_teste = teste[config.ALVO].to_numpy()

    ks_treino = metricas.ks(y_treino, score_treino)
    ks_teste = metricas.ks(y_teste, score_teste)
    # AUC e Gini exigem escore orientado ao evento; o score é orientado à
    # adimplência, então a avaliação usa a probabilidade de inadimplência.
    prob_teste = card.probabilidade(teste)
    auc_teste = metricas.auc(y_teste, prob_teste)
    gini_teste = metricas.gini(y_teste, prob_teste)
    valor_psi, detalhe_psi = metricas.psi(score_treino, score_teste)

    faixas_teste = card.faixas(score_teste)
    tabela_faixa = metricas.tabela_por_faixa(y_teste, score_teste, faixas_teste)
    tabela_faixa = tabela_faixa.sort_values("score_medio")
    eh_monotonica = metricas.monotonica(tabela_faixa["taxa_inadimplencia"])

    print(f"      KS treino {ks_treino:.3f} | KS teste {ks_teste:.3f} | "
          f"Gini {gini_teste:.3f} | PSI {valor_psi:.4f}")
    print(f"      monotonicidade por faixa: {'ok' if eh_monotonica else 'FALHOU'}")

    print("[5/7] Construindo a política de corte...")
    curva = politica.curva_corte(y_teste, score_teste)
    otimo = politica.corte_otimo(curva)
    escolhido = otimo
    criterio = "máximo resultado relativo"
    if apetite is not None:
        por_apetite = politica.corte_por_apetite(curva, apetite)
        if por_apetite:
            escolhido = por_apetite
            criterio = f"maior aprovação com inadimplência <= {apetite:.0%}"
        else:
            print(f"      nenhum corte atinge inadimplência <= {apetite:.0%}; "
                  "mantido o corte de máximo resultado")
    print(f"      corte {escolhido['corte']:.0f} ({criterio}): "
          f"aprova {escolhido['taxa_aprovacao']:.1%} da demanda com "
          f"{escolhido['taxa_inadimplencia_aprovados']:.2%} de inadimplência")

    print("[6/7] Teste de equidade sobre atributos vedados...")
    equidade = {
        atributo: politica.teste_equidade(teste, score_teste, escolhido["corte"], atributo)
        for atributo in config.VARIAVEIS_VEDADAS
    }
    alertas = sum(int((t["alerta"] == "INVESTIGAR").sum()) for t in equidade.values())
    print(f"      grupos com razão de impacto adverso < 0,80: {alertas}")

    print("[7/7] Gerando figuras e relatórios...")
    figuras = {
        "ks": graficos.curva_ks(y_teste, score_teste, ks_teste),
        "faixas": graficos.inadimplencia_por_faixa(tabela_faixa),
        "corte": graficos.curva_corte(curva, escolhido["corte"]),
        "psi": graficos.estabilidade(detalhe_psi, valor_psi),
        "iv": graficos.poder_preditivo(resumo),
    }

    config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    card.tabela_pontos().to_csv(config.DIR_RELATORIOS / "scorecard_pontos.csv", index=False)
    woe.tabelas_completas(card.binagens).to_csv(
        config.DIR_RELATORIOS / "tabelas_woe.csv", index=False
    )
    resumo.to_csv(config.DIR_RELATORIOS / "information_value.csv", index=False)
    tabela_faixa.to_csv(config.DIR_RELATORIOS / "inadimplencia_por_faixa.csv", index=False)
    curva.to_csv(config.DIR_RELATORIOS / "curva_ponto_corte.csv", index=False)
    pd.concat(
        [t.assign(atributo=a) for a, t in equidade.items()], ignore_index=True
    ).to_csv(config.DIR_RELATORIOS / "teste_equidade.csv", index=False)

    resultado = {
        "contratos": int(len(df)),
        "inadimplencia_global": float(df[config.ALVO].mean()),
        "variaveis_candidatas": len(variaveis),
        "variaveis_selecionadas": selecionadas,
        "variaveis_vedadas": config.VARIAVEIS_VEDADAS,
        "ks_treino": round(ks_treino, 4),
        "ks_teste": round(ks_teste, 4),
        "gini_teste": round(gini_teste, 4),
        "auc_teste": round(auc_teste, 4),
        "psi_treino_teste": round(valor_psi, 4),
        "monotonicidade_por_faixa": bool(eh_monotonica),
        "criterio_corte": criterio,
        "corte": int(escolhido["corte"]),
        "taxa_aprovacao": round(escolhido["taxa_aprovacao"], 4),
        "inadimplencia_aprovados": round(escolhido["taxa_inadimplencia_aprovados"], 4),
        "reducao_inadimplencia_vs_sem_politica": round(
            1 - escolhido["taxa_inadimplencia_aprovados"] / df[config.ALVO].mean(), 4
        ),
        "grupos_com_impacto_adverso": alertas,
        "figuras": figuras,
    }

    with open(config.DIR_RELATORIOS / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)

    print(f"\nArtefatos em {config.DIR_RELATORIOS}")
    return resultado


def main() -> int:
    parser = argparse.ArgumentParser(description="Scorecard de crédito PF")
    parser.add_argument(
        "--apetite",
        type=float,
        default=None,
        help="teto de inadimplência da carteira aprovada (ex.: 0.15)",
    )
    args = parser.parse_args()
    np.random.seed(config.SEMENTE)
    executar(args.apetite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
