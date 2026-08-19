"""Testes das métricas de risco: separação, estabilidade e monotonicidade."""

import numpy as np
import pandas as pd
import pytest

from scoring import metricas, woe


def test_ks_separacao_perfeita():
    y = np.array([0] * 50 + [1] * 50)
    escore = np.concatenate([np.linspace(600, 800, 50), np.linspace(300, 500, 50)])
    assert metricas.ks(y, escore) == pytest.approx(1.0, abs=1e-9)


def test_ks_sem_poder_discriminante():
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, 4000)
    escore = rng.normal(600, 40, 4000)
    assert metricas.ks(y, escore) < 0.10


def test_auc_coerente_com_gini():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 1000)
    escore = rng.normal(0, 1, 1000) - y * 0.8
    a = metricas.auc(y, escore)
    assert metricas.gini(y, escore) == pytest.approx(2 * a - 1)


def test_auc_invariante_a_transformacao_monotonica():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 800)
    escore = rng.normal(500, 60, 800) - y * 30
    assert metricas.auc(y, escore) == pytest.approx(
        metricas.auc(y, escore * 2 + 100), abs=1e-9
    )


def test_psi_nulo_para_mesma_populacao():
    rng = np.random.default_rng(11)
    amostra = rng.normal(600, 50, 5000)
    valor, detalhe = metricas.psi(amostra, amostra)
    assert valor == pytest.approx(0.0, abs=1e-9)
    assert len(detalhe) == 10


def test_psi_detecta_deslocamento_de_populacao():
    rng = np.random.default_rng(13)
    referencia = rng.normal(600, 50, 5000)
    deslocada = rng.normal(660, 50, 5000)
    valor, _ = metricas.psi(referencia, deslocada)
    assert valor > 0.25  # faixa que exige revisão do modelo


def test_monotonicidade():
    assert metricas.monotonica(pd.Series([0.40, 0.28, 0.15, 0.07]))
    assert not metricas.monotonica(pd.Series([0.40, 0.28, 0.31, 0.07]))


def test_tabela_por_faixa_soma_a_populacao():
    y = np.array([0, 1, 0, 1, 1, 0])
    escore = np.array([700, 400, 650, 380, 420, 690])
    faixas = pd.Series(["A", "F", "A", "F", "F", "A"])
    tab = metricas.tabela_por_faixa(y, escore, faixas)
    assert tab["contratos"].sum() == 6
    assert tab["participacao"].sum() == pytest.approx(1.0)


def test_woe_sinal_indica_risco():
    """WOE negativo deve marcar a faixa com mais inadimplência."""
    df = pd.DataFrame(
        {
            "x": [1] * 100 + [9] * 100,
            "alvo": [1] * 80 + [0] * 20 + [0] * 95 + [1] * 5,
        }
    )
    binagens = woe.ajustar(df, ["x"], "alvo", n_faixas=2, massa_minima=0.1)
    tabela = binagens["x"].tabela.sort_values("taxa_maus", ascending=False)
    assert tabela.iloc[0]["woe"] < 0 < tabela.iloc[-1]["woe"]
    assert binagens["x"].iv > 0.5  # separação quase total


def test_woe_reaplicavel_em_base_nova():
    rng = np.random.default_rng(5)
    treino = pd.DataFrame(
        {"x": rng.normal(0, 1, 1000), "alvo": rng.integers(0, 2, 1000)}
    )
    binagens = woe.ajustar(treino, ["x"], "alvo")
    novo = pd.DataFrame({"x": rng.normal(0, 1, 50)})
    transformado = woe.transformar(novo, binagens)
    assert transformado.shape == (50, 1)
    assert transformado.notna().all().all()
