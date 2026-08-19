"""Parâmetros de negócio e de modelagem do scorecard.

Concentra em um único lugar toda decisão discricionária do projeto, para que a
política resultante seja auditável: quem lê este arquivo sabe exatamente quais
premissas produziram o score, sem precisar ler o pipeline.
"""

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DIR_DADOS = RAIZ / "data"
DIR_RELATORIOS = RAIZ / "reports"
DIR_FIGURAS = DIR_RELATORIOS / "figuras"

URL_BASE = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)
ARQUIVO_XLS = "default of credit card clients.xls"

ALVO = "inadimplente"
SEMENTE = 42
PROPORCAO_TESTE = 0.30

# Variáveis deliberadamente excluídas da modelagem.
# SEX e MARRIAGE são atributos protegidos: usá-los como preditores em política
# de crédito é vedado pela prática de fair lending e sustenta alegação de
# discriminação. Ficam fora do modelo e entram apenas no teste de equidade.
VARIAVEIS_VEDADAS = ["SEX", "MARRIAGE"]

# Corte de Information Value para seleção de variáveis.
# Abaixo de 0,02 a variável não discrimina e sai do modelo.
IV_MINIMO = 0.02

# IV acima de 0,50 não reprova a variável automaticamente: dispara revisão de
# vazamento. Em scorecard comportamental, histórico de atraso legitimamente
# atinge IV alto — é a informação mais preditiva que a instituição possui, e
# descartá-la por regra mecânica destrói poder discriminante sem ganho de
# governança. Só entram no modelo as que passaram por revisão e constam abaixo.
IV_REVISAO = 0.50
VARIAVEIS_COMPORTAMENTAIS_APROVADAS = [
    "PAY_0",
    "PAY_2",
    "atraso_atual",
    "atraso_max_6m",
    "meses_em_atraso_6m",
    "meses_atraso_grave_6m",
]

# Correlação de Spearman acima da qual duas variáveis são consideradas
# redundantes; mantém-se a de maior IV.
CORRELACAO_MAXIMA = 0.75

# Escala do scorecard (convenção de mercado).
# 600 pontos equivalem a odds de 50:1 (50 adimplentes para 1 inadimplente) e
# cada 20 pontos dobram a odds.
PONTOS_BASE = 600
ODDS_BASE = 50.0
PDO = 20  # points to double the odds

# Faixas de score da política, definidas por quantil da distribuição de treino.
# Faixa fixa em pontos absolutos deixa bandas vazias quando o score se concentra;
# por quantil, toda faixa tem massa e a régua de risco permanece utilizável.
QUANTIS_FAIXA = [0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
ROTULOS_FAIXA = ["F (pior)", "E", "D", "C", "B", "A (melhor)"]

# Tamanho mínimo de grupo para o teste de equidade produzir conclusão.
# Abaixo disso a razão de impacto adverso oscila por ruído amostral.
MINIMO_GRUPO_EQUIDADE = 100

# Premissas de P&L para a curva de ponto de corte.
# Valores ilustrativos e declarados: o objetivo é demonstrar o método de
# escolha de cutoff, não estimar a margem real de uma carteira específica.
MARGEM_POR_ADIMPLENTE = 1.0  # unidade de receita por contrato que paga
PERDA_POR_INADIMPLENTE = 4.0  # unidade de perda por contrato que não paga
