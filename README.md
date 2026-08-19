# Scorecard de crédito pessoa física

Modelo de risco de crédito PF construído de ponta a ponta: da base bruta à **política de
corte** que uma área de crédito conseguiria homologar, implementar em motor e defender
em auditoria.

Não é um notebook de acurácia. A entrega final é uma tabela de pontos, um ponto de corte
justificado por apetite de risco e um teste de equidade — os três artefatos que um comitê
de crédito realmente pede.

**Base:** [UCI 350 — Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
· 30.000 contratos · 6 ciclos observados · inadimplência global de 22,12%.

---

## Resultado

| Indicador | Valor | Leitura |
|---|---|---|
| KS (teste) | **0,400** | acima de 0,30, o patamar mínimo para sustentar política |
| Gini (teste) | **0,518** | AUC de 0,759 |
| KS treino → teste | 0,412 → 0,400 | queda de 1,2 p.p.: sem sobreajuste relevante |
| PSI treino × teste | **0,0014** | muito abaixo de 0,10 — população estável |
| Monotonicidade por faixa | **sim** | inadimplência cai a cada faixa, de 68,0% a 6,0% |
| Grupos com impacto adverso | **0** | nenhuma razão abaixo de 0,80 entre grupos relevantes |

**Política resultante** (apetite de 12% de inadimplência): corte em **534 pontos**,
aprovando **64,4%** da demanda com **11,92%** de inadimplência na carteira aprovada —
**46,1% menos** inadimplência do que aprovar toda a demanda (22,12%).

| Faixa | Contratos | Participação | Inadimplência |
|---|---:|---:|---:|
| F (pior) | 897 | 10,0% | **68,0%** |
| E | 1.343 | 14,9% | 36,9% |
| D | 2.236 | 24,8% | 19,0% |
| C | 2.283 | 25,4% | 12,9% |
| B | 1.295 | 14,4% | 8,4% |
| A (melhor) | 946 | 10,5% | **6,0%** |

A pior faixa concentra **11 vezes** mais inadimplência que a melhor.

![Separação entre adimplentes e inadimplentes](reports/figuras/ks.png)
![Trade-off de política](reports/figuras/curva_corte.png)

---

## Como o modelo foi construído

**1. Engenharia de variáveis com sentido de negócio.** As 23 candidatas não são as colunas
cruas: são severidade e persistência de atraso, utilização do limite, razão de pagamento,
cobertura da dívida e tendência de endividamento — o que a esteira observa de fato.

**2. Binagem e WOE.** Cada variável é discretizada e convertida em *Weight of Evidence*.
Isso lineariza a relação com o log-odds, trata ausentes como categoria própria e torna
cada ponto do score rastreável até uma faixa concreta — requisito de explicabilidade
para auditoria.

**3. Seleção com revisão de vazamento.** IV abaixo de 0,02 elimina a variável. IV acima
de 0,50 **não** elimina: dispara revisão. Em scorecard comportamental, histórico de
atraso legitimamente atinge IV alto, e descartá-lo por regra mecânica destruiria poder
preditivo sem ganho de governança. Só entram as que constam da lista revisada em
[`config.py`](src/scoring/config.py). Variáveis redundantes (Spearman ≥ 0,75) saem,
mantendo a de maior IV.

**4. Regressão logística sobre WOE**, convertida em pontos pela escala de mercado —
600 pontos para odds de 50:1, PDO de 20. A saída é a
[tabela de pontos](reports/scorecard_pontos.csv), não um objeto serializado: é o que o
motor implementa e o auditor confere.

**5. Faixas por quantil do treino, congeladas.** Faixas fixas em pontos absolutos deixam
bandas vazias quando o score se concentra. Recalibrá-las no teste mascararia justamente
o deslocamento de população que o PSI existe para detectar.

**6. Política de corte por apetite.** A curva de corte responde à pergunta do comitê:
aprovando a partir deste score, quanto da demanda eu atendo e com que perda. O corte não
é escolha do analista — é consequência aritmética do teto de risco que a diretoria fixa.

---

## Decisões de compliance

**Atributos protegidos ficam fora do modelo.** `SEX` e `MARRIAGE` não são preditores.
Usar sexo ou estado civil em decisão de crédito sustenta alegação de discriminação, e o
ganho preditivo não compensa o risco jurídico e reputacional.

**Mas continuam sendo monitorados.** Variável aparentemente neutra pode reproduzir o
efeito por correlação. O [teste de equidade](reports/teste_equidade.csv) compara taxa de
aprovação entre grupos e aplica a regra dos quatro quintos: razão abaixo de 0,80 vira
alerta de investigação. Grupos com menos de 100 contratos são marcados como amostra
insuficiente em vez de gerarem alarme falso — sem esse piso, um grupo de 14 contratos
dispara alerta por puro ruído amostral.

Resultado atual: **nenhum grupo relevante** abaixo do limiar.

---

## Limitações declaradas

- **Não há validação out-of-time.** A base não traz data de originação; a partição é
  aleatória estratificada. PSI entre treino e teste mede estabilidade amostral, não
  estabilidade temporal — que é a que de fato degrada modelo em produção.
- **É scorecard comportamental, não de concessão.** Depende de histórico de pagamento
  observado. Para originação de cliente novo essas variáveis não existem, e o modelo
  precisaria ser reconstruído sobre dados cadastrais e de bureau.
- **As premissas de P&L são ilustrativas.** Margem e perda unitárias em `config.py`
  demonstram o método de escolha de corte; não estimam a margem real de uma carteira.
- **A base é de Taiwan, de 2005.** Serve para demonstrar método, não para calibrar
  política no mercado brasileiro.

---

## Reprodução

```bash
uv run pipeline.py --apetite 0.12
```

Baixa a base, treina, avalia, gera figuras e escreve todos os artefatos em `reports/`.
Semente fixa: a execução é determinística.

```bash
uv run --with pytest python -m pytest -q
```

10 testes cobrindo KS, AUC, Gini, PSI, monotonicidade e reaplicação da binagem em base
nova — incluindo o caso que pega o erro mais comum dessas métricas: escore orientado à
adimplência produz Gini negativo quando avaliado como se fosse orientado ao evento.

---

## Estrutura

```
src/scoring/
  config.py     parâmetros de negócio e modelagem — toda decisão discricionária
  dados.py      aquisição, limpeza e engenharia de variáveis
  woe.py        binagem, Weight of Evidence e Information Value
  modelo.py     regressão logística e conversão em tabela de pontos
  metricas.py   KS, AUC, Gini, PSI e monotonicidade
  politica.py   curva de corte, apetite de risco e teste de equidade
  graficos.py   figuras do relatório
pipeline.py     orquestração de ponta a ponta
reports/        artefatos gerados (CSV, JSON e figuras)
```

**Stack:** Python · pandas · scikit-learn · matplotlib · pytest · uv

---

João Pedro Da Silva Reis · [github.com/OrdepReis](https://github.com/OrdepReis) · joao_reis2@ufg.br
