# Comparação de Funções de Perda na Validação (Fase 3a)

Comparação estritamente na validação temporal (dobras 2022 e 2023 por origem móvel, semente 42). Os conjuntos de teste (2024–2025) e 2026 não foram tocados. Regra de troca: ganho mínimo de **+0,5 ponto** sobre a Poisson.

## 1. Dispersão do alvo `y` (treino, alvos até 2023-12)

| Base | Linhas | Proporção de zeros | Média | Variância | Razão var/média | P50 | P90 | P99 | Máximo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Município-mês (treino) | 6.768 | 23,73% | 147,5708 | 716.772,2636 | 4.857,14 | 7 | 239 | 2.343 | 21.667 |
| Grade 10 km — todas as células (treino) | 605.266 | 85,96% | 1,6501 | 142,4783 | 86,34 | 0 | 2 | 34 | 876 |
| Grade 5 km — todas as células (treino) | 2.384.592 | 93,46% | 0,4188 | 16,3110 | 38,94 | 0 | 0 | 9 | 468 |
| Grade 2,5 km — todas as células (treino) | 9.465.706 | 97,41% | 0,1055 | 1,8497 | 17,53 | 0 | 0 | 2 | 230 |
| Grade 5 km — top 15 municípios/mês (treino) | 759.674 | 91,63% | 0,7976 | 41,7771 | 52,38 | 0 | 0 | 19 | 468 |

## 2. Nível 1 (Município) — Validação (Captura@15)

- **Checagem obrigatória (`PARAMS_D0`, Poisson):** 2022 = 58,53%, 2023 = 54,29%, média = **56,41%** (referência: 56,4%).

| Perda | Melhor combinação | Dobra 2022 (%) | Dobra 2023 (%) | Média (%) | Diferença p/ Poisson (p.p.) |
|---|---|---:|---:|---:|---:|
| `poisson` | `{"max_depth": 5, "learning_rate": 0.03, "n_estimators": 300}` | 58,53 | 54,29 | 56,41 | 0,00 |
| `tweedie_1.2` | `{"max_depth": 3, "learning_rate": 0.03, "n_estimators": 300}` | 56,75 | 52,80 | 54,78 | -1,63 |
| `tweedie_1.5` | `{"max_depth": 5, "learning_rate": 0.03, "n_estimators": 300}` | 56,36 | 51,95 | 54,16 | -2,25 |
| `rank_pairwise` | `{"max_depth": 5, "learning_rate": 0.1, "n_estimators": 600}` | 55,09 | 53,22 | 54,16 | -2,25 |
| `rank_ndcg` | `{"max_depth": 3, "learning_rate": 0.03, "n_estimators": 300}` | 55,72 | 53,47 | 54,59 | -1,82 |

**Decisão Nível 1:** Poisson mantida

## 3. Nível 2 (Grade de 5 km) — Validação (CapturaÁrea@10%)

- **Checagem obrigatória (`PARAMS_G2`, Poisson):** 2022 = 52,38%, 2023 = 54,01%, média = **53,20%** (referência: 53,2%).

| Perda | Melhor combinação | Dobra 2022 (%) | Dobra 2023 (%) | Média (%) | Diferença p/ Poisson (p.p.) |
|---|---|---:|---:|---:|---:|
| `poisson` | `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 10}` | 52,38 | 54,01 | 53,20 | 0,00 |
| `tweedie_1.2` | `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10}` | 52,32 | 53,24 | 52,78 | -0,42 |
| `tweedie_1.5` | `{"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 1}` | 52,30 | 53,65 | 52,97 | -0,22 |
| `rank_pairwise` | `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 10}` | 50,47 | 51,81 | 51,14 | -2,06 |
| `rank_ndcg` | `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 1}` | 52,02 | 53,30 | 52,66 | -0,54 |

**Decisão Nível 2:** Poisson mantida

## 4. Tempos de execução

- Parte A (dispersão do alvo): 43,4 s
- Parte B (Nível 1 — município): 32,4 s
- Parte C (Nível 2 — grade 5 km): 2.902,9 s
- Total: 2.978,7 s
