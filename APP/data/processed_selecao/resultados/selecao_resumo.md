# Escolha dos Hiperparâmetros da Grade com Top-15 Previsto (Fase 3b)

Avaliação estritamente na validação temporal (dobras 2022 e 2023 por origem móvel, semente 42). Os conjuntos de teste (2024–2025) e 2026 não foram tocados.

## 1. Checagens obrigatórias e coincidência dos top-15

- **Nível 1 (`PARAMS_D0`, Poisson):** Captura@15 2022 = 58,53%, 2023 = 54,29%, média = **56,41%** (referência: 56,4%).
- **Nível 2 (`PARAMS_G2` em `obs_t`, Poisson):** CapturaÁrea@10% 2022 = 52,38%, 2023 = 54,01%, média = **53,20%** (referência: 53,2%).
- **Coincidência média entre top-15 observado em `t` e previsto para `t+1`:** **10,33 / 15** (68,9%) nos 24 meses (2022: 10,83/15; 2023: 9,83/15; mínimo = 6, máximo = 13).

## 2. Comparação dos critérios (`obs_t` vs `prev_t1`)

- **Melhor combinação por `obs_t`:** `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 10}` — média `obs_t` = **53,20%** (2022: 52,38%, 2023: 54,01%), média `prev_t1` = 53,95% (posição 3 em `prev_t1`).
- **Melhor combinação por `prev_t1`:** `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10}` — média `prev_t1` = **54,08%** (2022: 52,36%, 2023: 55,81%), média `obs_t` = 53,17% (posição 2 em `obs_t`).
- **Correlação de Spearman entre as ordens das 16 combinações:** ρ = **0,9353** (p = 1.0720e-07).
- **Diferença em `prev_t1` entre a melhor combinação por `prev_t1` e `PARAMS_G2`:** **+0,13 p.p.** (54,08% vs 53,95%, `PARAMS_G2` em posição 3/16 em `prev_t1`).

## 3. Tabela das 16 combinações (ordenada por `prev_t1`)

| Combinação | `obs_t` 2022 (%) | `obs_t` 2023 (%) | `obs_t` média (%) | Pos. `obs_t` | `prev_t1` 2022 (%) | `prev_t1` 2023 (%) | `prev_t1` média (%) | Pos. `prev_t1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10}` | 52,49 | 53,85 | 53,17 | 2 | 52,36 | 55,81 | 54,08 | 1 |
| `{"max_depth": 4, "learning_rate": 0.1, "n_estimators": 300, "min_child_weight": 10}` | 52,26 | 53,97 | 53,12 | 3 | 52,41 | 55,55 | 53,98 | 2 |
| `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 10}` | 52,38 | 54,01 | 53,20 | 1 | 51,95 | 55,95 | 53,95 | 3 |
| `{"max_depth": 6, "learning_rate": 0.1, "n_estimators": 300, "min_child_weight": 1}` | 51,99 | 53,83 | 52,91 | 7 | 51,70 | 55,90 | 53,80 | 4 |
| `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 1}` | 52,59 | 53,58 | 53,09 | 5 | 51,94 | 55,64 | 53,79 | 5 |
| `{"max_depth": 4, "learning_rate": 0.1, "n_estimators": 300, "min_child_weight": 1}` | 52,15 | 54,04 | 53,09 | 4 | 52,06 | 55,43 | 53,74 | 6 |
| `{"max_depth": 6, "learning_rate": 0.1, "n_estimators": 300, "min_child_weight": 10}` | 52,16 | 53,60 | 52,88 | 8 | 51,90 | 55,56 | 53,73 | 7 |
| `{"max_depth": 4, "learning_rate": 0.1, "n_estimators": 600, "min_child_weight": 1}` | 51,81 | 54,28 | 53,04 | 6 | 51,85 | 55,52 | 53,68 | 8 |
| `{"max_depth": 4, "learning_rate": 0.1, "n_estimators": 600, "min_child_weight": 10}` | 52,03 | 53,49 | 52,76 | 10 | 51,98 | 55,28 | 53,63 | 9 |
| `{"max_depth": 4, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 10}` | 51,08 | 54,02 | 52,55 | 12 | 51,18 | 55,72 | 53,45 | 10 |
| `{"max_depth": 4, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 1}` | 51,82 | 53,82 | 52,82 | 9 | 51,49 | 55,40 | 53,44 | 11 |
| `{"max_depth": 6, "learning_rate": 0.1, "n_estimators": 600, "min_child_weight": 10}` | 51,72 | 53,14 | 52,43 | 13 | 51,45 | 55,42 | 53,44 | 12 |
| `{"max_depth": 6, "learning_rate": 0.05, "n_estimators": 600, "min_child_weight": 1}` | 51,43 | 53,67 | 52,55 | 11 | 50,93 | 55,76 | 53,34 | 13 |
| `{"max_depth": 6, "learning_rate": 0.1, "n_estimators": 600, "min_child_weight": 1}` | 51,28 | 53,48 | 52,38 | 15 | 51,05 | 55,35 | 53,20 | 14 |
| `{"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 1}` | 51,46 | 53,14 | 52,30 | 16 | 51,38 | 55,00 | 53,19 | 15 |
| `{"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 10}` | 51,34 | 53,46 | 52,40 | 14 | 51,29 | 55,01 | 53,15 | 16 |

## 4. Tempos de execução

- Parte A (top-15 previsto na validação): 1,6 s
- Parte B (16 combinações sob `obs_t` e `prev_t1`): 215,7 s
- Total: 217,3 s

**Decisão:** Escolha mantida
