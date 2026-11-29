# Classes de Risco ELECTRE Tri-B com Calibração OOF do Perigo (Etapa 20)

Comparação das classes ELECTRE Tri-B no teste (2024–2025, 3.456 município-meses) entre a calibração oficial (`obs`, ECDF do `y` observado no treino) e a calibração fora da amostra (`oof`, ECDF das 5.184 previsões OOF do treino em 2021–2023). Pesos, perfis, limiares, atributos, hiperparâmetros e previsões de teste mantidos inalterados.

## 1. Resultado das três checagens obrigatórias

1. **Checagem 1 (total de previsões OOF no treino):** **5.184** previsões (144 municípios × 36 meses) — **APROVADA**.
2. **Checagem 2 (reprodução da versão `obs` vs oficial):** **3.456 / 3.456** (100,00%) idênticas a `electre_classes_teste.parquet` — **APROVADA**.
3. **Checagem 3 (medidas de referência, |diferença| ≤ 0,1):** todas as medidas aprovadas dentro da tolerância — **APROVADA**.

## 2. Tabela `obs` × `oof` completa

| Medida | `obs` | `oof` | Referência `obs` | Referência `oof` |
|---|---:|---:|---:|---:|
| Baixo (%) | 51,16 | 61,34 | 51,2 | 61,3 |
| Moderado (%) | 35,88 | 26,59 | 35,9 | 26,6 |
| Alto (%) | 9,61 | 8,77 | 9,6 | 8,8 |
| Critico (%) | 3,36 | 3,30 | 3,4 | 3,3 |
| Municipio-meses que mudam de classe (%) | – | 11,14 | – | 11,1 |
| Captura@15 hibrido B, total (%) | 45,11 | 45,25 | 45,1 | 45,3 |
| Captura@15 hibrido B, fogo em floresta (%) | 47,46 | 47,57 | 47,5 | 47,6 |
| Entropia normalizada, moda anual 2024 | 0,849 | 0,809 | 0,848 | 0,808 |
| Entropia normalizada, moda anual 2025 | 0,848 | 0,804 | 0,849 | 0,804 |

## 3. Top-15 municípios de classe mais alta em setembro de 2024 (coincidência: **15 / 15**)

| Pos. | `obs` — Município (`cd_mun`) | Classe `obs` | Prev. `obs` | `oof` — Município (`cd_mun`) | Classe `oof` | Prev. `oof` |
|---:|---|---|---:|---|---|---:|
| 1 | Portel (`1505809`) | Critico | 2.692,4 | Portel (`1505809`) | Critico | 2.692,4 |
| 2 | Pacajá (`1505486`) | Critico | 2.625,9 | Pacajá (`1505486`) | Critico | 2.625,9 |
| 3 | Novo Repartimento (`1505064`) | Critico | 1.567,0 | Novo Repartimento (`1505064`) | Critico | 1.567,0 |
| 4 | Aveiro (`1501006`) | Critico | 1.346,9 | Aveiro (`1501006`) | Critico | 1.346,9 |
| 5 | Moju (`1504703`) | Critico | 1.297,9 | Moju (`1504703`) | Critico | 1.297,9 |
| 6 | Placas (`1505650`) | Critico | 1.219,2 | Placas (`1505650`) | Critico | 1.219,2 |
| 7 | Tailândia (`1507953`) | Critico | 973,0 | Tailândia (`1507953`) | Critico | 973,0 |
| 8 | Anapu (`1500859`) | Critico | 972,0 | Anapu (`1500859`) | Critico | 972,0 |
| 9 | Mojuí dos Campos (`1504752`) | Critico | 935,1 | Mojuí dos Campos (`1504752`) | Critico | 935,1 |
| 10 | Dom Eliseu (`1502939`) | Critico | 793,1 | Dom Eliseu (`1502939`) | Critico | 793,1 |
| 11 | Uruará (`1508159`) | Critico | 711,7 | Uruará (`1508159`) | Critico | 711,7 |
| 12 | Medicilândia (`1504455`) | Critico | 558,4 | Medicilândia (`1504455`) | Critico | 558,4 |
| 13 | São Félix do Xingu (`1507300`) | Alto | 9.995,9 | São Félix do Xingu (`1507300`) | Alto | 9.995,9 |
| 14 | Novo Progresso (`1505031`) | Alto | 5.002,8 | Novo Progresso (`1505031`) | Alto | 5.002,8 |
| 15 | Rurópolis (`1506195`) | Alto | 1.924,0 | Rurópolis (`1506195`) | Alto | 1.924,0 |

## 4. Tempo de execução

- Tempo total da Etapa 20: **1,3 s**
