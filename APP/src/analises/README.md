# Análises complementares da qualificação

Scripts que geram os valores do texto que ainda não estavam no repositório: testes estatísticos com dependência temporal, frações menores da área e robustez das classes de risco. Nenhum deles treina modelo; todos leem previsões e séries já gravadas.

Rodar a partir de `APP/`, nesta ordem. As saídas vão para `data/processed_analises/resultados/`.

| Script | O que faz | Saídas | Onde aparece no texto |
|---|---|---|---|
| `01_grade_g2_extra.py` | Captura do modelo final da grade em 1%, 2%, 5%, 10% e 20% da área, ponta a ponta e na seca | `g2_extra_mensal.csv`, `g2_extra_resumo.csv` | Cap. 5, nível 2 |
| `02_testes_dependencia.py` | 46 comparações com Diebold-Mariano (fatores para h = 1 e h = 3), blocos móveis de 3 meses, Wilcoxon e Holm por família | `testes_dependencia.csv` | Cap. 5 e 6; Apêndice, testes com dependência temporal |
| `03_classes_oof.py` | Classes com a escala do perigo fora da amostra: distribuição, H3, sensibilidade de ±20%, veto, testes de H2 e SMAA (10.000 sorteios, semente 42) | `classes_oof_resumo.json`, `hibrido_oof_mensal_completo.csv`, `sensibilidade_oof.csv`, `veto_oof.csv`, `testes_h2_oof.csv`, `robustez_pesos_oof.csv` | Cap. 5, vulnerabilidade; Apêndice, robustez das classes |
| `04_peso_perigo.py` | Entropia das classes com o peso do perigo em 0,49; 0,50; 0,51; 0,55; 0,60 | `peso_perigo.csv` | Cap. 5; Apêndice, robustez das classes |
| `05_corte_treino.py` | Corte 0,75 contra 0,6875, só no treino (2021-2023, previsões fora da amostra) | `corte_treino.csv` | Cap. 7; Apêndice, robustez das classes |

Observações:
- A família "H2" do script 02 usa as classes da versão anterior da escala do perigo. Os valores oficiais de H2 são os de `testes_h2_oof.csv`, do script 03.
- O script 02 depende da saída do script 01. Os scripts 04 e 05 usam as funções do script 03.
- A pasta `saidas_esperadas/` traz as saídas obtidas com o commit 53fef6d, para conferência.
