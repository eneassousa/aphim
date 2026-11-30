"""Fase 3b: métricas extras do modelo final da grade (G2) no teste, a partir das previsões salvas.
Não treina nada. Reproduz a CapturaÁrea@10% do G2 (50,68) e dos baselines antes de calcular o resto."""
import sys, numpy as np, pandas as pd, geopandas as gpd
from pathlib import Path
D = 'data'  # rodar a partir de APP/:  python src/analises/01_grade_g2_extra.py
OUT = 'data/processed_analises/resultados'; Path(OUT).mkdir(parents=True, exist_ok=True)
g2 = pd.read_parquet(f'{D}/processed_recorrencia/resultados/recorrencia_predicoes_teste_grade.parquet')
mod = pd.read_parquet(f'{D}/processed_2026/grade_5000m_modelagem.parquet',
                      columns=['cell_id', 'mes_emissao', 'mes_alvo', 'y', 'focos_t', 'focos_media_hist_mes'])
cel = gpd.read_file(f'{D}/processed/grade_5000m_celulas.gpkg', ignore_geometry=True)[['cell_id', 'cd_mun', 'area_km2_dentro_pa']]
l1 = pd.read_parquet(f'{D}/processed/resultados/features_v2_predicoes_teste.parquet')
for d in (g2, cel, l1):
    d['cd_mun'] = d['cd_mun'].astype(str).str.zfill(7)
fixo = mod[(mod.mes_emissao >= '2019-01') & (mod.mes_emissao <= '2023-12')].groupby('cell_id').focos_t.sum().rename('fixo')
t = g2.merge(mod[['cell_id', 'mes_alvo', 'y', 'focos_t', 'focos_media_hist_mes']].rename(columns={'y': 'y_mod'}),
             on=['cell_id', 'mes_alvo'], how='left').merge(fixo, on='cell_id', how='left')
t = t.merge(cel[['cell_id', 'area_km2_dentro_pa']], on='cell_id', how='left')
print('y igual ao da base de modelagem:', bool((t.y == t.y_mod).all()), '| linhas', len(t))
t['fixo'] = t['fixo'].fillna(0)
t['oraculo'] = t['y']
MET = {'G2 (modelo final)': 'pred_g2', 'Histórico fixo da célula': 'fixo',
       'Climatologia da célula': 'focos_media_hist_mes', 'Persistência da célula': 'focos_t', 'Oráculo': 'oraculo'}
PCTS = [1, 2, 5, 10, 20]
reg = []
for m in sorted(t.mes_alvo.unique()):
    top = l1[l1.mes_alvo == m].sort_values(['pred_vencedor', 'cd_mun'], ascending=[False, True]).cd_mun.head(15).tolist()
    dm = t[t.mes_alvo == m]
    foc_pa = dm.y.sum()
    sub = dm[dm.cd_mun.isin(top)]
    for nome, col in MET.items():
        cap = {k: 0.0 for k in PCTS}; area = {k: 0.0 for k in PCTS}; tot = 0.0
        for _, gm in sub.groupby('cd_mun'):
            tot += gm.y.sum()
            s = gm.sort_values([col, 'cell_id'], ascending=[False, True])
            a = s.area_km2_dentro_pa.values; ca = np.cumsum(a); A = ca[-1]
            for k in PCTS:
                mk = (ca - a) < k / 100 * A
                cap[k] += s.y.values[mk].sum(); area[k] += a[mk].sum()
        r = dict(mes_alvo=m, metodo=nome, focos_top15=tot, focos_pa=foc_pa)
        for k in PCTS:
            r[f'cap_{k}'] = cap[k] / tot if tot else 0; r[f'foc_{k}'] = cap[k]; r[f'area_km2_{k}'] = area[k]
        r['ponta_10'] = cap[10] / foc_pa if foc_pa else 0
        reg.append(r)
M = pd.DataFrame(reg); M.to_csv(f'{OUT}/g2_extra_mensal.csv', index=False)
seca = M.mes_alvo.str[5:7].astype(int).between(7, 11)
res = []
for nome, g in M.groupby('metodo', sort=False):
    r = {'metodo': nome}
    for k in PCTS:
        r[f'@{k}% méd'] = 100 * g[f'cap_{k}'].mean()
        r[f'@{k}% agr'] = 100 * g[f'foc_{k}'].sum() / g.focos_top15.sum()
    r['ponta méd'] = 100 * g.ponta_10.mean(); r['ponta agr'] = 100 * g.foc_10.sum() / g.focos_pa.sum()
    r['@10% seca'] = 100 * g[seca.loc[g.index]].cap_10.mean()
    for k in PCTS:
        r[f'km² @{k}% (15 mun.)'] = g[f'area_km2_{k}'].mean()
    res.append(r)
R = pd.DataFrame(res); R.to_csv(f'{OUT}/g2_extra_resumo.csv', index=False)
pd.set_option('display.width', 250); print(R.round(1).T.to_string())
