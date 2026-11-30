"""Fase 3d: bootstrap em blocos (3 meses) e Diebold-Mariano com variância HAC, Holm por família.
Rodar a partir de APP/, depois do script 01:  python src/analises/02_testes_dependencia.py
Usa só as séries mensais já salvas; não treina nada."""
import numpy as np, pandas as pd
from scipy import stats
from pathlib import Path

R = Path('data'); OUT = Path('data/processed_analises/resultados'); OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42); B = 10000; BLOCO = 3

def pivot(df, met, col, mcol='metodo'):
    return df.pivot_table(index='mes_alvo', columns=mcol, values=col).sort_index()

def nw_lag(T):  # regra de Newey-West
    return int(np.floor(4 * (T / 100) ** (2 / 9)))

def dm(d):
    d = np.asarray(d, float); T = len(d); L = nw_lag(T); u = d - d.mean()
    s = (u @ u) / T
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / T
    est = d.mean() / np.sqrt(s / T)
    est *= np.sqrt((T - 1) / T)          # correção de Harvey, Leybourne e Newbold (1997) para h = 1
    return est, 2 * stats.t.sf(abs(est), T - 1), L

def bloco(d):
    d = np.asarray(d, float); T = len(d); nb = int(np.ceil(T / BLOCO))
    ini = rng.integers(0, T - BLOCO + 1, size=(B, nb))   # blocos móveis, sem emendar o fim no início (Künsch, 1989)
    idx = ini[:, :, None] + np.arange(BLOCO)
    m = d[idx.reshape(B, -1)[:, :T]].mean(1)
    return np.percentile(m, [2.5, 97.5])

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj

linhas = []
def familia(nome, tab, pares, metrica):
    res = []
    for a, b, rot in pares:
        d = (tab[a] - tab[b]).dropna().values
        est, p, L = dm(d); lo, hi = bloco(d)
        res.append(dict(familia=nome, metrica=metrica, modelo=a, comparado_com=b, rotulo=rot, n_meses=len(d),
                        dif_pontos=100 * d.mean(), ic_bloco_inf=100 * lo, ic_bloco_sup=100 * hi,
                        dm_estat=est, dm_lag=L, p_dm=p, p_wilcoxon=stats.wilcoxon(d).pvalue,
                        meses_melhor=int((d > 0).sum())))
    for r in res:   # mesmo teste com o fator de Harvey, Leybourne e Newbold para h = 3 (mais conservador)
        T = r['n_meses']; e3 = r['dm_estat'] / np.sqrt((T - 1) / T) * np.sqrt((T - 5 + 6 / T) / T)
        r['dm_estat_h3'] = e3; r['p_dm_h3'] = 2 * stats.t.sf(abs(e3), T - 1)
    ph = holm([r['p_dm'] for r in res]); pw = holm([r['p_wilcoxon'] for r in res]); p3 = holm([r['p_dm_h3'] for r in res])
    for r, x, y, v in zip(res, ph, pw, p3): r['p_dm_holm'] = x; r['p_wilcoxon_holm'] = y; r['p_dm_h3_holm'] = v
    linhas.extend(res)

P = 'processed/resultados/'
# Nível 1, teste 2024-2025
h = pivot(pd.read_csv(R / P / 'hibrido_mensal.csv'), None, 'captura_15')
base = pivot(pd.read_csv(R / P / 'baselines_mensal.csv'), None, 'captura_15', 'baseline')
n1 = h[['perigo_isolado', 'hibrido_B']].join(base)
familia('N1 teste', n1, [('perigo_isolado', 'climatologia_focos', 'clima'), ('perigo_isolado', 'persistencia', 'persist'),
                          ('perigo_isolado', 'historico_fixo', 'ranking fixo'), ('perigo_isolado', 'rf_inpe', 'INPE')], 'captura_15')
# H2
dn = pd.read_csv(R / P / 'dano_mensal.csv')
fl = pivot(dn, None, 'captura_floresta_15')
familia('H2', h.join(fl.add_suffix('_fl')),
        [('hibrido_B', 'perigo_isolado', 'B total'), ('hibrido_B_fl', 'perigo_isolado_fl', 'B floresta'),
         ('hibrido_B_abs_fl', 'perigo_isolado_fl', 'B km2 floresta'), ('perigo_x_floresta_fl', 'perigo_isolado_fl', 'perigo x floresta')],
        'captura_15 / floresta')
# Nível 2, teste
rec = pivot(pd.read_csv(R / 'processed_recorrencia/resultados/recorrencia_grade_mensal.csv'), None, 'captura_area_10')
g5 = pivot(pd.read_csv(R / P / 'grade_5000m_mensal.csv'), None, 'captura_area_10')
n2 = rec.join(g5[['xgboost', 'persistencia_celula', 'historico_fixo_celula']].rename(columns={'xgboost': 'G0', 'historico_fixo_celula': 'hist_5000m_orig'}))
cv = pd.read_csv(R / 'processed_convlstm/resultados/convlstm_teste_mensal.csv').set_index('mes_alvo')
n2 = n2.join(cv[['cap_area_10_convlstm']].rename(columns={'cap_area_10_convlstm': 'C1'}))
pares = [('G2_xgb_recorrencia', 'historico_fixo_celula', 'G2 x hist'), ('G2_xgb_recorrencia', 'climatologia_celula', 'G2 x clima'),
         ('G2_xgb_recorrencia', 'persistencia_celula', 'G2 x persist'), ('G2_xgb_recorrencia', 'G0', 'G2 x G0'),
         ('G2_xgb_recorrencia', 'G1_xgb_deter', 'G2 x G1'), ('G1_xgb_deter', 'G0', 'G1 x G0'),
         ('G0', 'hist_5000m_orig', 'G0 x hist'), ('G0', 'climatologia_celula', 'G0 x clima'), ('G0', 'persistencia_celula', 'G0 x persist'), ('C1', 'G1_xgb_deter', 'C1 x G1')]
tab = n2.copy()
for esc in ['10000m', '2500m']:
    g = pivot(pd.read_csv(R / P / f'grade_{esc}_mensal.csv'), None, 'captura_area_10').add_suffix('_' + esc)
    tab = tab.join(g)
    for bl in ['climatologia_celula', 'persistencia_celula', 'historico_fixo_celula']:
        pares.append((f'xgboost_{esc}', f'{bl}_{esc}', f'{esc} x {bl.split("_")[0]}'))
familia('N2 teste', tab, pares, 'captura_area_10')
# @1% e @2%
ex = pd.read_csv(OUT / 'g2_extra_mensal.csv')
for c in ['cap_1', 'cap_2']:
    t = pivot(ex, None, c)
    familia(f'N2 {c}', t, [('G2 (modelo final)', m, m) for m in t.columns if m != 'G2 (modelo final)' and 'ráculo' not in m], c)
# 2026, regime T25
g26 = pd.read_csv(R / 'processed_2026/resultados/teste2026_grade_mensal.csv').query("regime=='T25'").set_index('mes_alvo')
familia('2026 N2', g26, [('cap_area_10_g2', c, c.replace('cap_area_10_', '')) for c in
                         ['cap_area_10_hist_fixo', 'cap_area_10_clima', 'cap_area_10_persistencia', 'cap_area_10_g0', 'cap_area_10_g1']], 'captura_area_10')
m26 = pd.read_csv(R / 'processed_2026/resultados/teste2026_municipio_mensal.csv')
for reg in ['T25', 'T23']:
    t = m26.query('regime==@reg').set_index('mes_alvo')
    familia(f'2026 N1 {reg}', t, [('cap15_d0', c, c.replace('cap15_', '')) for c in ['cap15_clima', 'cap15_persistencia', 'cap15_hist_fixo']], 'captura_15')
g23 = pd.read_csv(R / 'processed_2026/resultados/teste2026_grade_mensal.csv').query("regime=='T23'").set_index('mes_alvo')
familia('2026 N2 T23', g23, [('cap_area_10_g2', c, c.replace('cap_area_10_', '')) for c in
                             ['cap_area_10_hist_fixo', 'cap_area_10_clima', 'cap_area_10_persistencia', 'cap_area_10_g0', 'cap_area_10_g1']], 'captura_area_10')

df = pd.DataFrame(linhas)
df.to_csv(OUT / 'testes_dependencia.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(df[['familia', 'rotulo', 'n_meses', 'dif_pontos', 'ic_bloco_inf', 'ic_bloco_sup', 'dm_estat', 'p_dm', 'p_dm_holm', 'p_dm_h3_holm', 'p_wilcoxon_holm', 'meses_melhor']].round(3).to_string())
