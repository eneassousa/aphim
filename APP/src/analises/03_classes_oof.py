"""Fase 3f: tudo o que o texto relata sobre as classes, refeito com a escala do perigo calibrada fora da amostra
(ECDF das 5.184 previsões de data/processed_oof/resultados/predicoes_oof_treino.parquet, commit 53fef6d).
Roda a partir de APP/:  python src/analises/03_classes_oof.py
Saídas: classes_oof_resumo.json, hibrido_oof_mensal_completo.csv, sensibilidade_oof.csv, veto_oof.csv, testes_h2_oof.csv,
robustez_pesos_oof.csv (SMAA, 10.000 rodadas por cenário, semente 42)."""
import importlib.util, sys, json, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/processed_analises/resultados'); OUT.mkdir(parents=True, exist_ok=True)
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
E5 = load('e5', 'src/processamento/05_vulnerabilidade_electre.py')
cfg = E5.carregar_config(); mc = cfg['multicriterio']; w, cr, w_n2 = E5.calcular_ahp(mc)
P = Path(cfg['caminhos']['processed'])
z = lambda d: d.assign(cd_mun=d.cd_mun.astype(str).str.zfill(7))
mod = z(pd.read_parquet(P / 'aphim_modelagem_v2.parquet')); prev = z(pd.read_parquet(P / 'resultados/features_v2_predicoes_teste.parquet'))
tr = mod[mod.conjunto == 'treino']; te = mod[mod.conjunto == 'teste'].merge(prev[['cd_mun', 'mes_alvo', 'pred_vencedor']], on=['cd_mun', 'mes_alvo'])
dano = z(pd.read_parquet(P / 'focos_dano_municipio_mes.parquet')); dcol = 'mes' if 'mes' in dano.columns else 'mes_alvo'
te = te.merge(dano[['cd_mun', dcol, 'focos_floresta']].rename(columns={dcol: 'mes_alvo'}), on=['cd_mun', 'mes_alvo'], how='left')
te = te.sort_values(['mes_alvo', 'cd_mun']).reset_index(drop=True)
oof = np.sort(pd.read_parquet('data/processed_oof/resultados/predicoes_oof_treino.parquet').pred_oof.values.astype(float)); assert len(oof) == 5184
ecdf = lambda v: (lambda arr: (lambda x: np.searchsorted(arr, x, side='right') / len(arr)))(np.sort(np.asarray(v, float)))
Fp = {'obs': ecdf(tr.y.values), 'oof': ecdf(oof)}
Fd, Fk, Ff, Fr = ecdf(tr.desmat_pct_area_prodes.values), ecdf(tr.desmat_km2_prodes.values), ecdf(tr.pct_floresta.values), ecdf(-tr.renda_pc.values)
def Gm(cal, km2=False):
    return np.column_stack([Fp[cal](te.pred_vencedor.values), (Fk(te.desmat_km2_prodes.values) if km2 else Fd(te.desmat_pct_area_prodes.values)),
                            Ff(te.pct_floresta.values), Fr(-te.renda_pc.values)])
q, p, lam = float(mc['electre']['limiar_q_percentil']), float(mc['electre']['limiar_p_percentil']), float(mc['electre']['corte_lambda'])
perf = [float(x) for x in mc['electre']['quantis_perfis']]
CRIT = ['perigo', 'desmat_pct_area_prodes', 'pct_floresta', 'renda_pc']; W0 = np.array([w[c] for c in CRIT])
def conc(G):
    out = []
    for h in range(3):
        d = G - perf[h]; c = np.clip((d + p) / (p - q), 0, 1); c[d >= -q] = 1; out.append(c)
    return np.stack(out)
def classes(Cp, Wm):
    C = np.einsum('hnj,sj->shn', Cp, Wm) >= lam - 1e-12
    cls = np.ones(C.shape[::2], int); cls = np.where(C[:, 0], 2, cls); cls = np.where(C[:, 1], 3, cls); cls = np.where(C[:, 2], 4, cls); return cls
def classes_veto(G, veto, crits):
    Cp = conc(G); cls = np.ones(len(G), int); done = np.zeros(len(G), bool)
    for h, ordem in ((2, 4), (1, 3), (0, 2)):
        C = Cp[h] @ W0; s = C.copy(); d0 = G - perf[h]
        for j in crits:
            d = np.clip((-d0[:, j] - p) / (veto - p), 0, 1); s = s * np.where(d > C, (1 - d) / np.maximum(1 - C, 1e-12), 1.0)
        ok = (s >= lam - 1e-12) & ~done; cls[ok] = ordem; done |= ok
    return cls
meses = te.mes_alvo.values; um_ = np.unique(meses); idx = [np.where(meses == m)[0] for m in um_]
y = te.y.values.astype(float); yf = te.focos_floresta.fillna(0).values.astype(float); pr = te.pred_vencedor.values; mun = te.cd_mun.values
def tops(score): return [ix[np.lexsort((mun[ix], -score[ix]))[:15]] for ix in idx]   # empate: cd_mun crescente
def cap_m(T, v): return np.array([v[t].sum() / v[ix].sum() if v[ix].sum() > 0 else np.nan for t, ix in zip(T, idx)])
def cap_agr(T, v): return 100 * sum(v[t].sum() for t in T) / v.sum()
NOME = {1: 'Baixo', 2: 'Moderado', 3: 'Alto', 4: 'Crítico'}
dist = lambda c: {NOME[k]: round(100 * float(np.mean(c == k)), 2) for k in (1, 2, 3, 4)}
def ent(d): v = np.array([x for x in d.values() if x > 0]) / 100; return round(float(-(v * np.log(v)).sum() / np.log(4)), 3)
R = {}; serie = {}
ref = z(pd.read_parquet(P / 'resultados/electre_classes_teste.parquet')); mp = {'Baixo': 1, 'Moderado': 2, 'Alto': 3, 'Critico': 4, 'Crítico': 4}
T_per = tops(pr); serie['perigo_isolado'] = (cap_m(T_per, y), cap_m(T_per, yf))
pf = pr * te.pct_floresta.values / 100; T_pf = tops(pf); serie['perigo_x_floresta'] = (cap_m(T_pf, y), cap_m(T_pf, yf))
cl = {}
for cal in ('obs', 'oof'):
    for km2 in (False, True):
        c = classes(conc(Gm(cal, km2)), W0[None])[0]; nome = f"hibrido_B{'_abs' if km2 else ''}_{cal}"; cl[nome] = c
        T = tops(c * 1e9 + pr); serie[nome] = (cap_m(T, y), cap_m(T, yf))
        R[nome] = dict(dist=dist(c), cap15_media=round(100 * np.nanmean(serie[nome][0]), 2), cap15_agregada=round(cap_agr(T, y), 2),
                       floresta_media=round(100 * np.nanmean(serie[nome][1]), 2), floresta_agregada=round(cap_agr(T, yf), 2))
chk = te[['cd_mun', 'mes_alvo']].assign(c=cl['hibrido_B_obs']).merge(ref[['cd_mun', 'mes_alvo', 'classe']])
R['reproducao_classes_oficiais_obs_pct'] = round(100 * float(np.mean(chk.classe.map(mp) == chk.c)), 2)
R['perigo_isolado'] = dict(cap15_media=round(100 * np.nanmean(serie['perigo_isolado'][0]), 2), cap15_agregada=round(cap_agr(T_per, y), 2),
                           floresta_media=round(100 * np.nanmean(serie['perigo_isolado'][1]), 2))
R['perigo_x_floresta'] = dict(cap15_media=round(100 * np.nanmean(serie['perigo_x_floresta'][0]), 2), floresta_media=round(100 * np.nanmean(serie['perigo_x_floresta'][1]), 2))
R['mudaram_obs_para_oof_pct'] = round(100 * float(np.mean(cl['hibrido_B_obs'] != cl['hibrido_B_oof'])), 2)
tb = pd.crosstab(pd.Series(cl['hibrido_B_obs']).map(NOME), pd.Series(cl['hibrido_B_oof']).map(NOME)); R['transicoes_oof_chave_externa_obs_chave_interna'] = tb.to_dict()
# H3
te['ano'] = te.mes_alvo.str[:4]; te['seca'] = te.mes_alvo.str[5:7].isin(['07', '08', '09', '10', '11']); h3 = {}
for cal in ('obs', 'oof'):
    te['_c'] = cl[f'hibrido_B_{cal}']
    for rot, sub in (('moda anual', te), ('moda da seca', te[te.seca])):
        for ano in ('2024', '2025'):
            s = sub[sub.ano == ano].groupby('cd_mun')['_c'].agg(lambda x: x.value_counts().sort_index(ascending=False).idxmax())
            d = dist(s.values); h3[f'{cal} | {rot} | {ano}'] = dict(dist=d, entropia=ent(d))
    d = dist(te['_c'].values); h3[f'{cal} | município-mês'] = dict(dist=d, entropia=ent(d))
R['h3'] = h3
# municípios citados no texto
nomes = te.drop_duplicates('cd_mun').set_index('cd_mun')['nm_mun'] if 'nm_mun' in te.columns else None
foco = te.assign(c=cl['hibrido_B_oof'])
R['classes_set2024_top_perigo'] = {(nomes[m] if nomes is not None else m): NOME[c] for m, c in foco[foco.mes_alvo == '2024-09'].sort_values('pred_vencedor', ascending=False).head(8)[['cd_mun', 'c']].values}
# sensibilidade +-20%
Cp = conc(Gm('oof')); T0 = tops(cl['hibrido_B_oof'] * 1e9 + pr); sens = []
for j, cn in enumerate(CRIT):
    for rot, f in (('+20%', 1.2), ('-20%', 0.8)):
        W = W0.copy(); W[j] *= f; W /= W.sum(); c = classes(Cp, W[None])[0]; T = tops(c * 1e9 + pr)
        sens.append(dict(criterio=cn, variacao=rot, captura_15=round(100 * np.nanmean(cap_m(T, y)), 2),
                         coincidencia_top15_media=round(float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(T, T0)])), 2),
                         mudaram_classe_pct=round(100 * float(np.mean(c != cl['hibrido_B_oof'])), 2)))
pd.DataFrame(sens).to_csv(OUT / 'sensibilidade_oof.csv', index=False)
# veto
vet = []
for v in (0.15, 0.25, 0.40):
    for rot, crits in (('só perigo', [0]), ('todos', [0, 1, 2, 3])):
        c = classes_veto(Gm('oof'), v, crits); T = tops(c * 1e9 + pr)
        vet.append(dict(veto=v, criterios=rot, mudaram_pct=round(100 * float(np.mean(c != cl['hibrido_B_oof'])), 1), **dist(c),
                        hibB_total=round(100 * np.nanmean(cap_m(T, y)), 1), hibB_floresta=round(100 * np.nanmean(cap_m(T, yf)), 1)))
pd.DataFrame(vet).to_csv(OUT / 'veto_oof.csv', index=False)
# série mensal e testes de H2 (Diebold-Mariano com HLN, blocos móveis não circulares, Holm na família de 4)
ms = pd.DataFrame({'mes_alvo': um_}); 
for k, (a, b) in serie.items(): ms[k + '_total'] = a; ms[k + '_floresta'] = b
ms.to_csv(OUT / 'hibrido_oof_mensal_completo.csv', index=False)
rng = np.random.default_rng(42); B = 10000; BL = 3
def dm(d):
    T = len(d); L = int(np.floor(4 * (T / 100) ** (2 / 9))); u = d - d.mean(); s = (u @ u) / T
    for l in range(1, L + 1): s += 2 * (1 - l / (L + 1)) * (u[l:] @ u[:-l]) / T
    e = d.mean() / np.sqrt(s / T) * np.sqrt((T - 1) / T); return e, 2 * stats.t.sf(abs(e), T - 1)
def bloco(d):
    T = len(d); nb = int(np.ceil(T / BL)); ini = rng.integers(0, T - BL + 1, size=(B, nb)); ix = ini[:, :, None] + np.arange(BL)
    return np.percentile(d[ix.reshape(B, -1)[:, :T]].mean(1), [2.5, 97.5])
def holm(pv):
    pv = np.asarray(pv); o = np.argsort(pv); m = len(pv); adj = np.empty(m); run = 0
    for k, i in enumerate(o): run = max(run, (m - k) * pv[i]); adj[i] = min(1, run)
    return adj
pares = [('hibrido_B_oof', 'total', 'B total'), ('hibrido_B_oof', 'floresta', 'B floresta'), ('hibrido_B_abs_oof', 'floresta', 'B km2 floresta'), ('perigo_x_floresta', 'floresta', 'perigo x floresta')]
res = []
for a, col, rot in pares:
    d = (ms[f'{a}_{col}'] - ms[f'perigo_isolado_{col}']).values; e, pv = dm(d); lo, hi = bloco(d)
    res.append(dict(rotulo=rot, dif_pontos=100 * d.mean(), ic_inf=100 * lo, ic_sup=100 * hi, p_dm=pv, p_wilcoxon=stats.wilcoxon(d).pvalue, meses_melhor=int((d > 0).sum()), meses_pior=int((d < 0).sum())))
Tt = pd.DataFrame(res); Tt['p_dm_holm'] = holm(Tt.p_dm)
_T = len(ms); _f3 = np.sqrt((_T - 5 + 6 / _T) / _T) / np.sqrt((_T - 1) / _T)   # fator de Harvey, Leybourne e Newbold para h = 3
Tt['p_dm_h3'] = [2 * stats.t.sf(abs(dm((ms[f'{a}_{col}'] - ms[f'perigo_isolado_{col}']).values)[0] * _f3), _T - 1) for a, col, _ in pares]; Tt['p_dm_h3_holm'] = holm(Tt.p_dm_h3); Tt['p_wilcoxon_holm'] = holm(Tt.p_wilcoxon); Tt.to_csv(OUT / 'testes_h2_oof.csv', index=False)
json.dump(R, open(OUT / 'classes_oof_resumo.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1)); print(pd.DataFrame(sens).to_string()); print(pd.DataFrame(vet).to_string()); print(Tt.round(4).to_string())
# SMAA
cl0 = cl['hibrido_B_oof']; a24 = (te.ano == '2024').values; m24, inv = np.unique(mun[a24], return_inverse=True)
def ent_moda(c):
    cnt = np.zeros((len(m24), 5)); np.add.at(cnt, (inv, c[a24]), 1); moda = 4 - np.argmax(cnt[:, :0:-1], axis=1)
    pdm = np.bincount(moda, minlength=5)[1:] / len(m24); pdm = pdm[pdm > 0]; return float(-(pdm * np.log(pdm)).sum() / np.log(4))
capm = lambda T, v: 100 * np.nanmean(cap_m(T, v)); bt, bf = capm(T_per, y), capm(T_per, yf)
rng = np.random.default_rng(42); N = 10000
def amostra(cen):
    if cen == 'vuln_livre': v = rng.dirichlet([1, 1, 1], N); return np.column_stack([np.full(N, .5), .5 * v])
    if cen == 'vuln_ordinal':
        out = []
        while sum(len(o) for o in out) < N:
            v = rng.dirichlet([1, 1, 1], N); out.append(v[(v[:, 0] >= v[:, 1]) & (v[:, 0] >= v[:, 2])])
        return np.column_stack([np.full(N, .5), .5 * np.concatenate(out)[:N]])
    return rng.dirichlet([1, 1, 1, 1], N)
lin = []
for cen in ('vuln_ordinal', 'vuln_livre', 'todos_livres'):
    Wm = amostra(cen); acc = np.zeros(len(te)); ht, hf, so, en = [], [], [], []
    for b in range(0, N, 500):
        CL = classes(Cp, Wm[b:b + 500]); acc += (CL == cl0).sum(0)
        for c in CL:
            T = tops(c * 1e9 + pr); ht.append(capm(T, y)); hf.append(capm(T, yf)); so.append(np.mean([len(np.intersect1d(a, b0)) for a, b0 in zip(T, T0)])); en.append(ent_moda(c))
    acc /= N; ht, hf, so, en = map(np.array, (ht, hf, so, en)); pc = lambda a: [round(float(x), 2) for x in np.percentile(a, [5, 50, 95])]
    veto_perdido = round(100 * float(np.mean(Wm[:, 0] <= 1 - lam)), 1)
    lin.append(dict(cenario=cen, aceit_media=round(100 * acc.mean(), 1), top15_sobreposicao=pc(so), hibB_total=pc(ht), pct_hibB_total_abaixo=round(100 * np.mean(ht < bt), 1),
                    hibB_floresta=pc(hf), pct_hibB_floresta_abaixo=round(100 * np.mean(hf < bf), 1), entropia=pc(en), pct_entropia_acima_wcama=round(100 * np.mean(en > 0.565), 1),
                    pct_sorteios_w_perigo_le_025=veto_perdido))
S = pd.DataFrame(lin); S.to_csv(OUT / 'robustez_pesos_oof.csv', index=False); pd.set_option('display.width', 250); print(S.T.to_string())
