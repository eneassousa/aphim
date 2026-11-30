"""Análise do corte lambda no treino (2021-2023, previsões fora da amostra); não usa o teste.
Roda a partir de APP/:  python src/analises/05_corte_treino.py   (usa as funções do script 03)"""
from pathlib import Path
import numpy as np, pandas as pd, io, contextlib, sys
src=(Path(__file__).resolve().parent / '03_classes_oof.py').read_text(encoding='utf-8').split("meses = te.mes_alvo.values")[0]
OUT=Path('data/processed_analises/resultados'); OUT.mkdir(parents=True, exist_ok=True); sys.argv=['x',str(OUT)]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
o=z(pd.read_parquet('data/processed_oof/resultados/predicoes_oof_treino.parquet'))
print(o.columns.tolist(), len(o))
t=tr.merge(o[['cd_mun','mes_alvo','pred_oof']],on=['cd_mun','mes_alvo']); print(len(t), t.mes_alvo.min(), t.mes_alvo.max())
G=np.column_stack([Fp['oof'](t.pred_oof.values),Fd(t.desmat_pct_area_prodes.values),Ff(t.pct_floresta.values),Fr(-t.renda_pc.values)])
Cp=conc(G)
def cls(W,l):
    C=np.einsum('hnj,j->hn',Cp,np.asarray(W))>=l-1e-12
    c=np.ones(C.shape[1],int); c=np.where(C[0],2,c); c=np.where(C[1],3,c); c=np.where(C[2],4,c); return c
dist=lambda c:[round(100*float(np.mean(c==k)),1) for k in (1,2,3,4)]
ref=cls(W0,0.75)
def pert(l,design):
    base=cls(W0,l); r=[]
    for j in range(4):
        for s in (+.02,-.02):
            W=W0.copy()
            if design=='renorm': W[j]+=s; W/=W.sum()
            else:
                W[j]+=s; k=[i for i in range(4) if i!=j]; W[k]-=s*W0[k]/W0[k].sum()
            r.append(100*np.mean(cls(W,l)!=base))
    return round(np.max(r),1),round(np.mean(r),1),round(np.median(r),1),[round(x,1) for x in r]
lin=[]
for l in (0.6875,0.75):
    c=cls(W0,l); mx,me,_,_=pert(l,'prop'); d=dist(c)
    lin.append(dict(corte=l,Baixo=d[0],Moderado=d[1],Alto=d[2],Critico=d[3],igual_ao_corte_075_pct=round(100*np.mean(c==ref),1),mudam_pm002_media_pct=float(me),mudam_pm002_max_pct=float(mx)))
R=pd.DataFrame(lin); R.to_csv(OUT/'corte_treino.csv',index=False); print(R.to_string())
