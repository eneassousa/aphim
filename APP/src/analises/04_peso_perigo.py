"""Entropia das classes (moda anual de 2024) quando o peso do perigo sai de 0,50, com os demais pesos na mesma proporção.
Roda a partir de APP/:  python src/analises/04_peso_perigo.py   (usa as funções do script 03)"""
import numpy as np, pandas as pd, sys, io, contextlib
from pathlib import Path
src = (Path(__file__).resolve().parent / '03_classes_oof.py').read_text(encoding='utf-8').split("# série mensal e testes de H2")[0]
OUT = Path('data/processed_analises/resultados'); OUT.mkdir(parents=True, exist_ok=True)
sys.argv = ['x', str(OUT)]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
a24 = (te.ano == '2024').values; m24, inv = np.unique(mun[a24], return_inverse=True)
def em(c):
    cnt = np.zeros((len(m24), 5)); np.add.at(cnt, (inv, c[a24]), 1); moda = 4 - np.argmax(cnt[:, :0:-1], axis=1)
    pdm = np.bincount(moda, minlength=5)[1:] / len(m24); pdm = pdm[pdm > 0]; return round(float(-(pdm * np.log(pdm)).sum() / np.log(4)), 3)
lin = []
for wp in (0.49, 0.50, 0.51, 0.55, 0.60):
    W = np.array([wp, 0.5 * (1 - wp), 0.25 * (1 - wp), 0.25 * (1 - wp)]); c = classes(Cp, W[None])[0]
    lin.append(dict(peso_perigo=wp, entropia_moda_2024=em(c), **dist(c)))
R = pd.DataFrame(lin); R.to_csv(OUT / 'peso_perigo.csv', index=False); print(R.to_string())
