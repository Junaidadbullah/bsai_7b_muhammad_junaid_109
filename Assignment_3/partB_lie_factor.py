# Generated from executed notebook; run from the W3_109 folder.


# --- CELL ---
from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
ROOT = Path.cwd()
if not (ROOT/'data').exists():
    ROOT = Path(__file__).resolve().parent if '__file__' in globals() else ROOT
sys.path.insert(0, str(ROOT))
from vizlib import PALETTE, lie_factor, simulate_cvd, worst_pair, verdict
OUT = ROOT/'figures'; OUT.mkdir(exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.dpi']=115
print('Data folder:', ROOT/'data')


# --- CELL ---
d=pd.read_csv(ROOT/'data/case07_lie_factor.csv');records=[]
for row in d.itertuples():
 lf,de,ge=lie_factor(row.value_start,row.value_end,row.ink_start,row.ink_end,ink_dimension=int(row.ink_dimension))
 records.append(dict(chart=row.chart_id,subject=row.subject,ink_dimension=row.ink_dimension,data_effect=de,graphic_effect=ge,lie_factor=lf,verdict='HONEST' if .95<=lf<=1.05 else ('EXAGGERATES' if lf>1 else 'UNDERSTATES')))
audit=pd.DataFrame(records).set_index('chart');print(audit.round(4).to_string());audit.to_csv(ROOT/'partB_audit.csv')


# --- CELL ---
for row in d.itertuples():
 print(row.chart_id,':',row.how_the_graphic_encodes_it)
print('Exactly honest chart:',audit.index[audit.verdict=='HONEST'].tolist())


# --- CELL ---
s=pd.read_csv(ROOT/'data/case07_dual_axis_series.csv');s['profit_pkr_m']=s.revenue_pkr_m-s.cost_pkr_m;print(s.to_string(index=False));assert (s.profit_pkr_m>0).all()
