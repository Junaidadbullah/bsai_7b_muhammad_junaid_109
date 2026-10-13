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
MY=['#1F77B4','#FF7F0E','#2CA02C','#D62728'];COURSE=PALETTE['series']+[PALETTE['series_4th']];kinds=['normal','deutan','protan','tritan'];fig,axes=plt.subplots(2,4,figsize=(13,4.7))
for row,(name,pal) in enumerate([('Matplotlib tab10',MY),('Course palette + fourth',COURSE)]):
 for j,k in enumerate(kinds):
  ax=axes[row,j];shown=pal if k=='normal' else simulate_cvd(pal,k)
  for i,color in enumerate(shown):ax.add_patch(plt.Rectangle((i,0),.92,1,color=color));ax.text(i+.45,-.18,str(i+1),ha='center')
  ax.set_xlim(-.1,4);ax.set_ylim(-.35,1.15);ax.axis('off');ax.set_title(f'{name}\n{k}')
fig.suptitle('Colour-vision simulation: same four swatches in four viewing modes');fig.tight_layout();fig.savefig(ROOT/'partC_palette.png',dpi=300,bbox_inches='tight');plt.show()
results=[]
for name,pal in [('tab10',MY),('course',COURSE)]:
 for k in kinds:
  i,j,ca,cb,de=worst_pair(pal,None if k=='normal' else k)
  results.append(dict(palette=name,simulation=k,slot_a=i,slot_b=j,delta_E=round(float(de),2),verdict=verdict(de)))
r=pd.DataFrame(results);print(r.to_string(index=False));r.to_csv(ROOT/'partC_audit.csv',index=False)
