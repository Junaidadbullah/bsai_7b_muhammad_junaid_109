from pathlib import Path
import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from vizlib import PALETTE
ROWS,COLS,TARGET,N_TARGETS,SEED=12,18,'3',9,1947
rng=np.random.default_rng(SEED);other=np.array(list('012456789'))
grid=rng.choice(other,size=(ROWS,COLS)).astype(str)
for x in rng.choice(ROWS*COLS,N_TARGETS,replace=False):grid.flat[x]=TARGET

def draw(ax,title,colour=False,size=False,shape=False):
 ax.set_xlim(-.5,COLS-.5);ax.set_ylim(-.5,ROWS-.5);ax.invert_yaxis();ax.axis('off');ax.set_title(title,fontsize=10)
 for r in range(ROWS):
  for c in range(COLS):
   t=grid[r,c]==TARGET
   if shape and t:ax.add_patch(plt.Circle((c,r),.40,fill=False,ec=PALETTE['ink'],lw=1.6))
   ax.text(c,r,grid[r,c],ha='center',va='center',fontsize=15 if size and t else 11,weight='bold' if size and t else 'normal',color=PALETTE['highlight'] if colour and t else PALETTE['ink'])
fig,axes=plt.subplots(2,2,figsize=(13,8));draw(axes[0,0],'1. No highlight');draw(axes[0,1],'2. Colour',colour=True);draw(axes[1,0],'3. Size only',size=True);draw(axes[1,1],'4. Colour and shape',colour=True,shape=True)
fig.suptitle('Count the nines? No: count exactly nine highlighted/hidden 3s | Same positions | Seed 1947',fontsize=12);fig.tight_layout();fig.savefig(ROOT/'popout_panels.png',dpi=300,bbox_inches='tight');plt.show()
# Balanced random presentation order is precomputed from a fixed RNG, not improvised in the room.
orders={f'P{i}':np.random.default_rng(SEED+i).permutation(np.arange(1,5)).tolist() for i in range(1,6)}
print('Participant presentation order:',orders)
rows=[{'participant':person,'presentation_order':j,'panel':panel,'seconds':np.nan,'correct_count':np.nan} for person,order in orders.items() for j,panel in enumerate(order,1)]
file=ROOT/'bonus_timings.csv'
if not file.exists():pd.DataFrame(rows).to_csv(file,index=False)
print('Template:',file)

results=pd.read_csv(ROOT/'bonus_timings.csv');assert len(results)==20 and results.participant.nunique()==5
assert results.groupby('participant').panel.nunique().eq(4).all()
complete=results.seconds.notna().all() and results.correct_count.notna().all()
if not complete:
 print('Real classroom observations not yet provided. No experimental timing graph or empirical conclusion is asserted.')
else:
 assert (results.seconds>0).all() and results.correct_count.isin(range(10)).all()
 means=results.groupby('panel').seconds.mean();fig,ax=plt.subplots(figsize=(7,4))
 ax.bar(means.index.astype(str),means.values,color=PALETTE['series'][0],alpha=.3)
 sns.stripplot(data=results,x='panel',y='seconds',ax=ax,color=PALETTE['highlight'],size=6,jitter=.1)
 ax.set_ylim(bottom=0);ax.set(xlabel='Panel (1=none, 2=colour, 3=size, 4=colour+shape)',ylabel='Seconds',title=f'Fastest observed: panel {means.idxmin()}; slowest: panel {means.idxmax()}')
 fig.text(.02,.01,'n=5 classmates; fixed-seed participant-wise random panel order; all 20 raw times shown',fontsize=8)
 fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(ROOT/'popout_experiment.png',dpi=300,bbox_inches='tight');plt.show()
 print(f'Fastest = panel {means.idxmin()} ({means.min():.2f}s); slowest = panel {means.idxmax()} ({means.max():.2f}s).')
 print(f'Redundant coding (panel 4 vs panel 2) mean difference = {means[4]-means[2]:+.2f} seconds; positive means an observed speed cost.')
 print('Accuracy table:');print(results.groupby('panel').correct_count.agg(['mean','min','max']))
