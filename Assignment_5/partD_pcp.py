"""D2 | Rank-scaled PCP with preregistered |Pearson r| greedy axis order."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import geolib
ROOT=Path(__file__).resolve().parent

def main():
    d=pd.read_csv(ROOT/'data'/'health_indicators.csv')
    num=['gdp_pc','healthcare_access','urban_pct','median_age','cases_per_100k']
    order=geolib.corr_chain(d,num)
    target='Andara'
    brush=d.region.eq(target).to_numpy()
    fig,ax=plt.subplots(figsize=(13,7))
    geolib.pcp(ax,d,order,how='rank',highlight=brush,hl_color='#b34246',
               bg_color='#98a0a7',alpha_bg=.25,lw_hl=1.7,lw_bg=.7)
    ax.set_ylim(-.10,1.14)
    ax.set_title('Higher healthcare access generally accompanies lower incidence',fontsize=15,pad=29)
    # Exact variables visible and foot/head range labels supplied by geolib.
    first=d[order[0]].corr(d[order[1]])
    second=d[order[2]].corr(d[order[3]])
    fig.subplots_adjust(left=.08,right=.97,top=.79,bottom=.30)
    fig.text(.085,.815,f'Highlighted in red = {target} ({brush.sum()} countries); remaining {len(d)-brush.sum()} grey',fontsize=10)
    fig.text(.04,.17,'All five variables: percentile-rank scaling (1/60–1); this reduces GDP-outlier compression but sacrifices raw distances.',fontsize=9)
    fig.text(.04,.13,'Order = greedy adjacent maximum absolute Pearson correlation, computed on original values before plotting:',fontsize=9)
    fig.text(.04,.095,' → '.join(order),fontsize=9,weight='bold')
    fig.text(.04,.05,f'Adjacent links: access/cases r={first:+.3f} (crossing waist); urban/median_age r={second:+.3f} (co-moving ranks). Synthetic CDB601220 data.',fontsize=8)
    fig.savefig(ROOT/'partD_pcp.png',dpi=300,bbox_inches='tight');plt.close(fig)
    print('D2: order:',order,'; scaling=rank; highlighted=',target,'; adjacent r:',round(first,4),round(second,4))
if __name__=='__main__':main()
