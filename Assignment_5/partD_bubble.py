"""D1 | Four-variable health bubble chart: x/y/area/identity hue."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
ROOT=Path(__file__).resolve().parent

def area(pop, low, high, observed_min, observed_max):
    """Marker AREA in points², with the chosen visible bounds (not radius)."""
    return low+(high-low)*(np.asarray(pop)-observed_min)/(observed_max-observed_min)

def main():
    d=pd.read_csv(ROOT/'data'/'health_indicators.csv')
    lo,hi=24,900
    mi,ma=d.pop_m.min(),d.pop_m.max()
    sizes=area(d.pop_m,lo,hi,mi,ma)
    colors=sns.color_palette('colorblind',n_colors=d.region.nunique())
    palette=dict(zip(sorted(d.region.unique()),colors))
    fig,ax=plt.subplots(figsize=(12,7))
    for region,g in d.groupby('region'):
        ax.scatter(g.gdp_pc,g.healthcare_access,s=sizes[g.index],color=palette[region],
                   label=region,alpha=.72,edgecolor='white',linewidth=.5)
    # Label diverse interpretive cases: GDP outlier, largest population, min/max access.
    sel=[d.loc[d.gdp_pc.idxmax(),'country'], d.loc[d.pop_m.idxmax(),'country'],
         d.loc[d.healthcare_access.idxmin(),'country'],d.loc[d.healthcare_access.idxmax(),'country']]
    for name in dict.fromkeys(sel):
        r=d[d.country==name].iloc[0]
        offset=(-48,11) if name==d.loc[d.gdp_pc.idxmax(),'country'] else (7,9)
        ax.annotate(name,(r.gdp_pc,r.healthcare_access),xytext=offset,textcoords='offset points',fontsize=9,
                    arrowprops={'arrowstyle':'-','color':'#8b929c','lw':.6})
    ax.set_xscale('log');ax.set_ylim(0,100)
    ax.set_xlabel('GDP per capita (USD per person; log axis)')
    ax.set_ylabel('Healthcare access (0–100 index)')
    ax.set_title('Healthcare access tends to rise with GDP per capita',pad=18)
    region_leg=ax.legend(title='Fictional region (hue = identity)',loc='upper left',ncol=2,fontsize=8,frameon=False)
    ax.add_artist(region_leg)
    # Exact inverse legend for AFFINE area mapping (geolib.size_legend assumes through-origin).
    refs=[mi,float(d.pop_m.median()),ma]
    handles=[ax.scatter([],[],s=area(v,lo,hi,mi,ma),color='#7b8490',alpha=.55,
                        edgecolor='white',label=f'{v:,.1f} million') for v in refs]
    ax.legend(handles=handles,title='Population (actual millions)',loc='upper left',bbox_to_anchor=(1.02,.65),fontsize=8,
              scatterpoints=1,labelspacing=1.6,frameon=True)
    ax.grid(alpha=.13)
    fig.subplots_adjust(left=.08,right=.73,bottom=.22,top=.88)
    fig.text(.06,.085,f'Marker area = {lo}–{hi} pt², proportional to pop_m on the observed range ({mi}–{ma} M); diameter ratio = {(hi/lo)**.5:.2f}.',fontsize=9)
    fig.text(.06,.055,'GDP outlier Aldonia ($120,219) retained on log axis; all 60 countries retained; synthetic teaching data (2026).',fontsize=9)
    fig.savefig(ROOT/'partD_bubble.png',dpi=300,bbox_inches='tight');plt.close(fig)
    print('D1: 60 countries; 6 regions; 0 excluded; size area bounds=',(lo,hi),'outlier retained.')
if __name__=='__main__':main()
