"""Five numerical channel/spatial decisions; generates an auditable printout + figures."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
import geolib

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'; FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
COLS=['gdp_pc','healthcare_access','urban_pct','median_age','cases_per_100k']


def shoelace_degrees(ring):
    x,y=np.asarray(ring,float).T
    return abs(np.sum(x*np.roll(y,-1)-y*np.roll(x,-1)))/2


def calc_b5_threshold():
    # Independent pair of 95% normal-approximation Poisson CIs must not overlap.
    # For identical population denominators, upper(9) < lower(18).
    def separable(n):
        first=geolib.funnel_limits([n],9).iloc[0]
        second=geolib.funnel_limits([n],18).iloc[0]
        return first.hi<second.lo
    lo,hi=1,1
    while not separable(hi):hi*=2
    while lo<hi:
        mid=(lo+hi)//2
        if separable(mid):hi=mid
        else:lo=mid+1
    return lo


def main():
    lines=[]
    def say(x): print(x);lines.append(x)
    health=pd.read_csv(DATA/'health_indicators.csv')
    lo,hi=24.0,900.0
    say('B1 | MARK AREA AND DIAMETER')
    say(f'Area range: {lo:.0f}–{hi:.0f} pt²; area ratio {hi/lo:.3f}:1; diameter ratio sqrt(900/24) = {np.sqrt(hi/lo):.4f}:1.')
    say('24 pt² keeps minimum bubbles visible; 900 pt² caps large bubbles so neighbours remain visible.')
    say('Scatter s=area in pt²; the encoding does not supply the radius directly. Actual population legend: min/median/max in millions.')
    say('')
    say('B2 | OVERPLOTTING, 9000 POINTS')
    sd=pd.read_csv(DATA/'scatter_dense.csv')
    fig,axs=plt.subplots(2,2,figsize=(12,9),sharex=True,sharey=True)
    axs[0,0].scatter(sd.x,sd.y,s=9,alpha=1,color='#356aa0',linewidth=0)
    axs[0,1].scatter(sd.x,sd.y,s=9,alpha=.10,color='#356aa0',linewidth=0)
    h=axs[1,0].hexbin(sd.x,sd.y,gridsize=45,cmap='Blues',mincnt=1)
    fig.colorbar(h,ax=axs[1,0],fraction=.046,label='observations / hex')
    sns.kdeplot(data=sd,x='x',y='y',fill=True,levels=14,thresh=.005,cmap='Blues',ax=axs[1,1])
    for ax,t in zip(axs.flat,['Opaque dots: cluster visible, main cloud saturated',
                              'Alpha 0.10: some local density visible',
                              'Hexbin grid 45: cluster stays distinct',
                              '2-D KDE: cluster smoothed into contours']):
        ax.set_title(t);ax.set_xlabel('x');ax.set_ylabel('y')
        ax.plot(3.1,3.0,marker='+',markersize=13,color='#bd4b48',mew=1.6)
    fig.suptitle('Same 9,000 points in four encodings; + is target (3.1, 3.0)',weight='bold',fontsize=15)
    fig.tight_layout();fig.savefig(FIG/'partB_overplotting.png',dpi=300,bbox_inches='tight');plt.close(fig)
    say('Cluster at (3.1, 3.0), n=800: opaque=visible (but density saturated), alpha=visible, hexbin=visible, KDE=visible (smoothed).')
    say('Publish hexbin: gridsize=45; transparent dots use alpha=0.10 and s=9 pt². (+) marks known target for audit, not a new observation.')
    say('')
    say('B3 | SCALING AND TWO-AXIS PCA')
    for method in ['minmax','zscore','rank']:
        scaled=geolib.scale_frame(health,COLS,method)
        x=scaled.gdp_pc
        say(f'{method:6} GDP axis min={x.min():.4f}; median={x.median():.4f}; p90={x.quantile(.9):.4f}; max={x.max():.4f}; below 0.1={(x<.1).sum()}')
    z=geolib.scale_frame(health,COLS,'zscore')
    p=PCA().fit(z)
    v=p.explained_variance_ratio_
    say(f'PCA on standardized numeric columns: PC1={v[0]:.4%}; PC2={v[1]:.4%}; retained={v[:2].sum():.4%}; missing={1-v[:2].sum():.4%}.')
    say('')
    say('B4 | PROJECTION / NORTHERN LAND SHARE')
    feats=geolib.read_geojson(DATA/'districts.geojson')
    sphere={f['code']:geolib.polygon_area_km2(f['ring']) for f in feats}
    degree={f['code']:shoelace_degrees(f['ring']) for f in feats}
    north=sorted(feats,key=lambda f:np.mean([p[1] for p in f['ring']]),reverse=True)[:4]
    north_codes=[f['code'] for f in north]
    sphshare={c:sphere[c]/sum(sphere.values()) for c in sphere}
    dgshare={c:degree[c]/sum(degree.values()) for c in degree}
    worst=max(sphere,key=lambda c:abs(sphshare[c]-dgshare[c]))
    say(f'Four northernmost (latitude of polygon vertices): {", ".join(north_codes)}')
    say(f'Northern four share spherical = {sum(sphshare[c] for c in north_codes)*100:.4f}%; raw degrees = {sum(dgshare[c] for c in north_codes)*100:.4f}%.')
    say(f'Largest individual share distortion: {worst}; spherical={sphshare[worst]*100:.4f}%; raw degrees={dgshare[worst]*100:.4f}%; error={(dgshare[worst]-sphshare[worst])*100:+.4f} percentage points.')
    say('Raw degree² is not a land-area unit; use spherical/equal-area computations for valid shares.')
    say('')
    say('B5 | POISSON FUNNEL / SMALL-AREA STABILITY')
    small=pd.read_csv(DATA/'smallarea_cases.csv')
    pooled=small.cases.sum()/small.population.sum()*100000
    rate=small.cases/small.population*100000
    limits=geolib.funnel_limits(small.population,pooled)
    # geolib returns SORTED dataframe, so align by its own population sequence.
    joined=small.assign(rate=rate).sort_values('population').reset_index(drop=True)
    outside=(joined.rate.lt(limits.lo)|joined.rate.gt(limits.hi))
    say(f'Pooled rate={pooled:.4f} / 100,000; outside 95% Poisson funnel={int(outside.sum())}/{len(joined)}: {joined.loc[outside,"unit"].tolist()}.')
    min_n=calc_b5_threshold()
    say(f'Minimum integer population for non-overlapping 95% Poisson rate intervals at 9 versus 18 per 100k: {min_n:,}.')
    say('This is the specified normal-approximation Poisson funnel rule, not a universal significance threshold.')
    fig,ax=plt.subplots(figsize=(10,6))
    ax.scatter(joined.population,joined.rate,color='#47779e',s=40,label='small-area units')
    ax.plot(limits.population,limits.lo,ls='--',color='#bb4f4c',label='95% lower control limit')
    ax.plot(limits.population,limits.hi,ls='--',color='#bb4f4c',label='95% upper control limit')
    ax.axhline(pooled,color='black',lw=1,label='pooled rate')
    for row in joined.loc[outside].itertuples():ax.annotate(row.unit,(row.population,row.rate),xytext=(5,6),textcoords='offset points')
    ax.set_xlabel('Unit resident population');ax.set_ylabel('Cases per 100,000 residents')
    ax.set_title('Observed variation widens as population falls: Poisson funnel')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(FIG/'partB_funnel.png',dpi=300,bbox_inches='tight');plt.close(fig)
    (ROOT/'partB_output.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\nSaved partB_output.txt, partB_overplotting.png and partB_funnel.png')

if __name__=='__main__':main()
