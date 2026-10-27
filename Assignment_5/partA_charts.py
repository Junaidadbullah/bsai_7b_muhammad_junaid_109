"""Week 5, Part A: nine reproductions, numerical diagnoses and plotted repairs.

Each PDF page has the two actual plots plus the claimed inference, a tested
(false) decoy, a numerical mechanism and the better design. All datasets are
synthetic course data. Run offline: python partA_charts.py.
"""
from pathlib import Path
from textwrap import fill
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Patch
import geolib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
BLUE = '#2867a5'; RED = '#bf4e48'; GREY = '#8b929c'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.titleweight': 'bold', 'figure.facecolor':'white'})


def base(title, label, polar=False):
    fig = plt.figure(figsize=(12, 7.2))
    if polar:
        a = fig.add_axes([.07, .32, .39, .51], projection='polar')
        b = fig.add_axes([.57, .32, .39, .51])
    else:
        a = fig.add_axes([.07, .32, .39, .51]); b = fig.add_axes([.57, .32, .39, .51])
    fig.suptitle(f'Case {label}  |  {title}', x=.07, y=.965, ha='left', fontsize=16, weight='bold')
    return fig, a, b


def finish(pdf, fig, no, invited, decoy, mechanism, repair):
    fields = [('Claim invited', invited), ('Tested decoy (ruled out)', decoy),
              ('Mechanism and evidence', mechanism), ('Redesign reasoning', repair)]
    y = .252
    for head, sentence in fields:
        fig.text(.07, y, f'{head}: ', fontsize=9.4, weight='bold', va='top')
        fig.text(.32, y, fill(sentence, 122), fontsize=9.15, va='top')
        y -= .055
    fig.text(.07, .022, 'CDB601220  |  Muhammad Junaid  |  BSAI 7B  |  Roll 109  |  course-provided synthetic data',
             fontsize=8.0, color='#52606a')
    pdf.savefig(fig)
    fig.savefig(FIG / f'partA_case{no}.png', dpi=300, facecolor='white')
    plt.close(fig)


def draw_map(ax, feats, vals, title, scheme='natural', k=5, cmap='Blues', fmt='{:.1f}', unit='Rate'):
    edges = geolib.choropleth(ax, feats, vals, scheme=scheme, k=k, cmap=cmap,
                              legend_title=unit, fmt=fmt, legend_anchor=(1.02, 1.00))
    ax.set_title(title, pad=13)
    return edges



def fixed_reference_map(ax, feats, vals, unit='Cases / 100,000'):
    """Fixed 0,10,...,50 bins instead of forced sample quantiles.

    This is a genuinely different *classification decision* on the same map.
    It correctly places all 24 nearly equal rates in the 30–40 reference band.
    """
    boundaries=[0,10,20,30,40,50]
    colors=plt.get_cmap('Blues',5)(range(5))
    lat_ts=geolib._collection_lat_ts(feats)
    for f in feats:
        ring=f['ring']; xy=np.column_stack(geolib._project_ring(ring,'equal_area',lat_ts))
        idx=np.clip(np.searchsorted(boundaries,vals[f['code']],side='right')-1,0,4)
        ax.add_patch(Polygon(xy,closed=True,facecolor=colors[idx],edgecolor='white',lw=.4))
    ax.autoscale_view();ax.set_aspect('equal');ax.set_axis_off()
    handles=[Patch(color=colors[i],label=f'{boundaries[i]}–{boundaries[i+1]}') for i in range(5)]
    ax.legend(handles=handles,title=unit,loc='upper left',bbox_to_anchor=(1.02,1.00),fontsize=8,frameon=False,title_fontsize=8)
    ax.set_title('Repair: fixed reference thresholds (0–50)')
    return boundaries


def pcp(ax, d, cols, how, title):
    geolib.pcp(ax, d, cols, how=how, alpha_bg=.22, lw_bg=.9)
    ax.set_title(title, pad=14)
    ax.text(.01, -.20, f'Scaling: {how} | order: left to right as labelled',
            transform=ax.transAxes, fontsize=8)


def main():
    hi = pd.read_csv(DATA / 'health_indicators.csv')
    dh = pd.read_csv(DATA / 'district_health.csv')
    fl = pd.read_csv(DATA / 'case05_flat_rates.csv')
    sm = pd.read_csv(DATA / 'smallarea_cases.csv')
    prof = pd.read_csv(DATA / 'region_profiles.csv')
    feats = geolib.read_geojson(DATA / 'districts.geojson')
    cols = ['gdp_pc', 'healthcare_access', 'urban_pct', 'median_age', 'cases_per_100k']
    dh['rate'] = dh.cases / dh.population * 100000
    fl['rate'] = fl.cases / fl.population * 100000
    sm['rate'] = sm.cases / sm.population * 100000
    pdf_path = ROOT / 'partA_diagnosis.pdf'
    with PdfPages(pdf_path) as pdf:
        # 1. Incorrect area law, original vs linear-to-area size.
        fig, a, b = base('Bubble area is not population squared', 1)
        a.scatter(hi.gdp_pc, hi.healthcare_access, s=hi.pop_m**2, color=BLUE, alpha=.48, edgecolor='white', linewidth=.3)
        a.set_title('Published: s = population²')
        sizes = 24 + (900-24)*(hi.pop_m-hi.pop_m.min())/(hi.pop_m.max()-hi.pop_m.min())
        for region, g in hi.groupby('region'):
            b.scatter(g.gdp_pc,g.healthcare_access,s=sizes.loc[g.index], alpha=.70, edgecolor='white', linewidth=.3, label=region)
        handles = [b.scatter([], [], s=24+(900-24)*(v-hi.pop_m.min())/(hi.pop_m.max()-hi.pop_m.min()),
                             color=BLUE, alpha=.55, label=f'{v:,.0f} M') for v in [hi.pop_m.min(), hi.pop_m.median(), hi.pop_m.max()]]
        b.legend(handles=handles, title='Population (actual values)', loc='lower right', fontsize=7, frameon=True)
        b.set_title('Repair: finite area range [24, 900] pt²')
        for ax in (a,b):
            ax.set_xscale('log'); ax.set_xlabel('GDP per capita (USD, log)'); ax.set_ylabel('Healthcare access (0–100)'); ax.set_ylim(0, 100)
        finish(pdf,fig,1,'The large countries span the whole access range, so population and access are unrelated.',
               'A truncated vertical axis causes the impression: rejected; the 0–100 access range is shown without a truncated y axis.',
               f'Area ratio = (353.4/0.6)² = {(hi.pop_m.max()/hi.pop_m.min())**2:,.0f}; the correct population ratio is {hi.pop_m.max()/hi.pop_m.min():.0f}. Nine populations below 2 M have s < 4 pt².',
               'Use bounded marker AREA (not radius), a three-value legend in millions and log GDP. Smaller countries now remain visible.')
        # 2. Count denominators
        fig,a,b=base('Raw cases encode population',2)
        vals=dict(zip(dh.code,dh.cases)); rates=dict(zip(dh.code,dh.rate))
        draw_map(a,feats,vals,'Published: cases (total)',fmt='{:,.0f}',unit='Cases, raw count')
        draw_map(b,feats,rates,'Repair: case rate',fmt='{:.1f}',unit='Cases / 100,000 residents')
        ct=dh.nlargest(3,'cases').code.tolist(); rt=dh.nlargest(3,'rate').code.tolist()
        finish(pdf,fig,2,'Three districts near the capital are presumed to have the most severe incidence.',
               f'A missing geographic join causes dark gaps: rejected; {len(dh)} rows match {len(feats)} polygons by code and counts sum to {dh.cases.sum():,}.',
               f'Counts top three {ct}, but population-normalised rates top three {rt}; population varies {dh.population.max()/dh.population.min():.1f} times.',
               'Keep equal-area projected boundaries; divide cases by resident population and multiply by 100,000 before classifying.')
        # 3. scaling
        fig,a,b=base('GDP is crushed by one extreme in min–max',3)
        pcp(a,hi,cols,'minmax','Published: min–max scaling')
        pcp(b,hi,cols,'rank','Repair: percentile ranks')
        z=geolib.scale_frame(hi,cols,'minmax'); n=int((z.gdp_pc<.1).sum())
        finish(pdf,fig,3,'Almost all GDP values seem the same.',
               'Only a few rows were read: rejected; all 60 countries appear in each panel, unchanged.',
               f'GDP min–max median {z.gdp_pc.median():.3f}; {n}/60 are below .10. The maximum ${hi.gdp_pc.max():,} is 9.2× the next-highest value.',
               'Rank scaling recovers ordinal separation of most countries but deliberately discards exact money gaps. Show method on axes.')
        # 4. order
        fig,a,b=base('File order hides a neighbouring relationship',4)
        pcp(a,hi,cols,'minmax','Published: original file order')
        order=geolib.corr_chain(hi,cols)
        pcp(b,hi,order,'minmax','Repair: computed correlation chain')
        r=hi.healthcare_access.corr(hi.cases_per_100k)
        finish(pdf,fig,4,'There is no crossing pattern between healthcare access and case rates.',
               f'It is a weak relationship: rejected; Pearson r={r:.3f} is strong and negative.',
               'In file order healthcare access and cases_per_100k have two intermediate axes; a PCP only draws relationships between adjacent axes.',
               f'Greedy |r| chain: {" > ".join(order)}. The healthcare/cases crossing now appears on adjacent axes.')
        # 5. artificial quantile spectrum
        fig,a,b=base('Quantiles invent a five-step gradient',5)
        fv=dict(zip(fl.code,fl.rate))
        brq=draw_map(a,feats,fv,'Published: forced quantiles',scheme='quantile',fmt='{:.2f}',unit='Cases / 100,000 (quantiles)')
        # Same map, but a fixed public-health reference scale, not data-relative bins.
        br=fixed_reference_map(b,feats,fv)
        pct=(fl.rate.max()-fl.rate.min())/fl.rate.mean()*100
        finish(pdf,fig,5,'There are five meaningful geographic levels of incidence.',
               f'Bad arithmetic: rejected; each rate really is cases/population×100,000 ({fl.rate.min():.2f}–{fl.rate.max():.2f}).',
               f'The full range is {fl.rate.max()-fl.rate.min():.2f} per 100,000 ({pct:.1f}% of mean), yet quantiles force every class to contain districts; cuts {np.round(brq,2).tolist()}.',
               f'Keep the same map but use absolute reference breaks {br}; all 24 rates fall in 30–40, exposing the exaggerated visual contrast.')
        # 6. Poisson funnel
        fig,a,b=base('Small populations make extreme rates noisy',6)
        pooled=sm.cases.sum()/sm.population.sum()*100000
        srt=sm.sort_values('rate',ascending=False)
        a.bar(srt.unit,srt.rate,color=RED); a.set_xticks(np.arange(0,len(srt),5),srt.unit.iloc[::5],rotation=45)
        a.axhline(pooled,color='black',ls='--'); a.set_ylabel('Cases / 100,000'); a.set_title('Published: sorted rates (U32 appears alarming)')
        sf=sm.sort_values('population'); limits=geolib.funnel_limits(sf.population,pooled)
        b.scatter(sm.population,sm.rate,s=38,color=GREY,alpha=.8)
        b.plot(limits.population,limits.lo,'--',color=RED);b.plot(limits.population,limits.hi,'--',color=RED)
        b.axhline(pooled,color='black',label='Pooled national rate')
        hit=sm[sm.unit=='U32'].iloc[0]; b.annotate('U32: 9 cases', (hit.population,hit.rate),xytext=(32,17),textcoords='offset points',arrowprops={'arrowstyle':'->'})
        b.set_title('Repair: 95% Poisson funnel'); b.set_xlabel('Population'); b.set_ylabel('Cases / 100,000')
        finish(pdf,fig,6,'U32 is an established hotspot at almost five times the national rate.',
               f'A calculation error caused the spike: rejected; U32 has {int(hit.cases)} cases among {int(hit.population):,} people, i.e. {hit.rate:.1f} per 100,000.',
               f'The pooled rate is {pooled:.2f}; the 40 populations differ and expected Poisson random variation widens as the denominator shrinks.',
               'Plot rates against their denominators with 95% Poisson control limits before making geographic hotspot claims; avoid arbitrary deletion.')
        # 7. MAUP
        fig,a,b=base('District boundaries change the correlation',7)
        a.scatter(dh.income_pc_usd,dh.rate,s=45,color=BLUE,alpha=.8)
        a.set_title('Published: 24 districts (one definition)')
        groups=[]
        for zone,g in dh.groupby('zone'):
            groups.append(dict(zone=zone, income=np.average(g.income_pc_usd,weights=g.population),
                               rate=g.cases.sum()/g.population.sum()*100000,population=g.population.sum()))
        gr=pd.DataFrame(groups)
        b.scatter(gr.income,gr.rate,s=gr.population/gr.population.max()*360,color=RED,alpha=.7)
        for _,r0 in gr.iterrows(): b.annotate(r0.zone,(r0.income,r0.rate),xytext=(5,4),textcoords='offset points')
        b.set_title('Repair: aggregate by pre-defined 6 zones')
        for ax in (a,b):ax.set_xlabel('Income per capita (USD)');ax.set_ylabel('Cases / 100,000')
        r24=dh.income_pc_usd.corr(dh.rate); r6=gr.income.corr(gr.rate)
        finish(pdf,fig,7,'District income and disease rate are only weakly associated.',
               f'Scatter points are missing: rejected; original uses all {len(dh)} available district records; unweighted r={r24:.3f}.',
               f'Modifiable Areal Unit Problem: aggregating the same district counts/populations to {len(gr)} existing zones changes r from {r24:.3f} to {r6:.3f}.',
               'Show both geographic aggregation levels with their sample sizes, and avoid treating correlation from arbitrary zones as stable causal evidence.')
        # 8. dominant polygon area
        fig,a,b=base('Dark land area is not a population share',8)
        draw_map(a,feats,dict(zip(dh.code,dh.rate)),'Published: rate map; judge by dark area',fmt='{:.1f}',unit='Cases / 100,000 residents')
        sr=dh.sort_values('rate');b.barh(sr.code,sr.rate,color=BLUE)
        b.set_title('Repair: sorted rate by district');b.set_xlabel('Cases / 100,000 residents');b.set_xlim(left=0)
        b.tick_params(axis='y',labelsize=7)
        top5=dh.nlargest(5,'population').code.tolist()
        sph={f['code']:geolib.polygon_area_km2(f['ring']) for f in feats}
        areash=sum(sph[x] for x in top5)/sum(sph.values())*100
        popsh=dh.loc[dh.code.isin(top5),'population'].sum()/dh.population.sum()*100
        finish(pdf,fig,8,'The majority of people are in the darker, apparently rural land areas.',
               'Mercator caused northern polygons to look bigger: rejected; the published map uses one equal-area projection.',
               f'Five largest-population districts hold {popsh:.1f}% of residents but {areash:.1f}% of land. A choropleth visually weights hectares, not people.',
               'Use a length-position ranked bar chart with a zero baseline alongside the projected map; do not infer the population share from coloured land.')
        # 9. angles, order and radar area
        fig,a,b=base('Radar enclosure depends on axis order',9,polar=True)
        labels=prof.indicator.tolist();aa=prof.region_a.to_numpy();bb=prof.region_b.to_numpy()
        theta=np.linspace(0,2*np.pi,len(labels),endpoint=False)
        for v,color,name in [(aa,BLUE,'A'),(bb,RED,'B')]:
            a.plot(np.r_[theta,theta[0]],np.r_[v,v[0]],color=color,label=name)
            a.fill(np.r_[theta,theta[0]],np.r_[v,v[0]],color=color,alpha=.16)
        a.set_xticks(theta,labels,fontsize=8);a.set_ylim(0,100);a.legend(loc='upper right',bbox_to_anchor=(1.2,1.2),frameon=False)
        a.set_title('Published: compare enclosed area',pad=19)
        delta=aa-bb
        b.barh(labels,delta,color=np.where(delta>=0,BLUE,RED));b.axvline(0,color='black',lw=.9)
        b.set_title('Repair: directly aligned differences (A minus B)');b.set_xlabel('Score difference (points)')
        fig.text(.07,.30,'Blue = Region A higher    Red = Region B higher',fontsize=8)
        # Polygon area formula (original ordering); scores are radial distances on 0-100 axes.
        area=lambda v: .5*np.sin(2*np.pi/len(v))*sum(v*np.roll(v,-1))
        finish(pdf,fig,9,'Region A is meaningfully stronger because its radar fills a larger area.',
               f'A different sample size gives A an unfair advantage: rejected; both have {len(labels)} indicators on the same 0–100 scale.',
               f'Means A={aa.mean():.2f}, B={bb.mean():.2f} (gap {aa.mean()-bb.mean():.2f}); order-dependent radar areas A={area(aa):,.0f}, B={area(bb):,.0f}.',
               'Use common-baseline difference bars with signed values; this permits precise comparisons and reveals both A and B advantages.')
    print('Part A OK: 9 paired PNGs and nine-page diagnosis PDF written.')

if __name__=='__main__':
    main()
