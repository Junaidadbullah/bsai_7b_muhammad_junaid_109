"""D3 | Equal-area, five-class disease rate map + separate raw-count bar chart."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import geolib
ROOT=Path(__file__).resolve().parent

def main():
    data=pd.read_csv(ROOT/'data'/'district_health.csv')
    feat=geolib.read_geojson(ROOT/'data'/'districts.geojson')
    fc={f['code'] for f in feat};dc=set(data.code)
    unmatched_data=sorted(dc-fc);unused_boundary=sorted(fc-dc)
    assert not unmatched_data and not unused_boundary and len(data)==len(feat)==24
    assert data.code.is_unique and (data.population>0).all()
    data['rate']=data.cases/data.population*100000
    fig,(bar_ax,map_ax)=plt.subplots(1,2,figsize=(15.5,7.8),gridspec_kw={'width_ratios':[1.30,1]})
    plot_df=data.nlargest(10,'cases').sort_values('cases')
    bar_ax.barh(plot_df.code,plot_df.cases,color='#3675a7')
    bar_ax.set_xlim(left=0);bar_ax.set_xlabel('Raw case count (absolute cases)')
    bar_ax.set_title('Raw case count is highest in D17',fontsize=13,pad=15)
    edges=geolib.choropleth(map_ax,feat,dict(zip(data.code,data.rate)),scheme='natural',k=5,
                            cmap='Blues',legend_title='Cases per 100,000 residents',fmt='{:.1f}',
                            legend_anchor=(1.02,1),legend_loc='upper left')
    map_ax.set_title('Normalized case rate | 5 natural-break classes\nLambert cylindrical equal-area',fontsize=13,pad=15)
    fig.suptitle('Outbreak intensity changes after population normalization',fontsize=16,weight='bold',y=.975)
    # Two separated lines in reserved footer space avoid printing over axis labels.
    fig.subplots_adjust(bottom=.19,top=.82,left=.06,right=.87,wspace=.28)
    source='Source: synthetic CDB601220 district_health.csv and districts.geojson (supplied 2026, fictional units).'
    fig.text(.055,.100,f'24/24 joins matched; missing data: 0; unused polygons: 0; suppressed/merged: 0. '
                      'Denominator: resident population; equal-area projection.',fontsize=9)
    fig.text(.055,.074,'Five Jenks natural-break edges: '+', '.join(f'{v:.1f}' for v in edges)+' cases per 100,000.',fontsize=9)
    fig.text(.055,.047,source,fontsize=9,color='#53616f')
    fig.savefig(ROOT/'partD_choropleth.png',dpi=300,bbox_inches='tight');plt.close(fig)
    print('D3: joins matched=24 unmatched=0; rate pooled=',data.cases.sum()/data.population.sum()*100000)
    print('D3: natural breaks=',edges)
    print('D3: count top3=',data.nlargest(3,'cases').code.tolist(),'rate top3=',data.nlargest(3,'rate').code.tolist())
if __name__=='__main__':main()
