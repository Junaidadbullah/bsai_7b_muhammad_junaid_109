"""Produce identical-boundary crime-count and crime-rate maps from course files.

The two stimuli differ only in the mapped attribute / denominator, not the
geometry, palette, classifier type, class count or labelling protocol.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import geolib

ROOT=Path(__file__).resolve().parent; DATA=ROOT/'data'

def main():
    crime=pd.read_csv(DATA/'county_crime.csv')
    assert crime.code.is_unique and (crime.population>0).all()
    all_features=geolib.read_geojson(DATA/'districts.geojson')
    lookup={f['code']:f for f in all_features}
    missed=sorted(set(crime.code)-set(lookup))
    unused=sorted(set(lookup)-set(crime.code))
    assert not missed, f'Unmatched county data rows: {missed}'
    assert unused==['D21','D22','D23','D24'],f'Unexpected polygons: {unused}'
    features=[lookup[c] for c in crime.code]
    crime['rate_per_100k']=crime.crimes_reported/crime.population*100000
    lat_ts=geolib._collection_lat_ts(features)
    for col,title,file,units,fmt in (
        ('crimes_reported','Map A | Number of reported crimes','partC_mapA.png','Reported crimes (count)','{:,.0f}'),
        ('rate_per_100k','Map B | Reported crimes per 100,000 residents','partC_mapB.png','Crimes per 100,000 residents','{:,.0f}')):
        fig=plt.figure(figsize=(13,8.5));ax=fig.add_axes([.045,.15,.62,.76]);guide=fig.add_axes([.76,.17,.21,.70]);guide.axis('off')
        edges=geolib.choropleth(ax,features,dict(zip(crime.code,crime[col])),scheme='natural',k=5,
                                cmap='Blues',legend_title=units,fmt=fmt,legend_loc='lower left',legend_anchor=(.02,.00))
        for f in features:
            lon,lat=geolib.representative_point(f['ring'])
            px,py=geolib.equal_area_xy([lon],[lat],lat_ts=lat_ts)
            ax.text(px[0],py[0],f['code'],ha='center',va='center',fontsize=8.3,color='#101923',weight='bold',zorder=10)
        ax.set_title('20 fictional counties | 5 natural-break classes | equal-area',fontsize=11,pad=15)
        guide.text(0,1.0,'COUNTY KEY',weight='bold',fontsize=12,va='top')
        for i,(code,county) in enumerate(zip(crime.code,crime.county)):
            guide.text(0,.95-i*.044,f'{code}  {county}',fontsize=8.8,va='top')
        fig.suptitle(title,fontsize=17,weight='bold',x=.045,y=.985,ha='left')
        fig.text(.045,.078,f'Boundaries: 20 matched D01–D20; 0 unmatched data rows; 4 unused polygons excluded: {", ".join(unused)}.',fontsize=9)
        fig.text(.045,.045,'Synthetic CDB601220 teaching data + course districts.geojson (2026); one Lambert cylindrical equal-area projection.',fontsize=8.5,color='#3b4652')
        fig.text(.045,.018,'Class intervals are printed in the map legend. Darker blue = more of the quantity named in the legend.',fontsize=8.5,color='#3b4652')
        fig.savefig(ROOT/file,dpi=300,bbox_inches='tight');plt.close(fig)
        print(file,'breaks:',[round(e,2) for e in edges])
    crime.to_csv(ROOT/'partC_joined_data.csv',index=False)
    print(f'COUNTY JOIN: matched={len(features)}, missing_data_rows={len(missed)}, unused_boundary_polygons={len(unused)}')
    print('Top 3 by count:',crime.nlargest(3,'crimes_reported').county.tolist())
    print('Top 3 by rate:',crime.nlargest(3,'rate_per_100k').county.tolist())
    print('Count/population Pearson r=',round(crime.crimes_reported.corr(crime.population),4))

if __name__=='__main__':main()
