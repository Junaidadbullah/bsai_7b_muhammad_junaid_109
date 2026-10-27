"""Rubric-driven local smoke tests. A PASS does not grade reader protocol."""
from pathlib import Path
import math
import re
import pandas as pd
import numpy as np
from PIL import Image
from pypdf import PdfReader
import geolib

ROOT=Path(__file__).resolve().parent
REPORT=[]

def record(label,check,details=''):
    assert bool(check),f'FAIL: {label} {details}'
    line=f'PASS  {label}' + (f' :: {details}' if details else '')
    REPORT.append(line);print(line)


def main():
    req=['partA_charts.py','partA_diagnosis.pdf','partB_decisions.py','partB_output.txt',
         'partC_maps.py','partC_mapA.png','partC_mapB.png','partC_reader_results.csv',
         'partD_bubble.py','partD_bubble.png','partD_pcp.py','partD_pcp.png',
         'partD_choropleth.py','partD_choropleth.png','partE_justification.py','partE_justification.pdf',
         'partC_analysis.py','partC_output.txt','partC_experiment_analysis.md','README.md']
    missing=[str(x) for x in req if not (ROOT/x).is_file()]
    record('All mandatory named scripts and exports exist',not missing,repr(missing))
    record('Part A diagnosis exactly 9 pages',len(PdfReader(ROOT/'partA_diagnosis.pdf').pages)==9)
    record('Part E PDF exactly 1 page',len(PdfReader(ROOT/'partE_justification.pdf').pages)==1)
    image_paths=list((ROOT/'figures').glob('partA_case*.png'))+[ROOT/n for n in ['partC_mapA.png','partC_mapB.png','partD_bubble.png','partD_pcp.png','partD_choropleth.png']]
    image_paths += [ROOT/'figures'/'partB_overplotting.png',ROOT/'figures'/'partB_funnel.png']
    record('Exactly nine Part A case-pair images',len(list((ROOT/'figures').glob('partA_case*.png')))==9)
    for im in image_paths:
        with Image.open(im) as png:
            dpi=png.info.get('dpi',(0,0))
            record(f'{im.name} 300 dpi and sufficient pixels',
                   min(dpi)>=299 and min(png.size)>=1400,
                   f'{png.size[0]}x{png.size[1]} @ {dpi[0]:.1f} dpi')
    d=pd.read_csv(ROOT/'data'/'district_health.csv')
    f=geolib.read_geojson(ROOT/'data'/'districts.geojson')
    record('24 unique matching district joins',d.code.is_unique and set(d.code)=={x['code'] for x in f})
    record('Health count sum matches brief',int(d.cases.sum())==30564)
    record('Health population total matches brief',int(d.population.sum())==57857000)
    d['rate']=d.cases/d.population*100000
    record('D3 top three rate',d.nlargest(3,'rate').code.tolist()==['D19','D20','D21'])
    record('D3 pooled rate within brief tolerance',math.isclose(d.cases.sum()/d.population.sum()*100000,52.8,abs_tol=.05))
    hc=pd.read_csv(ROOT/'data'/'health_indicators.csv')
    cols=['gdp_pc','healthcare_access','urban_pct','median_age','cases_per_100k']
    record('D2 greedy axis order',geolib.corr_chain(hc,cols)==['healthcare_access','cases_per_100k','urban_pct','median_age','gdp_pc'])
    record('D2 health/access coefficient',math.isclose(hc.healthcare_access.corr(hc.cases_per_100k),-.799,abs_tol=.002))
    dr=pd.read_csv(ROOT/'data'/'county_crime.csv')
    record('Part C count/pop r matches',math.isclose(dr.crimes_reported.corr(dr.population),.935,abs_tol=.001))
    joined=pd.read_csv(ROOT/'partC_joined_data.csv')
    record('Part C 20 unique counties matched',len(joined)==20 and joined.code.is_unique)
    unused={x['code'] for x in f}-set(dr.code)
    record('Part C four unused polygons documented',unused=={'D21','D22','D23','D24'})
    raw=pd.read_csv(ROOT/'data'/'partC_reader_responses.csv')
    from partC_analysis import main as recompute_partc
    recompute_partc()
    final=pd.read_csv(ROOT/'partC_reader_results.csv')
    record('30 unmodified human-reading choices',len(raw)==30 and len(raw[['reader_id','map_id','rank']].drop_duplicates())==30)
    record('Exactly 5 paired readers',len(final)==5 and set(final.overlap_count)=={1,2})
    record('Mean overlap is 1.6',math.isclose(final.overlap_count.mean(),1.6))
    e_text='\n'.join(page.extract_text() for page in PdfReader(ROOT/'partE_justification.pdf').pages).lower()
    record('E describes rank scaling, no outdated z-score claim', 'percentile-rank' in e_text and 'z-score scaled' not in e_text)
    record('E describes the raw-count counterfactual',all(x in e_text for x in ['d17','d13','d09','d19','d20','d21']))
    record('B output documents PCA and funnel',all(token in (ROOT/'partB_output.txt').read_text() for token in ['83.6678%','248,784','outside 95%']))
    (ROOT/'validation_report.txt').write_text('\n'.join(REPORT)+'\n\nAll local automatic checks passed; individual reader reasons and independent identity cannot be verified by code.\n',encoding='utf-8')
    print(f'\nVALIDATION PASS: {len(REPORT)} checks. See validation_report.txt')

if __name__=='__main__':main()
